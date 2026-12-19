# Copyright 2026 V-MaxFX Contributors.

"""Parity tests for batched Wayformer fast path and contiguous AttentionLayer."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import vmax
from vmax.agents.networks.encoders import attention_utils, wayformer


def _make_dummy_unflatten():
    """Return a deterministic unflatten_fn matching Wayformer's 5-modality input."""
    # Sizes: sdc (1, 5, 4), other (4, 5, 4), rg (16, 4), tl (3, 5, 3), gps (6, 2)
    sizes = [1 * 5 * 4, 4 * 5 * 4, 16 * 4, 3 * 5 * 3, 6 * 2]
    total = sum(sizes)

    def unflatten(obs: jax.Array):
        bs = obs.shape[0]
        parts = []
        offset = 0
        for sz in sizes:
            parts.append(obs[:, offset : offset + sz])
            offset += sz
        sdc = parts[0].reshape(bs, 1, 5, 4)
        other = parts[1].reshape(bs, 4, 5, 4)
        rg = parts[2].reshape(bs, 16, 4)
        tl = parts[3].reshape(bs, 3, 5, 3)
        gps = parts[4].reshape(bs, 6, 2)

        sdc_mask = jnp.ones((bs, 1, 5), dtype=jnp.bool_)
        other_mask = (jnp.arange(4)[None, :, None] < 3) & jnp.ones((bs, 4, 5), dtype=jnp.bool_)
        rg_mask = (jnp.arange(16)[None, :] < 12) & jnp.ones((bs, 16), dtype=jnp.bool_)
        tl_mask = (jnp.arange(3)[None, :, None] < 2) & jnp.ones((bs, 3, 5), dtype=jnp.bool_)
        return (sdc, other, rg, tl, gps), (sdc_mask, other_mask, rg_mask, tl_mask)

    return unflatten, total


@pytest.mark.parametrize("fusion_type", ["late", "hierarchical", "early"])
def test_wayformer_fastpath_matches_reference_forward_and_gradients(fusion_type: str):
    """Batched/fused Wayformer apply matches reference Flax module path in FP32."""
    unflatten, obs_dim = _make_dummy_unflatten()
    enc = wayformer.WayformerEncoder(
        unflatten_fn=unflatten,
        embedding_layer_sizes=(16, 16),
        attention_depth=2,
        dk=16,
        num_latents=8,
        latent_num_heads=2,
        latent_head_features=8,
        ff_mult=2,
        attn_dropout=0.0,
        ff_dropout=0.0,
        fusion_type=fusion_type,
    )

    rng = jax.random.PRNGKey(0)
    k_init, k_obs, k_scale = jax.random.split(rng, 3)
    obs = jax.random.normal(k_obs, (4, obs_dim), dtype=jnp.float32)

    with vmax.compute_dtype("float32"):
        variables = enc.init(k_init, obs)
        # Perturb ReZero scales away from zero so all attention/FF blocks actively contribute.
        def _nonzero_rezero(path, leaf):
            if any(getattr(p, "key", None) == "scale" for p in path):
                return jax.random.uniform(k_scale, leaf.shape, minval=0.1, maxval=0.9, dtype=leaf.dtype)
            return leaf

        variables = jax.tree.map_with_path(_nonzero_rezero, variables)

        # capture_intermediates=True forces the reference Flax module path cleanly.
        def ref_loss(v):
            y, _ = enc.apply(v, obs, capture_intermediates=True)
            return jnp.mean(y**2)

        def fast_loss(v):
            y = enc.apply(v, obs)
            return jnp.mean(y**2)

        # Strict IEEE FP32 parity (disables Ampere/Ada TF32 matmul rounding differences).
        with jax.default_matmul_precision("highest"):
            y_ref, _ = enc.apply(variables, obs, capture_intermediates=True)
            y_fast = enc.apply(variables, obs)
            assert float(jnp.max(jnp.abs(y_ref - y_fast))) < 1e-6

            l_ref, g_ref = jax.value_and_grad(ref_loss)(variables)
            l_fast, g_fast = jax.value_and_grad(fast_loss)(variables)
            assert abs(float(l_ref - l_fast)) < 1e-6
            max_grad_diff = max(
                float(jnp.max(jnp.abs(a - b)))
                for a, b in zip(jax.tree.leaves(g_ref), jax.tree.leaves(g_fast), strict=True)
            )
            assert max_grad_diff < 1e-6

        # Default matmul precision (TF32 on NVIDIA Ampere/Ada) remains tightly aligned.
        y_ref_def, _ = enc.apply(variables, obs, capture_intermediates=True)
        y_fast_def = enc.apply(variables, obs)
        assert float(jnp.max(jnp.abs(y_ref_def - y_fast_def))) < 5e-4


def test_wayformer_fastpath_bf16_isolation_and_fallback():
    """Opt-in bfloat16 works cleanly and leaves default float32 untouched."""
    unflatten, obs_dim = _make_dummy_unflatten()
    enc = wayformer.WayformerEncoder(
        unflatten_fn=unflatten,
        embedding_layer_sizes=(16,),
        attention_depth=2,
        dk=16,
        num_latents=8,
        latent_num_heads=2,
        latent_head_features=8,
        ff_mult=2,
        fusion_type="late",
    )
    obs = jax.random.normal(jax.random.PRNGKey(1), (4, obs_dim), dtype=jnp.float32)
    variables = enc.init(jax.random.PRNGKey(2), obs)

    with vmax.compute_dtype("bfloat16"):
        y_bf16 = enc.apply(variables, obs)
        assert y_bf16.dtype == jnp.bfloat16

    with vmax.compute_dtype("float32"):
        y_fp32 = enc.apply(variables, obs)
        assert y_fp32.dtype == jnp.float32


def test_standalone_wayformer_attention_bf16_float32_input_parity():
    """Standalone WayformerAttention with float32 input under bfloat16 matches reference dtype & FP32 softmax."""
    attn = wayformer.WayformerAttention(
        depth=2,
        num_latents=8,
        num_heads=2,
        head_features=8,
        ff_mult=1,
        attn_dropout=0.0,
        ff_dropout=0.0,
    )
    k_init, k_x, k_scale = jax.random.split(jax.random.PRNGKey(11), 3)
    x_f32 = jax.random.normal(k_x, (3, 10, 16), dtype=jnp.float32)
    mask = jnp.arange(10)[None, :] < jnp.array([[8], [5], [10]])

    with vmax.compute_dtype("float32"):
        variables = attn.init(k_init, x_f32, mask)

        def _nonzero_rezero(path, leaf):
            if any(getattr(p, "key", None) == "scale" for p in path):
                return jax.random.uniform(k_scale, leaf.shape, minval=0.2, maxval=0.8, dtype=leaf.dtype)
            return leaf

        variables = jax.tree.map_with_path(_nonzero_rezero, variables)

        with jax.default_matmul_precision("highest"):
            y_ref_f32, _ = attn.apply(variables, x_f32, mask, capture_intermediates=True)
            y_fast_f32 = attn.apply(variables, x_f32, mask)
            assert y_ref_f32.dtype == jnp.float32
            assert y_fast_f32.dtype == jnp.float32
            assert float(jnp.max(jnp.abs(y_ref_f32 - y_fast_f32))) < 1e-6

        hlo_f32 = jax.jit(lambda v, x, m: attn.apply(v, x, m)).lower(variables, x_f32, mask).as_text()
        assert "bf16" not in hlo_f32

    with vmax.compute_dtype("bfloat16"):
        y_ref_bf16, _ = attn.apply(variables, x_f32, mask, capture_intermediates=True)
        y_fast_bf16 = attn.apply(variables, x_f32, mask)
        assert y_ref_bf16.dtype == jnp.bfloat16
        assert y_fast_bf16.dtype == jnp.bfloat16
        assert float(jnp.max(jnp.abs(y_ref_bf16.astype(jnp.float32) - y_fast_bf16.astype(jnp.float32)))) < 5e-2

        hlo_bf16 = jax.jit(lambda v, x, m: attn.apply(v, x, m)).lower(variables, x_f32, mask).as_text()
        assert "bf16" in hlo_bf16
        # Softmax exponential must remain strictly float32.
        exp_lines = [line for line in hlo_bf16.splitlines() if "exponential" in line]
        assert exp_lines, "Expected softmax exponential op in lowered HLO"
        assert all("bf16" not in line and "f32" in line for line in exp_lines), exp_lines


def test_attention_layer_mask_q_and_mask_k_parity():
    """Contiguous (b, h, i, j) AttentionLayer matches reference (b, i, j, h) formulation."""
    layer = attention_utils.AttentionLayer(heads=4, head_features=8, dropout=0.0)
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(7), 3)
    x = jax.random.normal(k1, (3, 6, 32), dtype=jnp.float32)
    ctx = jax.random.normal(k2, (3, 10, 32), dtype=jnp.float32)
    mask_k = jnp.arange(10)[None, :] < jnp.array([[7], [4], [10]])
    mask_q = jnp.arange(6)[None, :] < jnp.array([[5], [3], [6]])

    variables = layer.init(k3, x, ctx, mask_k=mask_k, mask_q=mask_q, deterministic=True)
    y = layer.apply(variables, x, ctx, mask_k=mask_k, mask_q=mask_q, deterministic=True)

    # Independent reference using explicit (b, i, j, h) layout.
    p = variables["params"]
    q = jnp.dot(x, p["Dense_0"]["kernel"]).reshape(3, 6, 4, 8)
    k = jnp.dot(ctx, p["Dense_1"]["kernel"]).reshape(3, 10, 4, 8)
    v = jnp.dot(ctx, p["Dense_2"]["kernel"]).reshape(3, 10, 4, 8)
    sim = jnp.einsum("b i h d, b j h d -> b i j h", q, k) * jnp.asarray(8**-0.5, jnp.float32)
    big_neg = jnp.finfo(jnp.float32).min
    sim = jnp.where(mask_k[:, None, :, None], sim, big_neg)
    sim = jnp.where(mask_q[:, :, None, None], sim, big_neg)
    attn = jax.nn.softmax(sim, axis=-2)
    out = jnp.einsum("b i j h, b j h d -> b i h d", attn, v).reshape(3, 6, 32)
    y_ref = jnp.dot(out, p["Dense_3"]["kernel"]) + p["Dense_3"]["bias"]

    assert float(jnp.max(jnp.abs(y - y_ref))) < 1e-5


@pytest.mark.parametrize("fusion_type", ["late", "early"])
@pytest.mark.parametrize(("num_latents", "head_features"), [(8, 16), (32, 8)])
def test_wayformer_reassociation_and_fallback_branches_parity(
    fusion_type: str,
    num_latents: int,
    head_features: int,
):
    """Both K/Q reassociated (d*L < hd*(d+L)) and standard branches match Flax reference."""
    unflatten, obs_dim = _make_dummy_unflatten()
    enc = wayformer.WayformerEncoder(
        unflatten_fn=unflatten,
        embedding_layer_sizes=(16,),
        attention_depth=2,
        dk=16,
        num_latents=num_latents,
        latent_num_heads=2,
        latent_head_features=head_features,
        ff_mult=2,
        fusion_type=fusion_type,
    )
    k_init, k_obs, k_scale = jax.random.split(jax.random.PRNGKey(19), 3)
    obs = jax.random.normal(k_obs, (4, obs_dim), dtype=jnp.float32)
    variables = enc.init(k_init, obs)
    variables = jax.tree.map_with_path(
        lambda path, leaf: (
            jax.random.uniform(k_scale, leaf.shape, minval=0.2, maxval=0.8, dtype=leaf.dtype)
            if any(getattr(p, "key", None) == "scale" for p in path)
            else leaf
        ),
        variables,
    )
    with vmax.compute_dtype("float32"), jax.default_matmul_precision("highest"):
        y_ref, _ = enc.apply(variables, obs, capture_intermediates=True)
        y_fast = enc.apply(variables, obs)
        assert float(jnp.max(jnp.abs(y_ref - y_fast))) < 1e-6


@pytest.mark.parametrize("use_mask_q", [False, True])
@pytest.mark.parametrize("use_mask_k", [False, True])
def test_local_attention_layer_dot_product_attention_parity(use_mask_q: bool, use_mask_k: bool):
    """LocalAttentionLayer using jax.nn.dot_product_attention matches reference einsum+softmax forward & grad."""
    layer = attention_utils.LocalAttentionLayer(heads=4, head_features=8, dropout=0.0)
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(29), 4)
    bs, nq, nk, k_nbr = 3, 6, 12, 5
    x = jax.random.normal(k1, (bs, nq, 32), dtype=jnp.float32)
    ctx = jax.random.normal(k2, (bs, nk, 32), dtype=jnp.float32)
    index_pairs = jax.random.randint(k3, (bs, nq, k_nbr), 0, nk)
    mask_k = (jnp.arange(nk)[None, :] < jnp.array([[0], [4], [12]])) if use_mask_k else None
    mask_q = (jnp.arange(nq)[None, :] < jnp.array([[0], [3], [6]])) if use_mask_q else None

    variables = layer.init(k4, x, ctx, index_pairs, mask_q=mask_q, mask_k=mask_k, deterministic=True)

    def ref_apply(p, x_in):
        q = (jnp.dot(x_in, p["Dense_0"]["kernel"]) + p["Dense_0"]["bias"]).reshape(bs, nq, 4, 8)
        k = jnp.dot(ctx, p["Dense_1"]["kernel"])
        v = jnp.dot(ctx, p["Dense_2"]["kernel"])
        k = jnp.take_along_axis(k[:, :, None, :], index_pairs[:, :, :, None], axis=1).reshape(bs, nq, k_nbr, 4, 8)
        v = jnp.take_along_axis(v[:, :, None, :], index_pairs[:, :, :, None], axis=1).reshape(bs, nq, k_nbr, 4, 8)
        sim = jnp.einsum("b i h d, b i k h d -> b i k h", q, k) * jnp.asarray(8**-0.5, jnp.float32)
        big_neg = jnp.finfo(jnp.float32).min
        if mask_q is not None:
            sim = jnp.where(mask_q[:, :, None, None], sim, big_neg)
        if mask_k is not None:
            mk = jnp.take_along_axis(mask_k[:, :, None], index_pairs[:, :, :], axis=1)
            sim = jnp.where(mk[:, :, :, None], sim, big_neg)
        attn = jax.nn.softmax(sim, axis=-2)
        out = jnp.einsum("b i k h, b i k h d -> b i h d", attn, v).reshape(bs, nq, 32)
        return jnp.dot(out, p["Dense_3"]["kernel"]) + p["Dense_3"]["bias"]

    with vmax.compute_dtype("float32"), jax.default_matmul_precision("highest"):
        y = layer.apply(variables, x, ctx, index_pairs, mask_q=mask_q, mask_k=mask_k, deterministic=True)
        y_ref = ref_apply(variables["params"], x)
        assert jnp.all(jnp.isfinite(y))
        assert float(jnp.max(jnp.abs(y - y_ref))) < 1e-5

        g = jax.grad(
            lambda x_in: jnp.mean(
                layer.apply(variables, x_in, ctx, index_pairs, mask_q=mask_q, mask_k=mask_k, deterministic=True) ** 2,
            ),
        )(x)
        g_ref = jax.grad(lambda x_in: jnp.mean(ref_apply(variables["params"], x_in) ** 2))(x)
        assert jnp.all(jnp.isfinite(g))
        assert float(jnp.max(jnp.abs(g - g_ref))) < 1e-5
