# Copyright 2025 Valeo.

"""Wayformer encoder module.

Paper: https://arxiv.org/abs/2207.05844
"""

from functools import partial

import jax
import jax.nn.initializers as init
import jax.numpy as jnp
from flax import linen as nn

from vmax import mode as _mode
from vmax.agents import datatypes
from vmax.agents.networks import encoders


_MODALITY_ATTN_NAMES = (
    "sdc_traj_attention",
    "other_traj_attention",
    "rg_attention",
    "tl_attention",
    "gps_path_attention",
)


def _dense_apply(x: jax.Array, params: dict, dtype: jnp.dtype) -> jax.Array:
    y = jnp.dot(x.astype(dtype), params["kernel"].astype(dtype))
    if "bias" in params:
        y = y + params["bias"].astype(dtype)
    return y


def _ff_apply(x: jax.Array, params: dict, dtype: jnp.dtype) -> jax.Array:
    x = _dense_apply(x, params["Dense_0"], dtype)
    x = nn.gelu(x)
    return _dense_apply(x, params["Dense_1"], dtype)


def _use_mvo_reassoc(n_k: int, d_ctx: int, num_latents: int, heads: int, head_features: int, d_out: int) -> bool:
    """Return True when ((attn @ ctx) @ (W_v @ W_o)) strictly cuts FLOPs and eliminates V materialization."""
    dim = heads * head_features
    old_flops = (n_k * d_ctx + num_latents * n_k + num_latents * d_out) * dim
    new_flops = (n_k + d_out) * num_latents * heads * d_ctx
    return new_flops < old_flops


def _cross_attn_unbatched_q(
    latents: jax.Array,
    ctx: jax.Array,
    mask_k: jax.Array | None,
    params: dict,
    heads: int,
    head_features: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Cross-attention with unbatched latent Q and optimal K/Q and V/O algebraic reassociation."""
    bs, n_k, d_ctx = ctx.shape[0], ctx.shape[1], ctx.shape[2]
    num_latents = latents.shape[0]
    dim = heads * head_features
    d_out = params["Dense_3"]["kernel"].shape[-1]
    scale = jnp.asarray(head_features**-0.5, dtype)

    latents = latents.astype(dtype)
    ctx = ctx.astype(dtype)
    q = jnp.dot(latents, params["Dense_0"]["kernel"].astype(dtype)).reshape(num_latents, heads, head_features) * scale
    w_k = params["Dense_1"]["kernel"].astype(dtype)
    w_v = params["Dense_2"]["kernel"].astype(dtype)

    # Exact algebraic reassociation: (ctx @ W_k) @ q^T == ctx @ (W_k @ q^T).
    # Avoids materializing K and cuts FLOPs whenever d_ctx * L < hd * (d_ctx + L),
    # while keeping sim and V as separate contiguous GEMMs (no concat/slice copy overhead).
    if d_ctx * num_latents < head_features * (d_ctx + num_latents):
        m_qk = jnp.einsum("d h c, l h c -> d h l", w_k.reshape(d_ctx, heads, head_features), q).reshape(
            d_ctx,
            heads * num_latents,
        )
        sim = jnp.transpose(jnp.dot(ctx, m_qk).reshape(bs, n_k, heads, num_latents), (0, 2, 3, 1)).astype(jnp.float32)
    else:
        k = jnp.dot(ctx, w_k).reshape(bs, n_k, heads, head_features)
        sim = jnp.einsum("i h d, b j h d -> b h i j", q, k).astype(jnp.float32)

    if mask_k is not None:
        sim = jnp.where(mask_k[:, None, None, :], sim, jnp.finfo(jnp.float32).min)
    attn = nn.softmax(sim, axis=-1).astype(dtype)

    # Exact algebraic reassociation: (attn @ (ctx @ W_v)) @ W_o == (attn @ ctx) @ (W_v @ W_o).
    # Eliminates materializing and transposing (B, n_k, H*D_h) V when n_k is large (e.g. rg=200, early=280).
    if _use_mvo_reassoc(n_k, d_ctx, num_latents, heads, head_features, d_out):
        w_o = params["Dense_3"]["kernel"].astype(dtype).reshape(heads, head_features, d_out)
        m_vo = jnp.einsum("d h c, h c o -> h d o", w_v.reshape(d_ctx, heads, head_features), w_o).reshape(
            heads * d_ctx,
            d_out,
        )
        agg = jax.lax.batch_matmul(attn.reshape(bs, heads * num_latents, n_k), ctx).reshape(
            bs,
            heads,
            num_latents,
            d_ctx,
        )
        y = jnp.dot(jnp.swapaxes(agg, 1, 2).reshape(bs, num_latents, heads * d_ctx), m_vo)
        if "bias" in params["Dense_3"]:
            y = y + params["Dense_3"]["bias"].astype(dtype)
        return y

    v = jnp.dot(ctx, w_v).reshape(bs, n_k, heads, head_features)
    out = jnp.einsum("b h i j, b j h d -> b i h d", attn, v).reshape(bs, num_latents, dim)
    return _dense_apply(out, params["Dense_3"], dtype)


def _self_attn_direct(
    x: jax.Array,
    params: dict,
    heads: int,
    head_features: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Self-attention with fused FP32 QKV GEMM (0-ULP) and separate BF16 GEMMs."""
    bs, seq_len = x.shape[0], x.shape[1]
    dim = heads * head_features
    scale = jnp.asarray(head_features**-0.5, dtype)

    x = x.astype(dtype)
    if dtype == jnp.float32:
        wqkv = jnp.concatenate(
            [params["Dense_0"]["kernel"], params["Dense_1"]["kernel"], params["Dense_2"]["kernel"]],
            axis=-1,
        ).astype(dtype)
        q, k, v = jnp.split(jnp.dot(x, wqkv), 3, axis=-1)
        q = q.reshape(bs, seq_len, heads, head_features) * scale
        k = k.reshape(bs, seq_len, heads, head_features)
        v = v.reshape(bs, seq_len, heads, head_features)
    else:
        q = jnp.dot(x, params["Dense_0"]["kernel"].astype(dtype)).reshape(bs, seq_len, heads, head_features) * scale
        k = jnp.dot(x, params["Dense_1"]["kernel"].astype(dtype)).reshape(bs, seq_len, heads, head_features)
        v = jnp.dot(x, params["Dense_2"]["kernel"].astype(dtype)).reshape(bs, seq_len, heads, head_features)

    sim = jnp.einsum("b i h d, b j h d -> b h i j", q, k).astype(jnp.float32)
    attn = nn.softmax(sim, axis=-1).astype(dtype)
    out = jnp.einsum("b h i j, b j h d -> b i h d", attn, v).reshape(bs, seq_len, dim)
    return _dense_apply(out, params["Dense_3"], dtype)


def _has_wayformer_attn_params(params: dict, depth: int) -> bool:
    if "latents" not in params or "rezero_0" not in params or "attn_0" not in params or "ff_0" not in params:
        return False
    return all(
        f"rezero_{i}" in params and f"attn_{i}" in params and f"ff_{i}" in params
        for i in range(1, depth)
    )


def _wayformer_attn_fast(
    x: jax.Array,
    mask: jax.Array | None,
    params: dict,
    depth: int,
    heads: int,
    head_features: int,
    dtype: jnp.dtype,
) -> jax.Array:
    latents = params["latents"].astype(dtype)
    x_flat = x.reshape(x.shape[0], x.shape[1], -1)
    rz0 = params["rezero_0"]["scale"].astype(dtype)
    latent = latents[None, :, :] + rz0 * _cross_attn_unbatched_q(
        latents,
        x_flat,
        mask,
        params["attn_0"],
        heads,
        head_features,
        dtype,
    )
    latent = latent + rz0 * _ff_apply(latent, params["ff_0"], dtype)
    for i in range(1, depth):
        rzi = params[f"rezero_{i}"]["scale"].astype(dtype)
        latent = latent + rzi * _self_attn_direct(latent, params[f"attn_{i}"], heads, head_features, dtype)
        latent = latent + rzi * _ff_apply(latent, params[f"ff_{i}"], dtype)
    return latent


def _stack_param_trees(trees: list[dict]) -> dict:
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *trees)


def _batched_dense(x: jax.Array, params: dict, dtype: jnp.dtype) -> jax.Array:
    y = jax.lax.dot_general(x.astype(dtype), params["kernel"].astype(dtype), (((3,), (1,)), ((0,), (0,))))
    if "bias" in params:
        y = y + params["bias"].astype(dtype)[:, None, None, :]
    return y


def _batched_ff(x: jax.Array, params: dict, dtype: jnp.dtype) -> jax.Array:
    h = nn.gelu(_batched_dense(x, params["Dense_0"], dtype))
    return _batched_dense(h, params["Dense_1"], dtype)


def _batched_self_attn(
    x: jax.Array,
    params: dict,
    heads: int,
    head_features: int,
    dtype: jnp.dtype,
) -> jax.Array:
    num_mod, bs, seq_len = x.shape[0], x.shape[1], x.shape[2]
    dim = heads * head_features
    scale = jnp.asarray(head_features**-0.5, dtype)
    x = x.astype(dtype)
    if dtype == jnp.float32:
        wqkv = jnp.concatenate(
            [params["Dense_0"]["kernel"], params["Dense_1"]["kernel"], params["Dense_2"]["kernel"]],
            axis=-1,
        ).astype(dtype)
        qkv = jax.lax.dot_general(x, wqkv, (((3,), (1,)), ((0,), (0,))))
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q = q.reshape(num_mod, bs, seq_len, heads, head_features) * scale
        k = k.reshape(num_mod, bs, seq_len, heads, head_features)
        v = v.reshape(num_mod, bs, seq_len, heads, head_features)
    else:
        q = (
            jax.lax.dot_general(x, params["Dense_0"]["kernel"].astype(dtype), (((3,), (1,)), ((0,), (0,)))).reshape(
                num_mod,
                bs,
                seq_len,
                heads,
                head_features,
            )
            * scale
        )
        k = jax.lax.dot_general(x, params["Dense_1"]["kernel"].astype(dtype), (((3,), (1,)), ((0,), (0,)))).reshape(
            num_mod,
            bs,
            seq_len,
            heads,
            head_features,
        )
        v = jax.lax.dot_general(x, params["Dense_2"]["kernel"].astype(dtype), (((3,), (1,)), ((0,), (0,)))).reshape(
            num_mod,
            bs,
            seq_len,
            heads,
            head_features,
        )
    sim = jnp.einsum("m b i h d, m b j h d -> m b h i j", q, k).astype(jnp.float32)
    attn = nn.softmax(sim, axis=-1).astype(dtype)
    ao = jnp.einsum("m b h i j, m b j h d -> m b i h d", attn, v).reshape(num_mod, bs, seq_len, dim)
    return _batched_dense(ao, params["Dense_3"], dtype)


def _run_batched_modality_attentions(
    encs: tuple[jax.Array, ...],
    masks: tuple[jax.Array | None, ...],
    mod_params: list[dict],
    depth: int,
    heads: int,
    head_features: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Batch latent Q/K reassociation, V/O reassociation, output projections, and FF/self-attn blocks."""
    bs = encs[0].shape[0]
    d_ctx = encs[0].reshape(bs, encs[0].shape[1], -1).shape[-1]
    dim = heads * head_features
    d_out = mod_params[0]["attn_0"]["Dense_3"]["kernel"].shape[-1]
    scale = jnp.asarray(head_features**-0.5, dtype)
    num_mod = len(mod_params)

    lat_stack = jnp.stack([p["latents"].astype(dtype) for p in mod_params], axis=0)  # [5, L, D]
    num_latents = lat_stack.shape[1]

    # Single batched Q projection across all 5 modalities (5 GEMMs -> 1).
    wq_stack = jnp.stack([p["attn_0"]["Dense_0"]["kernel"].astype(dtype) for p in mod_params], axis=0)
    wk_stack = jnp.stack([p["attn_0"]["Dense_1"]["kernel"].astype(dtype) for p in mod_params], axis=0)
    wv_stack = jnp.stack([p["attn_0"]["Dense_2"]["kernel"].astype(dtype) for p in mod_params], axis=0)
    q_stack = jnp.einsum("m l d, m d k -> m l k", lat_stack, wq_stack).reshape(
        num_mod,
        num_latents,
        heads,
        head_features,
    ) * scale

    use_reassoc = d_ctx * num_latents < head_features * (d_ctx + num_latents)
    m_qk_stack = (
        jnp.einsum("m d h c, m l h c -> m d h l", wk_stack.reshape(num_mod, d_ctx, heads, head_features), q_stack)
        .reshape(num_mod, d_ctx, heads * num_latents)
        if use_reassoc
        else None
    )

    projected_outs: dict[int, jax.Array] = {}
    std_indices: list[int] = []
    std_raw_outs: list[jax.Array] = []
    for m_idx, (enc, m) in enumerate(zip(encs, masks, strict=True)):
        ctx = enc.reshape(bs, enc.shape[1], -1).astype(dtype)
        n_k = ctx.shape[1]
        if m_qk_stack is not None:
            sim = jnp.transpose(
                jnp.dot(ctx, m_qk_stack[m_idx]).reshape(bs, n_k, heads, num_latents),
                (0, 2, 3, 1),
            ).astype(jnp.float32)
        else:
            k = jnp.dot(ctx, wk_stack[m_idx]).reshape(bs, n_k, heads, head_features)
            sim = jnp.einsum("i h d, b j h d -> b h i j", q_stack[m_idx], k).astype(jnp.float32)
        if m is not None:
            sim = jnp.where(m[:, None, None, :], sim, jnp.finfo(jnp.float32).min)
        attn = nn.softmax(sim, axis=-1).astype(dtype)

        if _use_mvo_reassoc(n_k, d_ctx, num_latents, heads, head_features, d_out):
            d3 = mod_params[m_idx]["attn_0"]["Dense_3"]
            w_o = d3["kernel"].astype(dtype).reshape(heads, head_features, d_out)
            m_vo = jnp.einsum("d h c, h c o -> h d o", wv_stack[m_idx].reshape(d_ctx, heads, head_features), w_o)
            agg = jax.lax.batch_matmul(attn.reshape(bs, heads * num_latents, n_k), ctx).reshape(
                bs,
                heads,
                num_latents,
                d_ctx,
            )
            y = jnp.dot(
                jnp.swapaxes(agg, 1, 2).reshape(bs, num_latents, heads * d_ctx),
                m_vo.reshape(heads * d_ctx, d_out),
            )
            if "bias" in d3:
                y = y + d3["bias"].astype(dtype)
            projected_outs[m_idx] = y
        else:
            v = jnp.dot(ctx, wv_stack[m_idx]).reshape(bs, n_k, heads, head_features)
            std_indices.append(m_idx)
            std_raw_outs.append(jnp.einsum("b h i j, b j h d -> b i h d", attn, v).reshape(bs, num_latents, dim))

    if std_indices:
        std_out_params = _stack_param_trees([mod_params[i]["attn_0"]["Dense_3"] for i in std_indices])
        std_proj = _batched_dense(jnp.stack(std_raw_outs, axis=0), std_out_params, dtype)
        for pos, m_idx in enumerate(std_indices):
            projected_outs[m_idx] = std_proj[pos]

    cross_stack = jnp.stack([projected_outs[i] for i in range(num_mod)], axis=0)  # [5, B, L, D]

    rz0 = jnp.stack([p["rezero_0"]["scale"].astype(dtype) for p in mod_params], axis=0)  # [5, 1]
    lat_b = lat_stack[:, None, :, :] + rz0[:, None, None, :] * cross_stack  # [5, B, L, D]

    ff0_params = _stack_param_trees([p["ff_0"] for p in mod_params])
    lat_b = lat_b + rz0[:, None, None, :] * _batched_ff(lat_b, ff0_params, dtype)

    for i in range(1, depth):
        rzi = jnp.stack([p[f"rezero_{i}"]["scale"].astype(dtype) for p in mod_params], axis=0)
        ai_params = _stack_param_trees([p[f"attn_{i}"] for p in mod_params])
        ffi_params = _stack_param_trees([p[f"ff_{i}"] for p in mod_params])
        lat_b = lat_b + rzi[:, None, None, :] * _batched_self_attn(lat_b, ai_params, heads, head_features, dtype)
        lat_b = lat_b + rzi[:, None, None, :] * _batched_ff(lat_b, ffi_params, dtype)

    return lat_b  # [5, B, L, D]


class WayformerAttention(nn.Module):
    """Wayformer attention module.

    This module performs attention using a latent representation and cross attention.

    Args:
        depth: Number of layers.
        num_latents: Number of latent vectors.
        num_heads: Number of attention heads.
        head_features: Feature size per head.
        ff_mult: Feedforward multiplier.
        attn_dropout: Dropout factor in attention.
        ff_dropout: Dropout factor in feedforward network.

    """

    depth: int = 2
    num_latents: int = 32
    num_heads: int = 2
    head_features: int = 16
    ff_mult: int = 1
    attn_dropout: float = 0.0
    ff_dropout: float = 0.0

    @nn.compact
    def __call__(self, x, mask=None):
        """Forward pass of the Wayformer attention module.

        Args:
            x: Input tensor.
            mask: Input mask.

        Returns:
            Output tensor.

        """
        compute_dtype = _mode.get_compute_dtype()
        params = self.variables.get("params")
        if (
            not self.is_initializing()
            and not self.is_mutable_collection("intermediates")
            and self.attn_dropout == 0.0
            and self.ff_dropout == 0.0
            and params is not None
            and _has_wayformer_attn_params(params, self.depth)
        ):
            return _wayformer_attn_fast(
                x,
                mask,
                params,
                self.depth,
                self.num_heads,
                self.head_features,
                compute_dtype,
            )

        bs, dim = x.shape[0], x.shape[-1]
        latents = self.param("latents", init.normal(), (self.num_latents, dim * self.ff_mult)).astype(compute_dtype)
        latent = jnp.broadcast_to(latents[None, :, :], (bs, *latents.shape))
        x = x.reshape(x.shape[0], x.shape[1], -1)

        attn = partial(
            encoders.AttentionLayer,
            heads=self.num_heads,
            head_features=self.head_features,
            dropout=self.attn_dropout,
        )
        ff = partial(encoders.FeedForward, mult=self.ff_mult, dropout=self.ff_dropout)
        rz = encoders.ReZero(name="rezero_0")
        latent += rz(attn(name="attn_0")(latent, x, mask_k=mask))
        latent += rz(ff(name="ff_0")(latent))

        for i in range(1, self.depth):
            rz = encoders.ReZero(name=f"rezero_{i}")
            latent += rz(attn(name=f"attn_{i}")(latent))
            latent += rz(ff(name=f"ff_{i}")(latent))

        return latent


class WayformerEncoder(nn.Module):
    """Wayformer encoder module.

    This module encodes the observations using separate embeddings and applies the Wayformer attention.

    Args:
        unflatten_fn: Function to unflatten input observations.
        embedding_layer_sizes: Tuple with sizes of the MLP embedding layers.
        embedding_activation: Activation function in the MLP embedding.
        attention_depth: Depth of the attention layers.
        dk: Projection dimension.
        num_latents: Number of latent vectors.
        latent_num_heads: Number of attention heads for the latent layer.
        latent_head_features: Feature size per head in the latent layer.
        ff_mult: Multiplier used in the feedforward network.
        attn_dropout: Dropout probability in attention.
        ff_dropout: Dropout probability in the feedforward network.
        fusion_type: Fusion strategy.

    """

    unflatten_fn: callable = lambda x: x
    embedding_layer_sizes: tuple[int] = (256, 256)
    embedding_activation: datatypes.ActivationFn = nn.relu
    attention_depth: int = 2
    dk: int = 64
    num_latents: int = 64
    latent_num_heads: int = 4
    latent_head_features: int = 64
    ff_mult: int = 2
    attn_dropout: float = 0.0
    ff_dropout: float = 0.0
    fusion_type: str = "late"

    @nn.compact
    def __call__(self, obs: jax.Array) -> jax.Array:
        """Forward pass of the Wayformer encoder.

        Args:
            obs: Input observation tensor.

        Returns:
            Output encoded tensor.

        """
        features, masks = self.unflatten_fn(obs)

        sdc_traj_features, other_traj_features, rg_features, tl_features, gps_path_features = features
        sdc_traj_valid_mask, other_traj_valid_mask, rg_valid_mask, tl_valid_mask = masks

        num_objects, timestep_agent = other_traj_features.shape[-3:-1]
        num_roadgraph = rg_features.shape[-2]
        target_len = gps_path_features.shape[-2]
        num_light, timestep_tl = tl_features.shape[-3:-1]

        # Latent encoding - Projection (Page 3 paper)
        # We found the simple transformation Projection(xi) = relu(Wxi + b)
        # Latent encoding
        sdc_traj_encoding = encoders.build_mlp_embedding(
            sdc_traj_features,
            self.dk,
            self.embedding_layer_sizes,
            self.embedding_activation,
            "sdc_traj_enc",
        )
        other_traj_encoding = encoders.build_mlp_embedding(
            other_traj_features,
            self.dk,
            self.embedding_layer_sizes,
            self.embedding_activation,
            "other_traj_enc",
        )
        rg_encoding = encoders.build_mlp_embedding(
            rg_features,
            self.dk,
            self.embedding_layer_sizes,
            self.embedding_activation,
            "rg_enc",
        )
        tl_encoding = encoders.build_mlp_embedding(
            tl_features,
            self.dk,
            self.embedding_layer_sizes,
            self.embedding_activation,
            "tl_enc",
        )
        gps_path_encoding = encoders.build_mlp_embedding(
            gps_path_features,
            self.dk,
            self.embedding_layer_sizes,
            self.embedding_activation,
            "gps_path_enc",
        )

        # Positional Encoding - Page 3 paper (cast to compute_dtype; master params stay FP32)
        compute_dtype = _mode.get_compute_dtype()
        sdc_traj_encoding += jnp.expand_dims(
            self.param("sdc_traj_pe", init.normal(), (1, timestep_agent, self.dk)).astype(compute_dtype),
            0,
        )
        other_traj_encoding += jnp.expand_dims(
            self.param("other_traj_pe", init.normal(), (num_objects, timestep_agent, self.dk)).astype(compute_dtype),
            0,
        )
        rg_encoding += jnp.expand_dims(
            self.param("rg_pe", init.normal(), (num_roadgraph, self.dk)).astype(compute_dtype),
            0,
        )
        tl_encoding += jnp.expand_dims(
            self.param("tj_pe", init.normal(), (num_light, timestep_tl, self.dk)).astype(compute_dtype),
            0,
        )
        gps_path_encoding += jnp.expand_dims(
            self.param("gps_path_pe", init.normal(), (target_len, self.dk)).astype(compute_dtype),
            0,
        )

        # Temporal Encoding
        temp_pe_agents = self.param("temp_pe_agents", init.normal(), (timestep_agent,)).astype(compute_dtype)
        temp_pe_tl = self.param("temp_pe_tl", init.normal(), (timestep_tl,)).astype(compute_dtype)
        sdc_traj_encoding += temp_pe_agents[None, None, :, None]
        other_traj_encoding += temp_pe_agents[None, None, :, None]
        tl_encoding += temp_pe_tl[None, None, :, None]

        # Rearrange embeddings with temporal dim
        sdc_traj_encoding = sdc_traj_encoding.reshape(sdc_traj_encoding.shape[0], -1, sdc_traj_encoding.shape[-1])
        other_traj_encoding = other_traj_encoding.reshape(
            other_traj_encoding.shape[0],
            -1,
            other_traj_encoding.shape[-1],
        )
        tl_encoding = tl_encoding.reshape(tl_encoding.shape[0], -1, tl_encoding.shape[-1])

        # Masks
        sdc_traj_valid_mask = sdc_traj_valid_mask.reshape(sdc_traj_valid_mask.shape[0], -1)
        other_traj_valid_mask = other_traj_valid_mask.reshape(other_traj_valid_mask.shape[0], -1)
        tl_valid_mask = tl_valid_mask.reshape(tl_valid_mask.shape[0], -1)
        gps_path_mask = jnp.ones(gps_path_encoding.shape[:-1])

        # Only self attention mechanism in wayformer
        self_attn = partial(
            WayformerAttention,
            num_latents=self.num_latents,
            num_heads=self.latent_num_heads,
            head_features=self.latent_head_features,
            ff_mult=self.ff_mult,
            attn_dropout=self.attn_dropout,
            ff_dropout=self.ff_dropout,
        )

        params = self.variables.get("params")
        use_batched_modalities = (
            not self.is_initializing()
            and not self.is_mutable_collection("intermediates")
            and self.attn_dropout == 0.0
            and self.ff_dropout == 0.0
            and params is not None
            and all(
                name in params and _has_wayformer_attn_params(params[name], self.attention_depth)
                for name in _MODALITY_ATTN_NAMES
            )
        )

        # Early Fusion - fuse after attention for all types of features
        if self.fusion_type == "early":
            # Concat the embeddings then apply self attention on the input concatenated
            concat_embeddings = jnp.concatenate(
                [sdc_traj_encoding, other_traj_encoding, rg_encoding, tl_encoding, gps_path_encoding],
                axis=1,
            )
            concat_masks = jnp.concatenate(
                [
                    sdc_traj_valid_mask,
                    other_traj_valid_mask,
                    rg_valid_mask,
                    tl_valid_mask,
                    gps_path_mask,
                ],
                axis=1,
            )
            output = self_attn(depth=self.attention_depth, name="concat_attention")(
                concat_embeddings,
                concat_masks,
            )

        elif self.fusion_type == "late":
            if use_batched_modalities:
                lat_b = _run_batched_modality_attentions(
                    (sdc_traj_encoding, other_traj_encoding, rg_encoding, tl_encoding, gps_path_encoding),
                    (sdc_traj_valid_mask, other_traj_valid_mask, rg_valid_mask, tl_valid_mask, None),
                    [params[name] for name in _MODALITY_ATTN_NAMES],
                    self.attention_depth,
                    self.latent_num_heads,
                    self.latent_head_features,
                    compute_dtype,
                )
                return lat_b.mean(axis=(0, 2))

            # Late Fusion - fuse after attention for all types of features
            # Self attention all features embeddings
            output_sdc_traj = self_attn(depth=self.attention_depth, name="sdc_traj_attention")(
                sdc_traj_encoding,
                sdc_traj_valid_mask,
            )
            output_other_traj = self_attn(depth=self.attention_depth, name="other_traj_attention")(
                other_traj_encoding,
                other_traj_valid_mask,
            )
            output_rg = self_attn(depth=self.attention_depth, name="rg_attention")(rg_encoding, rg_valid_mask)
            output_tl = self_attn(depth=self.attention_depth, name="tl_attention")(tl_encoding, tl_valid_mask)
            output_gps_path = self_attn(depth=self.attention_depth, name="gps_path_attention")(gps_path_encoding)

            # [B,M,D]
            output = jnp.concatenate(
                [output_sdc_traj, output_other_traj, output_rg, output_tl, output_gps_path],
                axis=-2,
            )

        elif self.fusion_type == "hierarchical":
            if use_batched_modalities:
                lat_b = _run_batched_modality_attentions(
                    (sdc_traj_encoding, other_traj_encoding, rg_encoding, tl_encoding, gps_path_encoding),
                    (sdc_traj_valid_mask, other_traj_valid_mask, rg_valid_mask, tl_valid_mask, None),
                    [params[name] for name in _MODALITY_ATTN_NAMES],
                    self.attention_depth,
                    self.latent_num_heads,
                    self.latent_head_features,
                    compute_dtype,
                )
                output = jnp.transpose(lat_b, (1, 0, 2, 3)).reshape(
                    sdc_traj_encoding.shape[0],
                    5 * self.num_latents,
                    -1,
                )
            else:
                # Do both attention for each features + self attention after concatenation
                output_sdc_traj = self_attn(depth=self.attention_depth, name="sdc_traj_attention")(
                    sdc_traj_encoding,
                    sdc_traj_valid_mask,
                )
                output_other_traj = self_attn(depth=self.attention_depth, name="other_traj_attention")(
                    other_traj_encoding,
                    other_traj_valid_mask,
                )
                output_rg = self_attn(depth=self.attention_depth, name="rg_attention")(rg_encoding, rg_valid_mask)
                output_tl = self_attn(depth=self.attention_depth, name="tl_attention")(tl_encoding, tl_valid_mask)
                output_gps_path = self_attn(depth=self.attention_depth, name="gps_path_attention")(gps_path_encoding)

                # [B,M,D]
                output = jnp.concatenate(
                    [output_sdc_traj, output_other_traj, output_rg, output_tl, output_gps_path],
                    axis=-2,
                )

            # Self attention after concatenation of single attention per features
            output = self_attn(depth=self.attention_depth, name="concat_attention")(
                output,
                None,
            )

        # average over latent dimensions
        output = output.mean(axis=1)
        return output
