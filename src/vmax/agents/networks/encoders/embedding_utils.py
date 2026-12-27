# Copyright 2025 Valeo.


"""Module containing utility functions for constructing MLP embeddings and 5-modality tokens."""

import jax
import jax.nn.initializers as init
import jax.numpy as jnp
from flax import linen as nn

from vmax import mode as _mode


_MODALITY_ENC_NAMES = ("sdc_traj_enc", "other_traj_enc", "rg_enc", "tl_enc", "gps_path_enc")


def build_mlp_embedding(input_features, output_size, hidden_sizes, activation_fn, name_prefix):
    """Build an MLP embedding network with optional opt-in compute dtype."""
    compute_dtype = _mode.get_compute_dtype()
    x = input_features
    for i, hidden_size in enumerate(hidden_sizes):
        x = nn.Dense(hidden_size, dtype=compute_dtype, param_dtype=jnp.float32, name=f"{name_prefix}_layer_{i}")(x)
        if activation_fn:
            x = activation_fn(x)

    return nn.Dense(output_size, dtype=compute_dtype, param_dtype=jnp.float32, name=f"{name_prefix}_output")(x)


def _masked_temporal_max_pool(enc: jax.Array, mask: jax.Array) -> tuple[jax.Array, jax.Array]:
    pooled = nn.max_pool(enc - jnp.inf * ~jnp.expand_dims(mask, -1), (1, 1, enc.shape[2])).squeeze(2)
    return jnp.where(pooled == -jnp.inf, 0, pooled), jnp.max(mask, axis=-1)


def encode_five_modalities(
    module: nn.Module,
    obs: jax.Array,
    unflatten_fn,
    dk: int,
    embedding_layer_sizes: tuple[int, ...],
    embedding_activation,
    *,
    temporal_pool: bool = False,
    add_temporal_pe: bool = False,
    flatten_temporal: bool = True,
    tl_pe_name: str = "tj_pe",
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """Embed 5 observation modalities, add positional/temporal encodings, and format token masks."""
    features, masks = unflatten_fn(obs)
    _sdc_feat, other_feat, rg_feat, tl_feat, gps_feat = features
    sdc_mask, other_mask, rg_mask, tl_mask = masks

    num_objects, timestep_agent = other_feat.shape[-3:-1]
    num_roadgraph = rg_feat.shape[-2]
    target_len = gps_feat.shape[-2]
    num_light, timestep_tl = tl_feat.shape[-3:-1]

    sdc_enc, other_enc, rg_enc, tl_enc, gps_enc = (
        build_mlp_embedding(feat, dk, embedding_layer_sizes, embedding_activation, name)
        for feat, name in zip(features, _MODALITY_ENC_NAMES, strict=True)
    )

    if temporal_pool:
        sdc_enc, sdc_mask = _masked_temporal_max_pool(sdc_enc, sdc_mask)
        other_enc, other_mask = _masked_temporal_max_pool(other_enc, other_mask)
        tl_enc, tl_mask = _masked_temporal_max_pool(tl_enc, tl_mask)
        pe_specs = (
            ("sdc_traj_pe", (1, dk)),
            ("other_traj_pe", (num_objects, dk)),
            ("rg_pe", (num_roadgraph, dk)),
            (tl_pe_name, (num_light, dk)),
            ("gps_path_pe", (target_len, dk)),
        )
    else:
        pe_specs = (
            ("sdc_traj_pe", (1, timestep_agent, dk)),
            ("other_traj_pe", (num_objects, timestep_agent, dk)),
            ("rg_pe", (num_roadgraph, dk)),
            (tl_pe_name, (num_light, timestep_tl, dk)),
            ("gps_path_pe", (target_len, dk)),
        )

    compute_dtype = _mode.get_compute_dtype()
    encs = [
        enc + jnp.expand_dims(module.param(pe_name, init.normal(), pe_shape).astype(compute_dtype), 0)
        for enc, (pe_name, pe_shape) in zip((sdc_enc, other_enc, rg_enc, tl_enc, gps_enc), pe_specs, strict=True)
    ]
    sdc_enc, other_enc, rg_enc, tl_enc, gps_enc = encs

    if add_temporal_pe:
        temp_pe_agents = module.param("temp_pe_agents", init.normal(), (timestep_agent,)).astype(compute_dtype)
        temp_pe_tl = module.param("temp_pe_tl", init.normal(), (timestep_tl,)).astype(compute_dtype)
        sdc_enc += temp_pe_agents[None, None, :, None]
        other_enc += temp_pe_agents[None, None, :, None]
        tl_enc += temp_pe_tl[None, None, :, None]

    if flatten_temporal and not temporal_pool:
        sdc_enc = sdc_enc.reshape(sdc_enc.shape[0], -1, sdc_enc.shape[-1])
        other_enc = other_enc.reshape(other_enc.shape[0], -1, other_enc.shape[-1])
        tl_enc = tl_enc.reshape(tl_enc.shape[0], -1, tl_enc.shape[-1])
        sdc_mask = sdc_mask.reshape(sdc_mask.shape[0], -1)
        other_mask = other_mask.reshape(other_mask.shape[0], -1)
        tl_mask = tl_mask.reshape(tl_mask.shape[0], -1)

    gps_mask = jnp.ones(gps_enc.shape[:-1], dtype=bool if temporal_pool else jnp.float32)
    return (sdc_enc, other_enc, rg_enc, tl_enc, gps_enc), (sdc_mask, other_mask, rg_mask, tl_mask, gps_mask)
