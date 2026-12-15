# Copyright 2025 Valeo.


"""Module containing utility functions for constructing MLP embeddings."""

import jax.numpy as jnp
from flax import linen as nn

from vmax import mode as _mode


def build_mlp_embedding(input_features, output_size, hidden_sizes, activation_fn, name_prefix):
    """Build an MLP embedding network with optional opt-in compute dtype."""
    compute_dtype = _mode.get_compute_dtype()
    x = input_features
    for i, hidden_size in enumerate(hidden_sizes):
        x = nn.Dense(hidden_size, dtype=compute_dtype, param_dtype=jnp.float32, name=f"{name_prefix}_layer_{i}")(x)
        if activation_fn:
            x = activation_fn(x)

    output = nn.Dense(output_size, dtype=compute_dtype, param_dtype=jnp.float32, name=f"{name_prefix}_output")(x)

    return output
