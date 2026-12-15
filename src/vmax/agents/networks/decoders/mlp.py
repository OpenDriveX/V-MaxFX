# Copyright 2025 Valeo.


"""Multi-layer perceptron network module."""

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from flax import linen as nn

from vmax import mode as _mode
from vmax.agents import datatypes


class MLP(nn.Module):
    """Multi-layer perceptron network composed of dense layers with optional dropout."""

    layer_sizes: Sequence[int] = (256, 256)
    activation: datatypes.ActivationFn = nn.relu
    dropout_rate: float | None = None
    kernel_init: datatypes.Initializer = nn.initializers.lecun_uniform()

    @nn.compact
    def __call__(self, x: jax.Array, training: bool = False) -> jax.Array:
        """Run a forward pass through the MLP."""
        compute_dtype = _mode.get_compute_dtype()
        last_idx = len(self.layer_sizes) - 1
        for i, size in enumerate(self.layer_sizes):
            # Keep final output projection in float32 so distribution/value heads stay FP32.
            layer_dtype = jnp.float32 if i == last_idx else compute_dtype
            x = nn.Dense(
                size,
                kernel_init=self.kernel_init,
                dtype=layer_dtype,
                param_dtype=jnp.float32,
                name=f"hidden_{i}",
            )(x)

            if i != last_idx:
                x = self.activation(x)
            if self.dropout_rate is not None:
                x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=not training)

        return x
