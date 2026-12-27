# Copyright 2025 Valeo.


"""MLP encoder."""

import jax
import jax.numpy as jnp
from flax import linen as nn

from vmax.agents import datatypes
from vmax.agents.networks import decoders, encoders
from vmax.agents.networks.encoders.embedding_utils import _MODALITY_ENC_NAMES


class MLPEncoder(nn.Module):
    """MLP encoder module.

    Encodes input features via MLPs after applying masking and flattening operations.

    Args:
        unflatten_fn: Function to unflatten the input observations.
        embedding_layer_sizes: Tuple of layer sizes for the MLP embedding.
        embedding_activation: Activation function for the embedding MLP.
        dk: Projection dimension for the latent space.
        concat_layer_sizes: Sizes of the MLP layers used for concatenation.
        concat_activation: Activation function for the concatenation MLP.

    """

    unflatten_fn: callable = lambda x: x
    embedding_layer_sizes: tuple[int] = (256, 256)
    embedding_activation: datatypes.ActivationFn = nn.relu
    dk: int = 64
    concat_layer_sizes: tuple[int] = (256, 256)
    concat_activation: datatypes.ActivationFn = nn.relu

    @nn.compact
    def __call__(self, obs: jax.Array) -> jax.Array:
        """Perform the forward pass of the MLP encoder.

        Args:
            obs: Observation tensor.

        Returns:
            Encoded output tensor.

        """
        features, masks = self.unflatten_fn(obs)
        masked_flat = [
            (jnp.where(m[..., None], f, 0) if m is not None else f).reshape(f.shape[0], -1)
            for f, m in zip(features, (*masks, None), strict=True)
        ]
        encoded = [
            encoders.build_mlp_embedding(f, self.dk, self.embedding_layer_sizes, self.embedding_activation, name)
            for f, name in zip(masked_flat, _MODALITY_ENC_NAMES, strict=True)
        ]
        return decoders.MLP(layer_sizes=self.concat_layer_sizes, activation=self.concat_activation)(
            jnp.concatenate(encoded, axis=1),
        )
