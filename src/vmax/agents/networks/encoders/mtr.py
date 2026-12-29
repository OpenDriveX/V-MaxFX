# Copyright 2025 Valeo.


"""Motion Transformer Encoder.

Paper: https://arxiv.org/abs/2209.13508
"""

from functools import partial

import jax
import jax.numpy as jnp
from flax import linen as nn

from vmax.agents import datatypes
from vmax.agents.networks import encoders
from vmax.agents.networks.encoders.embedding_utils import encode_five_modalities


class MTRAttention(nn.Module):
    """Motion Transformer Attention module.

    Applies local attention guided by nearest neighbor indices for motion data.

    Args:
        depth: Number of attention blocks.
        num_heads: Number of attention heads.
        head_features: Feature size per attention head.
        ff_mult: Multiplier for the feedforward layer.
        attn_dropout: Dropout probability for attention.
        ff_dropout: Dropout probability for feedforward.
        k: Number of neighbors to use.

    """

    depth: int = 4
    num_heads: int = 2
    head_features: int = 64
    ff_mult: int = 4
    attn_dropout: float = 0.0
    ff_dropout: float = 0.0
    k: int = 8

    @nn.compact
    def __call__(self, latent, x, mask_latent=None, mask_x=None):
        """Compute the forward pass of the MTR attention module.

        Args:
            latent: Latent tensor.
            x: Input tensor.
            mask_latent: Mask for the latent tensor.
            mask_x: Mask for the input tensor.

        Returns:
            Updated latent tensor.

        """
        x = x.reshape(x.shape[0], x.shape[1], -1)
        latent = latent.reshape(latent.shape[0], latent.shape[1], -1)

        attn = partial(
            encoders.LocalAttentionLayer,
            heads=self.num_heads,
            head_features=self.head_features,
            dropout=self.attn_dropout,
        )
        ff = partial(encoders.FeedForward, mult=self.ff_mult, dropout=self.ff_dropout)

        knn = jax.vmap(lambda x, y, mask_y=None: encoders.nearest_neighbors_jax(x, y, self.k, mask_y))

        index_pairs = knn(latent, x, mask_y=mask_x)
        rz = encoders.ReZero(name="rezero_0")
        latent += rz(attn(name="attn_0")(latent, x, index_pairs, mask_q=mask_latent, mask_k=mask_x))

        for i in range(1, self.depth):
            rz = encoders.ReZero(name=f"rezero_{i}")
            index_pairs = knn(latent, x, mask_y=mask_x)
            latent += rz(attn(name=f"attn_{i}")(latent, x, index_pairs, mask_k=mask_x))
            latent += rz(ff(name=f"ff_{i}")(latent))

        return latent


class MTREncoder(nn.Module):
    """Motion Transformer Encoder module.

    Builds embeddings and applies MTR attention to encode the motion input.

    Args:
        unflatten_fn: Function to unflatten the input observation.
        embedding_layer_sizes: Sizes of the MLP embedding layers.
        embedding_activation: Activation function for the embeddings.
        encoder_depth: Depth of the encoder.
        num_latents: Number of latent tokens.
        latent_num_heads: Number of attention heads for latent space.
        latent_head_features: Feature size per latent head.
        ff_mult: Feedforward multiplier.
        ff_dropout: Dropout probability for feedforward.
        attn_dropout: Dropout probability for attention.
        dk: Projection dimension.
        k: Number of neighbors in local attention.

    """

    unflatten_fn: callable = lambda x: x
    embedding_layer_sizes: tuple[int] = (256, 256)
    embedding_activation: datatypes.ActivationFn = nn.relu
    encoder_depth: int = 4
    num_latents: int = 64
    latent_num_heads: int = 2
    latent_head_features: int = 16
    ff_mult: int = 4
    ff_dropout: float = 0.0
    attn_dropout: float = 0.0
    dk: int = 64
    k: int = 8

    @nn.compact
    def __call__(self, obs: jax.Array) -> jax.Array:
        """Forward pass of the MTR encoder."""
        encs, masks = encode_five_modalities(
            self,
            obs,
            self.unflatten_fn,
            self.dk,
            self.embedding_layer_sizes,
            self.embedding_activation,
            temporal_pool=True,
            tl_pe_name="tl_pe",
        )
        output = MTRAttention(
            depth=self.encoder_depth,
            num_heads=self.latent_num_heads,
            head_features=self.latent_head_features,
            ff_mult=self.ff_mult,
            attn_dropout=self.attn_dropout,
            ff_dropout=self.ff_dropout,
            k=self.k,
            name="mtr_attention",
        )(jnp.concatenate(encs, axis=1), encs[1], mask_latent=jnp.concatenate(masks, axis=1), mask_x=masks[1])
        return output.mean(axis=1)
