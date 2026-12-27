# Copyright 2025 Valeo.


"""Latent-Query Encoder Module.

Paper: https://arxiv.org/abs/2103.03206
"""

from functools import partial

import jax
import jax.nn.initializers as init
import jax.numpy as jnp
from flax import linen as nn

from vmax import mode as _mode
from vmax.agents import datatypes
from vmax.agents.networks import encoders
from vmax.agents.networks.encoders.embedding_utils import encode_five_modalities


class LQAttention(nn.Module):
    """Latent-Query attention module.

    Applies cross- and self-attention with an optional weight sharing mechanism.

    Args:
        depth: Number of attention blocks.
        num_latents: Number of latent vectors.
        latent_num_heads: Number of self-attention heads.
        latent_head_features: Feature size per latent head.
        cross_num_heads: Number of cross-attention heads.
        cross_head_features: Feature size per cross-attention head.
        ff_mult: Multiplier for the feedforward layers.
        attn_dropout: Dropout probability in attention.
        ff_dropout: Dropout probability in feedforward blocks.
        tie_layer_weights: If True, layer weights are shared across blocks.

    """

    depth: int = 4
    num_latents: int = 64
    latent_num_heads: int = 2
    latent_head_features: int = 64
    cross_num_heads: int = 2
    cross_head_features: int = 64
    ff_mult: int = 4
    attn_dropout: float = 0.0
    ff_dropout: float = 0.0
    tie_layer_weights: bool = False

    @nn.compact
    def __call__(self, x, mask=None):
        """Forward pass of the LQ attention module.

        Args:
            x: Input tensor.
            mask: Input mask.

        Returns:
            Output tensor after applying attention.

        """
        bs, dim = x.shape[0], x.shape[-1]
        compute_dtype = _mode.get_compute_dtype()

        # Learnable latent feature
        latents = self.param("latents", init.normal(), (self.num_latents, dim * self.ff_mult)).astype(compute_dtype)
        latent = jnp.broadcast_to(latents[None, :, :], (bs, *latents.shape))

        # Cross, self attention and feedforward layers
        cross_attn = partial(
            encoders.AttentionLayer,
            heads=self.cross_num_heads,
            head_features=self.cross_head_features,
            dropout=self.attn_dropout,
        )
        self_attn = partial(
            encoders.AttentionLayer,
            heads=self.latent_num_heads,
            head_features=self.latent_head_features,
            dropout=self.attn_dropout,
        )
        ff = partial(encoders.FeedForward, mult=self.ff_mult, dropout=self.ff_dropout)

        # Optionally share weights across repeats - Page 2 paper Perceiver
        if self.tie_layer_weights:
            ca = cross_attn(name="cross_attn")
            sa = self_attn(name="self_attn")
            cf = ff(name="cross_ff")
            lf = ff(name="self_ff")
        for i in range(self.depth):
            rz_c = encoders.ReZero(name=f"rezero_cross_{i}" if self.tie_layer_weights else f"rezero_cross{i}")
            rz_s = encoders.ReZero(name=f"rezero_self_{i}")
            ca_layer = ca if self.tie_layer_weights else cross_attn(name=f"cross_attn_{i}")
            cf_layer = cf if self.tie_layer_weights else ff(name=f"cross_ff_{i}")
            sa_layer = sa if self.tie_layer_weights else self_attn(name=f"latent_attn_{i}")
            lf_layer = lf if self.tie_layer_weights else ff(name=f"latent_ff_{i}")
            latent += rz_c(ca_layer(latent, x, mask_k=mask))
            latent += rz_c(cf_layer(latent))
            latent += rz_s(sa_layer(latent))
            latent += rz_s(lf_layer(latent))

        return latent


class LQEncoder(nn.Module):
    """Latent-Query encoder module.

    Encodes the input observations by building individual embeddings followed by the LQ attention module.

    Args:
        unflatten_fn: Function to unflatten the input observations.
        embedding_layer_sizes: Sizes for MLP embedding layers.
        embedding_activation: Activation function for the embeddings.
        encoder_depth: Depth of the encoder.
        dk: Projection dimension.
        num_latents: Number of latent tokens.
        latent_num_heads: Number of latent self-attention heads.
        latent_head_features: Feature size per latent head.
        cross_num_heads: Number of cross-attention heads.
        cross_head_features: Feature size per cross-attention head.
        ff_mult: Multiplier for the feedforward network.
        attn_dropout: Dropout factor in attention.
        ff_dropout: Dropout factor in feedforward network.
        tie_layer_weights: If true, reuses weights across attention blocks.

    """

    unflatten_fn: callable = lambda x: x
    embedding_layer_sizes: tuple[int] = (256, 256)
    embedding_activation: datatypes.ActivationFn = nn.relu
    encoder_depth: int = 4
    dk: int = 64
    num_latents: int = 64
    latent_num_heads: int = 2
    latent_head_features: int = 64
    cross_num_heads: int = 2
    cross_head_features: int = 64
    ff_mult: int = 4
    attn_dropout: float = 0.0
    ff_dropout: float = 0.0
    tie_layer_weights: bool = False

    @nn.compact
    def __call__(self, obs: jax.Array) -> jax.Array:
        """Forward pass of the LQ encoder."""
        encs, masks = encode_five_modalities(
            self,
            obs,
            self.unflatten_fn,
            self.dk,
            self.embedding_layer_sizes,
            self.embedding_activation,
        )
        output = LQAttention(
            depth=self.encoder_depth,
            num_latents=self.num_latents,
            latent_num_heads=self.latent_num_heads,
            latent_head_features=self.latent_head_features,
            cross_num_heads=self.cross_num_heads,
            cross_head_features=self.cross_head_features,
            ff_mult=self.ff_mult,
            attn_dropout=self.attn_dropout,
            ff_dropout=self.ff_dropout,
            tie_layer_weights=self.tie_layer_weights,
            name="lq_attention",
        )(jnp.concatenate(encs, axis=1), jnp.concatenate(masks, axis=1))
        return output.mean(axis=1)
