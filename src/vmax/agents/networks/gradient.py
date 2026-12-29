# Copyright 2024 The Brax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Source: https://github.com/google/brax/blob/main/brax/training/gradients.py

"""Brax training gradient utility functions."""

from collections.abc import Callable
from typing import Any

import flax
import jax
import jax.numpy as jnp
import optax
from jax import flatten_util


@flax.struct.dataclass
class FlatAdamState:
    """Contiguous 1D Adam optimizer state eliminating per-leaf CUDA kernel launches."""

    count: jax.Array
    mu: jax.Array
    nu: jax.Array


def flat_pmean(flat_grad: jax.Array, pmap_axis_name: str | None) -> jax.Array:
    """Average a contiguous 1D gradient vector across ``pmap_axis_name`` when multi-device."""
    if pmap_axis_name is None:
        return flat_grad
    from vmax.agents.pipeline import pmap as _pmap

    if jax.device_count() == 1 or _pmap.is_single_device_bypass_axis(pmap_axis_name):
        return flat_grad
    if jax.lax.axis_size(pmap_axis_name) == 1:
        return flat_grad
    return jax.lax.pmean(flat_grad, axis_name=pmap_axis_name)


def _flat_adam_update(
    flat_g: jax.Array,
    opt_state: FlatAdamState,
    learning_rate: float | Callable[[jax.Array], jax.Array],
    b1: float,
    b2: float,
    eps: float,
    *,
    acc_dtype: Any = None,
) -> tuple[jax.Array, FlatAdamState]:
    dtype = jnp.result_type(opt_state.mu.dtype, flat_g.dtype, jnp.float32) if acc_dtype is None else acc_dtype
    g = flat_g.astype(dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    b1_a = jnp.asarray(b1, dtype=dtype)
    b2_a = jnp.asarray(b2, dtype=dtype)
    eps_a = jnp.asarray(eps, dtype=dtype)
    step_lr = learning_rate(opt_state.count) if callable(learning_rate) else learning_rate
    lr_a = jnp.asarray(step_lr, dtype=dtype)
    max_i32 = jnp.int32(jnp.iinfo(jnp.int32).max)
    count = jnp.where(opt_state.count < max_i32, opt_state.count + jnp.int32(1), opt_state.count)
    mu = b1_a * opt_state.mu.astype(dtype) + (one - b1_a) * g
    nu = b2_a * opt_state.nu.astype(dtype) + (one - b2_a) * (g * g)
    m_hat = mu / (one - b1_a**count)
    v_hat = nu / (one - b2_a**count)
    updates = (-lr_a) * (m_hat / (jnp.sqrt(v_hat) + eps_a))
    return updates, FlatAdamState(
        count=count,
        mu=mu.astype(opt_state.mu.dtype),
        nu=nu.astype(opt_state.nu.dtype),
    )


def flat_adam_step(
    flat_params: jax.Array,
    flat_grads: jax.Array,
    opt_state: FlatAdamState,
    learning_rate: float | Callable[[jax.Array], jax.Array],
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    *,
    target_flat_params: jax.Array | None = None,
    tau: float | None = None,
):
    """Fused single-kernel Adam update + parameter apply (+ optional target EMA)."""
    acc_dtype = jnp.result_type(flat_params.dtype, opt_state.mu.dtype, jnp.float32)
    updates, new_state = _flat_adam_update(
        flat_grads,
        opt_state,
        learning_rate,
        b1,
        b2,
        eps,
        acc_dtype=acc_dtype,
    )
    new_params = flat_params + updates.astype(flat_params.dtype)
    if target_flat_params is not None and tau is not None:
        dtype = flat_params.dtype
        tau_a = jnp.asarray(tau, dtype=dtype)
        new_target = tau_a * new_params + (jnp.asarray(1.0, dtype=dtype) - tau_a) * target_flat_params
        return new_params, new_target, new_state
    return new_params, new_state


class FlatAdamOptimizer:
    """Optax-compatible Adam optimizer storing moments in contiguous 1D FP32 arrays."""

    _is_flat_adam = True

    def __init__(
        self,
        learning_rate: float | Callable[[jax.Array], jax.Array],
        b1: float = 0.9,
        b2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.learning_rate = learning_rate
        self.b1 = b1
        self.b2 = b2
        self.eps = eps

    def init(self, params: Any) -> FlatAdamState:
        flat_p, _ = flatten_util.ravel_pytree(params)
        zeros = jnp.zeros_like(flat_p)
        return FlatAdamState(count=jnp.zeros((), dtype=jnp.int32), mu=zeros, nu=zeros)

    def update(self, updates: Any, state: Any, params: Any = None) -> tuple[Any, Any]:
        if not isinstance(state, FlatAdamState):
            fallback = optax.adam(self.learning_rate, b1=self.b1, b2=self.b2, eps=self.eps)
            return fallback.update(updates, state, params)
        del params
        flat_g, unravel = flatten_util.ravel_pytree(updates)
        flat_step, new_state = _flat_adam_update(
            flat_g,
            state,
            self.learning_rate,
            self.b1,
            self.b2,
            self.eps,
        )
        out_dtype = jnp.result_type(state.mu.dtype, flat_g.dtype)
        return unravel(flat_step.astype(out_dtype)), new_state


def flat_adam(
    learning_rate: float | Callable[[jax.Array], jax.Array],
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> FlatAdamOptimizer:
    """Create a contiguous flat-vector Adam optimizer matching ``optax.adam`` to ~1 ULP."""
    return FlatAdamOptimizer(learning_rate=learning_rate, b1=b1, b2=b2, eps=eps)


def can_use_flat_adam(optimizer: Any, opt_state: Any, params: Any) -> bool:
    """Return True if ``(optimizer, opt_state, params)`` can execute the fused flat Adam path."""
    if not (getattr(optimizer, "_is_flat_adam", False) and isinstance(opt_state, FlatAdamState)):
        return False
    leaves = jax.tree.leaves(params)
    return bool(leaves) and all(jnp.asarray(x).dtype == jnp.float32 for x in leaves)


def loss_and_pgrad(loss_fn: Callable[..., float], pmap_axis_name: str | None, has_aux: bool = False):
    """Compute the loss and averaged gradients of the loss function.

    Args:
        loss_fn: A function that computes the loss.
        pmap_axis_name: The name of the pmapped axis for gradient averaging.
        has_aux: Flag indicating if auxiliary data is returned.

    Returns:
        The original value and grad function if no axis is provided,
        otherwise a function returning averaged gradients.

    """
    g = jax.value_and_grad(loss_fn, has_aux=has_aux)
    if pmap_axis_name is None:
        return g

    def h(*args, **kwargs):
        from vmax.agents.pipeline import pmap as _pmap

        value, grad = g(*args, **kwargs)
        # Single-device pmean is an identity; skipping it avoids emitting per-leaf
        # collective ops inside lax.scan that disable XLA fusion/command-buffers in
        # JAX >= 0.8, and also supports explicit num_devices=1 on multi-GPU hosts.
        if jax.device_count() == 1 or _pmap.is_single_device_bypass_axis(pmap_axis_name):
            return value, grad
        if jax.lax.axis_size(pmap_axis_name) == 1:
            return value, grad
        flat_grad, unravel = jax.flatten_util.ravel_pytree(grad)
        mean_flat = jax.lax.pmean(flat_grad, axis_name=pmap_axis_name)
        return value, unravel(mean_flat)

    return h


def gradient_update_fn(
    loss_fn: Callable[..., float],
    optimizer: optax.GradientTransformation,
    pmap_axis_name: str | None,
    has_aux: bool = False,
) -> callable:
    """Wrapper of the loss function that apply gradient updates.

    Args:
      loss_fn: The loss function.
      optimizer: The optimizer to apply gradients.
      pmap_axis_name: If relevant, the name of the pmap axis to synchronize
        gradients.
      has_aux: Whether the loss_fn has auxiliary data.

    Returns:
      A function that takes the same argument as the loss function plus the
      optimizer state. The output of this function is the loss, the new parameter,
      and the new optimizer state.

    """
    loss_and_pgrad_fn = loss_and_pgrad(loss_fn, pmap_axis_name=pmap_axis_name, has_aux=has_aux)

    def f(*args, optimizer_state):
        value, grads = loss_and_pgrad_fn(*args)
        params_update, optimizer_state = optimizer.update(grads, optimizer_state)
        params = optax.apply_updates(args[0], params_update)
        return value, params, optimizer_state

    return f
