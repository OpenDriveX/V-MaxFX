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

"""Parallel map utility functions."""

import contextlib
import contextvars
import functools
from typing import Any

import jax
import jax.numpy as jnp

from vmax import mode as _mode


_SINGLE_DEVICE_BYPASS_AXES: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "vmax_single_device_bypass_axes",
    default=frozenset(),
)


def is_single_device_bypass_axis(axis_name: str | None) -> bool:
    """Return True if ``axis_name`` is currently bypassed under single-device JIT."""
    return axis_name is not None and axis_name in _SINGLE_DEVICE_BYPASS_AXES.get()


@contextlib.contextmanager
def _bypass_collective_axis(axis_name: str):
    cur = _SINGLE_DEVICE_BYPASS_AXES.get()
    token = _SINGLE_DEVICE_BYPASS_AXES.set(cur | {axis_name})
    try:
        yield
    finally:
        _SINGLE_DEVICE_BYPASS_AXES.reset(token)


def compile_data_parallel(
    fun,
    *,
    axis_name: str = "batch",
    donate_argnums: tuple[int, ...] = (),
    num_devices: int | None = None,
):
    """Compile a device-parallel function cleanly for 1 or N local devices.

    On a single device (``num_devices == 1``), lowers directly to
    ``mode_aware_jit`` (preserving the leading ``(1, ...)`` device axis and
    buffer donation) instead of ``jax.pmap``, avoiding JAX >= 0.8 ``pmap``
    dispatch and collective-barrier overhead inside ``lax.scan``.
    On multiple devices, delegates to ``mode_aware_pmap``.
    """
    n_dev = jax.local_device_count() if num_devices is None else num_devices
    if n_dev == 1 and jax.process_count() == 1:

        def _squeeze_single(x):
            if hasattr(x, "shape") and (len(x.shape) < 1 or x.shape[0] != 1):
                raise ValueError(
                    f"Single-device compile_data_parallel expects leading axis size 1, got shape {x.shape}",
                )
            return x[0]

        def _single_device_wrapper(*args):
            squeezed = jax.tree.map(_squeeze_single, args)
            with _bypass_collective_axis(axis_name):
                out = fun(*squeezed)
            return jax.tree.map(lambda x: jnp.expand_dims(x, axis=0), out)

        functools.update_wrapper(_single_device_wrapper, fun)
        return _mode.mode_aware_jit(_single_device_wrapper, donate_argnums=donate_argnums)

    return _mode.mode_aware_pmap(fun, axis_name=axis_name, donate_argnums=donate_argnums)


def unpmap(v):
    """Unreplicate a pytree by extracting the first element of each device replica.

    Args:
        v: A pytree of arrays with device replicas.

    Returns:
        A pytree where each leaf is the first replica.

    """
    return jax.tree.map(lambda x: x[0], v)


def flatten_tree(v):
    """Flatten each array in a pytree.

    Args:
        v: A pytree of arrays.

    Returns:
        A pytree with each array flattened.

    """
    return jax.tree.map(lambda x: x.flatten(), v)


def bcast_local_devices(value, local_devices_to_use=1):
    """Broadcast a value to a subset of local devices using modern JAX sharding."""
    devices = jax.local_devices()[:local_devices_to_use]
    mesh = jax.make_mesh(
        (len(devices),),
        ("_bcast_dev",),
        axis_types=(jax.sharding.AxisType.Auto,),
        devices=devices,
    )
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("_bcast_dev"))

    def _replicate_leaf(x):
        arr = jnp.asarray(x)
        tiled = jnp.broadcast_to(arr[None, ...], (len(devices),) + arr.shape)
        return jax.device_put(tiled, sharding)

    return jax.tree.map(_replicate_leaf, value)


def synchronize_hosts() -> None:
    """Synchronize computation across hosts."""
    if jax.process_count() == 1:
        return

    # Make sure all processes stay up until the end of main.
    x = jnp.ones([jax.local_device_count()])
    x = jax.device_get(jax.pmap(lambda x: jax.lax.psum(x, "i"), "i")(x))

    assert x[0] == jax.device_count()


def _fingerprint(x: Any) -> jax.Array:
    """Compute a multi-moment order-sensitive fingerprint over a pytree.

    Combining sum, sum-of-squares, and position/leaf-weighted sum prevents
    cancellation collisions such as ``[1, -1]`` vs ``[0, 0]`` or permutations.
    """
    leaves = jax.tree.leaves(x)
    if not leaves:
        return jnp.zeros((3,), dtype=jnp.float32)
    acc = jnp.zeros((3,), dtype=jnp.float32)
    for leaf_idx, leaf in enumerate(leaves):
        flat = jnp.ravel(jnp.asarray(leaf, dtype=jnp.float32))
        idx_w = (jnp.arange(flat.size, dtype=jnp.float32) + 1.0) * (1.0 + 0.13 * leaf_idx)
        leaf_fp = jnp.stack([jnp.sum(flat), jnp.sum(flat * flat), jnp.sum(flat * idx_w)])
        acc = acc + leaf_fp
    return acc


def is_replicated(x: Any, axis_name: str) -> jax.Array:
    """Check if a pytree is replicated across devices.

    Should be called inside a function decorated with pmap.

    Args:
        x: A pytree to check.
        axis_name: The pmap axis name.

    Returns:
        A boolean array indicating if x is replicated.

    """
    fp = _fingerprint(x)
    return jnp.all(jax.lax.pmin(fp, axis_name=axis_name) == jax.lax.pmax(fp, axis_name=axis_name))


def assert_is_replicated(x: Any, debug: Any = None):
    """Assert that a pytree is replicated across devices.

    This function should be called from non-jitted code.

    Args:
        x: A pytree to check.
        debug: Optional debug message for failure.

    """
    f = functools.partial(is_replicated, axis_name="i")
    assert jax.pmap(f, axis_name="i")(x)[0], debug
