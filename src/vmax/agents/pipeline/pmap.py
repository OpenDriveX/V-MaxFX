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

        def _single_device_wrapper(*args):
            squeezed = jax.tree.map(lambda x: x[0], args)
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


def _fingerprint(x: Any) -> float:
    """Compute a fingerprint by summing the values in a pytree.

    Args:
        x: A pytree of arrays.

    Returns:
        The computed fingerprint as a float.

    """
    sums = jax.tree.map(jnp.sum, x)
    return jax.tree.reduce(lambda x, y: x + y, sums)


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
    return jax.lax.pmin(fp, axis_name=axis_name) == jax.lax.pmax(fp, axis_name=axis_name)


def assert_is_replicated(x: Any, debug: Any = None):
    """Assert that a pytree is replicated across devices.

    This function should be called from non-jitted code.

    Args:
        x: A pytree to check.
        debug: Optional debug message for failure.

    """
    f = functools.partial(is_replicated, axis_name="i")
    assert jax.pmap(f, axis_name="i")(x)[0], debug
