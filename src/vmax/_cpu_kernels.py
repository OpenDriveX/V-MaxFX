# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Optional multi-threaded C++17/AVX2 CPU kernels & XLA CPU FFI for V-MaxFX.

Lazily loads ``vmax._cpu_eval_c`` ONLY when JAX's active backend is CPU and
``VMAX_DISABLE_CPU_KERNELS`` is not set. Never initializes CUDA, never imported
by ``vmax.hardware`` or ``vmax.mode``, adapts thread count cleanly to host
hardware without overconsuming CPUs (overridable via ``VMAX_CPU_THREADS``), and
transparently falls back to pure JAX under autodiff or unsupported shapes.
"""

from __future__ import annotations

import atexit
import os
import threading
from collections.abc import Sequence
from typing import Any

import jax
import jax.dlpack as jdlpack
import jax.numpy as jnp
import numpy as np
from jax import ffi

from vmax import _cuda_kernels as _ck
from vmax import hardware as _hardware


try:
    from jax._src.lib import _jax as _xla_jax_ext  # type: ignore[attr-defined]

    _FAST_DLPACK_FN = getattr(_xla_jax_ext, "dlpack_managed_tensor_to_buffer", None)
except Exception:
    _FAST_DLPACK_FN = None

_LOCK = threading.RLock()
_INIT_DONE = False
_AVAILABLE = False
_FFI_AVAILABLE = False
_EXT: Any = None
_LAST_THREADS_ENV: str | None = None
_CPU_DL_DEV: Any = None
_CPU_DL_DEV_CHECKED = False


def _is_disabled_by_env() -> bool:
    val = os.environ.get("VMAX_DISABLE_CPU_KERNELS", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _is_cpu_backend() -> bool:
    return jax.default_backend() == "cpu"


def _resolve_slab_pool_bytes() -> int:
    override = os.environ.get("VMAX_SLAB_POOL_MIB", "").strip()
    if override:
        try:
            mib = int(override)
            return max(0, mib) << 20
        except ValueError:
            pass
    avail_mib = 8192
    try:
        hw = _hardware.detect_hardware()
        avail_mib = max(256, int(hw.available_ram_bytes // (1024 * 1024)))
    except Exception:
        try:
            with open("/proc/meminfo", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        avail_mib = int(line.split()[1]) // 1024
                        break
        except Exception:
            pass
    # Cap recycled slabs to ~4% of available (cgroup-aware) RAM (32..768 MiB).
    target_mib = min(768, max(32, int(avail_mib * 0.04)))
    return target_mib << 20


def _resolve_cpu_threads() -> int:
    override = os.environ.get("VMAX_CPU_THREADS", "").strip()
    if override:
        try:
            n = int(override)
            if n >= 1:
                return min(64, n)
        except ValueError:
            pass
    try:
        hw = _hardware.detect_hardware()
        cores = max(1, int(hw.effective_cores))
    except Exception:
        cores = max(1, int(os.cpu_count() or 1))
    # Cap auto pool at 32 threads (exact divisor of bs=64, single-socket NUMA
    # locality on dual-socket Xeon hosts, and ample headroom for custom models).
    return min(32, max(1, int(cores * 0.75)))


def _sync_runtime_threads() -> None:
    global _LAST_THREADS_ENV
    cur_env = os.environ.get("VMAX_CPU_THREADS", "").strip()
    if cur_env != _LAST_THREADS_ENV and _EXT is not None:
        _LAST_THREADS_ENV = cur_env
        _EXT.set_num_threads(_resolve_cpu_threads())


def is_available() -> bool:
    """Return True iff the native CPU engine is enabled, loaded, and active."""
    global _INIT_DONE, _AVAILABLE, _FFI_AVAILABLE, _EXT, _LAST_THREADS_ENV
    if _is_disabled_by_env():
        return False
    if not _is_cpu_backend():
        return False
    if _INIT_DONE:
        if _AVAILABLE:
            _sync_runtime_threads()
        return _AVAILABLE
    with _LOCK:
        if _INIT_DONE:
            if _AVAILABLE:
                _sync_runtime_threads()
            return _AVAILABLE
        _INIT_DONE = True
        try:
            from vmax import _cpu_eval_c as ext  # type: ignore[import-not-found]

            _LAST_THREADS_ENV = os.environ.get("VMAX_CPU_THREADS", "").strip()
            ext.set_num_threads(_resolve_cpu_threads())
            if hasattr(ext, "set_aligned_slab_pool_limit"):
                ext.set_aligned_slab_pool_limit(_resolve_slab_pool_bytes())
            atexit.register(ext.shutdown_pool)
            caps = ext.ffi_capsules()
            ffi_ok = False
            if isinstance(caps, dict) and caps:
                for name, cap in caps.items():
                    ffi.register_ffi_target(name, cap, platform="cpu")
                ffi_ok = True
            _EXT = ext
            _FFI_AVAILABLE = ffi_ok
            _AVAILABLE = True
        except Exception:
            _EXT = None
            _FFI_AVAILABLE = False
            _AVAILABLE = False
        return _AVAILABLE


def get_ext() -> Any:
    """Return the loaded ``vmax._cpu_eval_c`` module if enabled on CPU."""
    return _EXT if is_available() else None


def can_use_cpu_ffi(*arrays: Any) -> bool:
    """Return True iff CPU XLA FFI can safely run for the given array inputs."""
    if not is_available() or not _FFI_AVAILABLE:
        return False
    if _ck._has_active_batch_trace():
        return False
    return not _ck._has_ad_tracer(arrays)


def get_cpu_dlpack_device() -> Any:
    """Return the primary JAX CPU device for zero-copy DLPack wrapping, or None."""
    global _CPU_DL_DEV, _CPU_DL_DEV_CHECKED
    if _CPU_DL_DEV_CHECKED:
        return _CPU_DL_DEV
    _CPU_DL_DEV_CHECKED = True
    try:
        devs = jax.devices("cpu")
        _CPU_DL_DEV = devs[0] if devs else None
    except Exception:
        _CPU_DL_DEV = None
    return _CPU_DL_DEV


def wrap_cpu_jax_aligned(arr: np.ndarray) -> jax.Array:
    """Fast zero-copy DLPack wrap for guaranteed 64B-aligned C-contiguous slab views."""
    cpu_dev = _CPU_DL_DEV if _CPU_DL_DEV_CHECKED else get_cpu_dlpack_device()
    if _FAST_DLPACK_FN is not None and cpu_dev is not None:
        return _FAST_DLPACK_FN(arr.__dlpack__(), cpu_dev, None, False, 1, None)
    return wrap_cpu_jax(arr)


def wrap_cpu_jax(arr: np.ndarray) -> jax.Array:
    """Wrap a 64B-aligned C-contiguous NumPy view into a JAX CPU array zero-copy."""
    cpu_dev = get_cpu_dlpack_device()
    if (
        _FAST_DLPACK_FN is not None
        and cpu_dev is not None
        and arr.flags.c_contiguous
        and (arr.ctypes.data & 63) == 0
    ):
        try:
            return _FAST_DLPACK_FN(arr.__dlpack__(), cpu_dev, None, False, 1, None)
        except Exception:
            pass
    if arr.flags.c_contiguous and (arr.ctypes.data & 63) == 0:
        try:
            return jdlpack.from_dlpack(arr, copy=False)
        except Exception:
            pass
    return jnp.asarray(arr)


def prepare_aligned_layout(
    specs: Sequence[tuple[tuple[int, ...], Any] | None],
) -> tuple[list[tuple[int, ...] | None], list[int | None], list[np.dtype | None], int]:
    """Precompute 64B-aligned slab offsets and dtypes for repeated allocations."""
    shapes: list[tuple[int, ...] | None] = []
    offsets: list[int | None] = []
    dtypes: list[np.dtype | None] = []
    total = 0
    for s in specs:
        if s is None:
            shapes.append(None)
            offsets.append(None)
            dtypes.append(None)
            continue
        shape, dt_in = s
        dt = np.dtype(dt_in)
        nbytes = dt.itemsize
        for d in shape:
            nbytes *= int(d)
        shapes.append(shape)
        offsets.append(total)
        dtypes.append(dt)
        total += (max(1, nbytes) + 63) & ~63
    return shapes, offsets, dtypes, total


def alloc_aligned_views_precomputed(
    shapes: Sequence[tuple[int, ...] | None],
    offsets: Sequence[int | None],
    dtypes: Sequence[np.dtype | None],
    total: int,
) -> list[np.ndarray | None]:
    """Fast path for repeated identical aligned slab allocations."""
    if total == 0:
        return [None for _ in shapes]
    ext = get_ext()
    if ext is None:
        return [
            None if (sh is None or dt is None) else np.empty(sh, dtype=dt)
            for sh, dt in zip(shapes, dtypes, strict=True)
        ]
    slab = ext.alloc_aligned_slab(total)
    return [
        None if (sh is None or off is None or dt is None) else np.ndarray(sh, dtype=dt, buffer=slab, offset=off)
        for sh, off, dt in zip(shapes, offsets, dtypes, strict=True)
    ]


def alloc_aligned_views(
    specs: Sequence[tuple[tuple[int, ...], Any] | None],
) -> list[np.ndarray | None]:
    """Allocate 64-byte-aligned C-contiguous NumPy views from one recycled slab."""
    shapes, offsets, dtypes, total = prepare_aligned_layout(specs)
    return alloc_aligned_views_precomputed(shapes, offsets, dtypes, total)


def _as_dtype(arr: jax.Array, dtype: Any) -> jax.Array:
    return arr if arr.dtype == dtype else arr.astype(dtype)


def expert_episode_cpu(
    log_x: jax.Array,
    log_y: jax.Array,
    log_z: jax.Array,
    log_vx: jax.Array,
    log_vy: jax.Array,
    log_yaw: jax.Array,
    log_l: jax.Array,
    log_w: jax.Array,
    log_v: jax.Array,
    is_sdc: jax.Array,
    obj_types: jax.Array,
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_ids: jax.Array,
    rg_types: jax.Array,
    rg_valid: jax.Array,
    sp_x: jax.Array,
    sp_y: jax.Array,
    sp_arc: jax.Array,
    sp_ids: jax.Array,
    sp_valid: jax.Array,
    sp_on_route: jax.Array,
    tl_state: jax.Array,
    tl_lane_ids: jax.Array,
    tl_valid: jax.Array | None = None,
    *,
    action_mode: int,
    init_steps: int,
    num_steps: int,
    dt: float,
    max_accel: float,
    max_steering: float,
    normalize_actions: bool,
    allow_injection: bool,
    term_mask: int,
    math_exact: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-call fused CPU XLA FFI expert/constant rollout + all 14 metrics."""
    is_available()
    b_dim = int(log_x.shape[0])
    out_specs = (
        jax.ShapeDtypeStruct((14, b_dim, int(num_steps)), jnp.float32),
        jax.ShapeDtypeStruct((b_dim,), jnp.int32),
    )
    call = ffi.ffi_call(
        "vmax_expert_episode_cpu",
        out_specs,
        has_side_effect=False,
        vmap_method="sequential",
    )
    if tl_valid is None:
        tl_valid = jnp.ones_like(tl_state, dtype=jnp.bool_)
    return call(
        _as_dtype(log_x, jnp.float32),
        _as_dtype(log_y, jnp.float32),
        _as_dtype(log_z, jnp.float32),
        _as_dtype(log_vx, jnp.float32),
        _as_dtype(log_vy, jnp.float32),
        _as_dtype(log_yaw, jnp.float32),
        _as_dtype(log_l, jnp.float32),
        _as_dtype(log_w, jnp.float32),
        _as_dtype(log_v, jnp.bool_),
        _as_dtype(is_sdc, jnp.bool_),
        _as_dtype(obj_types, jnp.int32),
        _as_dtype(rg_x, jnp.float32),
        _as_dtype(rg_y, jnp.float32),
        _as_dtype(rg_z, jnp.float32),
        _as_dtype(rg_dx, jnp.float32),
        _as_dtype(rg_dy, jnp.float32),
        _as_dtype(rg_ids, jnp.int32),
        _as_dtype(rg_types, jnp.int32),
        _as_dtype(rg_valid, jnp.bool_),
        _as_dtype(sp_x, jnp.float32),
        _as_dtype(sp_y, jnp.float32),
        _as_dtype(sp_arc, jnp.float32),
        _as_dtype(sp_ids, jnp.int32),
        _as_dtype(sp_valid, jnp.bool_),
        _as_dtype(sp_on_route, jnp.bool_),
        _as_dtype(tl_state, jnp.int32),
        _as_dtype(tl_lane_ids, jnp.int32),
        _as_dtype(tl_valid, jnp.bool_),
        action_mode=np.int32(action_mode),
        init_steps=np.int32(init_steps),
        num_steps=np.int32(num_steps),
        dt=np.float64(dt),
        max_accel=np.float64(max_accel),
        max_steering=np.float64(max_steering),
        normalize_actions=np.int32(1 if normalize_actions else 0),
        allow_injection=np.int32(1 if allow_injection else 0),
        term_mask=np.int32(term_mask),
        math_exact=np.int32(1 if math_exact else 0),
    )


__all__ = [
    "alloc_aligned_views",
    "alloc_aligned_views_precomputed",
    "can_use_cpu_ffi",
    "expert_episode_cpu",
    "get_cpu_dlpack_device",
    "get_ext",
    "is_available",
    "prepare_aligned_layout",
    "wrap_cpu_jax",
    "wrap_cpu_jax_aligned",
]
