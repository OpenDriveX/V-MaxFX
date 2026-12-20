# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Optional XLA FFI CUDA kernels for V-MaxFX with transparent pure-JAX fallback.

Lazily loads ``libvmax_cuda.so`` only when JAX's active backend is CUDA GPU.
Never initializes CUDA on CPU/TPU/ROCm, never imported by ``vmax.hardware`` or
``vmax.mode``, and cleanly falls back to pure JAX on unsupported shapes/dtypes,
non-CUDA platforms, or under autodiff (``jax.grad`` / ``jax.jvp`` / ``jax.vjp``).
"""

from __future__ import annotations

import ctypes
import os
import threading
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import ffi


_LOCK = threading.RLock()
_INIT_DONE = False
_AVAILABLE = False
_LIB: Any = None

_TARGETS = (
    ("vmax_fused_rg_scan_cuda", "VmaxFusedRgScanFfi"),
    ("vmax_all14_metrics_algo_cuda", "VmaxAll14MetricsAlgoFfi"),
    ("vmax_rg_topk_sorted_cuda", "VmaxRgTopkSortedFfi"),
)


def _is_disabled_by_env() -> bool:
    val = os.environ.get("VMAX_DISABLE_CUDA_KERNELS", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _is_cuda_backend() -> bool:
    if jax.default_backend() != "gpu":
        return False
    try:
        dev = jax.devices()[0]
        pv = getattr(getattr(dev, "client", None), "platform_version", "")
        return isinstance(pv, str) and "cuda" in pv.lower() and "rocm" not in pv.lower()
    except Exception:
        return False


def is_available() -> bool:
    """Return True iff CUDA FFI kernels are compiled, loaded, and registered."""
    global _INIT_DONE, _AVAILABLE, _LIB
    if _is_disabled_by_env():
        return False
    if not _is_cuda_backend():
        return False
    if _INIT_DONE:
        return _AVAILABLE
    with _LOCK:
        if _INIT_DONE:
            return _AVAILABLE
        _INIT_DONE = True
        so_path = Path(__file__).with_name("libvmax_cuda.so")
        if not so_path.is_file():
            _AVAILABLE = False
            return False
        try:
            lib = ctypes.CDLL(str(so_path))
            for target_name, sym_name in _TARGETS:
                sym = getattr(lib, sym_name)
                ffi.register_ffi_target(target_name, ffi.pycapsule(sym), platform="CUDA")
            _LIB = lib
            _AVAILABLE = True
        except Exception:
            _AVAILABLE = False
        return _AVAILABLE


def _is_ad_tracer(obj: Any) -> bool:
    if not isinstance(obj, jax.core.Tracer):
        return False
    tname = type(obj).__name__
    if "JVP" in tname or "Linearize" in tname or "Grad" in tname or "Tangent" in tname:
        return True
    tr = getattr(obj, "_trace", None)
    if tr is not None:
        tr_name = type(tr).__name__
        if "JVP" in tr_name or "Linearize" in tr_name:
            return True
    for attr in ("val", "primal"):
        inner = getattr(obj, attr, None)
        if inner is not None and inner is not obj and _is_ad_tracer(inner):
            return True
    return False


def _has_ad_tracer(arrays: tuple[Any, ...]) -> bool:
    return any(_is_ad_tracer(a) for a in arrays)


def can_use_cuda_ffi(*arrays: Any) -> bool:
    """Return True iff CUDA FFI is active and none of ``arrays`` are AD tracers."""
    return is_available() and not _has_ad_tracer(arrays)


def fused_rg_scan_cuda(
    ego_x: jax.Array,
    ego_y: jax.Array,
    ego_z: jax.Array,
    ego_dir_x: jax.Array,
    ego_dir_y: jax.Array,
    ego_corners_xy: jax.Array,
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_types: jax.Array,
    rg_valid: jax.Array,
    *,
    need_lane_idx: bool,
    need_ddc: bool,
    need_offroad: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-block fused 1D roadgraph scan matching ``_fused_roadgraph_scan_1d`` at 0 ULP."""
    is_available()
    batch_shape = rg_x.shape[:-1]
    out_specs = (
        jax.ShapeDtypeStruct(batch_shape, jnp.int32),
        jax.ShapeDtypeStruct((*batch_shape, 4), jnp.int32),
        jax.ShapeDtypeStruct((*batch_shape, 4), jnp.int32),
        jax.ShapeDtypeStruct((*batch_shape, 4), jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, jnp.float32),
    )
    call = ffi.ffi_call(
        "vmax_fused_rg_scan_cuda",
        out_specs,
        has_side_effect=False,
        vmap_method="broadcast_all",
    )
    return call(
        ego_x,
        ego_y,
        ego_z,
        ego_dir_x,
        ego_dir_y,
        ego_corners_xy,
        rg_x,
        rg_y,
        rg_z,
        rg_dx,
        rg_dy,
        rg_types,
        rg_valid,
        need_lane_idx=np.int32(int(need_lane_idx)),
        need_ddc=np.int32(int(need_ddc)),
        need_offroad=np.int32(int(need_offroad)),
    )


def all14_metrics_algo_cuda(
    sim_x: jax.Array,
    sim_y: jax.Array,
    sim_z: jax.Array,
    sim_vx: jax.Array,
    sim_vy: jax.Array,
    sim_yaw: jax.Array,
    sim_l: jax.Array,
    sim_w: jax.Array,
    sim_v: jax.Array,
    log_x: jax.Array,
    log_y: jax.Array,
    log_vx: jax.Array,
    log_vy: jax.Array,
    log_v: jax.Array,
    is_sdc: jax.Array,
    obj_types: jax.Array,
    timestep: jax.Array,
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_ids: jax.Array,
    rg_types: jax.Array,
    rg_valid: jax.Array,
    prior_dx: jax.Array,
    prior_dy: jax.Array,
    prior_same: jax.Array,
    sp_x: jax.Array,
    sp_y: jax.Array,
    sp_arc: jax.Array,
    sp_ids: jax.Array,
    sp_valid: jax.Array,
    sp_on_route: jax.Array,
    tl_state: jax.Array,
    tl_lane_ids: jax.Array,
    *,
    use_rg_prior: bool,
    need_comfort_reward: bool,
    need_prev_prog: bool,
) -> tuple[jax.Array, ...]:
    """Single-launch 256-thread CTA computing all 14 standard V-Max algo_exact metrics."""
    is_available()
    batch_shape = sim_x.shape[:-2]
    f32 = jax.ShapeDtypeStruct(batch_shape, jnp.float32)
    b8 = jax.ShapeDtypeStruct(batch_shape, jnp.bool_)
    out_specs = (
        f32, b8,  # log_divergence
        f32, b8,  # overlap
        f32,      # offroad
        f32, b8,  # sdc_wrongway
        f32, b8,  # sdc_progression
        f32, b8,  # sdc_off_route
        f32,      # run_red_light
        f32,      # ttc
        f32,      # at_fault_collision
        f32, b8,  # comfort
        f32,      # speed_limit
        f32,      # on_multiple_lanes
        f32,      # driving_direction_compliance
        f32,      # progress_ratio_nuplan
        f32,      # comfort_reward
        f32,      # prev_progression
        f32,      # max_rg_sq
    )
    call = ffi.ffi_call(
        "vmax_all14_metrics_algo_cuda",
        out_specs,
        has_side_effect=False,
        vmap_method="broadcast_all",
    )
    return call(
        sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_l, sim_w, sim_v,
        log_x, log_y, log_vx, log_vy, log_v,
        is_sdc, obj_types, timestep,
        rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
        prior_dx, prior_dy, prior_same,
        sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_on_route,
        tl_state, tl_lane_ids,
        use_rg_prior=np.int32(int(use_rg_prior)),
        need_comfort_reward=np.int32(int(need_comfort_reward)),
        need_prev_prog=np.int32(int(need_prev_prog)),
    )


def rg_topk_sorted_cuda(
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_valid: jax.Array,
    cx: jax.Array,
    cy: jax.Array,
    *,
    k: int,
    pull_z_nan: bool,
    return_kplus1: bool,
) -> tuple[jax.Array, jax.Array]:
    """O(P) radix-select + ascending stream-compaction matching ``jnp.sort(top_k(-sq, k)[1])``."""
    is_available()
    batch_shape = rg_x.shape[:-1]
    out_specs = (
        jax.ShapeDtypeStruct((*batch_shape, k), jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, jnp.float32),
    )
    call = ffi.ffi_call(
        "vmax_rg_topk_sorted_cuda",
        out_specs,
        has_side_effect=False,
        vmap_method="broadcast_all",
    )
    return call(
        rg_x,
        rg_y,
        rg_z,
        rg_valid,
        cx,
        cy,
        k=np.int32(k),
        pull_z_nan=np.int32(int(pull_z_nan)),
        return_kplus1=np.int32(int(return_kplus1)),
    )
