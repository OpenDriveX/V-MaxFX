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
    ("vmax_rg_grid_build_cuda", "VmaxRgGridBuildFfi"),
    ("vmax_expert_episode_cuda", "VmaxExpertEpisodeFfi"),
    ("vmax_ai_init_cuda", "VmaxAiInitFfi"),
    ("vmax_ai_step_cuda", "VmaxAiStepFfi"),
    ("vmax_all14_metrics_grid_cuda", "VmaxAll14MetricsGridFfi"),
    ("vmax_vec_obs_grid_cuda", "VmaxVecObsGridFfi"),
    ("vmax_ext_init_cuda", "VmaxExtInitFfi"),
    ("vmax_ext_step_cuda", "VmaxExtStepFfi"),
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


class VmaxExtStepDirectArgs(ctypes.Structure):
    """C-ABI parameter struct for ``VmaxExtStepDirect`` (matches ``_cuda_r15_episode.cuh``)."""

    _fields_ = [
        ("stream_ptr", ctypes.c_void_p),
        ("sdc_buf", ctypes.c_void_p),
        ("in_obs_buf", ctypes.c_void_p),
        ("in_win_vals_buf", ctypes.c_void_p),
        ("in_win_valid_buf", ctypes.c_void_p),
        ("in_win_start_buf", ctypes.c_void_p),
        ("in_done_buf", ctypes.c_void_p),
        ("in_steps_buf", ctypes.c_void_p),
        ("out_obs_buf", ctypes.c_void_p),
        ("out_win_vals_buf", ctypes.c_void_p),
        ("out_win_valid_buf", ctypes.c_void_p),
        ("out_win_start_buf", ctypes.c_void_p),
        ("out_done_buf", ctypes.c_void_p),
        ("out_steps_buf", ctypes.c_void_p),
        ("out_timestep_buf", ctypes.c_void_p),
        ("prog_max_buf", ctypes.c_void_p),
        ("prev_rl_buf", ctypes.c_void_p),
        ("ep_metrics", ctypes.c_void_p),
        ("actions", ctypes.c_void_p),
        ("log_x", ctypes.c_void_p),
        ("log_y", ctypes.c_void_p),
        ("log_z", ctypes.c_void_p),
        ("log_vx", ctypes.c_void_p),
        ("log_vy", ctypes.c_void_p),
        ("log_yaw", ctypes.c_void_p),
        ("log_l", ctypes.c_void_p),
        ("log_w", ctypes.c_void_p),
        ("log_v", ctypes.c_void_p),
        ("is_sdc", ctypes.c_void_p),
        ("obj_types", ctypes.c_void_p),
        ("rg_x", ctypes.c_void_p),
        ("rg_y", ctypes.c_void_p),
        ("rg_dx", ctypes.c_void_p),
        ("rg_dy", ctypes.c_void_p),
        ("rg_ids", ctypes.c_void_p),
        ("rg_types", ctypes.c_void_p),
        ("rg_valid", ctypes.c_void_p),
        ("sp_x", ctypes.c_void_p),
        ("sp_y", ctypes.c_void_p),
        ("sp_arc", ctypes.c_void_p),
        ("sp_ids", ctypes.c_void_p),
        ("sp_valid", ctypes.c_void_p),
        ("sp_on_route", ctypes.c_void_p),
        ("tl_x", ctypes.c_void_p),
        ("tl_y", ctypes.c_void_p),
        ("tl_state", ctypes.c_void_p),
        ("tl_lane_ids", ctypes.c_void_p),
        ("tl_valid", ctypes.c_void_p),
        ("g_xyzi", ctypes.c_void_p),
        ("g_dir", ctypes.c_void_p),
        ("cell_offs", ctypes.c_void_p),
        ("lc_qm", ctypes.c_void_p),
        ("occ_bits", ctypes.c_void_p),
        ("grid_origin", ctypes.c_void_p),
        ("sdc_info", ctypes.c_void_p),
        ("max_exp_spd", ctypes.c_void_p),
        ("exp_cum", ctypes.c_void_p),
        ("sp_start_d", ctypes.c_void_p),
        ("sp_end_d", ctypes.c_void_p),
        ("sp_last_valid", ctypes.c_void_p),
        ("sp_chunk_bbox", ctypes.c_void_p),
        ("obj_feat_packed", ctypes.c_int64),
        ("device_id", ctypes.c_int32),
        ("step_s_val", ctypes.c_int32),
        ("B", ctypes.c_int32),
        ("N", ctypes.c_int32),
        ("T", ctypes.c_int32),
        ("P", ctypes.c_int32),
        ("M_paths", ctypes.c_int32),
        ("L_pts", ctypes.c_int32),
        ("C_ch", ctypes.c_int32),
        ("N_tl", ctypes.c_int32),
        ("init_steps", ctypes.c_int32),
        ("num_steps", ctypes.c_int32),
        ("dynamics_mode", ctypes.c_int32),
        ("obs_mode", ctypes.c_int32),
        ("win_steps", ctypes.c_int32),
        ("dt", ctypes.c_float),
        ("max_accel", ctypes.c_float),
        ("max_steering", ctypes.c_float),
        ("normalize_actions", ctypes.c_int32),
        ("allow_injection", ctypes.c_int32),
        ("term_mask", ctypes.c_int32),
        ("past_steps", ctypes.c_int32),
        ("num_closest_obj", ctypes.c_int32),
        ("rg_top_k", ctypes.c_int32),
        ("num_closest_tl", ctypes.c_int32),
        ("num_target_pts", ctypes.c_int32),
        ("points_gap", ctypes.c_int32),
        ("max_meters", ctypes.c_float),
        ("rg_feat_packed", ctypes.c_int32),
        ("tl_feat_packed", ctypes.c_int32),
        ("has_path_target", ctypes.c_int32),
        ("obj_feat_dim", ctypes.c_int32),
        ("rg_feat_dim", ctypes.c_int32),
        ("tl_feat_dim", ctypes.c_int32),
        ("obs_dim", ctypes.c_int32),
    ]


_DIRECT_LIB_CONFIGURED = False
_DIRECT_LIB_OK = False


def get_direct_lib() -> Any | None:
    """Return the loaded ``libvmax_cuda.so`` ctypes handle for direct stream launches, or ``None``."""
    global _DIRECT_LIB_CONFIGURED, _DIRECT_LIB_OK
    if not is_available() or _LIB is None:
        return None
    if not _DIRECT_LIB_CONFIGURED:
        with _LOCK:
            if not _DIRECT_LIB_CONFIGURED:
                try:
                    sync_fn = _LIB.VmaxDirectStreamSync
                    sync_fn.argtypes = [ctypes.c_int32, ctypes.c_void_p]
                    sync_fn.restype = ctypes.c_int32
                    step_fn = _LIB.VmaxExtStepDirect
                    step_fn.argtypes = [ctypes.POINTER(VmaxExtStepDirectArgs)]
                    step_fn.restype = ctypes.c_int32
                    _DIRECT_LIB_OK = True
                except AttributeError:
                    _DIRECT_LIB_OK = False
                _DIRECT_LIB_CONFIGURED = True
    return _LIB if _DIRECT_LIB_OK else None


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


def _has_active_trace_matching(substrings: tuple[str, ...]) -> bool:
    try:
        from jax._src import core as _jcore

        tr = getattr(_jcore.trace_ctx, "trace", None)
        depth = 0
        while tr is not None and depth < 32:
            tname = type(tr).__name__
            if any(s in tname for s in substrings):
                return True
            tr = getattr(tr, "parent_trace", None)
            depth += 1
    except Exception:
        return False
    return False


def _has_active_ad_trace() -> bool:
    """Return True if any enclosing JAX trace is an AD (JVP/Linearize/Grad) trace."""
    return _has_active_trace_matching(("JVP", "Linearize", "Grad"))


def _has_active_batch_trace() -> bool:
    """Return True if any enclosing JAX trace is a vmap/Batch trace."""
    return _has_active_trace_matching(("Batch",))


def _has_ad_tracer(arrays: tuple[Any, ...]) -> bool:
    return _has_active_ad_trace() or any(_is_ad_tracer(a) for a in arrays)


def can_use_cuda_ffi(*arrays: Any) -> bool:
    """Return True iff CUDA FFI is active and none of ``arrays`` or enclosing traces are AD."""
    return is_available() and not _has_ad_tracer(arrays)


def _fused_rg_scan_pure_ad(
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
    """Pure-JAX AD-safe reference for ``fused_rg_scan_cuda`` supporting arbitrary batch dims."""
    batch_shape = rg_x.shape[:-1]
    dz = (rg_z - ego_z[..., None]) * jnp.asarray(2.0, dtype=rg_z.dtype)
    dz2 = dz * dz
    inf_val = jnp.asarray(jnp.inf, dtype=dz2.dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dz2.dtype)

    def _canon(sq_d: jax.Array, mask: jax.Array) -> jax.Array:
        raw = jnp.where(mask, sq_d, inf_val)
        return jnp.where(jnp.isnan(raw), neg_inf, raw)

    def _argmin_and_min(d: jax.Array) -> tuple[jax.Array, jax.Array]:
        idx = jnp.argmin(d, axis=-1).astype(jnp.int32)
        val = jnp.take_along_axis(d, idx[..., None], axis=-1)[..., 0]
        return idx, val

    is_lc = ((rg_types == 1) | (rg_types == 2)) & rg_valid
    is_ed = ((rg_types == 15) | (rg_types == 16)) & rg_valid
    dot_ge = (rg_dx * ego_dir_x[..., None] + rg_dy * ego_dir_y[..., None]) >= 0.0
    is_al = is_lc & dot_ge
    is_mi = is_lc & (~dot_ge)

    win_sqs: list[jax.Array] = []
    if need_lane_idx:
        dxc = rg_x - ego_x[..., None]
        dyc = rg_y - ego_y[..., None]
        lane_idx, lane_sq = _argmin_and_min(_canon(dxc * dxc + dyc * dyc + dz2, is_lc))
        win_sqs.append(lane_sq)
    else:
        lane_idx = jnp.zeros(batch_shape, dtype=jnp.int32)

    if need_ddc or need_offroad:
        dxi = rg_x[..., None, :] - ego_corners_xy[..., 0:1]
        dyi = rg_y[..., None, :] - ego_corners_xy[..., 1:2]
        sqi = dxi * dxi + dyi * dyi + dz2[..., None, :]
        if need_ddc:
            idx_al, sq_al = _argmin_and_min(_canon(sqi, is_al[..., None, :]))
            idx_mi, sq_mi = _argmin_and_min(_canon(sqi, is_mi[..., None, :]))
            win_sqs.extend((jnp.max(sq_al, axis=-1), jnp.max(sq_mi, axis=-1)))
        else:
            idx_al = jnp.zeros((*batch_shape, 4), dtype=jnp.int32)
            idx_mi = jnp.zeros((*batch_shape, 4), dtype=jnp.int32)
        if need_offroad:
            idx_ed, sq_ed = _argmin_and_min(_canon(sqi, is_ed[..., None, :]))
            win_sqs.append(jnp.max(sq_ed, axis=-1))
        else:
            idx_ed = jnp.zeros((*batch_shape, 4), dtype=jnp.int32)
    else:
        idx_al = jnp.zeros((*batch_shape, 4), dtype=jnp.int32)
        idx_mi = jnp.zeros((*batch_shape, 4), dtype=jnp.int32)
        idx_ed = jnp.zeros((*batch_shape, 4), dtype=jnp.int32)

    max_win_sq = jnp.max(jnp.stack(win_sqs, axis=-1), axis=-1) if win_sqs else jnp.zeros(batch_shape, dtype=jnp.float32)
    return lane_idx, idx_al, idx_mi, idx_ed, max_win_sq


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

    @jax.custom_jvp
    def _call_ffi(ex, ey, ez, edx, edy, ec, rx, ry, rz, rdx, rdy, rty, rv):
        call = ffi.ffi_call(
            "vmax_fused_rg_scan_cuda",
            out_specs,
            has_side_effect=False,
            vmap_method="broadcast_all",
        )
        return call(
            ex, ey, ez, edx, edy, ec, rx, ry, rz, rdx, rdy, rty, rv,
            need_lane_idx=np.int32(int(need_lane_idx)),
            need_ddc=np.int32(int(need_ddc)),
            need_offroad=np.int32(int(need_offroad)),
        )

    @_call_ffi.defjvp
    def _call_ffi_jvp(primals, tangents):
        return jax.jvp(
            lambda *a: _fused_rg_scan_pure_ad(
                *a,
                need_lane_idx=need_lane_idx,
                need_ddc=need_ddc,
                need_offroad=need_offroad,
            ),
            primals,
            tangents,
        )

    return _call_ffi(
        ego_x, ego_y, ego_z, ego_dir_x, ego_dir_y, ego_corners_xy,
        rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_types, rg_valid,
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


def _rg_topk_sorted_pure_ad(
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
    dx = rg_x - cx[..., None]
    dy = rg_y - cy[..., None]
    sq_raw = jnp.where(rg_valid, dx * dx + dy * dy, jnp.inf)
    sq = jnp.where(jnp.isnan(sq_raw) | (rg_valid & jnp.isnan(rg_z)), -jnp.inf, sq_raw) if pull_z_nan else sq_raw
    take_k = k + 1 if return_kplus1 else k
    vals, idx = jax.lax.top_k(-sq, take_k)
    sorted_idx = jnp.sort(idx[..., :k], axis=-1).astype(jnp.int32)
    kth_sq = -vals[..., k if return_kplus1 else k - 1]
    return sorted_idx, kth_sq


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

    @jax.custom_jvp
    def _call_ffi(rx, ry, rz, rv, x, y):
        call = ffi.ffi_call(
            "vmax_rg_topk_sorted_cuda",
            out_specs,
            has_side_effect=False,
            vmap_method="broadcast_all",
        )
        return call(
            rx, ry, rz, rv, x, y,
            k=np.int32(k),
            pull_z_nan=np.int32(int(pull_z_nan)),
            return_kplus1=np.int32(int(return_kplus1)),
        )

    @_call_ffi.defjvp
    def _call_ffi_jvp(primals, tangents):
        return jax.jvp(
            lambda *a: _rg_topk_sorted_pure_ad(*a, k=k, pull_z_nan=pull_z_nan, return_kplus1=return_kplus1),
            primals,
            tangents,
        )

    return _call_ffi(rg_x, rg_y, rg_z, rg_valid, cx, cy)


def rg_grid_build_cuda(
    log_x: jax.Array,
    log_y: jax.Array,
    log_vx: jax.Array,
    log_vy: jax.Array,
    is_sdc: jax.Array,
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_z: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_types: jax.Array,
    rg_valid: jax.Array,
    sp_x: jax.Array,
    sp_y: jax.Array,
    sp_arc: jax.Array,
    sp_valid: jax.Array,
    sp_on_route: jax.Array,
    *,
    init_steps: int,
    build_other: bool,
) -> tuple[jax.Array, ...]:
    """Build exact 32x32+overflow+NaN 2D roadgraph spatial grid and static episode caches."""
    is_available()
    batch_shape = log_x.shape[:-2]
    t_dim = log_x.shape[-1]
    p_dim = rg_x.shape[-1]
    m_paths, l_pts = sp_x.shape[-2], sp_x.shape[-1]
    c_ch = (l_pts + 31) // 32
    out_specs = (
        jax.ShapeDtypeStruct((*batch_shape, p_dim, 4), jnp.float32),
        jax.ShapeDtypeStruct((*batch_shape, p_dim, 2), jnp.float32),
        jax.ShapeDtypeStruct((*batch_shape, 3, 1027), jnp.int32),
        jax.ShapeDtypeStruct((*batch_shape, 1026), jnp.uint8),
        jax.ShapeDtypeStruct((*batch_shape, 3, 32), jnp.uint32),
        jax.ShapeDtypeStruct((*batch_shape, 2), jnp.float32),
        jax.ShapeDtypeStruct((*batch_shape, 4), jnp.int32),
        jax.ShapeDtypeStruct(batch_shape, jnp.float32),
        jax.ShapeDtypeStruct((*batch_shape, t_dim), jnp.float32),
        jax.ShapeDtypeStruct((*batch_shape, m_paths), jnp.float32),
        jax.ShapeDtypeStruct((*batch_shape, m_paths), jnp.float32),
        jax.ShapeDtypeStruct((*batch_shape, m_paths), jnp.int32),
        jax.ShapeDtypeStruct((*batch_shape, 2, m_paths, c_ch, 4), jnp.float32),
    )
    call = ffi.ffi_call(
        "vmax_rg_grid_build_cuda",
        out_specs,
        has_side_effect=False,
        vmap_method="broadcast_all",
    )
    return call(
        log_x, log_y, log_vx, log_vy, is_sdc,
        rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_types, rg_valid,
        sp_x, sp_y, sp_arc, sp_valid, sp_on_route,
        init_steps=np.int32(init_steps),
        build_other=np.int32(int(build_other)),
    )


def expert_episode_cuda(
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
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_ids: jax.Array,
    rg_types: jax.Array,
    sp_x: jax.Array,
    sp_y: jax.Array,
    sp_arc: jax.Array,
    sp_ids: jax.Array,
    sp_valid: jax.Array,
    sp_on_route: jax.Array,
    tl_state: jax.Array,
    tl_lane_ids: jax.Array,
    grid_pack: tuple[jax.Array, ...],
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
) -> tuple[jax.Array, jax.Array]:
    """Run complete batched expert/constant 80-step episode + all-14 metrics in one FFI call."""
    is_available()
    b_dim, _, t_dim = log_x.shape
    out_specs = (
        jax.ShapeDtypeStruct((14, b_dim, num_steps), jnp.float32),
        jax.ShapeDtypeStruct((b_dim,), jnp.int32),
        jax.ShapeDtypeStruct((b_dim, 6, t_dim), jnp.float32),
        jax.ShapeDtypeStruct((b_dim, num_steps + 1), jnp.float32),
    )
    call = ffi.ffi_call("vmax_expert_episode_cuda", out_specs, has_side_effect=False)
    ep_metrics, steps_done, _, _ = call(
        log_x, log_y, log_z, log_vx, log_vy, log_yaw, log_l, log_w, log_v,
        is_sdc, obj_types,
        rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types,
        sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_on_route,
        tl_state, tl_lane_ids,
        *grid_pack,
        action_mode=np.int32(action_mode),
        init_steps=np.int32(init_steps),
        num_steps=np.int32(num_steps),
        dt=np.float32(dt),
        max_accel=np.float32(max_accel),
        max_steering=np.float32(max_steering),
        normalize_actions=np.int32(int(normalize_actions)),
        allow_injection=np.int32(int(allow_injection)),
        term_mask=np.int32(term_mask),
    )
    return ep_metrics, steps_done


def ai_init_cuda(
    log_x: jax.Array,
    log_y: jax.Array,
    log_vx: jax.Array,
    log_vy: jax.Array,
    log_yaw: jax.Array,
    log_l: jax.Array,
    log_w: jax.Array,
    log_v: jax.Array,
    obj_types: jax.Array,
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_ids: jax.Array,
    rg_types: jax.Array,
    rg_valid: jax.Array,
    sp_x: jax.Array,
    sp_y: jax.Array,
    sp_ids: jax.Array,
    sp_valid: jax.Array,
    sp_on_route: jax.Array,
    tl_x: jax.Array,
    tl_y: jax.Array,
    tl_state: jax.Array,
    tl_ids: jax.Array,
    tl_valid: jax.Array,
    g_xyzi: jax.Array,
    cell_offs: jax.Array,
    occ_bits: jax.Array,
    grid_origin: jax.Array,
    sdc_info: jax.Array,
    exp_cum: jax.Array,
    sp_last_valid: jax.Array,
    sp_chunk_bbox: jax.Array,
    *,
    init_steps: int,
    obs_attrs: dict[str, Any],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Initialize compact SDC buffer, initial VecFeaturesExtractor obs, prog_max, and prev_rl_id."""
    is_available()
    b_dim, _, t_dim = log_x.shape
    obs_dim = int(obs_attrs["obs_dim"])
    out_specs = (
        jax.ShapeDtypeStruct((b_dim, 6, t_dim), jnp.float32),
        jax.ShapeDtypeStruct((b_dim, obs_dim), jnp.float32),
        jax.ShapeDtypeStruct((b_dim,), jnp.float32),
        jax.ShapeDtypeStruct((b_dim,), jnp.int32),
    )
    call = ffi.ffi_call("vmax_ai_init_cuda", out_specs, has_side_effect=False)
    return call(
        log_x, log_y, log_vx, log_vy, log_yaw, log_l, log_w, log_v, obj_types,
        rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
        sp_x, sp_y, sp_ids, sp_valid, sp_on_route,
        tl_x, tl_y, tl_state, tl_ids, tl_valid,
        g_xyzi, cell_offs, occ_bits, grid_origin, sdc_info, exp_cum, sp_last_valid, sp_chunk_bbox,
        init_steps=np.int32(init_steps),
        **obs_attrs,
    )


def ai_step_cuda(
    sdc_buf: jax.Array,
    obs_buf: jax.Array,
    done_buf: jax.Array,
    steps_buf: jax.Array,
    prog_max_buf: jax.Array,
    prev_rl_buf: jax.Array,
    ep_metrics: jax.Array,
    actions: jax.Array,
    step_s: jax.Array,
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
    tl_x: jax.Array,
    tl_y: jax.Array,
    tl_state: jax.Array,
    tl_lane_ids: jax.Array,
    tl_valid: jax.Array,
    grid_pack: tuple[jax.Array, ...],
    *,
    init_steps: int,
    num_steps: int,
    dt: float,
    max_accel: float,
    max_steering: float,
    normalize_actions: bool,
    allow_injection: bool,
    term_mask: int,
    obs_attrs: dict[str, Any],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single fused in-place AI step: dynamics + all-14 metrics + done + next VecObs."""
    is_available()
    out_specs = (
        jax.ShapeDtypeStruct(sdc_buf.shape, jnp.float32),
        jax.ShapeDtypeStruct(obs_buf.shape, jnp.float32),
        jax.ShapeDtypeStruct(done_buf.shape, jnp.bool_),
        jax.ShapeDtypeStruct(steps_buf.shape, jnp.int32),
        jax.ShapeDtypeStruct(prog_max_buf.shape, jnp.float32),
        jax.ShapeDtypeStruct(prev_rl_buf.shape, jnp.int32),
        jax.ShapeDtypeStruct(ep_metrics.shape, jnp.float32),
    )
    call = ffi.ffi_call(
        "vmax_ai_step_cuda",
        out_specs,
        has_side_effect=False,
        input_output_aliases={0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6},
    )
    return call(
        sdc_buf, obs_buf, done_buf, steps_buf, prog_max_buf, prev_rl_buf, ep_metrics,
        actions, step_s,
        log_x, log_y, log_z, log_vx, log_vy, log_yaw, log_l, log_w, log_v,
        is_sdc, obj_types,
        rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
        sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_on_route,
        tl_x, tl_y, tl_state, tl_lane_ids, tl_valid,
        *grid_pack,
        init_steps=np.int32(init_steps),
        num_steps=np.int32(num_steps),
        dt=np.float32(dt),
        max_accel=np.float32(max_accel),
        max_steering=np.float32(max_steering),
        normalize_actions=np.int32(int(normalize_actions)),
        allow_injection=np.int32(int(allow_injection)),
        term_mask=np.int32(term_mask),
        **obs_attrs,
    )


def all14_metrics_grid_cuda(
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
    log_v: jax.Array,
    is_sdc: jax.Array,
    obj_types: jax.Array,
    timestep: jax.Array,
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_ids: jax.Array,
    rg_types: jax.Array,
    sp_x: jax.Array,
    sp_y: jax.Array,
    sp_arc: jax.Array,
    sp_ids: jax.Array,
    sp_valid: jax.Array,
    sp_on_route: jax.Array,
    tl_state: jax.Array,
    tl_lane_ids: jax.Array,
    grid_pack: tuple[jax.Array, ...],
    *,
    need_comfort_reward: bool,
    need_prev_prog: bool,
) -> tuple[jax.Array, ...]:
    """Single-launch 128-thread CTA computing all 14 metrics via a prebuilt 2D spatial grid."""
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
        "vmax_all14_metrics_grid_cuda",
        out_specs,
        has_side_effect=False,
        vmap_method="broadcast_all",
    )
    return call(
        sim_x, sim_y, sim_z, sim_vx, sim_vy, sim_yaw, sim_l, sim_w, sim_v,
        log_x, log_y, log_v,
        is_sdc, obj_types, timestep,
        rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types,
        sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_on_route,
        tl_state, tl_lane_ids,
        *grid_pack,
        need_comfort_reward=np.int32(int(need_comfort_reward)),
        need_prev_prog=np.int32(int(need_prev_prog)),
    )


def vec_obs_grid_cuda(
    sim_x: jax.Array,
    sim_y: jax.Array,
    sim_vx: jax.Array,
    sim_vy: jax.Array,
    sim_yaw: jax.Array,
    sim_l: jax.Array,
    sim_w: jax.Array,
    sim_v: jax.Array,
    obj_types: jax.Array,
    timestep: jax.Array,
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_ids: jax.Array,
    rg_types: jax.Array,
    rg_valid: jax.Array,
    sp_x: jax.Array,
    sp_y: jax.Array,
    sp_valid: jax.Array,
    sp_on_route: jax.Array,
    tl_x: jax.Array,
    tl_y: jax.Array,
    tl_state: jax.Array,
    tl_ids: jax.Array,
    tl_valid: jax.Array,
    g_xyzi: jax.Array,
    cell_offs: jax.Array,
    occ_bits: jax.Array,
    grid_origin: jax.Array,
    sdc_info: jax.Array,
    sp_chunk_bbox: jax.Array,
    *,
    obs_attrs: dict[str, Any],
) -> jax.Array:
    """Single-launch 128-thread CTA extracting exact VecFeaturesExtractor obs via a 2D grid."""
    is_available()
    batch_shape = sim_x.shape[:-2]
    obs_dim = int(obs_attrs["obs_dim"])
    out_spec = jax.ShapeDtypeStruct((*batch_shape, obs_dim), jnp.float32)
    call = ffi.ffi_call(
        "vmax_vec_obs_grid_cuda",
        out_spec,
        has_side_effect=False,
        vmap_method="broadcast_all",
    )
    return call(
        sim_x, sim_y, sim_vx, sim_vy, sim_yaw, sim_l, sim_w, sim_v,
        obj_types, timestep,
        rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
        sp_x, sp_y, sp_valid, sp_on_route,
        tl_x, tl_y, tl_state, tl_ids, tl_valid,
        g_xyzi, cell_offs, occ_bits, grid_origin, sdc_info, sp_chunk_bbox,
        **obs_attrs,
    )


_DUMMY_OBS_ATTRS = {
    "past_steps": np.int32(1),
    "num_closest_obj": np.int32(0),
    "rg_top_k": np.int32(0),
    "num_closest_tl": np.int32(0),
    "num_target_pts": np.int32(0),
    "points_gap": np.int32(1),
    "max_meters": np.float32(50.0),
    "obj_feat_packed": np.int64(0),
    "rg_feat_packed": np.int32(0),
    "tl_feat_packed": np.int32(0),
    "has_path_target": np.int32(0),
    "obj_feat_dim": np.int32(0),
    "rg_feat_dim": np.int32(0),
    "tl_feat_dim": np.int32(0),
    "obs_dim": np.int32(1),
}


def ext_init_cuda(
    log_x: jax.Array,
    log_y: jax.Array,
    log_vx: jax.Array,
    log_vy: jax.Array,
    log_yaw: jax.Array,
    log_l: jax.Array,
    log_w: jax.Array,
    log_v: jax.Array,
    obj_types: jax.Array,
    rg_x: jax.Array,
    rg_y: jax.Array,
    rg_dx: jax.Array,
    rg_dy: jax.Array,
    rg_ids: jax.Array,
    rg_types: jax.Array,
    rg_valid: jax.Array,
    sp_x: jax.Array,
    sp_y: jax.Array,
    sp_ids: jax.Array,
    sp_valid: jax.Array,
    sp_on_route: jax.Array,
    tl_x: jax.Array,
    tl_y: jax.Array,
    tl_state: jax.Array,
    tl_ids: jax.Array,
    tl_valid: jax.Array,
    g_xyzi: jax.Array,
    cell_offs: jax.Array,
    occ_bits: jax.Array,
    grid_origin: jax.Array,
    sdc_info: jax.Array,
    exp_cum: jax.Array,
    sp_last_valid: jax.Array,
    sp_chunk_bbox: jax.Array,
    *,
    init_steps: int,
    obs_mode: int,
    win_steps: int,
    obs_attrs: dict[str, Any] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Initialize compact external-policy session buffers (obs_mode: 0=none, 1=vec, 2=state_window)."""
    is_available()
    b_dim, n_obj, t_dim = log_x.shape
    attrs = obs_attrs if (obs_mode == 1 and obs_attrs is not None) else _DUMMY_OBS_ATTRS
    obs_dim = int(attrs["obs_dim"]) if obs_mode == 1 else 1
    win_c = 7 if obs_mode == 2 else 1
    win_n = n_obj if obs_mode == 2 else 1
    win_h = int(win_steps) if obs_mode == 2 else 1
    out_specs = (
        jax.ShapeDtypeStruct((b_dim, 6, t_dim), jnp.float32),
        jax.ShapeDtypeStruct((b_dim, obs_dim), jnp.float32),
        jax.ShapeDtypeStruct((b_dim, win_c, win_n, win_h), jnp.float32),
        jax.ShapeDtypeStruct((b_dim, win_n, win_h), jnp.bool_),
        jax.ShapeDtypeStruct((b_dim,), jnp.int32),
        jax.ShapeDtypeStruct((b_dim,), jnp.float32),
        jax.ShapeDtypeStruct((b_dim,), jnp.int32),
    )
    call = ffi.ffi_call("vmax_ext_init_cuda", out_specs, has_side_effect=False)
    return call(
        log_x, log_y, log_vx, log_vy, log_yaw, log_l, log_w, log_v, obj_types,
        rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
        sp_x, sp_y, sp_ids, sp_valid, sp_on_route,
        tl_x, tl_y, tl_state, tl_ids, tl_valid,
        g_xyzi, cell_offs, occ_bits, grid_origin, sdc_info, exp_cum, sp_last_valid, sp_chunk_bbox,
        init_steps=np.int32(init_steps),
        obs_mode=np.int32(obs_mode),
        win_steps=np.int32(win_steps),
        **attrs,
    )


def ext_step_cuda(
    sdc_buf: jax.Array,
    obs_buf: jax.Array,
    win_vals_buf: jax.Array,
    win_valid_buf: jax.Array,
    win_start_buf: jax.Array,
    done_buf: jax.Array,
    steps_buf: jax.Array,
    prog_max_buf: jax.Array,
    prev_rl_buf: jax.Array,
    ep_metrics: jax.Array,
    actions: jax.Array,
    step_s: jax.Array,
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
    tl_x: jax.Array,
    tl_y: jax.Array,
    tl_state: jax.Array,
    tl_lane_ids: jax.Array,
    tl_valid: jax.Array,
    grid_pack: tuple[jax.Array, ...],
    *,
    init_steps: int,
    num_steps: int,
    dynamics_mode: int,
    obs_mode: int,
    win_steps: int,
    dt: float,
    max_accel: float,
    max_steering: float,
    normalize_actions: bool,
    allow_injection: bool,
    term_mask: int,
    obs_attrs: dict[str, Any] | None = None,
    alias_outputs: bool = False,
) -> tuple[jax.Array, ...]:
    """Single fused in-place external-policy step supporting bicycle/state dynamics and none/vec/window obs."""
    is_available()
    attrs = obs_attrs if (obs_mode == 1 and obs_attrs is not None) else _DUMMY_OBS_ATTRS
    out_specs = (
        jax.ShapeDtypeStruct(sdc_buf.shape, jnp.float32),
        jax.ShapeDtypeStruct(obs_buf.shape, jnp.float32),
        jax.ShapeDtypeStruct(win_vals_buf.shape, jnp.float32),
        jax.ShapeDtypeStruct(win_valid_buf.shape, jnp.bool_),
        jax.ShapeDtypeStruct(win_start_buf.shape, jnp.int32),
        jax.ShapeDtypeStruct(done_buf.shape, jnp.bool_),
        jax.ShapeDtypeStruct(steps_buf.shape, jnp.int32),
        jax.ShapeDtypeStruct(prog_max_buf.shape, jnp.float32),
        jax.ShapeDtypeStruct(prev_rl_buf.shape, jnp.int32),
        jax.ShapeDtypeStruct(ep_metrics.shape, jnp.float32),
    )
    aliases = {i: i for i in range(10)} if alias_outputs else {0: 0, 7: 7, 8: 8, 9: 9}
    call = ffi.ffi_call(
        "vmax_ext_step_cuda",
        out_specs,
        has_side_effect=False,
        input_output_aliases=aliases,
    )
    return call(
        sdc_buf, obs_buf, win_vals_buf, win_valid_buf, win_start_buf,
        done_buf, steps_buf, prog_max_buf, prev_rl_buf, ep_metrics,
        actions, step_s,
        log_x, log_y, log_z, log_vx, log_vy, log_yaw, log_l, log_w, log_v,
        is_sdc, obj_types,
        rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
        sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_on_route,
        tl_x, tl_y, tl_state, tl_lane_ids, tl_valid,
        *grid_pack,
        init_steps=np.int32(init_steps),
        num_steps=np.int32(num_steps),
        dynamics_mode=np.int32(dynamics_mode),
        obs_mode=np.int32(obs_mode),
        win_steps=np.int32(win_steps),
        dt=np.float32(dt),
        max_accel=np.float32(max_accel),
        max_steering=np.float32(max_steering),
        normalize_actions=np.int32(int(normalize_actions)),
        allow_injection=np.int32(int(allow_injection)),
        term_mask=np.int32(term_mask),
        **attrs,
    )
