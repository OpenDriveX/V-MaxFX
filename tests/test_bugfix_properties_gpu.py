# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Live-GPU property-based regression tests for all 20 physical CUDA bugs in V-MaxFX.

Covers 100% of GPU bugs from the V-MaxFX catalog:
  V_MAXFX-BUG-73, V_MAXFX-BUG-74, V_MAXFX-BUG-75, V_MAXFX-BUG-76, V_MAXFX-BUG-77,
  V_MAXFX-BUG-78, V_MAXFX-BUG-79, V_MAXFX-BUG-83, V_MAXFX-BUG-84, V_MAXFX-BUG-85,
  V_MAXFX-BUG-95, V_MAXFX-BUG-96, V_MAXFX-BUG-97, V_MAXFX-BUG-98, V_MAXFX-BUG-113,
  V_MAXFX-BUG-122, V_MAXFX-BUG-126, V_MAXFX-BUG-127, V_MAXFX-BUG-128, V_MAXFX-BUG-129.

Cleanly skipped on CPU-only CI (``CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu``).
"""

from __future__ import annotations

import atexit
import contextlib
import math
import os
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from waymax import datatypes as wm_dt
from waymax import dynamics as wm_dyn

import _prop_testing as pt
from vmax import _cuda_kernels as _ck
from vmax.scripts.evaluate import _cuda_episode as cuda_ep
from vmax.scripts.evaluate import external as ext_mod
from vmax.simulator import make_env_for_evaluation
from vmax.simulator import metrics as vmax_metrics
from vmax.simulator.wrappers.interfaces.brax import _try_build_grid_cache
from vmax.simulator.wrappers.observation import pack_vec_obs_cuda_attrs


_HAS_CUDA_GPU = _ck.is_available()


def _detect_torch_cuda() -> bool:
    if not _HAS_CUDA_GPU:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


_HAS_TORCH_CUDA = _detect_torch_cuda()

_SKIP_NO_CUDA = pytest.mark.skipif(not _HAS_CUDA_GPU, reason="requires CUDA GPU")
_SKIP_NO_TORCH_CUDA = pytest.mark.skipif(
    not (_HAS_CUDA_GPU and _HAS_TORCH_CUDA),
    reason="requires CUDA GPU and PyTorch CUDA",
)

_OBS_CFG: dict[str, Any] = {
    "obs_past_num_steps": 5,
    "objects": {"features": ["waypoints", "velocity", "yaw", "size", "valid"], "num_closest_objects": 4},
    "roadgraphs": {
        "features": ["waypoints", "direction", "types", "valid"],
        "roadgraph_top_k": 32,
        "interval": 1,
        "max_meters": 50,
    },
    "traffic_lights": {"features": ["waypoints", "state", "valid"], "num_closest_traffic_lights": 3},
    "path_target": {"features": ["waypoints"], "num_points": 5, "points_gap": 4},
}

_ALL14_KEYS = cuda_ep._ALL14_ORDERED_KEYS


@contextlib.contextmanager
def _disable_cuda_kernels():
    old = os.environ.get("VMAX_DISABLE_CUDA_KERNELS")
    os.environ["VMAX_DISABLE_CUDA_KERNELS"] = "1"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("VMAX_DISABLE_CUDA_KERNELS", None)
        else:
            os.environ["VMAX_DISABLE_CUDA_KERNELS"] = old


def _assert_f32_zero_ulp(actual: Any, expected: Any, err_msg: str = "") -> None:
    """Assert 0-ULP bit-exact FP32 equality, treating any two NaNs as equal and -0.0 == +0.0."""
    a = np.asarray(actual, dtype=np.float32)
    b = np.asarray(expected, dtype=np.float32)
    assert a.shape == b.shape, f"{err_msg}: shape {a.shape} != {b.shape}"
    a_nan = np.isnan(a)
    b_nan = np.isnan(b)
    np.testing.assert_array_equal(a_nan, b_nan, err_msg=f"{err_msg}: NaN mask mismatch")
    keep = ~a_nan
    if np.any(keep):
        ak = np.where(a[keep] == 0.0, np.float32(0.0), a[keep])
        bk = np.where(b[keep] == 0.0, np.float32(0.0), b[keep])
        np.testing.assert_array_equal(
            ak.view(np.uint32),
            bk.view(np.uint32),
            err_msg=f"{err_msg}: non-zero ULP diff (actual={ak}, expected={bk})",
        )


def _make_rg(num_rg: int = 128, *, seed: int = 0) -> wm_dt.RoadgraphPoints:
    rng = np.random.default_rng(seed)
    q = max(1, num_rg // 4)
    rg_x = np.zeros((num_rg,), dtype=np.float32)
    rg_y = np.zeros((num_rg,), dtype=np.float32)
    rg_z = np.zeros((num_rg,), dtype=np.float32)
    rg_dx = np.ones((num_rg,), dtype=np.float32)
    rg_dy = np.zeros((num_rg,), dtype=np.float32)
    rg_ids = np.ones((num_rg,), dtype=np.int32)
    rg_types = np.full((num_rg,), 2, dtype=np.int32)
    rg_valid = np.ones((num_rg,), dtype=np.bool_)

    xs = np.linspace(-20.0, 200.0, q, dtype=np.float32)
    rg_x[:q], rg_y[:q], rg_dx[:q], rg_ids[:q], rg_types[:q] = xs, 0.0, 1.0, 10, 2
    end2 = min(num_rg, 2 * q)
    if end2 > q:
        rg_x[q:end2] = np.linspace(200.0, -20.0, end2 - q, dtype=np.float32)
        rg_y[q:end2], rg_dx[q:end2], rg_ids[q:end2], rg_types[q:end2] = 4.0, -1.0, 11, 2
    end3 = min(num_rg, 3 * q)
    if end3 > end2:
        h = (end3 - end2) // 2
        rg_x[end2 : end2 + h] = np.linspace(-20.0, 200.0, h, dtype=np.float32)
        rg_y[end2 : end2 + h], rg_dx[end2 : end2 + h] = -5.0, 1.0
        rg_ids[end2 : end2 + h], rg_types[end2 : end2 + h] = 20, 15
        rg_x[end2 + h : end3] = np.linspace(200.0, -20.0, end3 - end2 - h, dtype=np.float32)
        rg_y[end2 + h : end3], rg_dx[end2 + h : end3] = 9.0, -1.0
        rg_ids[end2 + h : end3], rg_types[end2 + h : end3] = 21, 15
    rem = num_rg - end3
    if rem > 0:
        rg_x[end3:] = np.linspace(-20.0, 200.0, rem, dtype=np.float32) + rng.uniform(-0.1, 0.1, rem).astype(np.float32)
        rg_y[end3:], rg_ids[end3:], rg_types[end3:] = 2.0, 30, 6
    return wm_dt.RoadgraphPoints(
        x=jnp.asarray(rg_x), y=jnp.asarray(rg_y), z=jnp.asarray(rg_z),
        dir_x=jnp.asarray(rg_dx), dir_y=jnp.asarray(rg_dy), dir_z=jnp.zeros((num_rg,), jnp.float32),
        ids=jnp.asarray(rg_ids), types=jnp.asarray(rg_types), valid=jnp.asarray(rg_valid),
    )


def _make_scenario(
    *,
    num_objects: int = 8,
    num_timesteps: int = 25,
    num_rg_points: int = 128,
    num_paths: int = 3,
    num_path_points: int = 300,
    num_tl: int = 4,
    seed: int = 0,
    timestep: int = 12,
) -> wm_dt.SimulatorState:
    rng = np.random.default_rng(seed)
    t = np.arange(num_timesteps, dtype=np.float32) * 0.1
    x = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    y = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    vx = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    vy = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    yaw = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    x[0] = 8.0 * t + rng.uniform(-0.5, 0.5)
    y[0] = 0.2 * np.sin(0.5 * t)
    vx[0], vy[0] = 8.0, 0.1 * np.cos(0.5 * t)
    yaw[0] = np.arctan2(vy[0], vx[0])
    for i in range(1, num_objects):
        x[i] = 15.0 + 12.0 * i + 6.0 * t
        y[i] = ((-1) ** i) * (4.0 + 2.0 * i)
        vx[i] = 6.0

    ts_row = (np.arange(num_timesteps, dtype=np.int32) * 100_000)[None, :]
    traj = wm_dt.Trajectory(
        x=jnp.asarray(x), y=jnp.asarray(y), z=jnp.zeros_like(jnp.asarray(x)),
        vel_x=jnp.asarray(vx), vel_y=jnp.asarray(vy), yaw=jnp.asarray(yaw),
        length=jnp.full((num_objects, num_timesteps), 4.5, jnp.float32),
        width=jnp.full((num_objects, num_timesteps), 2.0, jnp.float32),
        height=jnp.full((num_objects, num_timesteps), 1.6, jnp.float32),
        valid=jnp.ones((num_objects, num_timesteps), jnp.bool_),
        timestamp_micros=jnp.asarray(np.broadcast_to(ts_row, (num_objects, num_timesteps)).copy()),
    )
    is_sdc = jnp.arange(num_objects) == 0
    meta = wm_dt.ObjectMetadata(
        ids=jnp.arange(num_objects, dtype=jnp.int32),
        object_types=jnp.ones((num_objects,), jnp.int32),
        is_sdc=is_sdc, is_modeled=jnp.ones((num_objects,), jnp.bool_),
        is_valid=jnp.ones((num_objects,), jnp.bool_),
        objects_of_interest=jnp.zeros((num_objects,), jnp.bool_), is_controlled=is_sdc,
    )
    rg = _make_rg(num_rg_points, seed=seed)
    px = np.linspace(-5.0, 145.0, num_path_points, dtype=np.float32)
    sp_x = np.broadcast_to(px[None, :], (num_paths, num_path_points)).copy()
    sp_y = np.stack([np.full((num_path_points,), 0.0 if p == 0 else 3.5 * p, np.float32) for p in range(num_paths)])
    sp_arc = sp_x - sp_x[:, :1]
    sp_ids = np.stack([np.full((num_path_points,), 10 + p, np.int32) for p in range(num_paths)])
    sp_onr = np.array([[p == 0] for p in range(num_paths)], dtype=np.bool_)
    sdc_paths = wm_dt.Paths(
        x=jnp.asarray(sp_x), y=jnp.asarray(sp_y), z=jnp.zeros((num_paths, num_path_points), jnp.float32),
        ids=jnp.asarray(sp_ids), valid=jnp.ones((num_paths, num_path_points), jnp.bool_),
        arc_length=jnp.asarray(sp_arc), on_route=jnp.asarray(sp_onr),
    )
    tl = wm_dt.TrafficLights(
        x=jnp.full((num_tl, num_timesteps), 50.0, jnp.float32),
        y=jnp.broadcast_to(np.linspace(-3.0, 3.0, num_tl, np.float32)[:, None], (num_tl, num_timesteps)),
        z=jnp.zeros((num_tl, num_timesteps), jnp.float32),
        state=jnp.full((num_tl, num_timesteps), 6, jnp.int32),
        lane_ids=jnp.broadcast_to(np.arange(10, 10 + num_tl, dtype=np.int32)[:, None], (num_tl, num_timesteps)),
        valid=jnp.ones((num_tl, num_timesteps), jnp.bool_),
    )
    return wm_dt.SimulatorState(
        sim_trajectory=traj, log_trajectory=traj, log_traffic_light=tl,
        object_metadata=meta, timestep=jnp.int32(timestep), roadgraph_points=rg, sdc_paths=sdc_paths,
    )


def _stack(scenarios: list[wm_dt.SimulatorState]) -> wm_dt.SimulatorState:
    return jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *scenarios)


_SHARED_METRICS_CACHE: dict[tuple[int, bool], tuple[Any, Any, Any]] = {}


def _get_shared_metric_runners(max_num_objects: int = 8, batched: bool = False):
    key = (max_num_objects, batched)
    if key not in _SHARED_METRICS_CACHE:
        env = make_env_for_evaluation(
            max_num_objects=max_num_objects,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type=None,
            termination_keys=("offroad", "overlap"),
            precision_mode="algo_exact",
        )
        inner = env.env.env

        def _one(s):
            return vmax_metrics.compute_shared_metrics(
                inner, s, need_comfort_reward=True, need_prev_progression=True, return_max_rg_sq=False,
            )

        fn = jax.vmap(_one) if batched else _one
        j_cuda = jax.jit(fn)
        with _disable_cuda_kernels():
            j_pure = jax.jit(fn)
        _SHARED_METRICS_CACHE[key] = (inner, j_cuda, j_pure)
    return _SHARED_METRICS_CACHE[key]


def _call_grid_build(sc: wm_dt.SimulatorState, *, init_steps: int = 11, build_other: bool | int = True):
    lt, rg, sp = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths
    sp_onr = sp.on_route[..., 0] if sp.on_route.ndim == sp.x.ndim else sp.on_route
    return _ck.rg_grid_build_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, sc.object_metadata.is_sdc,
        rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.types, rg.valid,
        sp.x, sp.y, sp.arc_length, sp.valid, sp_onr,
        init_steps=init_steps,
        build_other=build_other,
    )


def _call_all14_grid(
    sc: wm_dt.SimulatorState,
    grid_pack: tuple[jax.Array, ...],
    *,
    need_comfort_reward: bool = True,
    need_prev_prog: bool = True,
):
    st, lt, rg, sp, tl = sc.sim_trajectory, sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    sp_onr = sp.on_route[..., 0] if sp.on_route.ndim == sp.x.ndim else sp.on_route
    return _ck.all14_metrics_grid_cuda(
        st.x, st.y, st.z, st.vel_x, st.vel_y, st.yaw, st.length, st.width, st.valid,
        lt.x, lt.y, lt.valid,
        sc.object_metadata.is_sdc, sc.object_metadata.object_types, sc.timestep,
        rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types,
        sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr,
        tl.state, tl.lane_ids,
        grid_pack,
        need_comfort_reward=need_comfort_reward,
        need_prev_prog=need_prev_prog,
    )


def _call_vec_obs_grid(
    sc: wm_dt.SimulatorState,
    grid_pack: tuple[jax.Array, ...],
    obs_attrs: dict[str, Any],
) -> jax.Array:
    st, rg, sp, tl = sc.sim_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    sp_onr = sp.on_route[..., 0] if sp.on_route.ndim == sp.x.ndim else sp.on_route
    return _ck.vec_obs_grid_cuda(
        st.x, st.y, st.vel_x, st.vel_y, st.yaw, st.length, st.width, st.valid,
        sc.object_metadata.object_types, sc.timestep,
        rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
        sp.x, sp.y, sp.valid, sp_onr,
        tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
        grid_pack[0], grid_pack[2], grid_pack[4], grid_pack[5], grid_pack[6], grid_pack[12],
        obs_attrs=obs_attrs,
    )


def _verify_cuda_hlo_present(j_fn: Any, sample_arg: Any, target: str) -> None:
    hlo = j_fn.lower(sample_arg).as_text()
    assert target in hlo, f"Expected CUDA FFI target {target!r} in lowered HLO"


# ===========================================================================
# 1. V_MAXFX-BUG-73: CUDA xla_hypot IEEE-754 Inf/NaN & scaling 0-ULP parity
# ===========================================================================


_BUG73_CARTESIAN_DONE = False


def _run_bug73_cartesian(j_cuda_b: Any, j_pure_b: Any) -> None:
    vals = np.array([0.0, -0.0, 1e-38, 1.0, 1e38, np.inf, -np.inf, np.nan], dtype=np.float32)
    base = _make_scenario(num_objects=4, num_timesteps=16, num_rg_points=64, seed=73, timestep=12)
    # Place ego at y=10.0 (> 6.0m from all lane centers y=0.0, 4.0) so max_lat_ml > 2.05 and
    # on_multiple_lanes directly exposes xla_hypot(vx, vy) * 0.1 across all 64 pairs.
    base = base.replace(sim_trajectory=base.sim_trajectory.replace(y=base.sim_trajectory.y.at[0, 12].set(10.0)))
    pairs_x = np.repeat(vals, len(vals))
    pairs_y = np.tile(vals, len(vals))
    st_b = jax.tree.map(lambda a: jnp.broadcast_to(a[None, ...], (64, *a.shape)).copy(), base)
    st_vel = st_b.replace(
        sim_trajectory=st_b.sim_trajectory.replace(
            vel_x=st_b.sim_trajectory.vel_x.at[:, 0, 12].set(jnp.asarray(pairs_x)),
            vel_y=st_b.sim_trajectory.vel_y.at[:, 0, 12].set(jnp.asarray(pairs_y)),
        ),
    )
    _verify_cuda_hlo_present(j_cuda_b, st_vel, "vmax_all14_metrics_algo_cuda")
    mc, _ = j_cuda_b(st_vel)
    mp, _ = j_pure_b(st_vel)
    _assert_f32_zero_ulp(mc["on_multiple_lanes"].value, mp["on_multiple_lanes"].value, "BUG-73 cartesian oml")
    _assert_f32_zero_ulp(mc["speed_limit"].value, mp["speed_limit"].value, "BUG-73 cartesian speed_limit")

    gp_b = _call_grid_build(st_vel, build_other=False)
    g_outs = _call_all14_grid(st_vel, gp_b, need_comfort_reward=False, need_prev_prog=False)
    _assert_f32_zero_ulp(g_outs[17], mp["on_multiple_lanes"].value, "BUG-73 cartesian grid oml")
    _assert_f32_zero_ulp(g_outs[16], mp["speed_limit"].value, "BUG-73 cartesian grid speed_limit")

    # Explicit non-vacuity checks on on_multiple_lanes (vals = [0, -0, 1e-38, 1, 1e38, +inf, -inf, nan]).
    oml = np.asarray(mc["on_multiple_lanes"].value, dtype=np.float32).reshape(len(vals), len(vals))
    for i in (0, 1, 2, 3, 4, 7):
        assert np.isnan(oml[i, 7]) and np.isnan(oml[7, i]), f"Expected NaN oml for ({vals[i]}, NaN)"
    for i in (5, 6):
        assert np.all(np.isposinf(oml[i, :])) and np.all(np.isposinf(oml[:, i])), (
            f"Expected +inf oml for ({vals[i]}, *)"
        )
    assert np.all(oml[:2, :2] == 0.0)
    finite_nz = np.ones((5, 5), dtype=bool)
    finite_nz[:2, :2] = False
    oml_fnz = oml[:5, :5][finite_nz]
    assert np.all(np.isfinite(oml_fnz) & (oml_fnz > 0.0)), f"Expected positive finite oml, got {oml_fnz}"

    # Also check all 64 (dx_log, dy_log) Cartesian pairs on log_trajectory xla_hypot -> progress_ratio_nuplan.
    st_log = st_b.replace(
        log_trajectory=st_b.log_trajectory.replace(
            x=st_b.log_trajectory.x.at[:, 0, 11].set(st_b.log_trajectory.x[:, 0, 10] + jnp.asarray(pairs_x)),
            y=st_b.log_trajectory.y.at[:, 0, 11].set(st_b.log_trajectory.y[:, 0, 10] + jnp.asarray(pairs_y)),
        ),
    )
    mc_l, _ = j_cuda_b(st_log)
    mp_l, _ = j_pure_b(st_log)
    np.testing.assert_allclose(
        np.asarray(mc_l["progress_ratio_nuplan"].value),
        np.asarray(mp_l["progress_ratio_nuplan"].value),
        rtol=1e-5, atol=1e-5, equal_nan=True,
    )
    pr = np.asarray(mc_l["progress_ratio_nuplan"].value, dtype=np.float32).reshape(len(vals), len(vals))
    assert np.isnan(pr[3, 7]) and np.isnan(pr[0, 7]), "Expected NaN progress_ratio_nuplan for (finite, NaN) log delta"


@_SKIP_NO_CUDA
@pt.forall(
    trials=16,
    vx=pt.floats(-1e3, 1e3, allow_nan=True, allow_infinity=True, special=(0.0, -0.0, 1e-38, 1e38), width=32),
    vy=pt.floats(-1e3, 1e3, allow_nan=True, allow_infinity=True, special=(0.0, -0.0, 1e-38, 1e38), width=32),
    dx_log=pt.floats(-50.0, 50.0, allow_nan=True, allow_infinity=True, special=(0.0, -0.0, 1e-38, 1e38), width=32),
    dy_log=pt.floats(-50.0, 50.0, allow_nan=True, allow_infinity=True, special=(0.0, -0.0, 1e-38, 1e38), width=32),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_73_xla_hypot_ieee754_inf_nan_and_scaling_zero_ulp(
    vx: float, vy: float, dx_log: float, dy_log: float, seed: int,
):
    """[V_MAXFX-BUG-73] CUDA xla_hypot matches jnp.hypot 0-ULP on all (finite, +-inf, NaN, +-0, 1e+-38) pairs."""
    global _BUG73_CARTESIAN_DONE
    _, j_cuda_b, j_pure_b = _get_shared_metric_runners(max_num_objects=4, batched=True)
    _, j_cuda_1, j_pure_1 = _get_shared_metric_runners(max_num_objects=4, batched=False)

    # First trial deterministically checks full 8x8 = 64 Cartesian product in batched CUDA launches.
    if not _BUG73_CARTESIAN_DONE:
        _run_bug73_cartesian(j_cuda_b, j_pure_b)
        _BUG73_CARTESIAN_DONE = True

    sc = _make_scenario(num_objects=4, num_timesteps=16, num_rg_points=64, seed=seed, timestep=12)
    sim_t = sc.sim_trajectory.replace(
        y=sc.sim_trajectory.y.at[0, 12].set(jnp.float32(10.0)),
        vel_x=sc.sim_trajectory.vel_x.at[0, 12].set(jnp.float32(vx)),
        vel_y=sc.sim_trajectory.vel_y.at[0, 12].set(jnp.float32(vy)),
    )
    log_t = sc.log_trajectory.replace(
        x=sc.log_trajectory.x.at[0, 11].set(sc.log_trajectory.x[0, 10] + jnp.float32(dx_log)),
        y=sc.log_trajectory.y.at[0, 11].set(sc.log_trajectory.y[0, 10] + jnp.float32(dy_log)),
    )
    sc = sc.replace(sim_trajectory=sim_t, log_trajectory=log_t)
    mc, _ = j_cuda_1(sc)
    mp, _ = j_pure_1(sc)
    _assert_f32_zero_ulp(mc["on_multiple_lanes"].value, mp["on_multiple_lanes"].value, "BUG-73 rand oml")
    _assert_f32_zero_ulp(mc["speed_limit"].value, mp["speed_limit"].value, "BUG-73 rand speed_limit")
    np.testing.assert_allclose(
        np.asarray(mc["progress_ratio_nuplan"].value),
        np.asarray(mp["progress_ratio_nuplan"].value),
        rtol=1e-5, atol=1e-5, equal_nan=True,
    )


# ===========================================================================
# 2. V_MAXFX-BUG-74: upstream_corner_overlap_1v1 NaN propagation
# ===========================================================================


@_SKIP_NO_CUDA
@pt.forall(
    trials=20,
    target_obj=pt.sampled_from([0, 1]),
    field=pt.sampled_from(["x", "y", "length", "width", "yaw", "none"]),
    bad_val=pt.sampled_from([float("nan"), float("inf"), float("-inf")]),
    dx=pt.floats(-3.0, 3.0, width=32),
    dy=pt.floats(-2.0, 2.0, width=32),
    yaw_b=pt.floats(-math.pi, math.pi, width=32),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_74_upstream_corner_overlap_nan_propagation(
    target_obj: int, field: str, bad_val: float, dx: float, dy: float, yaw_b: float, seed: int,
):
    """[V_MAXFX-BUG-74] CUDA upstream_corner_overlap_1v1 returns False on any NaN/Inf box corner or projection."""
    _, j_cuda, j_pure = _get_shared_metric_runners(max_num_objects=4, batched=False)
    sc = _make_scenario(num_objects=4, num_timesteps=16, num_rg_points=64, seed=seed, timestep=12)
    t = 12
    ex = float(sc.sim_trajectory.x[0, t])
    ey = float(sc.sim_trajectory.y[0, t])
    st = sc.sim_trajectory.replace(
        x=sc.sim_trajectory.x.at[1, t].set(jnp.float32(ex + dx)),
        y=sc.sim_trajectory.y.at[1, t].set(jnp.float32(ey + dy)),
        yaw=sc.sim_trajectory.yaw.at[1, t].set(jnp.float32(yaw_b)),
    )
    if field != "none":
        arr = getattr(st, field)
        st = st.replace(**{field: arr.at[target_obj, t].set(jnp.float32(bad_val))})
    sc_test = sc.replace(sim_trajectory=st)

    mc, _ = j_cuda(sc_test)
    mp, _ = j_pure(sc_test)
    _assert_f32_zero_ulp(mc["overlap"].value, mp["overlap"].value, f"BUG-74 algo overlap ({field}={bad_val})")
    if field != "none" and (math.isnan(bad_val) or field in ("yaw", "x", "y")):
        assert float(mc["overlap"].value) == 0.0

    # Also verify grid-accelerated all14 kernel uses identical NaN-propagating corner SAT.
    gp = _call_grid_build(sc_test, build_other=False)
    grid_outs = _call_all14_grid(sc_test, gp)
    _assert_f32_zero_ulp(grid_outs[2], mp["overlap"].value, f"BUG-74 grid overlap ({field}={bad_val})")


# ===========================================================================
# 3. V_MAXFX-BUG-75: Negative and out-of-range timestep wrapping in all14 CTA
# ===========================================================================


@_SKIP_NO_CUDA
@pt.forall(
    trials=10,
    use_batched=pt.booleans(),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_75_all14_negative_and_oob_timestep_wrapping(use_batched: bool, seed: int):
    """[V_MAXFX-BUG-75] CUDA all-14 metrics match pure-JAX dynamic_slice wrapping on negative & >= T timesteps."""
    _, j_cuda_b, j_pure_b = _get_shared_metric_runners(max_num_objects=4, batched=True)
    _, j_cuda_1, j_pure_1 = _get_shared_metric_runners(max_num_objects=4, batched=False)

    t_len = 20
    base = _make_scenario(num_objects=4, num_timesteps=t_len, num_rg_points=64, seed=seed, timestep=10)
    # Give distinct positions/speeds at t=0, t=10, t=T-2, t=T-1 so clamping -1 -> 0 vs T-1 diverges strongly.
    st = base.sim_trajectory
    st = st.replace(
        x=st.x.at[0, 0].set(-15.0).at[0, t_len - 1].set(120.0),
        y=st.y.at[0, 0].set(0.0).at[0, t_len - 1].set(7.5),
        vel_x=st.vel_x.at[0, 0].set(2.0).at[0, t_len - 1].set(32.0),
    )
    base = base.replace(sim_trajectory=st)
    ts_cases = (-t_len - 2, -t_len, -2, -1, 0, 1, 10, t_len - 1, t_len + 2)

    if use_batched:
        scs = [base.replace(timestep=jnp.int32(ts)) for ts in ts_cases]
        sc_b = _stack(scs)
        mc, ec = j_cuda_b(sc_b)
        mp, ep = j_pure_b(sc_b)
        for k in mp:
            np.testing.assert_allclose(
                np.asarray(mc[k].value), np.asarray(mp[k].value), rtol=1e-5, atol=1e-5, equal_nan=True, err_msg=k,
            )
            np.testing.assert_array_equal(np.asarray(mc[k].valid, bool), np.asarray(mp[k].valid, bool))
        for k in ("comfort_reward", "prev_progression"):
            np.testing.assert_allclose(np.asarray(ec[k]), np.asarray(ep[k]), rtol=1e-5, atol=1e-5, equal_nan=True)
    else:
        for ts in (-t_len - 2, -2, -1, 0, t_len - 1, t_len + 2):
            sc_t = base.replace(timestep=jnp.int32(ts))
            mc, ec = j_cuda_1(sc_t)
            mp, ep = j_pure_1(sc_t)
            for k in mp:
                np.testing.assert_allclose(
                    np.asarray(mc[k].value), np.asarray(mp[k].value),
                    rtol=1e-5, atol=1e-5, equal_nan=True, err_msg=f"ts={ts} {k}",
                )
            np.testing.assert_allclose(
                np.asarray(ec["comfort_reward"]), np.asarray(ep["comfort_reward"]),
                rtol=1e-5, atol=1e-5, equal_nan=True,
            )


# ===========================================================================
# 4. V_MAXFX-BUG-76: NaN propagation in comfort & comfort_reward SavGol
# ===========================================================================


@_SKIP_NO_CUDA
@pt.forall(
    trials=18,
    field=pt.sampled_from(["vel_x", "vel_y", "yaw"]),
    offset=pt.integers(0, 9),
    t_cur=pt.integers(10, 19),
    inject_nan=pt.booleans(),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_76_comfort_and_comfort_reward_nan_propagation(
    field: str, offset: int, t_cur: int, inject_nan: bool, seed: int,
):
    """[V_MAXFX-BUG-76] Any NaN in the 10-step comfort window yields comfort=0.0 and comfort_reward=NaN."""
    _, j_cuda, j_pure = _get_shared_metric_runners(max_num_objects=4, batched=False)
    sc = _make_scenario(num_objects=4, num_timesteps=22, num_rg_points=64, seed=seed, timestep=t_cur)
    st = sc.sim_trajectory
    if inject_nan:
        nan_step = max(0, min(t_cur - 9 + offset, 21))
        arr = getattr(st, field)
        st = st.replace(**{field: arr.at[0, nan_step].set(jnp.nan)})
    sc = sc.replace(sim_trajectory=st)

    mc, ec = j_cuda(sc)
    mp, ep = j_pure(sc)
    _assert_f32_zero_ulp(mc["comfort"].value, mp["comfort"].value, "BUG-76 algo comfort")
    np.testing.assert_allclose(
        np.asarray(ec["comfort_reward"]), np.asarray(ep["comfort_reward"]), rtol=1e-5, atol=1e-5, equal_nan=True,
    )
    if inject_nan:
        assert float(mc["comfort"].value) == 0.0
        assert math.isnan(float(ec["comfort_reward"]))

    gp = _call_grid_build(sc, build_other=False)
    g_outs = _call_all14_grid(sc, gp, need_comfort_reward=True, need_prev_prog=False)
    _assert_f32_zero_ulp(g_outs[14], mp["comfort"].value, "BUG-76 grid comfort")
    if inject_nan:
        assert math.isnan(float(g_outs[20]))


# ===========================================================================
# 5. V_MAXFX-BUG-77: progress_ratio_nuplan warp max reduction NaN propagation
# ===========================================================================


@_SKIP_NO_CUDA
@pt.forall(
    trials=16,
    coord=pt.sampled_from(["x", "y"]),
    nan_t=pt.integers(10, 47),
    mid_k=pt.integers(1, 35),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_77_progress_ratio_nuplan_warp_max_nan_propagation(
    coord: str, nan_t: int, mid_k: int, seed: int,
):
    """[V_MAXFX-BUG-77] NaN in s_exp_cum propagates through warp __shfl_down_sync max reduction to NaN."""
    _, j_cuda, j_pure = _get_shared_metric_runners(max_num_objects=4, batched=False)
    # T=48 -> M=38 > 32 so warp reduction spans multiple lanes and iterations.
    sc = _make_scenario(num_objects=4, num_timesteps=48, num_rg_points=64, seed=seed, timestep=40)
    lt = sc.log_trajectory
    lt_nan = lt.replace(**{coord: getattr(lt, coord).at[0, nan_t].set(jnp.nan)})
    sc_nan = sc.replace(log_trajectory=lt_nan)

    mc, _ = j_cuda(sc_nan)
    mp, _ = j_pure(sc_nan)
    np.testing.assert_allclose(
        np.asarray(mc["progress_ratio_nuplan"].value),
        np.asarray(mp["progress_ratio_nuplan"].value),
        rtol=1e-5, atol=1e-5, equal_nan=True,
    )
    assert math.isnan(float(mc["progress_ratio_nuplan"].value))

    # Directly inject NaN at intermediate exp_cum[mid_k] while keeping total=exp_cum[M-1] finite
    # to isolate the warp max_p fmaxf_nan reduction (old fmaxf would return a finite ratio!).
    gp = list(_call_grid_build(sc, build_other=False))
    exp_cum_mod = gp[8].at[mid_k].set(jnp.nan).at[37].set(jnp.float32(50.0))
    gp[8] = exp_cum_mod
    g_outs = _call_all14_grid(sc, tuple(gp), need_comfort_reward=False, need_prev_prog=False)
    assert math.isnan(float(g_outs[19])), f"Expected NaN progress_ratio_nuplan for NaN exp_cum[{mid_k}]"


# ===========================================================================
# 6. V_MAXFX-BUG-78: NaN propagation in on_multiple_lanes & DDC max_lat_*
# ===========================================================================


@_SKIP_NO_CUDA
@pt.forall(
    trials=18,
    field=pt.sampled_from(["x", "y", "dir_x", "dir_y"]),
    aligned=pt.booleans(),
    ego_y_shift=pt.floats(-3.0, 3.0, width=32),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_78_oml_and_ddc_max_lat_nan_propagation(
    field: str, aligned: bool, ego_y_shift: float, seed: int,
):
    """[V_MAXFX-BUG-78] NaN in nearest lane center propagates through max_lat_* so DDC/OML match pure-JAX."""
    _, j_cuda, j_pure = _get_shared_metric_runners(max_num_objects=4, batched=False)
    sc = _make_scenario(num_objects=4, num_timesteps=16, num_rg_points=64, seed=seed, timestep=12)
    t = 12
    eyaw = float(sc.sim_trajectory.yaw[0, t])
    ex = float(sc.sim_trajectory.x[0, t])
    ey = float(sc.sim_trajectory.y[0, t]) + ego_y_shift
    st = sc.sim_trajectory.replace(y=sc.sim_trajectory.y.at[0, t].set(jnp.float32(ey)))

    # Push normal aligned lane centers far away (+50m) so max_lat_al > 2.05 is True,
    # then inject one valid lane-center point with NaN in `field`.
    rg = sc.roadgraph_points
    sign_dir = 1.0 if aligned else -1.0
    rg_mod = rg.replace(
        x=rg.x.at[0].set(jnp.float32(ex)),
        y=(rg.y + 50.0).at[0].set(jnp.float32(ey)),
        dir_x=rg.dir_x.at[0].set(jnp.float32(sign_dir * math.cos(eyaw))),
        dir_y=rg.dir_y.at[0].set(jnp.float32(sign_dir * math.sin(eyaw))),
        types=rg.types.at[0].set(jnp.int32(2)),
        valid=rg.valid.at[0].set(True),
    )
    rg_mod = rg_mod.replace(**{field: getattr(rg_mod, field).at[0].set(jnp.nan)})
    sc_test = sc.replace(sim_trajectory=st, roadgraph_points=rg_mod)

    mc, _ = j_cuda(sc_test)
    mp, _ = j_pure(sc_test)
    _assert_f32_zero_ulp(mc["on_multiple_lanes"].value, mp["on_multiple_lanes"].value, f"BUG-78 oml {field}")
    _assert_f32_zero_ulp(
        mc["driving_direction_compliance"].value,
        mp["driving_direction_compliance"].value,
        f"BUG-78 ddc {field}",
    )
    gp = _call_grid_build(sc_test, build_other=False)
    g_outs = _call_all14_grid(sc_test, gp, need_comfort_reward=False, need_prev_prog=False)
    _assert_f32_zero_ulp(g_outs[17], mp["on_multiple_lanes"].value, f"BUG-78 grid oml {field}")
    _assert_f32_zero_ulp(g_outs[18], mp["driving_direction_compliance"].value, f"BUG-78 grid ddc {field}")


# ===========================================================================
# 7. V_MAXFX-BUG-79: VmaxAll14MetricsAlgoImpl invalid dimension checks & B==0
# ===========================================================================


def _make_all14_raw_args(b: int, n: int, t: int, p: int, m_paths: int, l_pts: int, n_tl: int) -> tuple[jax.Array, ...]:
    z_nt = jnp.zeros((b, n, t), jnp.float32)
    b_nt = jnp.ones((b, n, t), jnp.bool_)
    z_p = jnp.zeros((b, p), jnp.float32)
    i_p = jnp.ones((b, p), jnp.int32)
    b_p = jnp.ones((b, p), jnp.bool_)
    z_sp = jnp.zeros((b, m_paths, l_pts), jnp.float32)
    i_sp = jnp.ones((b, m_paths, l_pts), jnp.int32)
    b_sp = jnp.ones((b, m_paths, l_pts), jnp.bool_)
    i_tl = jnp.ones((b, n_tl, t), jnp.int32)
    return (
        z_nt, z_nt, z_nt, z_nt, z_nt, z_nt, z_nt, z_nt, b_nt,
        z_nt, z_nt, z_nt, z_nt, b_nt,
        jnp.ones((b, n), jnp.bool_), jnp.ones((b, n), jnp.int32), jnp.full((b,), 10, jnp.int32),
        z_p, z_p, z_p, z_p, z_p, i_p, i_p, b_p,
        z_p, z_p, b_p,
        z_sp, z_sp, z_sp, i_sp, b_sp, jnp.ones((b, m_paths), jnp.bool_),
        i_tl, i_tl,
    )


_BUG79_ALL_CHECKED = False


@_SKIP_NO_CUDA
@pt.forall(
    trials=10,
    b_pos=pt.integers(1, 4),
    bad_idx=pt.integers(0, 8),
)
def test_gpu_bug_79_all14_ffi_invalid_dims_rejected_and_zero_batch_ok(b_pos: int, bad_idx: int):
    """[V_MAXFX-BUG-79] all14_metrics_algo_cuda rejects invalid dims when B > 0 and succeeds cleanly when B == 0."""
    global _BUG79_ALL_CHECKED
    # Valid B == 0 must succeed cleanly without launching a 0-block kernel.
    ok_args = _make_all14_raw_args(0, 2, 16, 8, 2, 16, 2)
    ok_out = jax.block_until_ready(
        _ck.all14_metrics_algo_cuda(*ok_args, use_rg_prior=False, need_comfort_reward=True, need_prev_prog=True),
    )
    assert ok_out[0].shape == (0,)

    def _invalid_specs(b: int) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return (
            ("N=0", (b, 0, 16, 8, 2, 16, 2)),
            ("T=0", (b, 2, 0, 8, 2, 16, 2)),
            ("T=10", (b, 2, 10, 8, 2, 16, 2)),
            ("T=129", (b, 2, 129, 8, 2, 16, 2)),
            ("P=0", (b, 2, 16, 0, 2, 16, 2)),
            ("M=0", (b, 2, 16, 8, 0, 16, 2)),
            ("M=129", (b, 2, 16, 8, 129, 16, 2)),
            ("L=0", (b, 2, 16, 8, 2, 0, 2)),
            ("N_tl=0", (b, 2, 16, 8, 2, 16, 0)),
        )

    # First trial exhaustively checks all 9 invalid dimensions at B=1 so 100% of branches execute.
    if not _BUG79_ALL_CHECKED:
        for _label, dims in _invalid_specs(1):
            with pytest.raises(jax.errors.JaxRuntimeError, match=r"invalid|unsupported|Invalid"):
                jax.block_until_ready(
                    _ck.all14_metrics_algo_cuda(
                        *_make_all14_raw_args(*dims),
                        use_rg_prior=False, need_comfort_reward=True, need_prev_prog=True,
                    ),
                )
        _BUG79_ALL_CHECKED = True

    # Randomized trial checks (b_pos, bad_idx) across varying positive batch sizes.
    _label, dims = _invalid_specs(b_pos)[bad_idx]
    with pytest.raises(jax.errors.JaxRuntimeError, match=r"invalid|unsupported|Invalid"):
        jax.block_until_ready(
            _ck.all14_metrics_algo_cuda(
                *_make_all14_raw_args(*dims),
                use_rg_prior=False, need_comfort_reward=True, need_prev_prog=True,
            ),
        )

    # Also verify rg_topk_sorted_cuda rejects P=0 when B > 0 (must not collapse B to 0).
    with pytest.raises(jax.errors.JaxRuntimeError, match=r"invalid|Invalid"):
        jax.block_until_ready(
            _ck.rg_topk_sorted_cuda(
                jnp.zeros((b_pos, 0), jnp.float32),
                jnp.zeros((b_pos, 0), jnp.float32),
                jnp.zeros((b_pos, 0), jnp.float32),
                jnp.zeros((b_pos, 0), jnp.bool_),
                jnp.zeros((b_pos,), jnp.float32),
                jnp.zeros((b_pos,), jnp.float32),
                k=1,
                pull_z_nan=False,
                return_kplus1=False,
            ),
        )


# ===========================================================================
# 8. V_MAXFX-BUG-83: CUDA all-14 overlap grazing corner-SAT & zero-dim guard
# ===========================================================================


@_SKIP_NO_CUDA
@pt.forall(
    trials=20,
    yaw_a=pt.floats(-math.pi, math.pi, width=32),
    yaw_b=pt.floats(-math.pi, math.pi, width=32),
    eps=pt.floats(-1e-4, 1e-4, width=32),
    mode=pt.sampled_from(["grazing_edge", "grazing_corner", "zero_l_ego", "zero_w_ego", "zero_l_oth", "zero_w_oth"]),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_83_all14_overlap_grazing_corner_sat_and_zero_dim(
    yaw_a: float, yaw_b: float, eps: float, mode: str, seed: int,
):
    """[V_MAXFX-BUG-83] CUDA all-14 overlap matches Waymax corner-SAT 0-ULP on grazing OBBs and zero-dim boxes."""
    _, j_cuda, j_pure = _get_shared_metric_runners(max_num_objects=4, batched=False)
    sc = _make_scenario(num_objects=4, num_timesteps=16, num_rg_points=64, seed=seed, timestep=12)
    t = 12
    la, wa, lb, wb = 4.5, 2.0, 4.5, 2.0
    ca, sa = math.cos(yaw_a), math.sin(yaw_a)
    cb, sb = math.cos(yaw_b), math.sin(yaw_b)
    # Place box B right on the separation boundary along A's longitudinal or lateral axis.
    proj_x = 0.5 * la + 0.5 * lb * abs(ca * cb + sa * sb) + 0.5 * wb * abs(ca * sb - sa * cb)
    proj_y = 0.5 * wa + 0.5 * lb * abs(-sa * cb + ca * sb) + 0.5 * wb * abs(sa * sb + ca * cb)
    if mode == "grazing_edge":
        xb, yb = (proj_x + eps) * ca, (proj_x + eps) * sa
    elif mode == "grazing_corner":
        xb = (proj_x * 0.6 + eps) * ca - (proj_y + eps) * sa
        yb = (proj_x * 0.6 + eps) * sa + (proj_y + eps) * ca
    else:
        xb, yb = 0.0, 0.0
        if mode == "zero_l_ego":
            la = 0.0
        elif mode == "zero_w_ego":
            wa = 0.0
        elif mode == "zero_l_oth":
            lb = 0.0
        elif mode == "zero_w_oth":
            wb = 0.0

    st = sc.sim_trajectory
    st = st.replace(
        x=st.x.at[0, t].set(0.0).at[1, t].set(jnp.float32(xb)),
        y=st.y.at[0, t].set(0.0).at[1, t].set(jnp.float32(yb)),
        yaw=st.yaw.at[0, t].set(jnp.float32(yaw_a)).at[1, t].set(jnp.float32(yaw_b)),
        length=st.length.at[0, t].set(jnp.float32(la)).at[1, t].set(jnp.float32(lb)),
        width=st.width.at[0, t].set(jnp.float32(wa)).at[1, t].set(jnp.float32(wb)),
    )
    sc_test = sc.replace(sim_trajectory=st)
    mc, _ = j_cuda(sc_test)
    mp, _ = j_pure(sc_test)
    _assert_f32_zero_ulp(mc["overlap"].value, mp["overlap"].value, f"BUG-83 algo overlap ({mode})")
    _assert_f32_zero_ulp(mc["at_fault_collision"].value, mp["at_fault_collision"].value, f"BUG-83 algo afc ({mode})")
    gp = _call_grid_build(sc_test, build_other=False)
    g_outs = _call_all14_grid(sc_test, gp, need_comfort_reward=False, need_prev_prog=False)
    _assert_f32_zero_ulp(g_outs[2], mp["overlap"].value, f"BUG-83 grid overlap ({mode})")


# ===========================================================================
# 9. V_MAXFX-BUG-84: CUDA all-14 TTC grazing two-tier corner-SAT parity
# ===========================================================================


@_SKIP_NO_CUDA
@pt.forall(
    trials=20,
    k_hit=pt.integers(1, 45),
    sep=pt.floats(-8e-3, 8e-3, width=32),
    yaw_b=pt.floats(-math.pi, math.pi, width=32),
    ego_spd=pt.floats(4.0, 14.0, width=32),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_84_all14_ttc_grazing_two_tier_corner_sat_parity(
    k_hit: int, sep: float, yaw_b: float, ego_spd: float, seed: int,
):
    """[V_MAXFX-BUG-84] CUDA all-14 TTC matches pure-JAX algo_exact TimeToCollisionMetric on grazing ticks."""
    _, j_cuda, j_pure = _get_shared_metric_runners(max_num_objects=4, batched=False)
    sc = _make_scenario(num_objects=4, num_timesteps=16, num_rg_points=64, seed=seed, timestep=12)
    t = 12
    tk = 0.1 * k_hit
    la, wa, lb, wb = 4.5, 2.0, 4.5, 2.0
    cb, sb = math.cos(yaw_b), math.sin(yaw_b)
    # Ego drives along +x at ego_spd from (0, 0); other vehicle crosses laterally so at tick tk
    # their lateral OBB separation is `sep` in [-8e-3, +8e-3] (right inside the 1e-2f grazing band!).
    half_y = 0.5 * wa + 0.5 * lb * abs(sb) + 0.5 * wb * abs(cb)
    x_hit = ego_spd * tk
    vxb, vyb = 0.0, 0.0
    xb = x_hit
    yb = half_y + sep
    # Ensure agent B is strictly ahead (< 30 deg from ego rear) by requiring x_hit > 6.0 if needed.
    if xb < 6.0:
        xb = 8.0
        vxb = (xb - x_hit) / (-tk)

    st = sc.sim_trajectory
    st = st.replace(
        x=st.x.at[0, t].set(0.0).at[1, t].set(jnp.float32(xb)),
        y=st.y.at[0, t].set(0.0).at[1, t].set(jnp.float32(yb)),
        vel_x=st.vel_x.at[0, t].set(jnp.float32(ego_spd)).at[1, t].set(jnp.float32(vxb)),
        vel_y=st.vel_y.at[0, t].set(0.0).at[1, t].set(jnp.float32(vyb)),
        yaw=st.yaw.at[0, t].set(0.0).at[1, t].set(jnp.float32(yaw_b)),
        length=st.length.at[0, t].set(la).at[1, t].set(lb),
        width=st.width.at[0, t].set(wa).at[1, t].set(wb),
    )
    sc_test = sc.replace(sim_trajectory=st)
    mc, _ = j_cuda(sc_test)
    mp, _ = j_pure(sc_test)
    _assert_f32_zero_ulp(mc["ttc"].value, mp["ttc"].value, f"BUG-84 algo ttc (k={k_hit}, sep={sep})")
    gp = _call_grid_build(sc_test, build_other=False)
    g_outs = _call_all14_grid(sc_test, gp, need_comfort_reward=False, need_prev_prog=False)
    _assert_f32_zero_ulp(g_outs[12], mp["ttc"].value, f"BUG-84 grid ttc (k={k_hit}, sep={sep})")


# ===========================================================================
# 10. V_MAXFX-BUG-85: Speed-limit FP64-rounded threshold table 0-ULP parity
# ===========================================================================


def _step_ulps_f32(val: float, steps: int) -> np.float32:
    v = np.float32(val)
    direction = np.float32(np.inf if steps > 0 else -np.inf)
    for _ in range(abs(steps)):
        v = np.nextafter(v, direction, dtype=np.float32)
    return v


@_SKIP_NO_CUDA
@pt.forall(
    trials=16,
    ulp_exp=pt.integers(-2, 2),
    ulp_ego=pt.integers(-2, 2),
    ltype=pt.sampled_from([1, 2]),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_85_speed_limit_fp64_rounded_thresholds_zero_ulp(
    ulp_exp: int, ulp_ego: int, ltype: int, seed: int,
):
    """[V_MAXFX-BUG-85] CUDA speed_limit thresholds equal np.float32(mph / 2.237) bit-for-bit across {25,35,45,70}."""
    _, j_cuda_b, j_pure_b = _get_shared_metric_runners(max_num_objects=4, batched=True)
    base = _make_scenario(num_objects=4, num_timesteps=16, num_rg_points=64, seed=seed, timestep=12)
    rg = base.roadgraph_points
    # Make all lane centers type `ltype` (1=freeway, 2=surface street)
    rg = rg.replace(types=jnp.where((rg.types == 1) | (rg.types == 2), jnp.int32(ltype), rg.types))
    base = base.replace(roadgraph_points=rg)

    mphs = (25.0, 35.0, 45.0, 70.0)
    scs = []
    for mph in mphs:
        thresh = float(np.float32(mph / 2.237))
        exp_spd = _step_ulps_f32(thresh, ulp_exp)
        ego_spd = _step_ulps_f32(thresh, ulp_ego)
        lt = base.log_trajectory.replace(
            vel_x=jnp.full_like(base.log_trajectory.vel_x, jnp.float32(exp_spd)),
            vel_y=jnp.zeros_like(base.log_trajectory.vel_y),
        )
        st = base.sim_trajectory.replace(
            vel_x=base.sim_trajectory.vel_x.at[0, 12].set(jnp.float32(ego_spd)),
            vel_y=base.sim_trajectory.vel_y.at[0, 12].set(jnp.float32(0.0)),
        )
        scs.append(base.replace(log_trajectory=lt, sim_trajectory=st))

    sc_b = _stack(scs)
    mc, _ = j_cuda_b(sc_b)
    mp, _ = j_pure_b(sc_b)
    _assert_f32_zero_ulp(mc["speed_limit"].value, mp["speed_limit"].value, f"BUG-85 algo ltype={ltype}")
    gp = _call_grid_build(sc_b, build_other=False)
    g_outs = _call_all14_grid(sc_b, gp, need_comfort_reward=False, need_prev_prog=False)
    _assert_f32_zero_ulp(g_outs[16], mp["speed_limit"].value, f"BUG-85 grid ltype={ltype}")


# ===========================================================================
# 11. V_MAXFX-BUG-95: Hostile +-inf/NaN/+-1e20 SDC in block128_extract_vec_obs
# ===========================================================================


_VEC_ENV_CACHE: dict[tuple[int, int, int, int], tuple[Any, Any]] = {}


def _get_vec_obs_env(num_objects: int, rg_top_k: int, num_target_pts: int, points_gap: int):
    key = (num_objects, rg_top_k, num_target_pts, points_gap)
    if key not in _VEC_ENV_CACHE:
        cfg = {
            "obs_past_num_steps": 5,
            "objects": {
                "features": ["waypoints", "velocity", "yaw", "size", "valid"],
                "num_closest_objects": min(2, num_objects - 1),
            },
            "roadgraphs": {
                "features": ["waypoints", "direction", "types", "valid"],
                "roadgraph_top_k": rg_top_k,
                "interval": 1,
                "max_meters": 50,
            },
            "traffic_lights": {"features": ["waypoints", "state", "valid"], "num_closest_traffic_lights": 2},
            "path_target": {"features": ["waypoints"], "num_points": num_target_pts, "points_gap": points_gap},
        }
        env = make_env_for_evaluation(
            max_num_objects=num_objects,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec",
            observation_config=cfg,
            termination_keys=("offroad", "overlap"),
            precision_mode="algo_exact",
        )
        obs_w = env.env.env
        with _disable_cuda_kernels():
            j_pure = jax.jit(obs_w.observe)
        _VEC_ENV_CACHE[key] = (obs_w, j_pure)
    return _VEC_ENV_CACHE[key]


def _hostile_coord(kind: str, normal: float) -> float:
    mapping = {
        "finite": normal,
        "+inf": float("inf"),
        "-inf": float("-inf"),
        "nan": float("nan"),
        "+1e20": 1e20,
        "-1e20": -1e20,
    }
    return mapping[kind]


_BUG95_CATALOG_DONE = False

_BUG95_CATALOG_PAIRS: tuple[tuple[str, str], ...] = (
    ("+inf", "finite"),
    ("-inf", "finite"),
    ("+1e20", "finite"),
    ("-1e20", "finite"),
    ("finite", "+inf"),
    ("finite", "-inf"),
    ("finite", "+1e20"),
    ("finite", "-1e20"),
    ("+inf", "-inf"),
    ("+1e20", "-1e20"),
    ("nan", "finite"),
    ("finite", "nan"),
)


def _run_bug95_case(
    sdc_x_kind: str,
    sdc_y_kind: str,
    rg_mask_mode: str,
    rg_special: str,
    rg_top_k: int,
    seed: int,
    *,
    hostile_log: bool = True,
) -> None:
    obs_w, j_pure = _get_vec_obs_env(num_objects=4, rg_top_k=rg_top_k, num_target_pts=5, points_gap=4)
    sc = _make_scenario(num_objects=4, num_timesteps=16, num_rg_points=80, num_path_points=300, seed=seed, timestep=10)
    sx = _hostile_coord(sdc_x_kind, float(sc.sim_trajectory.x[0, 10]))
    sy = _hostile_coord(sdc_y_kind, float(sc.sim_trajectory.y[0, 10]))
    st = sc.sim_trajectory.replace(
        x=sc.sim_trajectory.x.at[0, 10].set(jnp.float32(sx)),
        y=sc.sim_trajectory.y.at[0, 10].set(jnp.float32(sy)),
    )
    rg = sc.roadgraph_points
    if rg_mask_mode == "all_true":
        rg = rg.replace(valid=jnp.ones_like(rg.valid))
    elif rg_mask_mode == "all_false":
        rg = rg.replace(valid=jnp.zeros_like(rg.valid))
    else:
        rg = rg.replace(valid=(jnp.arange(rg.x.shape[0]) % 3) != 0)
    if rg_special == "mix_inf":
        rg = rg.replace(x=rg.x.at[0].set(jnp.inf).at[3].set(-jnp.inf))
    elif rg_special == "mix_nan":
        rg = rg.replace(x=rg.x.at[1].set(jnp.nan), y=rg.y.at[4].set(jnp.nan))

    log_t = st if hostile_log else sc.log_trajectory
    sc_test = sc.replace(sim_trajectory=st, log_trajectory=log_t, roadgraph_points=rg)
    gp = _call_grid_build(sc_test, build_other=True)
    obs_attrs = pack_vec_obs_cuda_attrs(obs_w, n_obj=4, max_past_steps=11, p_rg=80, l_pts=300, n_tl=4)
    assert obs_attrs is not None
    obs_cuda = jax.block_until_ready(_call_vec_obs_grid(sc_test, gp, obs_attrs))
    obs_pure = jax.block_until_ready(j_pure(sc_test))
    np.testing.assert_allclose(np.asarray(obs_cuda), np.asarray(obs_pure), rtol=0, atol=1e-5, equal_nan=True)


@_SKIP_NO_CUDA
@pt.forall(
    trials=16,
    sdc_x_kind=pt.sampled_from(["+inf", "-inf", "nan", "+1e20", "-1e20", "finite"]),
    sdc_y_kind=pt.sampled_from(["+inf", "-inf", "nan", "+1e20", "-1e20", "finite"]),
    rg_mask_mode=pt.sampled_from(["all_true", "all_false", "mixed"]),
    rg_special=pt.sampled_from(["finite", "mix_inf", "mix_nan"]),
    rg_top_k=pt.sampled_from([8, 32, 64]),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_95_vec_obs_hostile_inf_nan_overflow_no_oob_and_parity(
    sdc_x_kind: str, sdc_y_kind: str, rg_mask_mode: str, rg_special: str, rg_top_k: int, seed: int,
):
    """[V_MAXFX-BUG-95] Hostile +-inf/NaN/+-1e20 SDC coords never OOB in CUDA VecObs and match pure-JAX."""
    global _BUG95_CATALOG_DONE
    if not _BUG95_CATALOG_DONE:
        # Deterministically cover exact catalog case: (+-inf/+-1e20/nan, finite) x all_true x finite roadgraph.
        for idx, (sx_k, sy_k) in enumerate(_BUG95_CATALOG_PAIRS):
            for hostile_log in (False, True):
                _run_bug95_case(sx_k, sy_k, "all_true", "finite", 32, seed + idx, hostile_log=hostile_log)
        _BUG95_CATALOG_DONE = True
    _run_bug95_case(sdc_x_kind, sdc_y_kind, rg_mask_mode, rg_special, rg_top_k, seed)


# ===========================================================================
# 12. V_MAXFX-BUG-96: path_target stride-128 loop (>128 pts) & L_pts == 299
# ===========================================================================


_BUG96_CASES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 299),
    (1, 5, 300),
    (128, 1, 299),
    (129, 1, 299),
    (150, 1, 300),
    (298, 1, 350),
)


@_SKIP_NO_CUDA
@pt.forall(
    trials=2,
    m_paths=pt.sampled_from([1, 3, 8]),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_96_vec_obs_path_target_stride128_and_l299_bounds(
    m_paths: int, seed: int,
):
    """[V_MAXFX-BUG-96] path_target writes all 0..num_target_pts-1 (incl. >128 & L_pts==299) without OOB."""
    for case_idx, (num_target_pts, points_gap, l_pts) in enumerate(_BUG96_CASES):
        obs_w, j_pure = _get_vec_obs_env(
            num_objects=4, rg_top_k=16, num_target_pts=num_target_pts, points_gap=points_gap,
        )
        sc = _make_scenario(
            num_objects=4, num_timesteps=16, num_rg_points=64,
            num_paths=m_paths, num_path_points=l_pts, seed=seed + case_idx, timestep=10,
        )
        # Shift ego near the end of path on half the cases/seeds to trigger OOB -1.0 fill branch in L_pts > 299.
        if (seed + case_idx) % 2 == 1:
            st = sc.sim_trajectory.replace(x=sc.sim_trajectory.x.at[0, 10].set(jnp.float32(138.0)))
            sc = sc.replace(sim_trajectory=st, log_trajectory=st)

        gp = _call_grid_build(sc, build_other=True)
        obs_attrs = pack_vec_obs_cuda_attrs(obs_w, n_obj=4, max_past_steps=11, p_rg=64, l_pts=l_pts, n_tl=4)
        assert obs_attrs is not None
        obs_cuda = jax.block_until_ready(_call_vec_obs_grid(sc, gp, obs_attrs))
        obs_pure = jax.block_until_ready(j_pure(sc))
        np.testing.assert_allclose(np.asarray(obs_cuda), np.asarray(obs_pure), rtol=0, atol=1e-5, equal_nan=True)


# ===========================================================================
# 13. V_MAXFX-BUG-97: R15 C++ XLA FFI rank, shape, attr & B == 0 validation
# ===========================================================================


def _make_r15_bundle(b: int, *, t_len: int = 20, seed: int = 0):
    if b == 0:
        base = _make_scenario(num_objects=4, num_timesteps=t_len, num_rg_points=64, num_path_points=300, seed=seed)
        sc = jax.tree.map(lambda a: jnp.zeros((0, *a.shape), dtype=a.dtype), base)
    else:
        sc = _stack([
            _make_scenario(num_objects=4, num_timesteps=t_len, num_rg_points=64, num_path_points=300, seed=seed + i)
            for i in range(b)
        ])
    obs_w, _ = _get_vec_obs_env(num_objects=4, rg_top_k=16, num_target_pts=5, points_gap=4)
    obs_attrs = pack_vec_obs_cuda_attrs(obs_w, n_obj=4, max_past_steps=11, p_rg=64, l_pts=300, n_tl=4)
    assert obs_attrs is not None
    gp = _call_grid_build(sc, init_steps=11, build_other=True)
    return sc, gp, obs_attrs


def _check_r15_valid_b0(sc0, gp0, obs_attrs) -> None:
    lt, rg, sp, tl = sc0.log_trajectory, sc0.roadgraph_points, sc0.sdc_paths, sc0.log_traffic_light
    sp_onr = sp.on_route[..., 0]
    gp0_chk = _call_grid_build(sc0, init_steps=11, build_other=True)
    jax.block_until_ready(gp0_chk)
    assert gp0[0].shape == (0, 64, 4) and gp0_chk[0].shape == (0, 64, 4)
    ep0, st0 = _ck.expert_episode_cuda(
        lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc0.object_metadata.is_sdc, sc0.object_metadata.object_types,
        rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types,
        sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr, tl.state, tl.lane_ids, gp0,
        action_mode=0, init_steps=11, num_steps=9, dt=0.1, max_accel=6.0, max_steering=0.3,
        normalize_actions=True, allow_injection=True, term_mask=6,
    )
    jax.block_until_ready((ep0, st0))
    assert ep0.shape == (14, 0, 9) and st0.shape == (0,)
    sdc_ai, obs_ai, pmax_ai, prl_ai = _ck.ai_init_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc0.object_metadata.object_types, rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
        sp.x, sp.y, sp.ids, sp.valid, sp_onr, tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
        gp0[0], gp0[2], gp0[4], gp0[5], gp0[6], gp0[8], gp0[11], gp0[12],
        init_steps=11, obs_attrs=obs_attrs,
    )
    jax.block_until_ready((sdc_ai, obs_ai, pmax_ai, prl_ai))
    ai_st0 = _ck.ai_step_cuda(
        sdc_ai, obs_ai,
        jnp.zeros((0,), jnp.bool_), jnp.zeros((0,), jnp.int32), pmax_ai, prl_ai,
        jnp.full((14, 0, 9), -2.0, jnp.float32), jnp.zeros((0, 2), jnp.float32), jnp.int32(0),
        lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc0.object_metadata.is_sdc, sc0.object_metadata.object_types,
        rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
        sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr,
        tl.x, tl.y, tl.state, tl.lane_ids, tl.valid, gp0,
        init_steps=11, num_steps=9, dt=0.1, max_accel=6.0, max_steering=0.3,
        normalize_actions=True, allow_injection=True, term_mask=6, obs_attrs=obs_attrs,
    )
    jax.block_until_ready(ai_st0)
    assert ai_st0[0].shape == (0, 6, 20) and ai_st0[6].shape == (14, 0, 9)
    sdc_e, obs_e, wv_e, wm_e, ws_e, pmax_e, prl_e = _ck.ext_init_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc0.object_metadata.object_types, rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
        sp.x, sp.y, sp.ids, sp.valid, sp_onr, tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
        gp0[0], gp0[2], gp0[4], gp0[5], gp0[6], gp0[8], gp0[11], gp0[12],
        init_steps=11, obs_mode=1, win_steps=5, obs_attrs=obs_attrs,
    )
    jax.block_until_ready((sdc_e, obs_e, wv_e, wm_e, ws_e, pmax_e, prl_e))
    ext_st0 = _ck.ext_step_cuda(
        sdc_e, obs_e, wv_e, wm_e, ws_e,
        jnp.zeros((0,), jnp.bool_), jnp.zeros((0,), jnp.int32), pmax_e, prl_e,
        jnp.full((14, 0, 9), -2.0, jnp.float32), jnp.zeros((0, 2), jnp.float32), jnp.int32(0),
        lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc0.object_metadata.is_sdc, sc0.object_metadata.object_types,
        rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
        sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr,
        tl.x, tl.y, tl.state, tl.lane_ids, tl.valid, gp0,
        init_steps=11, num_steps=9, dynamics_mode=0, obs_mode=1, win_steps=5,
        dt=0.1, max_accel=6.0, max_steering=0.3, normalize_actions=True,
        allow_injection=True, term_mask=6, obs_attrs=obs_attrs,
    )
    jax.block_until_ready(ext_st0)
    assert ext_st0[0].shape == (0, 6, 20) and ext_st0[9].shape == (14, 0, 9)
    jax.block_until_ready(_call_all14_grid(sc0, gp0))
    jax.block_until_ready(_call_vec_obs_grid(sc0, gp0, obs_attrs))


def _check_r15_invalid_step_handlers(
    sc, gp, obs_attrs, bad_attrs: dict[str, Any], bad_dt: float,
) -> None:
    lt, rg, sp, tl = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    sp_onr = sp.on_route[..., 0]
    b = int(lt.x.shape[0])
    t_len = int(lt.x.shape[2])
    obs_dim = int(obs_attrs["obs_dim"])

    # 4. ai_step_cuda: invalid dt, mismatched actions shape, and invalid ObsConfig (even when B == 0!)
    sdc_ai, obs_ai, pmax_ai, prl_ai = _ck.ai_init_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc.object_metadata.object_types, rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
        sp.x, sp.y, sp.ids, sp.valid, sp_onr, tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
        gp[0], gp[2], gp[4], gp[5], gp[6], gp[8], gp[11], gp[12],
        init_steps=11, obs_attrs=obs_attrs,
    )
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            _ck.ai_step_cuda(
                sdc_ai, obs_ai,
                jnp.zeros((b,), jnp.bool_), jnp.zeros((b,), jnp.int32), pmax_ai, prl_ai,
                jnp.full((14, b, 9), -2.0, jnp.float32), jnp.zeros((b, 2), jnp.float32), jnp.int32(0),
                lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.is_sdc, sc.object_metadata.object_types,
                rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
                sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr,
                tl.x, tl.y, tl.state, tl.lane_ids, tl.valid, gp,
                init_steps=11, num_steps=9, dt=bad_dt, max_accel=6.0, max_steering=0.3,
                normalize_actions=True, allow_injection=True, term_mask=6, obs_attrs=obs_attrs,
            ),
        )
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            _ck.ai_step_cuda(
                jnp.zeros((b, 6, t_len), jnp.float32), jnp.zeros((b, obs_dim), jnp.float32),
                jnp.zeros((b,), jnp.bool_), jnp.zeros((b,), jnp.int32),
                jnp.zeros((b,), jnp.float32), jnp.zeros((b,), jnp.int32),
                jnp.full((14, b, 9), -2.0, jnp.float32), jnp.zeros((b, 3), jnp.float32), jnp.int32(0),
                lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.is_sdc, sc.object_metadata.object_types,
                rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
                sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr,
                tl.x, tl.y, tl.state, tl.lane_ids, tl.valid, gp,
                init_steps=11, num_steps=9, dt=0.1, max_accel=6.0, max_steering=0.3,
                normalize_actions=True, allow_injection=True, term_mask=6, obs_attrs=obs_attrs,
            ),
        )
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            _ck.ai_step_cuda(
                jnp.zeros((b, 6, t_len), jnp.float32), jnp.zeros((b, obs_dim), jnp.float32),
                jnp.zeros((b,), jnp.bool_), jnp.zeros((b,), jnp.int32),
                jnp.zeros((b,), jnp.float32), jnp.zeros((b,), jnp.int32),
                jnp.full((14, b, 9), -2.0, jnp.float32), jnp.zeros((b, 2), jnp.float32), jnp.int32(0),
                lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.is_sdc, sc.object_metadata.object_types,
                rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
                sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr,
                tl.x, tl.y, tl.state, tl.lane_ids, tl.valid, gp,
                init_steps=11, num_steps=9, dt=0.1, max_accel=6.0, max_steering=0.3,
                normalize_actions=True, allow_injection=True, term_mask=6, obs_attrs=bad_attrs,
            ),
        )

    # 5. ext_step_cuda: invalid dynamics_mode & action shape mismatch (even when B == 0!)
    sdc_b, obs_b, wv_b, wm_b, ws_b, pmax_b, prl_b = _ck.ext_init_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc.object_metadata.object_types, rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
        sp.x, sp.y, sp.ids, sp.valid, sp_onr, tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
        gp[0], gp[2], gp[4], gp[5], gp[6], gp[8], gp[11], gp[12],
        init_steps=11, obs_mode=1, win_steps=5, obs_attrs=obs_attrs,
    )
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            _ck.ext_step_cuda(
                sdc_b, obs_b, wv_b, wm_b, ws_b,
                jnp.zeros((b,), jnp.bool_), jnp.zeros((b,), jnp.int32), pmax_b, prl_b,
                jnp.full((14, b, 9), -2.0, jnp.float32), jnp.zeros((b, 2), jnp.float32), jnp.int32(0),
                lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.is_sdc, sc.object_metadata.object_types,
                rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
                sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr,
                tl.x, tl.y, tl.state, tl.lane_ids, tl.valid, gp,
                init_steps=11, num_steps=9, dynamics_mode=2, obs_mode=1, win_steps=5,
                dt=0.1, max_accel=6.0, max_steering=0.3, normalize_actions=True,
                allow_injection=True, term_mask=6, obs_attrs=obs_attrs,
            ),
        )
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            _ck.ext_step_cuda(
                jnp.zeros((b, 6, t_len), jnp.float32), jnp.zeros((b, obs_dim), jnp.float32),
                jnp.zeros((b, 1, 1, 1), jnp.float32), jnp.zeros((b, 1, 1), jnp.bool_), jnp.zeros((b,), jnp.int32),
                jnp.zeros((b,), jnp.bool_), jnp.zeros((b,), jnp.int32),
                jnp.zeros((b,), jnp.float32), jnp.zeros((b,), jnp.int32),
                jnp.full((14, b, 9), -2.0, jnp.float32), jnp.zeros((b, 3), jnp.float32), jnp.int32(0),
                lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.is_sdc, sc.object_metadata.object_types,
                rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
                sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr,
                tl.x, tl.y, tl.state, tl.lane_ids, tl.valid, gp,
                init_steps=11, num_steps=9, dynamics_mode=0, obs_mode=1, win_steps=5,
                dt=0.1, max_accel=6.0, max_steering=0.3, normalize_actions=True,
                allow_injection=True, term_mask=6, obs_attrs=obs_attrs,
            ),
        )


def _check_r15_invalid_rejections(sc, gp, obs_attrs, bad_dt: float, bad_init: int) -> None:
    lt, rg, sp, tl = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    sp_onr = sp.on_route[..., 0]
    # 1. rg_grid_build_cuda: bad init_steps, invalid build_other=2, shape 1-off, wrong rank
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(_call_grid_build(sc, init_steps=bad_init, build_other=True))
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(_call_grid_build(sc, init_steps=11, build_other=2))
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            _ck.rg_grid_build_cuda(
                lt.x, lt.y, lt.vel_x, lt.vel_y, sc.object_metadata.is_sdc,
                rg.x, rg.y[:, :-1], rg.z, rg.dir_x, rg.dir_y, rg.types, rg.valid,
                sp.x, sp.y, sp.arc_length, sp.valid, sp_onr, init_steps=11, build_other=True,
            ),
        )
    with pytest.raises(jax.errors.JaxRuntimeError, match=r"invalid tensor ranks|Invalid"):
        jax.block_until_ready(
            _ck.rg_grid_build_cuda(
                lt.x, lt.y, lt.vel_x, lt.vel_y, sc.object_metadata.is_sdc,
                rg.x[:, None, :], rg.y, rg.z, rg.dir_x, rg.dir_y, rg.types, rg.valid,
                sp.x, sp.y, sp.arc_length, sp.valid, sp_onr, init_steps=11, build_other=True,
            ),
        )
    # 2. expert_episode_cuda: bad dt and bad action_mode (must fail even when B == 0!)
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            _ck.expert_episode_cuda(
                lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.is_sdc, sc.object_metadata.object_types,
                rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types,
                sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr, tl.state, tl.lane_ids, gp,
                action_mode=0, init_steps=11, num_steps=9, dt=bad_dt, max_accel=6.0, max_steering=0.3,
                normalize_actions=True, allow_injection=True, term_mask=6,
            ),
        )
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            _ck.expert_episode_cuda(
                lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.is_sdc, sc.object_metadata.object_types,
                rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types,
                sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr, tl.state, tl.lane_ids, gp,
                action_mode=2, init_steps=11, num_steps=9, dt=0.1, max_accel=6.0, max_steering=0.3,
                normalize_actions=True, allow_injection=True, term_mask=6,
            ),
        )
    # 3. ai_init_cuda & ext_init_cuda: bad ObsConfig (points_gap * num_target_pts >= 299) & bad obs_mode
    bad_attrs = {**obs_attrs, "points_gap": np.int32(60), "num_target_pts": np.int32(5)}
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            _ck.ai_init_cuda(
                lt.x, lt.y, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.object_types, rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
                sp.x, sp.y, sp.ids, sp.valid, sp_onr, tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
                gp[0], gp[2], gp[4], gp[5], gp[6], gp[8], gp[11], gp[12],
                init_steps=11, obs_attrs=bad_attrs,
            ),
        )
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            _ck.ext_init_cuda(
                lt.x, lt.y, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.object_types, rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
                sp.x, sp.y, sp.ids, sp.valid, sp_onr, tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
                gp[0], gp[2], gp[4], gp[5], gp[6], gp[8], gp[11], gp[12],
                init_steps=11, obs_mode=3, win_steps=5, obs_attrs=obs_attrs,
            ),
        )
    _check_r15_invalid_step_handlers(sc, gp, obs_attrs, bad_attrs, bad_dt)
    # 6. vec_obs_grid_cuda & all14_metrics_grid_cuda: mismatched buffer shape
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(_call_vec_obs_grid(sc, gp, bad_attrs))
    with pytest.raises(jax.errors.JaxRuntimeError):
        gp_bad = (*gp[:-1], gp[-1][..., :-1])
        jax.block_until_ready(_call_all14_grid(sc, gp_bad))


@contextlib.contextmanager
def _force_ffi_side_effect():
    """Patch jax.ffi.ffi_call to has_side_effect=True so XLA does not DCE B==0 FFI calls."""
    orig_ffi_call = jax.ffi.ffi_call

    def _wrapped(target_name, result_shape_dtypes, **kwargs):
        kwargs["has_side_effect"] = True
        return orig_ffi_call(target_name, result_shape_dtypes, **kwargs)

    try:
        with mock.patch.object(_ck.ffi, "ffi_call", _wrapped):
            yield
    finally:
        # Drain any pending error runtime tokens created by expected invalid has_side_effect=True calls.
        with contextlib.suppress(Exception):
            jax.effects_barrier()


@_SKIP_NO_CUDA
@pt.forall(
    trials=4,
    b_pos=pt.sampled_from([1, 2]),
    bad_dt=pt.sampled_from([0.0, -0.1, float("nan"), float("inf")]),
    bad_init=pt.sampled_from([10, 12, 0]),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_97_r15_ffi_rank_shape_attr_and_b0_validation(
    b_pos: int, bad_dt: float, bad_init: int, seed: int,
):
    """[V_MAXFX-BUG-97] All R15 CUDA FFI handlers reject invalid shapes/attrs even when B == 0; valid B == 0 works."""
    for b_dim in (0, b_pos):
        sc, gp, obs_attrs = _make_r15_bundle(b_dim, seed=seed)
        # When B == 0, XLA's ZeroSizedHloElimination skips has_side_effect=False calls; force
        # has_side_effect=True to genuinely invoke the C++ FFI handler and test its B==0 validation!
        ctx = _force_ffi_side_effect() if b_dim == 0 else contextlib.nullcontext()
        with ctx:
            if b_dim == 0:
                _check_r15_valid_b0(sc, gp, obs_attrs)
            _check_r15_invalid_rejections(sc, gp, obs_attrs, bad_dt=bad_dt, bad_init=bad_init)


# ===========================================================================
# 14. V_MAXFX-BUG-98: Arbitrary batch rank 0..8 & vmap for grid/metrics/obs
# ===========================================================================


@_SKIP_NO_CUDA
@pt.forall(
    trials=8,
    seed=pt.integers(0, 500),
)
def test_gpu_bug_98_rg_grid_and_step_kernels_arbitrary_batch_rank_and_vmap(seed: int):
    """[V_MAXFX-BUG-98] rg_grid_build_cuda, all14_metrics_grid_cuda, vec_obs_grid_cuda support rank 0..N & vmap."""
    obs_w, j_pure_obs = _get_vec_obs_env(num_objects=4, rg_top_k=16, num_target_pts=5, points_gap=4)
    _, _, j_pure_m = _get_shared_metric_runners(max_num_objects=4, batched=False)
    obs_attrs = pack_vec_obs_cuda_attrs(obs_w, n_obj=4, max_past_steps=11, p_rg=64, l_pts=300, n_tl=4)
    assert obs_attrs is not None

    s0 = _make_scenario(num_objects=4, num_timesteps=16, num_rg_points=64, num_path_points=300, seed=seed, timestep=11)
    ref_m, _ = j_pure_m(s0)
    ref_obs = j_pure_obs(s0)

    def _run_all(sc_in):
        gp = _call_grid_build(sc_in, build_other=True)
        m_out = _call_all14_grid(sc_in, gp, need_comfort_reward=True, need_prev_prog=True)
        o_out = _call_vec_obs_grid(sc_in, gp, obs_attrs)
        return gp[5], m_out[0], m_out[4], o_out

    for batch_shape in ((), (1,), (4,), (2, 3), (0, 2)):
        sc_b = jax.tree.map(lambda a, bs=batch_shape: jnp.broadcast_to(a, (*bs, *a.shape)).copy(), s0)
        origin, logdiv, offroad, obs = jax.block_until_ready(jax.jit(_run_all)(sc_b))
        assert origin.shape == (*batch_shape, 2)
        assert logdiv.shape == batch_shape
        assert offroad.shape == batch_shape
        assert obs.shape == (*batch_shape, int(obs_attrs["obs_dim"]))
        if math.prod(batch_shape) > 0:
            obs_dim = int(obs_attrs["obs_dim"])
            np.testing.assert_allclose(
                np.asarray(logdiv).reshape(-1)[0], np.asarray(ref_m["log_divergence"].value), atol=1e-5,
            )
            np.testing.assert_allclose(
                np.asarray(offroad).reshape(-1)[0], np.asarray(ref_m["offroad"].value), atol=1e-5,
            )
            np.testing.assert_allclose(
                np.asarray(obs).reshape(-1, obs_dim)[0], np.asarray(ref_obs), atol=1e-5,
            )

    # Also verify nested jax.vmap over (2, 3) leading dimensions.
    sc_23 = jax.tree.map(lambda a: jnp.broadcast_to(a, (2, 3, *a.shape)).copy(), s0)
    origin_v, logdiv_v, _, obs_v = jax.block_until_ready(jax.jit(jax.vmap(jax.vmap(_run_all)))(sc_23))
    assert origin_v.shape == (2, 3, 2) and logdiv_v.shape == (2, 3) and obs_v.shape == (2, 3, int(obs_attrs["obs_dim"]))
    np.testing.assert_allclose(np.asarray(obs_v[1, 2]), np.asarray(ref_obs), atol=1e-5)


# ===========================================================================
# 15. V_MAXFX-BUG-122: vec_obs_grid_cuda USE_FULL_SIM=true (no null deref / frozen tdim)
# ===========================================================================


_BUG122_ENV_CACHE: list[Any] = []


@_SKIP_NO_CUDA
@pt.forall(
    trials=14,
    ts=pt.sampled_from([-1, 10, 14, 19]),
    has_sdc=pt.booleans(),
    hostile_rg=pt.sampled_from(["normal", "nan", "overflow", "empty"]),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_122_vec_obs_grid_full_sim_mutated_non_sdc_and_time_varying_dims(
    ts: int, has_sdc: bool, hostile_rg: str, seed: int,
):
    """[V_MAXFX-BUG-122] vec_obs_grid_cuda reads full sim_trajectory & time-varying dims with zero null deref."""
    obs_w, j_pure = _get_vec_obs_env(num_objects=6, rg_top_k=24, num_target_pts=5, points_gap=4)
    # Use P=260 >= _GRID_CACHE_MIN_RG_POINTS (256) so BraxWrapper._try_build_grid_cache activates too!
    sc = _make_scenario(num_objects=6, num_timesteps=20, num_rg_points=260, num_path_points=300, seed=seed, timestep=ts)
    rng = np.random.default_rng(seed + 122)
    # Mutate BOTH non-SDC sim_trajectory positions AND time-varying length/width at t > 10 (t0)!
    st = sc.sim_trajectory
    new_x = np.asarray(st.x).copy()
    new_y = np.asarray(st.y).copy()
    new_l = np.asarray(st.length).copy()
    new_w = np.asarray(st.width).copy()
    new_x[1:, 11:] += rng.uniform(-8.0, 8.0, size=(5, 9)).astype(np.float32)
    new_y[1:, 11:] += rng.uniform(-6.0, 6.0, size=(5, 9)).astype(np.float32)
    new_l[:, 11:] = rng.uniform(2.5, 9.0, size=(6, 9)).astype(np.float32)
    new_w[:, 11:] = rng.uniform(1.2, 3.2, size=(6, 9)).astype(np.float32)
    st_mut = st.replace(x=jnp.asarray(new_x), y=jnp.asarray(new_y), length=jnp.asarray(new_l), width=jnp.asarray(new_w))

    rg = sc.roadgraph_points
    if hostile_rg == "nan":
        rg = rg.replace(x=rg.x.at[2].set(jnp.nan), z=rg.z.at[5].set(jnp.nan))
    elif hostile_rg == "overflow":
        rg = rg.replace(x=rg.x.at[0].set(800.0), y=rg.y.at[0].set(-750.0))
    elif hostile_rg == "empty":
        rg = rg.replace(valid=jnp.zeros_like(rg.valid))

    meta = sc.object_metadata
    if not has_sdc:
        meta = meta.replace(is_sdc=jnp.zeros_like(meta.is_sdc))

    sc_test = sc.replace(sim_trajectory=st_mut, roadgraph_points=rg, object_metadata=meta)
    # Build grid on log_trajectory (pre-mutation), then observe mutated full sim_trajectory via vec_obs_grid_cuda!
    gp = _call_grid_build(sc_test, build_other=True)
    obs_attrs = pack_vec_obs_cuda_attrs(obs_w, n_obj=6, max_past_steps=11, p_rg=260, l_pts=300, n_tl=4)
    assert obs_attrs is not None
    obs_cuda = jax.block_until_ready(_call_vec_obs_grid(sc_test, gp, obs_attrs))
    obs_pure = jax.block_until_ready(j_pure(sc_test))
    np.testing.assert_allclose(np.asarray(obs_cuda), np.asarray(obs_pure), rtol=0, atol=1e-5, equal_nan=True)

    # Also verify via BraxWrapper._observe_with_grid_cache integration path.
    if not _BUG122_ENV_CACHE:
        _BUG122_ENV_CACHE.append(
            make_env_for_evaluation(
                max_num_objects=6, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
                sdc_paths_from_data=True, observation_type="vec", observation_config={
                    **_OBS_CFG,
                    "objects": {
                        "features": ["waypoints", "velocity", "yaw", "size", "valid"],
                        "num_closest_objects": 2,
                    },
                    "roadgraphs": {**_OBS_CFG["roadgraphs"], "roadgraph_top_k": 24},
                    "traffic_lights": {**_OBS_CFG["traffic_lights"], "num_closest_traffic_lights": 2},
                },
            ),
        )
    env_full = _BUG122_ENV_CACHE[0]
    gc = _try_build_grid_cache(env_full.env.env, sc_test, None, require_vec_obs=True)
    assert gc is not None
    obs_wrap = jax.block_until_ready(env_full.env._observe_with_grid_cache(sc_test, gc))
    np.testing.assert_allclose(np.asarray(obs_wrap), np.asarray(obs_pure), rtol=0, atol=1e-5, equal_nan=True)


# ===========================================================================
# PyTorch + CUDA Direct-Stream & DLPack Interop Tests (5 GPU Bugs)
# ===========================================================================


_EXT_ENV_CACHE: dict[tuple[str, str], Any] = {}
_EXT_SESS_CACHE: dict[tuple[str, str, int], tuple[ext_mod.BatchedEvalSession, ext_mod.BatchedEvalSession]] = {}


def _get_ext_env(obs_mode: str, dyn_kind: str = "bicycle"):
    key = (obs_mode, dyn_kind)
    if key not in _EXT_ENV_CACHE:
        dyn = wm_dyn.InvertibleBicycleModel(normalize_actions=True) if dyn_kind == "bicycle" else wm_dyn.StateDynamics()
        _EXT_ENV_CACHE[key] = make_env_for_evaluation(
            max_num_objects=8,
            dynamics_model=dyn,
            sdc_paths_from_data=True,
            observation_type="vec" if obs_mode == "vec" else None,
            observation_config=_OBS_CFG if obs_mode == "vec" else None,
            termination_keys=("offroad", "overlap"),
            precision_mode="algo_exact",
        )
    return _EXT_ENV_CACHE[key]


def _get_ext_sessions(
    obs_mode: str, dyn_kind: str = "bicycle", window_steps: int = 6,
) -> tuple[ext_mod.BatchedEvalSession, ext_mod.BatchedEvalSession]:
    key = (obs_mode, dyn_kind, window_steps)
    if key not in _EXT_SESS_CACHE:
        env = _get_ext_env(obs_mode, dyn_kind)
        sess_t = ext_mod.BatchedEvalSession(env, obs_mode=obs_mode, window_steps=window_steps, framework="torch")
        sess_j = ext_mod.BatchedEvalSession(env, obs_mode=obs_mode, window_steps=window_steps, framework="jax")
        atexit.register(sess_t.close)
        atexit.register(sess_j.close)
        _EXT_SESS_CACHE[key] = (sess_t, sess_j)
    return _EXT_SESS_CACHE[key]


def _make_ext_batch(b_dim: int, *, num_timesteps: int = 22, seed: int = 0, make_first_offroad: bool = False):
    scs = [
        _make_scenario(num_objects=8, num_timesteps=num_timesteps, num_rg_points=128, seed=seed + i)
        for i in range(b_dim)
    ]
    if make_first_offroad and b_dim >= 1:
        scs[0] = scs[0].replace(
            roadgraph_points=scs[0].roadgraph_points.replace(y=scs[0].roadgraph_points.y + 30.0),
        )
    return _stack(scs)


def _make_ext_action(sc_b: wm_dt.SimulatorState, dyn_kind: str, step_k: int, rng: np.random.Generator) -> np.ndarray:
    b_dim = int(sc_b.log_trajectory.x.shape[0])
    if dyn_kind == "bicycle":
        return rng.uniform(-0.15, 0.15, size=(b_dim, 2)).astype(np.float32)
    lt = sc_b.log_trajectory
    t_next = 11 + step_k
    return np.stack(
        [lt.x[:, 0, t_next], lt.y[:, 0, t_next], lt.yaw[:, 0, t_next], lt.vel_x[:, 0, t_next], lt.vel_y[:, 0, t_next]],
        axis=-1,
    ).astype(np.float32)


# ===========================================================================
# 16. V_MAXFX-BUG-113: Direct CUDA stream mid-episode copy safety & stream switch
# ===========================================================================


def _assert_step_batch_equal(obs_mode: str, sb_t: ext_mod.StepBatch, sb_j: ext_mod.StepBatch) -> None:
    np.testing.assert_array_equal(sb_t.done.cpu().numpy(), np.asarray(sb_j.done))
    np.testing.assert_array_equal(sb_t.steps.cpu().numpy(), np.asarray(sb_j.steps))
    np.testing.assert_array_equal(sb_t.timestep.cpu().numpy(), np.asarray(sb_j.timestep))
    if obs_mode == "vec":
        np.testing.assert_array_equal(sb_t.obs.cpu().numpy(), np.asarray(sb_j.obs))
    elif obs_mode == "state_window":
        assert sb_t.state_window is not None and sb_j.state_window is not None
        np.testing.assert_array_equal(
            sb_t.state_window.hist_vals.cpu().numpy(), np.asarray(sb_j.state_window.hist_vals),
        )
        np.testing.assert_array_equal(
            sb_t.state_window.hist_valid.cpu().numpy(), np.asarray(sb_j.state_window.hist_valid),
        )
        np.testing.assert_array_equal(
            sb_t.state_window.win_start.cpu().numpy(), np.asarray(sb_j.state_window.win_start),
        )


_BUG113_COMBOS: tuple[tuple[str, str], ...] = (
    ("vec", "bicycle"),
    ("state_window", "bicycle"),
    ("none", "bicycle"),
    ("vec", "state"),
    ("state_window", "state"),
    ("none", "state"),
)


def _run_bug113_combo(obs_mode: str, dyn_kind: str, b1: int, b2: int, seed: int) -> None:
    import torch

    env = _get_ext_env(obs_mode, dyn_kind)
    sc1 = _make_ext_batch(b1, num_timesteps=20, seed=seed, make_first_offroad=True)
    sc2 = _make_ext_batch(b2, num_timesteps=20, seed=seed + 50, make_first_offroad=False)
    rng = np.random.default_rng(seed + 113)

    prev_dev = torch.cuda.current_device()
    sess_t, sess_j = _get_ext_sessions(obs_mode, dyn_kind, window_steps=6)
    sess_t.reset(sc1)
    sess_j.reset(sc1)
    assert sess_t.using_direct_cuda is True

    alt_stream = torch.cuda.Stream()
    mid_ep_snap = None
    mid_sdc_snap = None
    for k in range(3):
        act_np = _make_ext_action(sc1, dyn_kind, k, rng)
        act_t = torch.as_tensor(act_np, device="cuda")
        if k % 2 == 1:
            with torch.cuda.stream(alt_stream):
                sb_t = sess_t.step(act_t)
            alt_stream.synchronize()
        else:
            sb_t = sess_t.step(act_t)
            torch.cuda.current_stream().synchronize()
        sb_j = sess_j.step(jnp.asarray(act_np))
        _assert_step_batch_equal(obs_mode, sb_t, sb_j)
        assert torch.cuda.current_device() == prev_dev
        if k == 1:
            mid_ep, mid_st = sess_t.finalize()
            mid_ep_snap = {mk: np.asarray(mv).copy() for mk, mv in mid_ep.items()}
            mid_sdc_t = sess_t.sdc_trajectory
            mid_sdc_snap = mid_sdc_t.cpu().numpy().copy()
            assert int(np.max(np.asarray(mid_st))) <= 2

    # Stepping further MUST NOT mutate mid-episode finalize() / sdc_trajectory snapshots!
    assert mid_ep_snap is not None and mid_sdc_snap is not None
    np.testing.assert_array_equal(mid_sdc_t.cpu().numpy(), mid_sdc_snap)
    for mk, snap in mid_ep_snap.items():
        np.testing.assert_array_equal(np.asarray(mid_ep[mk]), snap)

    # Unfinalized reset() changing batch size B1 -> B2 must sync and run cleanly.
    sess_t.reset(sc2)
    sess_j.reset(sc2)
    assert sess_t.using_direct_cuda is True and sess_t.batch_size == b2
    act2 = _make_ext_action(sc2, dyn_kind, 0, rng)
    sb_t2 = sess_t.step(torch.as_tensor(act2, device="cuda"))
    torch.cuda.current_stream().synchronize()
    sb_j2 = sess_j.step(jnp.asarray(act2))
    _assert_step_batch_equal(obs_mode, sb_t2, sb_j2)

    # CPU torch_device & mismatched GPU index must disable direct CUDA cleanly.
    sess_cpu = ext_mod.BatchedEvalSession(env, obs_mode=obs_mode, window_steps=6, framework="torch", torch_device="cpu")
    try:
        sess_cpu.reset(sc2)
        assert sess_cpu.using_direct_cuda is False
    finally:
        sess_cpu.close()
    assert ext_mod._resolve_direct_torch_device(0, "cuda:99") is None
    assert torch.cuda.current_device() == prev_dev


@_SKIP_NO_TORCH_CUDA
@pt.forall(
    trials=2,
    b1=pt.integers(2, 4),
    b2=pt.integers(1, 3),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_113_direct_cuda_stream_copy_safety_switch_and_device_ctx(
    b1: int, b2: int, seed: int,
):
    """[V_MAXFX-BUG-113] Direct CUDA stream launcher matches JAX bit-exact across stream switches & mid-ep copies."""
    for combo_idx, (obs_mode, dyn_kind) in enumerate(_BUG113_COMBOS):
        _run_bug113_combo(obs_mode, dyn_kind, b1, b2, seed + combo_idx * 7)


# ===========================================================================
# 17. V_MAXFX-BUG-126: JAX <-> PyTorch DLPack CUDA stream synchronization
# ===========================================================================


_EXT_NONDIRECT_SESS_CACHE: dict[tuple[str, int], ext_mod.BatchedEvalSession] = {}
_HEAVY_MATMUL_CACHE: dict[str, Any] = {}


def _get_nondirect_torch_session(obs_mode: str, window_steps: int = 6) -> ext_mod.BatchedEvalSession:
    key = (obs_mode, window_steps)
    if key not in _EXT_NONDIRECT_SESS_CACHE:
        env = _get_ext_env(obs_mode, "bicycle")
        sess = ext_mod.BatchedEvalSession(env, obs_mode=obs_mode, window_steps=window_steps, framework="torch")
        atexit.register(sess.close)
        _EXT_NONDIRECT_SESS_CACHE[key] = sess
    return _EXT_NONDIRECT_SESS_CACHE[key]


def _get_heavy_gpu_mats() -> tuple[np.ndarray, np.ndarray, jax.Array, jax.Array, Any, Any]:
    """Return cached 2048x2048 FP32 matrices (scaled to keep chained matmuls O(1)) on NumPy, JAX, and Torch."""
    if not _HEAVY_MATMUL_CACHE:
        import torch

        rng = np.random.default_rng(126_2048)
        scale = np.float32(1.0 / math.sqrt(2048.0))
        a_np = rng.standard_normal((2048, 2048), dtype=np.float32) * scale
        b_np = rng.standard_normal((2048, 2048), dtype=np.float32) * scale
        j_a = jax.block_until_ready(jnp.asarray(a_np))
        j_b = jax.block_until_ready(jnp.asarray(b_np))
        t_a = torch.as_tensor(a_np, device="cuda")
        t_b = torch.as_tensor(b_np, device="cuda")
        torch.cuda.current_stream().synchronize()
        _HEAVY_MATMUL_CACHE["mats"] = (a_np, b_np, j_a, j_b, t_a, t_b)
    return _HEAVY_MATMUL_CACHE["mats"]


def _assert_bug126_leaf_and_torch_import_syncs(
    b_dim: int, alpha: float, act_np: np.ndarray,
) -> None:
    import torch

    a_np, b_np, j_a, j_b, t_a, t_b = _get_heavy_gpu_mats()

    # 1. Heavy async JAX compute -> _export_leaf must block_until_ready BEFORE torch.from_dlpack.
    with jax.default_matmul_precision("highest"):
        j_prod = (((j_a * jnp.float32(alpha)) @ j_b) @ j_b) @ j_b
    arr_cls = type(j_prod)
    orig_bur = arr_cls.block_until_ready
    orig_tdl = torch.from_dlpack
    ev_leaf: list[tuple[str, int]] = []

    def _spy_bur(self, _orig=orig_bur, _ev=ev_leaf):
        _ev.append(("arr_block", id(self)))
        return _orig(self)

    def _spy_tdl(obj, *args, _orig=orig_tdl, _ev=ev_leaf, **kwargs):
        _ev.append(("torch_from_dlpack", id(obj)))
        return _orig(obj, *args, **kwargs)

    with (
        mock.patch.object(arr_cls, "block_until_ready", _spy_bur),
        mock.patch.object(torch, "from_dlpack", _spy_tdl),
    ):
        t_exp = ext_mod._export_leaf(j_prod, "torch")
    assert ("arr_block", id(j_prod)) in ev_leaf and ("torch_from_dlpack", id(j_prod)) in ev_leaf
    assert ev_leaf.index(("arr_block", id(j_prod))) < ev_leaf.index(("torch_from_dlpack", id(j_prod)))
    np.testing.assert_array_equal(t_exp.cpu().numpy(), np.asarray(jax.device_get(j_prod)))
    ref_sub = (((alpha * a_np[:16, :]) @ b_np) @ b_np) @ b_np[:, :16]
    np.testing.assert_allclose(t_exp[:16, :16].cpu().numpy(), ref_sub, rtol=1e-3, atol=1e-3)

    # 2. Heavy async JAX action -> _prepare_direct_torch_actions must block_until_ready BEFORE torch.from_dlpack.
    j_act = (((j_a * jnp.float32(alpha)) @ j_b) @ j_b)[:b_dim, :2] * jnp.float32(0.0) + jnp.asarray(act_np)
    ev_leaf.clear()
    with (
        mock.patch.object(arr_cls, "block_until_ready", _spy_bur),
        mock.patch.object(torch, "from_dlpack", _spy_tdl),
    ):
        t_act = ext_mod._prepare_direct_torch_actions(j_act, b_dim, 2, torch.device("cuda:0"))
    assert ("arr_block", id(j_act)) in ev_leaf and ("torch_from_dlpack", id(j_act)) in ev_leaf
    assert ev_leaf.index(("arr_block", id(j_act))) < ev_leaf.index(("torch_from_dlpack", id(j_act)))
    np.testing.assert_array_equal(t_act.cpu().numpy(), act_np)

    # 3. Heavy async PyTorch compute on non-default & default streams -> _torch_tensor_to_jax_f32 must sync stream!
    t_act_src = torch.as_tensor(act_np, device="cuda")
    torch.cuda.current_stream().synchronize()
    orig_sync = torch.cuda.Stream.synchronize
    orig_jdl = ext_mod.jdlpack.from_dlpack
    for use_nd in (True, False):
        stream = torch.cuda.Stream() if use_nd else torch.cuda.current_stream()
        ev_imp: list[tuple[str, int]] = []

        def _spy_sync(self, _orig=orig_sync, _ev=ev_imp):
            _ev.append(("stream_sync", int(self.cuda_stream)))
            return _orig(self)

        def _spy_jdl(obj, *args, _orig=orig_jdl, _ev=ev_imp, **kwargs):
            ptr = int(obj.data_ptr()) if hasattr(obj, "data_ptr") else id(obj)
            _ev.append(("jax_from_dlpack", ptr))
            return _orig(obj, *args, **kwargs)

        with (
            mock.patch.object(torch.cuda.Stream, "synchronize", _spy_sync),
            mock.patch.object(ext_mod.jdlpack, "from_dlpack", _spy_jdl),
            torch.cuda.stream(stream),
        ):
            heavy = (((t_a * alpha) @ t_b) @ t_b) @ t_b
            t_out = heavy[:b_dim, :2] * 0.0 + t_act_src
            j_imp = ext_mod._torch_tensor_to_jax_f32(t_out)
        sync_ev = ("stream_sync", int(stream.cuda_stream))
        dl_ev = ("jax_from_dlpack", int(t_out.data_ptr()))
        assert sync_ev in ev_imp and dl_ev in ev_imp
        assert ev_imp.index(sync_ev) < ev_imp.index(dl_ev)
        np.testing.assert_array_equal(np.asarray(j_imp), act_np)


def _assert_bug126_session_syncs(
    obs_mode: str, b_dim: int, seed: int, alpha: float, act_np: np.ndarray,
) -> None:
    import torch

    _, _, j_a, j_b, t_a, t_b = _get_heavy_gpu_mats()
    sc_b = _make_ext_batch(b_dim, num_timesteps=20, seed=seed)
    sess_t, sess_j = _get_ext_sessions(obs_mode, "bicycle", window_steps=6)
    nd_stream = torch.cuda.Stream()

    # 4. Direct-CUDA reset(): spy _build_step_batch_cuda and _try_activate_direct_torch block_until_ready ordering.
    reset_events: list[tuple[str, Any]] = []
    orig_jbur = ext_mod.jax.block_until_ready
    orig_tdl = torch.from_dlpack
    orig_pop = ext_mod._populate_direct_args

    def _spy_jbur(x, _orig=orig_jbur, _ev=reset_events):
        _ev.append(("jax_block", {id(leaf) for leaf in jax.tree.leaves(x)}))
        return _orig(x)

    def _spy_tdl(obj, *args, _orig=orig_tdl, _ev=reset_events, **kwargs):
        _ev.append(("torch_from_dlpack", id(obj)))
        return _orig(obj, *args, **kwargs)

    def _spy_pop(*args, _orig=orig_pop, _ev=reset_events, **kwargs):
        _ev.append(("populate_direct_args", None))
        return _orig(*args, **kwargs)

    with (
        mock.patch.object(ext_mod.jax, "block_until_ready", _spy_jbur),
        mock.patch.object(torch, "from_dlpack", _spy_tdl),
        mock.patch.object(ext_mod, "_populate_direct_args", _spy_pop),
    ):
        sb_t0 = sess_t.reset(sc_b)
    sb_j0 = sess_j.reset(sc_b)
    assert sess_t.using_direct_cuda is True
    assert sess_t._cuda_state_bufs is not None and sess_t._cuda_static_args is not None
    state_ids = {id(a) for a in sess_t._cuda_state_bufs}
    meta_id = id(sess_t._cuda_meta_view)
    grid_ids = {id(a) for a in sess_t._cuda_static_args[-1]}
    first_dl_idx = next(i for i, (k, _) in enumerate(reset_events) if k == "torch_from_dlpack")
    pop_idx = next(i for i, (k, _) in enumerate(reset_events) if k == "populate_direct_args")
    assert any(k == "jax_block" and (state_ids | {meta_id}).issubset(v) for k, v in reset_events[:first_dl_idx]), (
        "BUG-126: _build_step_batch_cuda must sync _cuda_state_bufs & _cuda_meta_view before torch.from_dlpack"
    )
    assert any(
        k == "jax_block" and (state_ids | {meta_id} | grid_ids).issubset(v) for k, v in reset_events[:pop_idx]
    ), "BUG-126: _try_activate_direct_torch must sync state_bufs, meta_view, and _cuda_static_args[-1]"
    _assert_step_batch_equal(obs_mode, sb_t0, sb_j0)

    # Direct-CUDA step() with fresh heavy async JAX action on non-default stream.
    j_act_step = (((j_a * jnp.float32(alpha)) @ j_b) @ j_b)[:b_dim, :2] * jnp.float32(0.0) + jnp.asarray(act_np)
    arr_cls = type(j_act_step)
    orig_bur = arr_cls.block_until_ready
    ev_step: list[tuple[str, int]] = []

    def _spy_step_bur(self, _orig=orig_bur, _ev=ev_step):
        _ev.append(("arr_block", id(self)))
        return _orig(self)

    def _spy_step_tdl(obj, *args, _orig=orig_tdl, _ev=ev_step, **kwargs):
        _ev.append(("torch_from_dlpack", id(obj)))
        return _orig(obj, *args, **kwargs)

    with (
        mock.patch.object(arr_cls, "block_until_ready", _spy_step_bur),
        mock.patch.object(torch, "from_dlpack", _spy_step_tdl),
        torch.cuda.stream(nd_stream),
    ):
        sb_t1 = sess_t.step(j_act_step)
    nd_stream.synchronize()
    assert ("arr_block", id(j_act_step)) in ev_step and ("torch_from_dlpack", id(j_act_step)) in ev_step
    assert ev_step.index(("arr_block", id(j_act_step))) < ev_step.index(("torch_from_dlpack", id(j_act_step)))
    sb_j1 = sess_j.step(jnp.asarray(act_np))
    _assert_step_batch_equal(obs_mode, sb_t1, sb_j1)

    # 5. Non-direct CUDA torch stepping: verifies BOTH _torch_tensor_to_jax_f32 stream sync AND
    # _build_step_batch_cuda block_until_ready((_cuda_state_bufs, _cuda_meta_view)) during step().
    sess_nd = _get_nondirect_torch_session(obs_mode, window_steps=6)
    with mock.patch.object(ext_mod._ck, "get_direct_lib", return_value=None):
        sb_nd0 = sess_nd.reset(sc_b)
    assert sess_nd.backend == "cuda_ext" and sess_nd.using_direct_cuda is False
    _assert_step_batch_equal(obs_mode, sb_nd0, sb_j0)

    t_act_src = torch.as_tensor(act_np, device="cuda")
    torch.cuda.current_stream().synchronize()
    orig_sync = torch.cuda.Stream.synchronize
    orig_jdl = ext_mod.jdlpack.from_dlpack
    ev_nd: list[tuple[str, Any]] = []

    def _spy_nd_sync(self, _orig=orig_sync, _ev=ev_nd):
        _ev.append(("stream_sync", int(self.cuda_stream)))
        return _orig(self)

    def _spy_nd_jdl(obj, *args, _orig=orig_jdl, _ev=ev_nd, **kwargs):
        ptr = int(obj.data_ptr()) if hasattr(obj, "data_ptr") else id(obj)
        _ev.append(("jax_from_dlpack", ptr))
        return _orig(obj, *args, **kwargs)

    def _spy_nd_jbur(x, _orig=orig_jbur, _ev=ev_nd):
        _ev.append(("jax_block", {id(leaf) for leaf in jax.tree.leaves(x)}))
        return _orig(x)

    def _spy_nd_tdl(obj, *args, _orig=orig_tdl, _ev=ev_nd, **kwargs):
        _ev.append(("torch_from_dlpack", id(obj)))
        return _orig(obj, *args, **kwargs)

    with (
        mock.patch.object(torch.cuda.Stream, "synchronize", _spy_nd_sync),
        mock.patch.object(ext_mod.jdlpack, "from_dlpack", _spy_nd_jdl),
        mock.patch.object(ext_mod.jax, "block_until_ready", _spy_nd_jbur),
        mock.patch.object(torch, "from_dlpack", _spy_nd_tdl),
        torch.cuda.stream(nd_stream),
    ):
        heavy = (((t_a * alpha) @ t_b) @ t_b) @ t_b
        t_act_nd = heavy[:b_dim, :2] * 0.0 + t_act_src
        sb_nd1 = sess_nd.step(t_act_nd)
    sync_ev = ("stream_sync", int(nd_stream.cuda_stream))
    jdl_ev = ("jax_from_dlpack", int(t_act_nd.data_ptr()))
    assert sync_ev in ev_nd and jdl_ev in ev_nd and ev_nd.index(sync_ev) < ev_nd.index(jdl_ev)
    assert sess_nd._cuda_state_bufs is not None
    nd_state_ids = {id(a) for a in sess_nd._cuda_state_bufs}
    nd_meta_id = id(sess_nd._cuda_meta_view)
    first_tdl_idx = next(i for i, (k, _) in enumerate(ev_nd) if k == "torch_from_dlpack")
    assert any(k == "jax_block" and (nd_state_ids | {nd_meta_id}).issubset(v) for k, v in ev_nd[:first_tdl_idx]), (
        "BUG-126: non-direct step _build_step_batch_cuda must sync state_bufs & meta_view before torch.from_dlpack"
    )
    _assert_step_batch_equal(obs_mode, sb_nd1, sb_j1)


@_SKIP_NO_TORCH_CUDA
@pt.forall(
    trials=3,
    b_dim=pt.sampled_from([1, 2, 4]),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_126_jax_torch_dlpack_stream_synchronization(
    b_dim: int, seed: int,
):
    """[V_MAXFX-BUG-126] JAX<->PyTorch DLPack handoffs sync streams across export, import, and direct/non-direct."""
    rng = np.random.default_rng(seed + 126)
    alpha = float(rng.uniform(0.6, 1.4))
    act_np = rng.uniform(-0.2, 0.2, size=(b_dim, 2)).astype(np.float32)
    _assert_bug126_leaf_and_torch_import_syncs(b_dim, alpha, act_np)
    for obs_idx, obs_mode in enumerate(("vec", "state_window", "none")):
        _assert_bug126_session_syncs(obs_mode, b_dim, seed + obs_idx * 17, alpha, act_np)


# ===========================================================================
# 18. V_MAXFX-BUG-127: record_stream() in _step_direct_torch across streams
# ===========================================================================


_BUG127_FULL_SEQ_DONE: set[str] = set()


def _expected_direct_record_ptrs(sess_t: ext_mod.BatchedEvalSession, obs_mode: str, act_t: Any) -> set[int]:
    exp_ptrs = {
        int(act_t.data_ptr()),
        int(sess_t._direct_prev_done.data_ptr()),
        int(sess_t._direct_prev_steps.data_ptr()),
    }
    if obs_mode == "vec":
        exp_ptrs.add(int(sess_t._direct_prev_obs.data_ptr()))
    elif obs_mode == "state_window":
        exp_ptrs.update({
            int(sess_t._direct_prev_wv.data_ptr()),
            int(sess_t._direct_prev_wm.data_ptr()),
            int(sess_t._direct_prev_ws.data_ptr()),
        })
    return exp_ptrs


def _run_bug127_obs_mode(obs_mode: str, b_pair: tuple[int, int], seed: int) -> None:
    import torch

    sess_t, sess_j = _get_ext_sessions(obs_mode, "bicycle", window_steps=6)
    rng = np.random.default_rng(seed + 127)
    s_alt = torch.cuda.Stream()
    s_churn = torch.cuda.Stream()
    b_seq: tuple[int, ...] = (4, 1, 8, 2) if obs_mode not in _BUG127_FULL_SEQ_DONE else b_pair
    _BUG127_FULL_SEQ_DONE.add(obs_mode)

    for b_dim in b_seq:
        sc_b = _make_ext_batch(b_dim, num_timesteps=20, seed=seed + b_dim * 13, make_first_offroad=(b_dim > 1))
        sess_t.reset(sc_b)
        sess_j.reset(sc_b)
        assert sess_t.using_direct_cuda is True

        recorded: list[tuple[int, int]] = []
        orig_rec = torch.Tensor.record_stream

        def _spy_record(self, st, _orig=orig_rec, _rec=recorded):
            _rec.append((int(self.data_ptr()), int(st.cuda_stream)))
            return _orig(self, st)

        for k in range(3):
            act_np = rng.uniform(-0.2, 0.2, size=(b_dim, 2)).astype(np.float32)
            act_t = torch.as_tensor(act_np, device="cuda")
            target_stream = s_alt if (k % 2 == 1) else torch.cuda.current_stream()
            if k in (0, 1):
                recorded.clear()
                exp_ptrs = _expected_direct_record_ptrs(sess_t, obs_mode, act_t)
                with (
                    mock.patch.object(torch.Tensor, "record_stream", _spy_record),
                    torch.cuda.stream(target_stream),
                ):
                    sb_t = sess_t.step(act_t)
                got_ptrs = {p for p, s_id in recorded if s_id == int(target_stream.cuda_stream)}
                assert exp_ptrs.issubset(got_ptrs), f"Missing record_stream for {obs_mode} k={k}: {exp_ptrs - got_ptrs}"
            else:
                with torch.cuda.stream(target_stream):
                    sb_t = sess_t.step(act_t)
            if k >= 1:
                # Drop act_t and immediately churn allocations on another stream to stress caching allocator!
                del act_t
                with torch.cuda.stream(s_churn):
                    churn = torch.full((b_dim, 64), -999.0, dtype=torch.float32, device="cuda")
                    churn.mul_(2.0)
                    del churn

            sb_j = sess_j.step(jnp.asarray(act_np))
            target_stream.synchronize()
            _assert_step_batch_equal(obs_mode, sb_t, sb_j)


@_SKIP_NO_TORCH_CUDA
@pt.forall(
    trials=4,
    b_pair=pt.sampled_from([(4, 1), (8, 2), (1, 4), (2, 8)]),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_127_direct_torch_record_stream_prevents_allocator_reuse(
    b_pair: tuple[int, int], seed: int,
):
    """[V_MAXFX-BUG-127] _step_direct_torch calls record_stream on live buffers & stays bit-exact under pressure."""
    for obs_idx, obs_mode in enumerate(("vec", "state_window", "none")):
        _run_bug127_obs_mode(obs_mode, b_pair, seed + obs_idx * 19)


# ===========================================================================
# 19. V_MAXFX-BUG-128: BatchedEvalSession.all_done() cross-stream sync
# ===========================================================================


@_SKIP_NO_TORCH_CUDA
@pt.forall(
    trials=5,
    b_dim=pt.sampled_from([1, 2, 4, 8]),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_128_direct_torch_all_done_cross_stream_sync(
    b_dim: int, seed: int,
):
    """[V_MAXFX-BUG-128] BatchedEvalSession.all_done() syncs non-default stream & matches JAX bit-for-bit."""
    import torch

    _, _, _, _, delay_a, delay_b = _get_heavy_gpu_mats()
    # All scenarios start offroad so step 0 transitions all_done from False -> True on s_nd!
    scs = [
        _make_scenario(num_objects=8, num_timesteps=20, num_rg_points=128, seed=seed + i)
        for i in range(b_dim)
    ]
    scs = [s.replace(roadgraph_points=s.roadgraph_points.replace(y=s.roadgraph_points.y + 30.0)) for s in scs]
    sc_b = _stack(scs)

    sess_t, sess_j = _get_ext_sessions("state_window", "bicycle", window_steps=6)
    s_nd = torch.cuda.Stream()
    s_other = torch.cuda.Stream()
    act_np = np.zeros((b_dim, 2), dtype=np.float32)

    for use_second_stream in (False, True):
        with torch.cuda.stream(s_nd):
            sess_t.reset(sc_b)
        sess_j.reset(sc_b)
        assert sess_t.using_direct_cuda is True
        assert sess_t.all_done() == sess_j.all_done() is False

        # Pre-stage action tensor on device and sync before launching heavy async work + step on s_nd.
        act_t = torch.as_tensor(act_np, device="cuda")
        torch.cuda.current_stream().synchronize()
        with torch.cuda.stream(s_nd):
            for _ in range(6):
                _ = delay_a @ delay_b
            sess_t.step(act_t)

        # Call all_done() IMMEDIATELY outside s_nd (BEFORE sess_j.step()) and spy on _sync_direct_stream!
        sync_calls: list[tuple[bool, int]] = []
        orig_sync = sess_t._sync_direct_stream

        def _spy_sync(_orig=orig_sync, _calls=sync_calls, _sess=sess_t) -> None:
            _calls.append((bool(_sess._direct_dirty), int(_sess._direct_last_stream)))
            _orig()

        with mock.patch.object(sess_t, "_sync_direct_stream", side_effect=_spy_sync):
            if use_second_stream:
                with torch.cuda.stream(s_other):
                    got_done = sess_t.all_done()
            else:
                got_done = sess_t.all_done()
        assert sync_calls == [(True, int(s_nd.cuda_stream))], (
            f"BUG-128: expected cross-stream _sync_direct_stream on s_nd, got {sync_calls}"
        )
        assert sess_t._direct_dirty is False

        sess_j.step(jnp.asarray(act_np))
        exp_done = sess_j.all_done()
        assert got_done == exp_done is True


# ===========================================================================
# 20. V_MAXFX-BUG-129: Direct-torch finalize() after JAX session (CUDA Graph)
# ===========================================================================


@_SKIP_NO_TORCH_CUDA
@pt.forall(
    trials=9,
    b_dim=pt.sampled_from([1, 2, 4, 8]),
    obs_mode=pt.sampled_from(["vec", "state_window", "none"]),
    n_steps=pt.integers(0, 5),
    seed=pt.integers(0, 500),
)
def test_gpu_bug_129_direct_torch_finalize_after_jax_no_cudagraph_error(
    b_dim: int, obs_mode: str, n_steps: int, seed: int,
):
    """[V_MAXFX-BUG-129] Reusing _unpack_finalize_cuda across JAX then direct-torch sessions never fails CUDA Graph."""
    import torch

    env = _get_ext_env(obs_mode, "bicycle")
    sc_b = _make_ext_batch(b_dim, num_timesteps=20, seed=seed, make_first_offroad=(b_dim >= 2))
    rng = np.random.default_rng(seed + 129)
    acts = [rng.uniform(-0.15, 0.15, size=(b_dim, 2)).astype(np.float32) for _ in range(n_steps)]

    # Step 1: Compile & execute _unpack_finalize_cuda via a JAX session at batch size B.
    sess_j = ext_mod.BatchedEvalSession(env, obs_mode=obs_mode, window_steps=6, framework="jax")
    sess_t = ext_mod.BatchedEvalSession(env, obs_mode=obs_mode, window_steps=6, framework="torch")
    try:
        sess_j.reset(sc_b)
        for a in acts:
            sess_j.step(jnp.asarray(a))
        ep_j, st_j = sess_j.finalize()

        # Step 2: Run a direct-CUDA PyTorch session at the exact same B (step-0 and mid-episode finalize).
        sess_t.reset(sc_b)
        assert sess_t.using_direct_cuda is True
        ep0_t, st0_t = sess_t.finalize()
        assert int(np.max(np.asarray(st0_t))) == 0 and len(ep0_t) >= 14

        for a in acts:
            sess_t.step(torch.as_tensor(a, device="cuda"))
        ep_t, st_t = sess_t.finalize()

        np.testing.assert_array_equal(np.asarray(st_t), np.asarray(st_j))
        for k in ep_j:
            np.testing.assert_array_equal(np.asarray(ep_t[k]), np.asarray(ep_j[k]), err_msg=f"BUG-129 {k}")
    finally:
        sess_t.close()
        sess_j.close()
