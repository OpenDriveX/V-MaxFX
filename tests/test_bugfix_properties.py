# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Property-based regression tests for V-MaxFX (Part 1: metrics, overrides, wrappers, mode, networks).

Covers 55 CPU-testable bugs:
  BUG-01..29, BUG-35..40, BUG-43, BUG-49..50, BUG-55, BUG-57..62, BUG-69..71, BUG-82, BUG-89, BUG-103..107.
"""

from __future__ import annotations

import itertools
import math
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import flax.struct
import jax
import jax.numpy as jnp
import matplotlib as mpl
import numpy as np
import optax
import pytest
from scipy import signal as scipy_signal
from scipy import stats as scipy_stats
from waymax import config as wm_config
from waymax import datatypes as wm_dt
from waymax import dynamics as wm_dyn
from waymax import env as wm_env
from waymax import metrics as wm_metrics
from waymax.agents import expert as wm_expert
from waymax.metrics import metric_factory as _wm_metric_factory
from waymax.metrics import route as _wm_route_metrics
from waymax.utils import geometry as wm_geom

import _prop_testing as pt
import vmax
from vmax import _cuda_kernels as _ck
from vmax import mode as vmax_mode
from vmax.agents import pipeline
from vmax.agents.learning.imitation.bc import bc_factory
from vmax.agents.networks import decoders, distributions, gradient, network_factory
from vmax.agents.networks.encoders import attention_utils, wayformer
from vmax.agents.pipeline import inference as vmax_inf
from vmax.agents.pipeline import pmap as vmax_pmap
from vmax.agents.rule_based import pdm
from vmax.scripts.evaluate import evaluate as eval_script
from vmax.scripts.evaluate import utils as eval_utils
from vmax.simulator import make_env, make_env_for_evaluation, make_env_for_training, make_gym_env, sim_factory, wrappers
from vmax.simulator import metrics as vmax_metrics
from vmax.simulator.features.extractor import vec_extractor
from vmax.simulator.metrics import at_fault_collision as afc_mod
from vmax.simulator.metrics import comfort as comfort_mod
from vmax.simulator.metrics import driving_direction_compliance as ddc_mod
from vmax.simulator.metrics import progress_ratio as pr_mod
from vmax.simulator.metrics import red_light as rl_mod
from vmax.simulator.metrics import route as route_mod
from vmax.simulator.metrics import speed_limit as sl_mod
from vmax.simulator.metrics import ttc as ttc_mod
from vmax.simulator.metrics import utils as mutils
from vmax.simulator.overrides.datatypes import observation as ov_obs
from vmax.simulator.overrides.datatypes import roadgraph as ov_rg
from vmax.simulator.overrides.datatypes import route as ov_route
from vmax.simulator.overrides.visualization import viz as ov_viz
from vmax.simulator.visualization import viz as vmax_viz
from vmax.simulator.wrappers import reward as reward_mod
from vmax.simulator.wrappers.base import Wrapper
from vmax.simulator.wrappers.interfaces import brax as brax_mod
from vmax.simulator.wrappers.interfaces import gym as gym_mod


mpl.use("Agg")

_OBS_CFG = {
    "obs_past_num_steps": 5,
    "objects": {"features": ["waypoints", "velocity", "yaw", "size", "valid"], "num_closest_objects": 2},
    "roadgraphs": {
        "features": ["waypoints", "direction", "types", "valid"],
        "roadgraph_top_k": 32,
        "interval": 1,
        "max_meters": 50,
    },
    "traffic_lights": {"features": ["waypoints", "state", "valid"], "num_closest_traffic_lights": 3},
    "path_target": {"features": ["waypoints"], "num_points": 5, "points_gap": 4},
}

_REW_CFG = {
    "offroad": -1.0,
    "overlap": -1.0,
    "comfort": 0.5,
    "below_ttc": -0.5,
    "red_light": -1.0,
    "overspeed": -0.5,
    "lane_deviation": -0.5,
    "progression": 0.2,
}


def _cpu_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_PLATFORMS": "cpu",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if extra:
        env.update(extra)
    return env


def _run_py(code: str, *, extra_env: dict[str, str] | None = None, unset_env: tuple[str, ...] = ()) -> str:
    env = _cpu_env(extra_env)
    for k in unset_env:
        env.pop(k, None)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc.stdout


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
    n2 = end2 - q
    if n2 > 0:
        rg_x[q:end2] = np.linspace(200.0, -20.0, n2, dtype=np.float32)
        rg_y[q:end2], rg_dx[q:end2], rg_ids[q:end2], rg_types[q:end2] = 4.0, -1.0, 11, 2
    end3 = min(num_rg, 3 * q)
    n3 = end3 - end2
    if n3 > 0:
        h = n3 // 2
        rg_x[end2 : end2 + h] = np.linspace(-20.0, 200.0, h, dtype=np.float32)
        rg_y[end2 : end2 + h], rg_dx[end2 : end2 + h] = -5.0, 1.0
        rg_ids[end2 : end2 + h], rg_types[end2 : end2 + h] = 20, 15
        rg_x[end2 + h : end3] = np.linspace(200.0, -20.0, n3 - h, dtype=np.float32)
        rg_y[end2 + h : end3], rg_dx[end2 + h : end3] = 9.0, -1.0
        rg_ids[end2 + h : end3], rg_types[end2 + h : end3] = 21, 15
    rem = num_rg - end3
    if rem > 0:
        rg_x[end3:] = np.linspace(-20.0, 200.0, rem, dtype=np.float32) + rng.uniform(-0.1, 0.1, rem).astype(np.float32)
        rg_y[end3:], rg_ids[end3:], rg_types[end3:] = 2.0, 30, 6
    return wm_dt.RoadgraphPoints(
        x=jnp.asarray(rg_x),
        y=jnp.asarray(rg_y),
        z=jnp.asarray(rg_z),
        dir_x=jnp.asarray(rg_dx),
        dir_y=jnp.asarray(rg_dy),
        dir_z=jnp.zeros((num_rg,), dtype=jnp.float32),
        ids=jnp.asarray(rg_ids),
        types=jnp.asarray(rg_types),
        valid=jnp.asarray(rg_valid),
    )


def _make_state(
    *,
    num_objects: int = 6,
    num_timesteps: int = 25,
    num_rg_points: int = 128,
    num_paths: int = 2,
    num_path_points: int = 300,
    num_tl: int = 4,
    sdc_idx: int = 0,
    timestep: int = 10,
    seed: int = 0,
    no_sdc: bool = False,
) -> wm_dt.SimulatorState:
    rng = np.random.default_rng(seed)
    t = np.arange(num_timesteps, dtype=np.float32) * 0.1
    x = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    y = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    z = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    vx = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    vy = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    yaw = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    length = np.full((num_objects, num_timesteps), 4.5, dtype=np.float32)
    width = np.full((num_objects, num_timesteps), 2.0, dtype=np.float32)
    height = np.full((num_objects, num_timesteps), 1.6, dtype=np.float32)
    valid = np.ones((num_objects, num_timesteps), dtype=np.bool_)
    ts_row = (np.arange(num_timesteps, dtype=np.int32) * 100_000)[None, :]
    ts_micros = np.broadcast_to(ts_row, (num_objects, num_timesteps)).copy()

    for i in range(num_objects):
        if i == sdc_idx:
            x[i] = 8.0 * t + rng.uniform(-0.5, 0.5)
            y[i] = 0.2 * np.sin(0.5 * t)
            vx[i] = 8.0
            vy[i] = 0.1 * np.cos(0.5 * t)
            yaw[i] = np.arctan2(vy[i], vx[i])
        else:
            x[i] = 15.0 + 10.0 * i + 6.0 * t
            y[i] = ((-1) ** i) * (4.0 + 2.0 * i)
            vx[i] = 6.0
            vy[i] = 0.0
            yaw[i] = 0.0

    traj = wm_dt.Trajectory(
        x=jnp.asarray(x),
        y=jnp.asarray(y),
        z=jnp.asarray(z),
        vel_x=jnp.asarray(vx),
        vel_y=jnp.asarray(vy),
        yaw=jnp.asarray(yaw),
        length=jnp.asarray(length),
        width=jnp.asarray(width),
        height=jnp.asarray(height),
        valid=jnp.asarray(valid),
        timestamp_micros=jnp.asarray(ts_micros),
    )
    is_sdc = np.zeros((num_objects,), dtype=np.bool_)
    if not no_sdc:
        is_sdc[sdc_idx] = True
    meta = wm_dt.ObjectMetadata(
        ids=jnp.arange(num_objects, dtype=jnp.int32),
        object_types=jnp.ones((num_objects,), dtype=jnp.int32),
        is_sdc=jnp.asarray(is_sdc),
        is_modeled=jnp.ones((num_objects,), dtype=jnp.bool_),
        is_valid=jnp.ones((num_objects,), dtype=jnp.bool_),
        objects_of_interest=jnp.zeros((num_objects,), dtype=jnp.bool_),
        is_controlled=jnp.asarray(is_sdc),
    )
    rg = _make_rg(num_rg_points, seed=seed)

    sp_x = np.zeros((num_paths, num_path_points), dtype=np.float32)
    sp_y = np.zeros((num_paths, num_path_points), dtype=np.float32)
    sp_arc = np.zeros((num_paths, num_path_points), dtype=np.float32)
    sp_ids = np.zeros((num_paths, num_path_points), dtype=np.int32)
    sp_onr = np.zeros((num_paths, 1), dtype=np.bool_)
    px = np.linspace(-5.0, 145.0, num_path_points, dtype=np.float32)
    for p in range(num_paths):
        sp_x[p] = px
        sp_y[p] = 0.0 if p == 0 else (3.5 * p)
        sp_arc[p] = px - px[0]
        sp_ids[p] = 10 + p
        if p == 0:
            sp_onr[p, 0] = True
    sdc_paths = wm_dt.Paths(
        x=jnp.asarray(sp_x),
        y=jnp.asarray(sp_y),
        z=jnp.zeros((num_paths, num_path_points), dtype=jnp.float32),
        ids=jnp.asarray(sp_ids),
        valid=jnp.ones((num_paths, num_path_points), dtype=jnp.bool_),
        arc_length=jnp.asarray(sp_arc),
        on_route=jnp.asarray(sp_onr),
    )

    tl = wm_dt.TrafficLights(
        x=jnp.full((num_tl, num_timesteps), 50.0, dtype=jnp.float32),
        y=jnp.broadcast_to(jnp.linspace(-3.0, 3.0, num_tl, dtype=jnp.float32)[:, None], (num_tl, num_timesteps)),
        z=jnp.zeros((num_tl, num_timesteps), dtype=jnp.float32),
        state=jnp.full((num_tl, num_timesteps), 6, dtype=jnp.int32),
        lane_ids=jnp.broadcast_to(jnp.arange(10, 10 + num_tl, dtype=jnp.int32)[:, None], (num_tl, num_timesteps)),
        valid=jnp.ones((num_tl, num_timesteps), dtype=jnp.bool_),
    )
    return wm_dt.SimulatorState(
        sim_trajectory=traj,
        log_trajectory=traj,
        log_traffic_light=tl,
        object_metadata=meta,
        timestep=jnp.int32(timestep),
        roadgraph_points=rg,
        sdc_paths=sdc_paths,
    )


def _upstream_waymax_has_overlap(box_a: jax.Array, box_b: jax.Array) -> bool:
    def _corners(b: jax.Array) -> jax.Array:
        c, s = jnp.cos(b[4]), jnp.sin(b[4])
        lc, ls = b[2] / 2 * c, b[2] / 2 * s
        wc, ws = b[3] / 2 * c, b[3] / 2 * s
        pts = jnp.array(
            [[lc + ws, ls - wc], [lc - ws, ls + wc], [-lc - ws, -ls + wc], [-lc + ws, -ls - wc]],
            dtype=jnp.float32,
        )
        return pts + b[jnp.newaxis, :2]

    def _ov(first: jax.Array, second: jax.Array) -> jax.Array:
        c, s = jnp.cos(first[4]), jnp.sin(first[4])
        nt = jnp.stack([jnp.stack([c, -s], axis=-1), jnp.stack([s, c], axis=-1)], axis=-2)
        pa = jnp.matmul(_corners(first), nt, precision="float32")
        pb = jnp.matmul(_corners(second), nt, precision="float32")
        dist = jnp.minimum(jnp.max(pa, axis=-2), jnp.max(pb, axis=-2)) - jnp.maximum(
            jnp.min(pa, axis=-2),
            jnp.min(pb, axis=-2),
        )
        return jnp.all(dist > 0, axis=-1)

    return bool(_ov(box_a, box_b) & _ov(box_b, box_a))


# ===========================================================================
# Group A: Simulator Metrics (22 CPU-testable bugs)
# ===========================================================================


_AFC_JIT = vmax.jit(lambda s: afc_mod.AtFaultCollisionMetric().compute(s).value)


@pt.forall(
    trials=20,
    seed=pt.integers(0, 10_000),
)
def test_bug_01_at_fault_collision_permutation_invariance(seed: int):
    """[V_MAXFX-BUG-01] AtFaultCollisionMetric in math_exact is strictly permutation-invariant for sdc_index != 0."""
    n_obj = 6
    rng = np.random.default_rng(seed)
    sdc_idx = int(rng.integers(1, n_obj))
    st = _make_state(
        num_objects=n_obj, num_timesteps=12, num_rg_points=32, num_path_points=16,
        sdc_idx=sdc_idx, timestep=5, seed=seed,
    )
    x = np.asarray(st.sim_trajectory.x).copy()
    y = np.asarray(st.sim_trajectory.y).copy()
    vx = np.asarray(st.sim_trajectory.vel_x).copy()
    vy = np.asarray(st.sim_trajectory.vel_y).copy()
    yaw = np.asarray(st.sim_trajectory.yaw).copy()
    valid = np.asarray(st.sim_trajectory.valid).copy()
    obj_types = rng.choice([1, 2, 3], size=n_obj).astype(np.int32)

    # Place object 0 right in front of ego to force a collision at slot 0.
    x[:, 5] = rng.uniform(-10.0, 10.0, size=n_obj).astype(np.float32)
    y[:, 5] = rng.uniform(-5.0, 5.0, size=n_obj).astype(np.float32)
    x[sdc_idx, 5], y[sdc_idx, 5], yaw[sdc_idx, 5] = 0.0, 0.0, 0.0
    vx[sdc_idx, 5], vy[sdc_idx, 5] = float(rng.uniform(1.0, 10.0)), 0.0
    x[0, 5], y[0, 5], yaw[0, 5] = 3.5, 0.0, 0.0
    vx[0, 5], vy[0, 5] = 0.0, 0.0
    valid[:, 5] = rng.choice([True, False], size=n_obj, p=[0.8, 0.2])
    valid[sdc_idx, 5] = True
    valid[0, 5] = True

    traj = st.sim_trajectory.replace(
        x=jnp.asarray(x), y=jnp.asarray(y), vel_x=jnp.asarray(vx), vel_y=jnp.asarray(vy),
        yaw=jnp.asarray(yaw), valid=jnp.asarray(valid),
    )
    meta = st.object_metadata.replace(object_types=jnp.asarray(obj_types))
    s1 = st.replace(sim_trajectory=traj, object_metadata=meta)

    perm = jnp.asarray(rng.permutation(n_obj), dtype=jnp.int32)
    s2 = s1.replace(
        sim_trajectory=jax.tree.map(lambda a: a[perm], s1.sim_trajectory),
        object_metadata=jax.tree.map(lambda a: a[perm], s1.object_metadata),
    )
    with vmax.precision_mode("math_exact"):
        r1 = float(_AFC_JIT(s1))
        r2 = float(_AFC_JIT(s2))
    assert r1 >= 1.0, "Collision with object 0 was dropped when sdc_index > 0"
    assert r1 == r2


def _ensure_vmax_metrics() -> None:
    registered = set(wm_metrics.get_metric_names())
    for key in vmax_metrics._VMAX_METRICS_REGISTRY:
        if key not in registered:
            wm_metrics.register_metric(key, vmax_metrics.get_metrics(key))


@jax.jit
def _bug02_algo_pair(bumper: jax.Array, target: jax.Array) -> tuple[jax.Array, jax.Array]:
    boxes = jnp.stack([bumper, target], axis=0)
    algo_ov = afc_mod._upstream_corner_overlap_one_to_all(boxes[0], boxes)[1]

    def _ov(first: jax.Array, second: jax.Array) -> jax.Array:
        c, s = jnp.cos(first[4]), jnp.sin(first[4])
        nt = jnp.stack([jnp.stack([c, -s], axis=-1), jnp.stack([s, c], axis=-1)], axis=-2)
        pa = jnp.matmul(wm_geom.corners_from_bbox(first), nt, precision="float32")
        pb = jnp.matmul(wm_geom.corners_from_bbox(second), nt, precision="float32")
        dist = jnp.minimum(jnp.max(pa, axis=-2), jnp.max(pb, axis=-2)) - jnp.maximum(
            jnp.min(pa, axis=-2),
            jnp.min(pb, axis=-2),
        )
        return jnp.all(dist > 0, axis=-1)

    return algo_ov, _ov(bumper, target) & _ov(target, bumper)


@pt.forall(
    trials=30,
    theta=pt.floats(0.0, 2.0 * math.pi, special=(0.0, math.pi / 4, math.pi / 2, math.pi, 1.5 * math.pi)),
    tx=pt.floats(-500.0, 500.0),
    ty=pt.floats(-500.0, 500.0),
    ego_l=pt.floats(3.0, 6.0),
    ego_w=pt.floats(1.5, 2.5),
)
def test_bug_02_front_bumper_rotation_invariance_and_algo_parity(
    theta: float, tx: float, ty: float, ego_l: float, ego_w: float,
):
    """[V_MAXFX-BUG-02] math_exact front bumper collision is rigid-transform invariant; algo_exact matches Waymax."""
    c, s = math.cos(theta), math.sin(theta)
    tgt_l, tgt_w = 4.0, 2.0
    gap = 0.5 * ego_l + 0.5 * tgt_l - 0.5  # 0.5m frontal penetration
    ex, ey = tx, ty
    gx, gy = tx + gap * c, ty + gap * s

    bumper = jnp.array([ex + 0.5 * ego_l * c, ey + 0.5 * ego_l * s, 0.0, ego_w, theta], dtype=jnp.float32)
    target = jnp.array([gx, gy, tgt_l, tgt_w, theta], dtype=jnp.float32)
    algo_ov, ref_ov = _bug02_algo_pair(bumper, target)
    assert bool(algo_ov) == bool(ref_ov)

    st = _make_state(num_objects=3, num_timesteps=12, num_rg_points=32, num_path_points=16, sdc_idx=1, timestep=5)
    t_i = 5
    tr = st.sim_trajectory
    tr = tr.replace(
        x=jnp.zeros_like(tr.x).at[1, t_i].set(ex).at[0, t_i].set(gx),
        y=jnp.zeros_like(tr.y).at[1, t_i].set(ey).at[0, t_i].set(gy),
        yaw=jnp.zeros_like(tr.yaw).at[1, t_i].set(theta).at[0, t_i].set(theta),
        length=jnp.full_like(tr.length, tgt_l).at[1, t_i].set(ego_l),
        width=jnp.full_like(tr.width, tgt_w).at[1, t_i].set(ego_w),
        vel_x=jnp.zeros_like(tr.vel_x).at[1, t_i].set(5.0 * c),
        vel_y=jnp.zeros_like(tr.vel_y).at[1, t_i].set(5.0 * s),
        valid=jnp.zeros_like(tr.valid).at[1, t_i].set(True).at[0, t_i].set(True),
    )
    syn = st.replace(sim_trajectory=tr)
    with vmax.precision_mode("math_exact"):
        res_v = float(_AFC_JIT(syn))
    assert res_v == 1.0


_BUG03_JIT = vmax.jit(comfort_mod._compute_comfort_kinematics, static_argnums=(1,))


@pt.forall(
    trials=30,
    radius=pt.floats(8.0, 200.0),
    speed=pt.floats(0.0, 35.0),
    theta0=pt.floats(-math.pi, math.pi, special=(-math.pi, 0.0, math.pi - 0.05)),
    dt=pt.sampled_from([0.05, 0.1, 0.2]),
    ccw=pt.booleans(),
)
def test_bug_03_comfort_centripetal_body_acceleration(
    radius: float, speed: float, theta0: float, dt: float, ccw: bool,
):
    """[V_MAXFX-BUG-03] math_exact body-frame accel includes centripetal v * yaw_rate on circular turns."""
    sign = 1.0 if ccw else -1.0
    omega = sign * (speed / radius)
    if abs(omega * dt) > 0.25:
        omega = math.copysign(0.25 / dt, omega)
        speed = abs(omega) * radius
    t = np.arange(10, dtype=np.float64) * dt
    phi = theta0 + omega * t
    yaw = np.arctan2(np.sin(phi), np.cos(phi))
    vx = speed * np.cos(phi)
    vy = speed * np.sin(phi)
    traj = wm_dt.Trajectory(
        x=jnp.zeros((10,), jnp.float32),
        y=jnp.zeros((10,), jnp.float32),
        z=jnp.zeros((10,), jnp.float32),
        vel_x=jnp.asarray(vx, jnp.float32),
        vel_y=jnp.asarray(vy, jnp.float32),
        yaw=jnp.asarray(yaw, jnp.float32),
        length=jnp.full((10,), 4.5, jnp.float32),
        width=jnp.full((10,), 2.0, jnp.float32),
        height=jnp.full((10,), 1.6, jnp.float32),
        valid=jnp.ones((10,), jnp.bool_),
        timestamp_micros=jnp.arange(10, dtype=jnp.int32),
    )
    with vmax.precision_mode("math_exact"):
        a_lat, a_lon, _, yaw_rate, _ = _BUG03_JIT(traj, dt)
    exp_alat = sign * (speed**2) / radius
    tol_a = max(0.05, 0.02 * abs(exp_alat))
    np.testing.assert_allclose(np.asarray(a_lat), exp_alat, atol=tol_a, rtol=0.02)
    np.testing.assert_allclose(np.asarray(a_lon), 0.0, atol=max(0.05, 0.02 * abs(exp_alat)))
    np.testing.assert_allclose(np.asarray(yaw_rate), omega, atol=2e-3)


@pt.forall(
    trials=30,
    n=pt.integers(5, 25),
    w_idx=pt.integers(0, 3),
    delta=pt.floats(0.1, 1.0),
    seed=pt.integers(0, 10_000),
)
def test_bug_04_savgol_interp_exact_polynomial_boundaries(n: int, w_idx: int, delta: float, seed: int):
    """[V_MAXFX-BUG-04] math_exact savgol_filter_jax matches analytic derivatives & SciPy mode='interp'."""
    w = min([3, 5, 7, 9][w_idx], n if n % 2 == 1 else n - 1)
    rng = np.random.default_rng(seed)
    polyorder = int(rng.integers(1, min(5, w)))
    deriv = int(rng.integers(0, min(4, polyorder + 1)))
    coeffs = rng.uniform(-1.5, 1.5, size=polyorder + 1)
    t = np.linspace(-1.0, 1.0, n, dtype=np.float64) * ((n - 1) * delta * 0.5)
    y = sum(coeffs[k] * (t**k) for k in range(polyorder + 1))
    exact_d = np.zeros_like(t)
    for k in range(deriv, polyorder + 1):
        exact_d += coeffs[k] * (math.factorial(k) / math.factorial(k - deriv)) * (t ** (k - deriv))

    y_f32 = y.astype(np.float32)
    scipy_d = scipy_signal.savgol_filter(
        y_f32.astype(np.float64), window_length=w, polyorder=polyorder, deriv=deriv, delta=delta, mode="interp",
    )
    with vmax.precision_mode("math_exact"):
        jax_d = np.asarray(mutils.savgol_filter_jax(jnp.asarray(y_f32), w, polyorder, deriv=deriv, delta=delta))
    scale = max(1.0, float(np.max(np.abs(exact_d))))
    np.testing.assert_allclose(jax_d, exact_d, rtol=2e-3, atol=3e-3 * scale)
    np.testing.assert_allclose(jax_d, scipy_d, rtol=2e-3, atol=3e-3 * scale)


_BUG05_JIT = vmax.jit(mutils.get_agent_relative_angle)


@pt.forall(
    trials=30,
    ego_x=pt.floats(-1e3, 1e3),
    ego_y=pt.floats(-1e3, 1e3),
    ego_yaw=pt.floats(-math.pi, math.pi),
    seed=pt.integers(0, 10_000),
)
def test_bug_05_relative_angle_coincident_and_collinear_finite(
    ego_x: float, ego_y: float, ego_yaw: float, seed: int,
):
    """[V_MAXFX-BUG-05] math_exact get_agent_relative_angle is finite in [0, pi] with 0 at coincident points."""
    n_agents = 16
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-50.0, 50.0, size=(n_agents, 2)).astype(np.float32) + np.array([ego_x, ego_y], dtype=np.float32)
    c, s = np.float32(math.cos(ego_yaw)), np.float32(math.sin(ego_yaw))
    coinc_indices = [0, 1]
    pts[0] = np.array([ego_x, ego_y], dtype=np.float32)
    pts[1] = np.array([ego_x, ego_y], dtype=np.float32) + np.float32(1e-13)
    r1 = np.float32(rng.uniform(0.1, 20.0))
    pts[2] = np.array([ego_x + r1 * c, ego_y + r1 * s], dtype=np.float32)
    r2 = np.float32(rng.uniform(0.1, 20.0))
    pts[3] = np.array([ego_x - r2 * c, ego_y - r2 * s], dtype=np.float32)

    with vmax.precision_mode("math_exact"):
        ang = np.asarray(
            _BUG05_JIT(jnp.array([ego_x, ego_y], jnp.float32), jnp.float32(ego_yaw), jnp.asarray(pts)),
        )
    assert ang.shape == (n_agents,)
    assert np.all(np.isfinite(ang))
    assert np.all((ang >= -1e-6) & (ang <= math.pi + 1e-5))
    for idx in coinc_indices:
        assert ang[idx] == 0.0


_BUG06_JIT_VAL_GRAD: list[object] = []


def _mk_bug06_traj(tx, ty, tv):
    t_len = tx.shape[0]
    z = jnp.zeros((t_len,), jnp.float32)
    return wm_dt.Trajectory(
        x=tx, y=ty, z=z, vel_x=z, vel_y=z, yaw=z,
        length=jnp.full((t_len,), 4.5, jnp.float32),
        width=jnp.full((t_len,), 2.0, jnp.float32),
        height=jnp.full((t_len,), 1.6, jnp.float32),
        valid=tv,
        timestamp_micros=jnp.arange(t_len, dtype=jnp.int32),
    )


@pt.forall(
    trials=25,
    valid_post=pt.integers(3, 12),
    frac=pt.floats(0.05, 0.95),
    stationary=pt.booleans(),
    seed=pt.integers(0, 10_000),
)
def test_bug_06_progress_ratio_valid_mask_interpolation_and_grad(
    valid_post: int, frac: float, stationary: bool, seed: int,
):
    """[V_MAXFX-BUG-06] math_exact progress_ratio masks invalid expert pts, interpolates segments, & has finite grad."""
    rng = np.random.default_rng(seed)
    t_len = 24
    n_post = t_len - 10
    step_len = 0.0 if stationary else float(rng.uniform(2.0, 8.0))
    exp_x = np.zeros((t_len,), dtype=np.float32)
    exp_y = np.zeros((t_len,), dtype=np.float32)
    exp_valid = np.ones((t_len,), dtype=np.bool_)
    if not stationary:
        exp_x[10:] = np.arange(n_post, dtype=np.float32) * step_len
        exp_valid[10 + valid_post :] = False
        # Place invalid trailing points right on top of the SDC's mid-segment position.
        exp_x[10 + valid_post :] = np.float32(frac * step_len)
        exp_y[10 + valid_post :] = np.float32(0.5)

    sdc_x = np.zeros((t_len,), dtype=np.float32)
    sdc_y = np.zeros((t_len,), dtype=np.float32)
    if not stationary:
        sdc_x[10:] = np.float32(frac * step_len)
        sdc_y[10:] = np.float32(0.5)

    if not _BUG06_JIT_VAL_GRAD:
        def _eval(sx, sy, ex, ey, ev):
            with vmax.precision_mode("math_exact"):
                return pr_mod.progress_ratio(
                    _mk_bug06_traj(sx, sy, jnp.ones((t_len,), jnp.bool_)),
                    _mk_bug06_traj(ex, ey, ev),
                )

        _BUG06_JIT_VAL_GRAD.append(jax.jit(jax.value_and_grad(_eval, argnums=(0, 1))))

    val, (gx, gy) = _BUG06_JIT_VAL_GRAD[0](  # type: ignore[operator]
        jnp.asarray(sdc_x), jnp.asarray(sdc_y), jnp.asarray(exp_x), jnp.asarray(exp_y), jnp.asarray(exp_valid),
    )
    assert np.isfinite(float(val))
    assert np.all(np.isfinite(np.asarray(gx)))
    assert np.all(np.isfinite(np.asarray(gy)))
    if stationary:
        assert float(val) == 1.0
    else:
        # Invalid expert points sitting right on top of SDC must NOT hijack polyline projection.
        total_exp = float(np.sum(np.hypot(np.diff(exp_x[10:]), np.diff(exp_y[10:]))))
        expected_ratio = (frac * step_len) / total_exp
        np.testing.assert_allclose(float(val), expected_ratio, atol=1e-4)


_BUG07_JIT = vmax.jit(rl_mod.get_previous_lane_id_before_closed_line_idx)


@pt.forall(
    trials=30,
    case=pt.sampled_from(["disjoint", "first", "interior", "last"]),
    seed=pt.integers(0, 10_000),
)
def test_bug_07_red_light_prev_lane_id_no_negative_wrap(case: str, seed: int):
    """[V_MAXFX-BUG-07] math_exact get_previous_lane_id_before_closed_line_idx returns -1 on disjoint (no [-1] wrap)."""
    length = 24
    rng = np.random.default_rng(seed)
    path = rng.integers(10, 500, size=length, dtype=np.int32)
    path[-1] = int(rng.integers(501, 999))  # Distinct from -1 so wraparound would be caught immediately.
    if case == "disjoint":
        closed = np.array([1001, 1002, 1003], dtype=np.int32)
        expected = -1
    elif case == "first":
        closed = np.array([path[0], 1002, 1003], dtype=np.int32)
        expected = int(path[0])
    elif case == "last":
        path[:-1] = np.where(path[:-1] == path[-1], path[-1] - 1, path[:-1])
        closed = np.array([path[-1], 1002, 1003], dtype=np.int32)
        expected = int(path[length - 2])
    else:
        k = int(rng.integers(0, length))
        closed = np.array([path[k], 1002, 1003], dtype=np.int32)
        first_k = int(np.flatnonzero(path == path[k])[0])
        expected = int(path[max(0, first_k - 1)])

    with vmax.precision_mode("math_exact"):
        got = int(_BUG07_JIT(jnp.asarray(path), jnp.asarray(closed)))
    assert got == expected


_BUG08_JIT = vmax.jit(lambda s, q: rl_mod.get_closest_rg_id_on_selected_path(s, q, 0))
_BUG09_JIT = vmax.jit(lambda s: route_mod.OffRouteMetric().compute(s))
_BUG10_JIT = vmax.jit(sl_mod.infer_speed_limit_from_log_trajectory)
_BUG11_TTC_JIT = vmax.jit(lambda x, y, vx, vy, hl, hw, cb, sb, v: ttc_mod.TimeToCollisionMetric()._compute_ttc_arrays(
    x, y, vx, vy, hl, hw, cb, sb, v, 0,
)[1])


@pt.forall(
    trials=25,
    mode_case=pt.sampled_from(["long_seg_vs_distractor", "degenerate_seg", "isolated_valid"]),
    shift=pt.floats(-50.0, 50.0),
)
def test_bug_08_red_light_closest_rg_id_continuous_segment(mode_case: str, shift: float):
    """[V_MAXFX-BUG-08] math_exact get_closest_rg_id_on_selected_path projects continuously with edge-case guards."""
    st = _make_state(num_objects=2, num_timesteps=12, num_rg_points=16, num_paths=1, num_path_points=6, timestep=5)
    if mode_case == "long_seg_vs_distractor":
        px = jnp.array([[shift, shift + 40.0, shift + 20.0, shift + 20.0, 0.0, 0.0]], jnp.float32)
        py = jnp.array([[0.0, 0.0, 3.0, 8.0, 0.0, 0.0]], jnp.float32)
        pv = jnp.array([[True, True, True, True, False, False]], jnp.bool_)
        pids = jnp.array([[100, 100, 200, 200, -1, -1]], jnp.int32)
        q = jnp.array([shift + 20.0, 0.5], jnp.float32)
        expected = 100
    elif mode_case == "degenerate_seg":
        px = jnp.array([[shift, shift, shift + 10.0, shift + 20.0, 0.0, 0.0]], jnp.float32)
        py = jnp.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], jnp.float32)
        pv = jnp.array([[True, True, True, True, False, False]], jnp.bool_)
        pids = jnp.array([[77, 77, 88, 88, -1, -1]], jnp.int32)
        q = jnp.array([shift, 0.1], jnp.float32)
        expected = 77
    else:
        px = jnp.array([[shift, 0.0, shift + 10.0, 0.0, shift + 20.0, 0.0]], jnp.float32)
        py = jnp.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], jnp.float32)
        pv = jnp.array([[True, False, True, False, True, False]], jnp.bool_)
        pids = jnp.array([[11, -1, 22, -1, 33, -1]], jnp.int32)
        q = jnp.array([shift + 9.5, 0.2], jnp.float32)
        expected = 22

    paths = wm_dt.Paths(
        x=px, y=py, z=jnp.zeros_like(px), ids=pids, valid=pv,
        arc_length=jnp.zeros_like(px), on_route=jnp.array([[True]], jnp.bool_),
    )
    syn = st.replace(sdc_paths=paths)
    with vmax.precision_mode("math_exact"):
        got = _BUG08_JIT(syn, q)
    assert got.shape == (1,)
    assert int(got[0]) == expected


@pt.forall(
    trials=25,
    gap=pt.floats(10.0, 60.0),
    sdc_valid=pt.booleans(),
    has_on_route=pt.booleans(),
    y_off=pt.floats(0.0, 6.0),
)
def test_bug_09_off_route_shape_and_cross_id_phantom_chord(
    gap: float, sdc_valid: bool, has_on_route: bool, y_off: float,
):
    """[V_MAXFX-BUG-09] math_exact OffRouteMetric returns scalar (), respects path IDs, and handles invalid/no-route."""
    st = _make_state(num_objects=2, num_timesteps=12, num_rg_points=16, num_paths=2, num_path_points=4, timestep=5)
    mid_x = gap * 0.5
    tr = st.sim_trajectory.replace(
        x=st.sim_trajectory.x.at[0, 5].set(mid_x),
        y=st.sim_trajectory.y.at[0, 5].set(y_off),
        valid=st.sim_trajectory.valid.at[0, 5].set(sdc_valid),
    )
    px = jnp.array([[-10.0, 0.0, gap, gap + 10.0], [100.0, 110.0, 120.0, 130.0]], jnp.float32)
    py = jnp.zeros((2, 4), jnp.float32)
    pids = jnp.array([[1, 1, 2, 2], [3, 3, 3, 3]], jnp.int32)
    pon = jnp.array([[has_on_route], [False]], jnp.bool_)
    paths = wm_dt.Paths(
        x=px, y=py, z=jnp.zeros_like(px), ids=pids, valid=jnp.ones((2, 4), jnp.bool_),
        arc_length=jnp.zeros_like(px), on_route=pon,
    )
    syn = st.replace(sim_trajectory=tr, sdc_paths=paths)
    with vmax.precision_mode("math_exact"):
        res = _BUG09_JIT(syn)
    assert res.value.shape == ()
    assert res.valid.shape == ()
    assert np.isfinite(float(res.value))
    if not sdc_valid or not has_on_route:
        assert float(res.value) == 0.0
    else:
        true_dist = math.hypot(mid_x, y_off)
        np.testing.assert_allclose(float(res.value), true_dist, atol=1e-4)


@pt.forall(
    trials=30,
    speed=pt.floats(
        0.0,
        60.0,
        allow_nan=True,
        allow_infinity=True,
        special=(0.0, 25.0 / 2.237, 35.0 / 2.237, 45.0 / 2.237, 70.0 / 2.237, 35.0),
    ),
    pmode=pt.sampled_from(["algo_exact", "math_exact"]),
)
def test_bug_10_speed_limit_bounds_and_nan_parity(speed: float, pmode: str):
    """[V_MAXFX-BUG-10] infer_speed_limit_from_log_trajectory stays in bounds [0, 3] and handles >70mph, +inf, NaN."""
    if math.isfinite(speed) and speed < 0.0:
        speed = abs(speed)
    st = _make_state(num_objects=2, num_timesteps=12, num_rg_points=16, num_path_points=16, timestep=5)
    vx = jnp.zeros_like(st.log_trajectory.vel_x).at[0, 3].set(jnp.float32(speed))
    vy = jnp.zeros_like(st.log_trajectory.vel_y)
    syn = st.replace(log_trajectory=st.log_trajectory.replace(vel_x=vx, vel_y=vy))
    with vmax.precision_mode(pmode):
        got = float(_BUG10_JIT(syn))
    limits = np.array([25.0, 35.0, 45.0, 70.0], dtype=np.float32) / np.float32(2.237)
    if math.isnan(speed) or math.isinf(speed) or np.float32(speed) > limits[-1]:
        expected = float(limits[-1])
    else:
        idx = min(int(np.searchsorted(limits, np.float32(speed))), 3)
        expected = float(limits[idx])
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


@pt.forall(
    trials=30,
    t_hit=pt.floats(0.02, 0.08),
    rel_v=pt.floats(15.0, 35.0),
    theta=pt.floats(-math.pi, math.pi),
    tx=pt.floats(-100.0, 100.0),
    ty=pt.floats(-100.0, 100.0),
    vshift_x=pt.floats(-15.0, 15.0),
    vshift_y=pt.floats(-15.0, 15.0),
)
def test_bug_11_ttc_continuous_subtick_and_galilean_invariance(
    t_hit: float, rel_v: float, theta: float, tx: float, ty: float, vshift_x: float, vshift_y: float,
):
    """[V_MAXFX-BUG-11] math_exact TTC catches sub-tick tunneling collisions and is rigid + Galilean invariant."""
    box_l, box_w = 0.3, 0.3
    sep0 = rel_v * t_hit + box_l
    if t_hit + (2.0 * box_l) / rel_v >= 0.098:
        rel_v = 30.0
        sep0 = rel_v * t_hit + box_l

    def _run_ttc(rot: float, ox: float, oy: float, svx: float, svy: float) -> float:
        c, s = math.cos(rot), math.sin(rot)
        x = jnp.array([ox, ox + sep0 * c], dtype=jnp.float32)
        y = jnp.array([oy, oy + sep0 * s], dtype=jnp.float32)
        vx = jnp.array([svx + rel_v * c, svx], dtype=jnp.float32)
        vy = jnp.array([svy + rel_v * s, svy], dtype=jnp.float32)
        hl = jnp.full((2,), 0.5 * box_l, jnp.float32)
        hw = jnp.full((2,), 0.5 * box_w, jnp.float32)
        cb = jnp.full((2,), c, jnp.float32)
        sb = jnp.full((2,), s, jnp.float32)
        valid = jnp.ones((2,), jnp.bool_)
        with vmax.precision_mode("math_exact"):
            return float(_BUG11_TTC_JIT(x, y, vx, vy, hl, hw, cb, sb, valid))

    ttc_base = _run_ttc(0.0, 0.0, 0.0, 0.0, 0.0)
    ttc_xform = _run_ttc(theta, tx, ty, vshift_x, vshift_y)
    np.testing.assert_allclose(ttc_base, t_hit, atol=2e-3)
    np.testing.assert_allclose(ttc_xform, ttc_base, atol=2e-3)


@pt.forall(
    trials=25,
    zero_mask=pt.tuples(pt.booleans(), pt.booleans(), pt.booleans(), pt.booleans()),
    yaw=pt.floats(-math.pi, math.pi),
)
def test_bug_12_ttc_algo_exact_zero_dim_degenerate_obb(zero_mask: tuple[bool, bool, bool, bool], yaw: float):
    """[V_MAXFX-BUG-12] algo_exact TTC reports no collision whenever ego or other box has zero length or width."""
    zl_a, zw_a, zl_b, zw_b = zero_mask
    hl = jnp.array([0.0 if zl_a else 2.0, 0.0 if zl_b else 2.0], jnp.float32)
    hw = jnp.array([0.0 if zw_a else 1.0, 0.0 if zw_b else 1.0], jnp.float32)
    x = jnp.array([0.0, 0.0], jnp.float32)
    y = jnp.array([0.0, 0.0], jnp.float32)
    vx = jnp.array([0.0, 0.0], jnp.float32)
    vy = jnp.array([0.0, 0.0], jnp.float32)
    cb = jnp.array([math.cos(yaw), math.cos(yaw)], jnp.float32)
    sb = jnp.array([math.sin(yaw), math.sin(yaw)], jnp.float32)
    valid = jnp.ones((2,), jnp.bool_)
    with vmax.precision_mode("algo_exact"):
        ttc = float(_BUG11_TTC_JIT(x, y, vx, vy, hl, hw, cb, sb, valid))
    if any(zero_mask):
        assert ttc == 5.0
    else:
        assert ttc == 0.0


_BUG36_CACHE: dict[tuple[str, bool, bool], object] = {}


@pt.forall(
    trials=16,
    depth=pt.integers(0, 3),
    override_kind=pt.sampled_from(["none", "wrapper_metrics", "non_wrapper_proxy", "env_subclass"]),
    need_comfort=pt.booleans(),
    need_prev_prog=pt.booleans(),
)
def test_bug_36_unwrap_planning_env_respects_custom_metrics(
    depth: int, override_kind: str, need_comfort: bool, need_prev_prog: bool,
):
    """[V_MAXFX-BUG-36] _unwrap_planning_env returns None and compute_shared_metrics invokes custom metrics()."""
    sentinel_val = jnp.float32(42.5)

    class _CustomEnv(wm_env.PlanningAgentEnvironment):
        def metrics(self, state):
            base = super().metrics(state)
            base["custom_sentinel"] = wm_metrics.MetricResult.create_and_validate(sentinel_val, jnp.bool_(True))
            return base

    class _CustomMetricsWrapper(Wrapper):
        def metrics(self, state):
            base = self.env.metrics(state)
            base["custom_sentinel"] = wm_metrics.MetricResult.create_and_validate(sentinel_val, jnp.bool_(True))
            return base

    class _ProxyEnv:
        def __init__(self, inner):
            self.env = inner

        def metrics(self, state):
            base = self.env.metrics(state)
            base["custom_sentinel"] = wm_metrics.MetricResult.create_and_validate(sentinel_val, jnp.bool_(True))
            return base

    base_cls = _CustomEnv if override_kind == "env_subclass" else wm_env.PlanningAgentEnvironment
    env_cfg = wm_config.EnvironmentConfig(
        max_num_objects=4,
        metrics=wm_config.MetricsConfig(metrics_to_run=("offroad", "overlap")),
    )
    env: object = base_cls(dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True), config=env_cfg)
    for _ in range(depth):
        env = Wrapper(env)
    if override_kind == "wrapper_metrics":
        env = _CustomMetricsWrapper(env)
    elif override_kind == "non_wrapper_proxy":
        env = _ProxyEnv(env)

    unwrapped = vmax_metrics._unwrap_planning_env(env)
    ck = (override_kind, need_comfort, need_prev_prog)
    if ck not in _BUG36_CACHE:
        _BUG36_CACHE[ck] = jax.jit(
            lambda s: vmax_metrics.compute_shared_metrics(
                env, s, need_comfort_reward=need_comfort, need_prev_progression=need_prev_prog,
            ),
        )
    st = _make_state(num_objects=4, num_timesteps=15, num_rg_points=32, num_path_points=16, timestep=10)
    shared_m, extras = _BUG36_CACHE[ck](st)  # type: ignore[operator]
    if override_kind == "none":
        assert unwrapped is not None
    else:
        assert unwrapped is None
        assert extras == {}
        assert "custom_sentinel" in shared_m
        assert float(shared_m["custom_sentinel"].value) == 42.5


_BUG37_CACHE: dict[str | None, tuple[object, object, object]] = {}


@pt.forall(
    trials=10,
    global_mode=pt.sampled_from(["algo_exact", "math_exact"]),
    env_mode=pt.sampled_from(["algo_exact", "math_exact", None]),
    seed=pt.integers(0, 1000),
)
def test_bug_37_compute_shared_metrics_honors_env_local_precision_mode(
    global_mode: str, env_mode: str | None, seed: int,
):
    """[V_MAXFX-BUG-37] Direct compute_shared_metrics honors base_env.config.precision_mode over global mode."""
    if env_mode not in _BUG37_CACHE:
        _ensure_vmax_metrics()
        cfg = wm_config.EnvironmentConfig(
            max_num_objects=4,
            metrics=wm_config.MetricsConfig(metrics_to_run=("comfort", "offroad", "log_divergence")),
            precision_mode=env_mode,
        )
        inner = wm_env.PlanningAgentEnvironment(
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True), config=cfg,
        )
        j_pair = vmax.jit(
            lambda s: (
                vmax_metrics.compute_shared_metrics(
                    inner, s, need_comfort_reward=True, need_prev_progression=False,
                )[0],
                inner.metrics(s),
            ),
        )
        _BUG37_CACHE[env_mode] = (inner, j_pair, j_pair)
    _, j_pair, _ = _BUG37_CACHE[env_mode]
    st = _make_state(num_objects=4, num_timesteps=20, num_rg_points=32, num_path_points=30, timestep=12, seed=seed)
    t = np.arange(20, dtype=np.float32) * 0.1
    phi = 0.5 * t
    tr = st.sim_trajectory.replace(
        vel_x=st.sim_trajectory.vel_x.at[0].set(jnp.asarray(12.0 * np.cos(phi))),
        vel_y=st.sim_trajectory.vel_y.at[0].set(jnp.asarray(12.0 * np.sin(phi))),
        yaw=st.sim_trajectory.yaw.at[0].set(jnp.asarray(phi)),
    )
    st = st.replace(sim_trajectory=tr)
    with vmax.precision_mode(global_mode):
        shared_m, ref_m = j_pair(st)  # type: ignore[operator]
    for k in ref_m:
        np.testing.assert_allclose(
            np.asarray(shared_m[k].value), np.asarray(ref_m[k].value), rtol=1e-5, atol=1e-5, err_msg=k,
        )
        np.testing.assert_array_equal(np.asarray(shared_m[k].valid), np.asarray(ref_m[k].valid))


@pt.forall(
    trials=15,
    kind=pt.sampled_from(["mixed", "all_invalid", "aligned_only", "misaligned_only"]),
    seed=pt.integers(0, 10_000),
)
def test_bug_38_ddc_float32_and_x64_float64_parity(kind: str, seed: int):
    """[V_MAXFX-BUG-38] _is_ego_driving_into_oncoming_from_ego succeeds in float32 & float64 matching dual argmin."""
    rng = np.random.default_rng(seed)
    p_len = 24
    rg = _make_rg(p_len, seed=seed)
    if kind == "all_invalid":
        rg = rg.replace(valid=jnp.zeros((p_len,), jnp.bool_))
    elif kind == "aligned_only":
        rg = rg.replace(dir_x=jnp.ones((p_len,), jnp.float32), dir_y=jnp.zeros((p_len,), jnp.float32))
    elif kind == "misaligned_only":
        rg = rg.replace(dir_x=-jnp.ones((p_len,), jnp.float32), dir_y=jnp.zeros((p_len,), jnp.float32))

    ex, ey = float(rng.uniform(-5.0, 20.0)), float(rng.uniform(-2.0, 6.0))
    ez, eyaw = 0.0, float(rng.uniform(-0.3, 0.3))
    corners = wm_geom.corners_from_bbox(jnp.array([ex, ey, 4.5, 2.0, eyaw], jnp.float32))
    got = ddc_mod._is_ego_driving_into_oncoming_from_ego(corners, jnp.float32(ez), jnp.float32(eyaw), rg)
    assert got.shape == () and got.dtype == jnp.bool_

    # Independent reference using jnp.argmin.
    is_lc = ((rg.types == 1) | (rg.types == 2)) & rg.valid
    dot = rg.dir_x * math.cos(eyaw) + rg.dir_y * math.sin(eyaw)
    dz2 = ((rg.z - ez) * 2.0) ** 2
    dx = rg.x[None, :] - corners[:, 0:1]
    dy = rg.y[None, :] - corners[:, 1:2]
    sq = dx * dx + dy * dy + dz2[None, :]
    idx_al = jnp.argmin(jnp.where((is_lc & (dot >= 0))[None, :], sq, jnp.inf), axis=-1)
    idx_mi = jnp.argmin(jnp.where((is_lc & (dot < 0))[None, :], sq, jnp.inf), axis=-1)
    ref = ddc_mod._ddc_wrongway_from_indices(corners, rg, idx_al, idx_mi)
    assert bool(got) == bool(ref)


def test_bug_38_ddc_float64_subprocess():
    """[V_MAXFX-BUG-38] Subprocess check under JAX_ENABLE_X64=1 verifies float64 reduce init dtype parity."""
    code = """
import jax, jax.numpy as jnp, numpy as np
from waymax import datatypes as wm_dt
from waymax.utils import geometry as wm_geom
from vmax.simulator.metrics import driving_direction_compliance as ddc

assert jax.config.jax_enable_x64
rng = np.random.default_rng(7)
for trial in range(12):
    p = 16
    rg = wm_dt.RoadgraphPoints(
        x=jnp.asarray(rng.uniform(-10, 50, p), dtype=jnp.float64),
        y=jnp.asarray(rng.uniform(-5, 5, p), dtype=jnp.float64),
        z=jnp.zeros((p,), dtype=jnp.float64),
        dir_x=jnp.asarray(rng.choice([-1.0, 1.0], p), dtype=jnp.float64),
        dir_y=jnp.zeros((p,), dtype=jnp.float64),
        dir_z=jnp.zeros((p,), dtype=jnp.float64),
        ids=jnp.arange(p, dtype=jnp.int32),
        types=jnp.full((p,), 2, dtype=jnp.int32),
        valid=jnp.asarray(rng.choice([True, False], p), dtype=jnp.bool_),
    )
    corners = wm_geom.corners_from_bbox(jnp.array([5.0, 2.0, 4.5, 2.0, 0.0], dtype=jnp.float64))
    res = ddc._is_ego_driving_into_oncoming_from_ego(corners, jnp.float64(0.0), jnp.float64(0.0), rg)
    assert res.shape == () and res.dtype == jnp.bool_
print("X64_DDC_OK")
"""
    assert "X64_DDC_OK" in _run_py(code, extra_env={"JAX_ENABLE_X64": "1"})


@pt.forall(
    trials=30,
    v=pt.sampled_from([-1e9, 0.0, 0.5, 1.0, float("inf"), float("nan")]),
    idx=pt.sampled_from([0, 1, 5, 1000, 2_147_483_646]),
)
def test_bug_39_ddc_argmin_monoid_identity_law(v: float, idx: int):
    """[V_MAXFX-BUG-39] _argmin_2way and _argmin_2way_canon satisfy op(init, x) == x == op(x, init) for all (v, i)."""
    max_i32 = jnp.int32(jnp.iinfo(jnp.int32).max)
    init = (jnp.float32(jnp.inf), max_i32, jnp.float32(jnp.inf), max_i32)
    elem = (jnp.float32(v), jnp.int32(idx), jnp.float32(v), jnp.int32(idx))

    def _same(lhs, rhs):
        for a, b in zip(lhs, rhs, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    _same(ddc_mod._argmin_2way(init, elem), elem)
    _same(ddc_mod._argmin_2way(elem, init), elem)
    if not math.isnan(v):
        _same(ddc_mod._argmin_2way_canon(init, elem), elem)
        _same(ddc_mod._argmin_2way_canon(elem, init), elem)


@pt.forall(
    trials=30,
    va=pt.sampled_from([0.5, 1.0, float("inf"), float("nan")]),
    vb=pt.sampled_from([0.5, 1.0, float("inf"), float("nan")]),
    vc=pt.sampled_from([0.5, 1.0, float("inf"), float("nan")]),
    ia=pt.integers(0, 5),
    ib=pt.integers(0, 5),
    ic=pt.integers(0, 5),
    seed=pt.integers(0, 10_000),
)
def test_bug_40_ddc_argmin_associativity_and_nan_wins_parity(
    va: float, vb: float, vc: float, ia: int, ib: int, ic: int, seed: int,
):
    """[V_MAXFX-BUG-40] _argmin_2way is strictly associative on NaN/+inf/ties and matches jnp.argmin bit-exact."""
    a = (jnp.float32(va), jnp.int32(ia), jnp.float32(va), jnp.int32(ia))
    b = (jnp.float32(vb), jnp.int32(ib), jnp.float32(vb), jnp.int32(ib))
    c = (jnp.float32(vc), jnp.int32(ic), jnp.float32(vc), jnp.int32(ic))
    lhs = ddc_mod._argmin_2way(ddc_mod._argmin_2way(a, b), c)
    rhs = ddc_mod._argmin_2way(a, ddc_mod._argmin_2way(b, c))
    for x, y in zip(lhs, rhs, strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    rng = np.random.default_rng(seed)
    p = 20
    d = rng.uniform(0.0, 10.0, size=(4, p)).astype(np.float32)
    # Inject ties, +inf, and NaNs at boundary and interior indices.
    d[:, 0] = rng.choice([0.5, np.inf, np.nan], size=4).astype(np.float32)
    d[:, p // 2] = rng.choice([0.5, np.inf, np.nan], size=4).astype(np.float32)
    d[:, -1] = rng.choice([0.5, np.inf, np.nan], size=4).astype(np.float32)
    dj = jnp.asarray(d)
    idx_arr = jnp.broadcast_to(jnp.arange(p, dtype=jnp.int32)[None, :], (4, p))
    max_i32 = jnp.int32(jnp.iinfo(jnp.int32).max)
    init = (jnp.float32(jnp.inf), max_i32, jnp.float32(jnp.inf), max_i32)

    _, idx_raw, _, _ = jax.lax.reduce((dj, idx_arr, dj, idx_arr), init, ddc_mod._argmin_2way, dimensions=(1,))
    d_canon = jnp.where(jnp.isnan(dj), jnp.float32(-jnp.inf), dj)
    _, idx_can, _, _ = jax.lax.reduce(
        (d_canon, idx_arr, d_canon, idx_arr), init, ddc_mod._argmin_2way_canon, dimensions=(1,),
    )
    ref = jnp.argmin(dj, axis=-1).astype(jnp.int32)
    np.testing.assert_array_equal(np.asarray(idx_raw), np.asarray(ref))
    np.testing.assert_array_equal(np.asarray(idx_can), np.asarray(ref))


@jax.jit
def _bug57_fused_vs_ref(st2):
    rg = st2.roadgraph_points
    tr = st2.sim_trajectory
    ex, ey, ez, eyaw = tr.x[0, 5], tr.y[0, 5], tr.z[0, 5], tr.yaw[0, 5]
    corners = wm_geom.corners_from_bbox(jnp.array([ex, ey, tr.length[0, 5], tr.width[0, 5], eyaw]))
    with vmax.precision_mode("algo_exact"):
        lane_f, ww_f, off_f = ddc_mod._fused_roadgraph_scan_1d(
            ex, ey, ez, eyaw, corners, rg, need_lane_idx=True, need_ddc=True, need_offroad=True,
        )
        lane_ref = mutils.get_closest_lane_center_idx(jnp.array([ex, ey, ez]), rg)
        ww_ref = ddc_mod._is_ego_driving_into_oncoming_from_ego(corners, ez, eyaw, rg)
        off_ref = wm_metrics.OffroadMetric().compute_sdc(st2).value
    return lane_f, ww_f, off_f, lane_ref, ww_ref, off_ref


@pt.forall(
    trials=25,
    mode_case=pt.sampled_from(["normal", "nan_lane", "nan_edge", "no_edges", "all_invalid", "exact_ties"]),
    seed=pt.integers(0, 10_000),
)
def test_bug_57_fused_roadgraph_scan_1d_zero_ulp_parity(mode_case: str, seed: int):
    """[V_MAXFX-BUG-57] _fused_roadgraph_scan_1d matches standalone lane/DDC/Offroad bit-for-bit incl. NaNs & ties."""
    st = _make_state(num_objects=2, num_timesteps=12, num_rg_points=48, num_path_points=16, timestep=5, seed=seed)
    rg = st.roadgraph_points
    if mode_case == "nan_lane":
        rg = rg.replace(z=rg.z.at[2].set(jnp.nan))
    elif mode_case == "nan_edge":
        edge_idxs = np.flatnonzero(np.asarray(wm_dt.is_road_edge(rg.types)))
        rg = rg.replace(x=rg.x.at[int(edge_idxs[0])].set(jnp.nan))
    elif mode_case == "no_edges":
        rg = rg.replace(types=jnp.where(wm_dt.is_road_edge(rg.types), jnp.int32(1), rg.types))
    elif mode_case == "all_invalid":
        rg = rg.replace(valid=jnp.zeros_like(rg.valid))
    elif mode_case == "exact_ties":
        rg = rg.replace(x=jnp.zeros_like(rg.x), y=jnp.zeros_like(rg.y), z=jnp.zeros_like(rg.z))

    lane_f, ww_f, off_f, lane_ref, ww_ref, off_ref = _bug57_fused_vs_ref(st.replace(roadgraph_points=rg))
    np.testing.assert_array_equal(np.asarray(lane_f), np.asarray(lane_ref))
    np.testing.assert_array_equal(np.asarray(ww_f), np.asarray(ww_ref))
    np.testing.assert_array_equal(np.asarray(off_f), np.asarray(off_ref))


_BUG59_ENV: list[object] = []


@pt.forall(
    trials=16,
    no_sdc=pt.booleans(),
    overlap_slot0=pt.booleans(),
    sdc_slot=pt.integers(0, 4),
    seed=pt.integers(0, 10_000),
)
def test_bug_59_shared_kinematic_overlap_no_sdc_parity(
    no_sdc: bool, overlap_slot0: bool, sdc_slot: int, seed: int,
):
    """[V_MAXFX-BUG-59] Shared overlap matches standalone OverlapMetric 0-ULP even when is_sdc is all False."""
    st = _make_state(
        num_objects=5, num_timesteps=15, num_rg_points=32, num_path_points=16,
        sdc_idx=sdc_slot, timestep=10, seed=seed, no_sdc=no_sdc,
    )
    if overlap_slot0:
        tr = st.sim_trajectory
        tr = tr.replace(
            x=tr.x.at[1, 10].set(tr.x[0, 10]),
            y=tr.y.at[1, 10].set(tr.y[0, 10]),
            yaw=tr.yaw.at[1, 10].set(tr.yaw[0, 10]),
        )
        st = st.replace(sim_trajectory=tr)
    if not _BUG59_ENV:
        eval_env = make_env_for_evaluation(
            max_num_objects=5,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type=None,
        )
        inner = eval_env.env.env
        j_pair = jax.jit(
            lambda s: (vmax_metrics.compute_shared_metrics(inner, s)[0]["overlap"], inner.metrics(s)["overlap"]),
        )
        _BUG59_ENV.append(j_pair)
    sh_ov, ref_ov = _BUG59_ENV[0](st)  # type: ignore[operator]
    np.testing.assert_array_equal(np.asarray(sh_ov.value), np.asarray(ref_ov.value))
    np.testing.assert_array_equal(np.asarray(sh_ov.valid), np.asarray(ref_ov.valid))


_BUG62_CACHE: dict[tuple[str, bool], tuple[object, object]] = {}


@pt.forall(
    trials=12,
    pmode=pt.sampled_from(["algo_exact", "math_exact"]),
    legacy_sig=pt.booleans(),
    seed=pt.integers(0, 1000),
)
def test_bug_62_progression_metric_curr_pidx_compat(pmode: str, legacy_sig: bool, seed: int):
    """[V_MAXFX-BUG-62] _eval_shared_route_metrics_with_prev works with & without curr_pidx_per_path kwarg."""
    ck = (pmode, legacy_sig)
    if ck not in _BUG62_CACHE:
        class _LegacyProg(_wm_route_metrics.ProgressionMetric):
            def _compute_from_min_sq(
                self, simulator_state, sdc_x, sdc_y, sdc_valid, min_sq_per_path, sdc_start_end_xy=None,
            ):
                return super()._compute_from_min_sq(
                    simulator_state, sdc_x, sdc_y, sdc_valid, min_sq_per_path, sdc_start_end_xy=sdc_start_end_xy,
                )

        class _ModernProg(_wm_route_metrics.ProgressionMetric):
            def _compute_from_min_sq(
                self,
                simulator_state,
                sdc_x,
                sdc_y,
                sdc_valid,
                min_sq_per_path,
                sdc_start_end_xy=None,
                curr_pidx_per_path=None,
            ):
                del curr_pidx_per_path
                return super()._compute_from_min_sq(
                    simulator_state, sdc_x, sdc_y, sdc_valid, min_sq_per_path, sdc_start_end_xy=sdc_start_end_xy,
                )

        sub_prog = _LegacyProg() if legacy_sig else _ModernProg()
        ref_prog = _wm_route_metrics.ProgressionMetric()

        @jax.jit
        def _eval_pair(s):
            with (
                mock.patch.dict(_wm_metric_factory._METRICS_REGISTRY, {"sdc_progression": sub_prog}),
                vmax.precision_mode(pmode),
            ):
                out, prev_p = vmax_metrics._eval_shared_route_metrics_with_prev(
                    s, ["sdc_progression", "sdc_off_route", "sdc_wrongway"], need_prev_progression=True,
                )
                ref = ref_prog.compute(s)
            return out["sdc_progression"], prev_p, ref

        _BUG62_CACHE[ck] = (sub_prog, _eval_pair)

    sub_prog, eval_pair = _BUG62_CACHE[ck]
    vmax_metrics._supports_curr_pidx.cache_clear()
    assert vmax_metrics._supports_curr_pidx(type(sub_prog)) is (not legacy_sig)
    st = _make_state(num_objects=4, num_timesteps=15, num_rg_points=32, num_path_points=30, timestep=10, seed=seed)
    got_prog, prev_p, ref = eval_pair(st)  # type: ignore[operator]
    np.testing.assert_array_equal(np.asarray(got_prog.value), np.asarray(ref.value))
    np.testing.assert_array_equal(np.asarray(got_prog.valid), np.asarray(ref.valid))
    assert prev_p is not None and np.isfinite(float(prev_p))


@pt.forall(
    trials=10,
    seed=pt.integers(0, 10_000),
)
def test_bug_69_empty_and_all_invalid_roadgraph_sentinel_clamp(seed: int):
    """[V_MAXFX-BUG-69] P==0 rejects CUDA fused scan, and lax.reduce clamps INT_MAX sentinel back to 0."""
    rng = np.random.default_rng(seed)
    ego_x = jnp.float32(rng.uniform(-100.0, 100.0))
    ego_y = jnp.float32(rng.uniform(-100.0, 100.0))
    ego_z = jnp.float32(rng.uniform(-5.0, 5.0))
    ego_yaw = jnp.float32(rng.uniform(-math.pi, math.pi))
    ego_l = float(rng.uniform(3.0, 6.0))
    ego_w = float(rng.uniform(1.5, 2.5))
    corners = wm_geom.corners_from_bbox(jnp.array([ego_x, ego_y, ego_l, ego_w, ego_yaw], jnp.float32))

    for p_len in (0, 1, 8, 32):
        if p_len == 0:
            rg = wm_dt.RoadgraphPoints(
                x=jnp.zeros((0,), jnp.float32),
                y=jnp.zeros((0,), jnp.float32),
                z=jnp.zeros((0,), jnp.float32),
                dir_x=jnp.ones((0,), jnp.float32),
                dir_y=jnp.zeros((0,), jnp.float32),
                dir_z=jnp.zeros((0,), jnp.float32),
                ids=jnp.zeros((0,), jnp.int32),
                types=jnp.zeros((0,), jnp.int32),
                valid=jnp.zeros((0,), jnp.bool_),
            )
            with mock.patch.object(_ck, "can_use_cuda_ffi", return_value=True):
                assert ddc_mod._can_use_fused_rg_scan_cuda(ego_x, ego_y, ego_z, ego_yaw, corners, rg) is False
            lane_idx, _, _ = ddc_mod._fused_roadgraph_scan_1d(
                ego_x, ego_y, ego_z, ego_yaw,
                corners, rg, need_lane_idx=True, need_ddc=False, need_offroad=False,
            )
            assert int(lane_idx) == 0
        else:
            ang = rng.uniform(-math.pi, math.pi, size=(p_len,)).astype(np.float32)
            rg_x = rng.uniform(-100.0, 100.0, size=(p_len,)).astype(np.float32)
            rg_y = rng.uniform(-100.0, 100.0, size=(p_len,)).astype(np.float32)
            rg_z = rng.uniform(-5.0, 5.0, size=(p_len,)).astype(np.float32)
            if p_len >= 8:
                rg_x[0] = np.nan
            rg = wm_dt.RoadgraphPoints(
                x=jnp.asarray(rg_x),
                y=jnp.asarray(rg_y),
                z=jnp.asarray(rg_z),
                dir_x=jnp.asarray(np.cos(ang), jnp.float32),
                dir_y=jnp.asarray(np.sin(ang), jnp.float32),
                dir_z=jnp.zeros((p_len,), jnp.float32),
                ids=jnp.asarray(rng.integers(1, 50, size=(p_len,)), jnp.int32),
                types=jnp.asarray(rng.choice([2, 15, 6], size=(p_len,)), jnp.int32),
                valid=jnp.zeros((p_len,), jnp.bool_),
            )
            lane_idx, ww, off = ddc_mod._fused_roadgraph_scan_1d(
                ego_x, ego_y, ego_z, ego_yaw,
                corners, rg, need_lane_idx=True, need_ddc=True, need_offroad=True,
            )
            assert int(lane_idx) == 0
            assert ww.dtype == jnp.bool_ and off.dtype == jnp.float32
            ref_ww = ddc_mod._is_ego_driving_into_oncoming_from_ego(corners, ego_z, ego_yaw, rg)
            assert bool(ww) == bool(ref_ww)


@pt.forall(
    trials=25,
    mismatch=pt.sampled_from(["log_t_len", "log_n_obj", "tl_t_len", "tl_lane_ids_shape"]),
    delta=pt.integers(1, 5),
)
def test_bug_82_all14_cuda_shape_mismatch_guards(mismatch: str, delta: int):
    """[V_MAXFX-BUG-82] _can_use_all14_metrics_cuda rejects log_trajectory and log_traffic_light shape mismatches."""
    st = _make_state(num_objects=4, num_timesteps=20, num_rg_points=32, num_path_points=16, num_tl=3, timestep=10)
    make_env_for_evaluation(max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True))
    metrics_tuple = tuple(vmax_metrics._ALL14_METRIC_CLASSES.keys())

    if mismatch == "log_t_len":
        lt = jax.tree.map(lambda a: jnp.pad(a, [(0, 0), (0, delta)]), st.log_trajectory)
        bad = st.replace(log_trajectory=lt)
    elif mismatch == "log_n_obj":
        lt = jax.tree.map(lambda a: jnp.pad(a, [(0, delta), (0, 0)]), st.log_trajectory)
        bad = st.replace(log_trajectory=lt)
    elif mismatch == "tl_t_len":
        tl = jax.tree.map(lambda a: jnp.pad(a, [(0, 0), (0, delta)]), st.log_traffic_light)
        bad = st.replace(log_traffic_light=tl)
    else:
        tl = st.log_traffic_light.replace(lane_ids=jnp.pad(st.log_traffic_light.lane_ids, [(0, 0), (0, delta)]))
        bad = st.replace(log_traffic_light=tl)

    with vmax.precision_mode("algo_exact"), mock.patch.object(_ck, "can_use_cuda_ffi", return_value=True):
        ok_good, _ = vmax_metrics._can_use_all14_metrics_cuda(st, metrics_tuple, None)
        ok_bad, extra_bad = vmax_metrics._can_use_all14_metrics_cuda(bad, metrics_tuple, None)
    assert ok_good is True
    assert ok_bad is False and extra_bad == []


# ===========================================================================
# Group B: Overrides & Extractors (8 CPU-testable bugs)
# ===========================================================================


_BUG13_JIT = jax.jit(
    lambda rg, rp, ry: ov_rg.filter_box_roadgraph_points(
        rg, rp, ry, {"front": 15, "back": 15, "left": 15, "right": 15}, topk=20,
    ),
)
_BUG14_JIT = jax.jit(lambda paths, rp: ov_route.filter_sdc_paths(paths, rp, 8))


@pt.forall(
    trials=25,
    yaw=pt.floats(-math.pi, math.pi),
    large_id_base=pt.integers(2**25, 2**30 - 1000),
    seed=pt.integers(0, 10_000),
)
def test_bug_13_filter_box_roadgraph_no_resurrection_no_mutation_exact_int32(
    yaw: float, large_id_base: int, seed: int,
):
    """[V_MAXFX-BUG-13] filter_box_roadgraph_points preserves immutability, valid mask, and >2^24 int32 IDs."""
    rng = np.random.default_rng(seed)
    p_len = 64
    rg_x = rng.uniform(-30.0, 30.0, size=(1, p_len)).astype(np.float32)
    rg_y = rng.uniform(-30.0, 30.0, size=(1, p_len)).astype(np.float32)
    rg_valid = rng.choice([True, False], size=(1, p_len))
    rg_x[0, :4] = 0.0
    rg_y[0, :4] = 0.0
    rg_valid[0, :4] = False
    rg_x[0, 4:12] = rng.uniform(-2.0, 2.0, size=8).astype(np.float32)
    rg_y[0, 4:12] = rng.uniform(-2.0, 2.0, size=8).astype(np.float32)
    rg_valid[0, 4:12] = True
    rg_ids = (large_id_base + np.arange(p_len, dtype=np.int32))[None, :]
    rg_ids[0, 5] = -(large_id_base + 7)
    rg = wm_dt.RoadgraphPoints(
        x=jnp.asarray(rg_x), y=jnp.asarray(rg_y), z=jnp.zeros((1, p_len), jnp.float32),
        dir_x=jnp.ones((1, p_len), jnp.float32), dir_y=jnp.zeros((1, p_len), jnp.float32),
        dir_z=jnp.zeros((1, p_len), jnp.float32),
        ids=jnp.asarray(rg_ids), types=jnp.full((1, p_len), 2, jnp.int32),
        valid=jnp.asarray(rg_valid),
    )
    orig_valid_copy = np.asarray(rg.valid).copy()
    ref_pt = jnp.array([[0.0, 0.0]], jnp.float32)
    ref_yaw = jnp.array([yaw], jnp.float32)

    with vmax.precision_mode("math_exact"):
        out = _BUG13_JIT(rg, ref_pt, ref_yaw)
    np.testing.assert_array_equal(np.asarray(rg.valid), orig_valid_copy)
    assert out.ids.dtype == jnp.int32
    valid_out_ids = set(np.asarray(out.ids[0])[np.asarray(out.valid[0])].tolist())
    orig_valid_ids = set(rg_ids[0][rg_valid[0]].tolist())
    assert valid_out_ids.issubset(orig_valid_ids)
    for expected_id in rg_ids[0, 4:12].tolist():
        assert expected_id in valid_out_ids


@pt.forall(
    trials=25,
    offset_from_end=pt.integers(1, 8),
    large_id_base=pt.integers(2**25, 2**30 - 1000),
)
def test_bug_14_filter_sdc_paths_math_exact_oob_bool_and_int32(
    offset_from_end: int, large_id_base: int,
):
    """[V_MAXFX-BUG-14] math_exact filter_sdc_paths fills OOB with valid=False, ids=-1 (int32), exact >2^24 ids."""
    path_len = 32
    px = jnp.arange(path_len, dtype=jnp.float32)[None, :]
    py = jnp.zeros((1, path_len), jnp.float32)
    pids = (large_id_base + jnp.arange(path_len, dtype=jnp.int32))[None, :]
    paths = wm_dt.Paths(
        x=px, y=py, z=jnp.zeros_like(px), ids=pids,
        valid=jnp.ones((1, path_len), jnp.bool_),
        arc_length=px, on_route=jnp.array([[True]], jnp.bool_),
    )
    near_end = float(path_len - offset_from_end)
    ref_pt = jnp.array([[near_end, 0.0]], jnp.float32)
    with vmax.precision_mode("math_exact"):
        out = _BUG14_JIT(paths, ref_pt)
    assert out.valid.dtype == jnp.bool_
    assert out.ids.dtype == jnp.int32
    sdc_idx = round(near_end)
    in_bounds = max(0, path_len - (sdc_idx + 1))
    assert np.all(np.asarray(out.valid[0, :in_bounds]))
    assert not np.any(np.asarray(out.valid[0, in_bounds:]))
    assert np.all(np.asarray(out.ids[0, in_bounds:]) == -1)
    assert np.all(np.asarray(out.x[0, in_bounds:]) == -1.0)
    if in_bounds > 0:
        expected_ids = np.arange(sdc_idx + 1, sdc_idx + 1 + in_bounds, dtype=np.int32) + large_id_base
        np.testing.assert_array_equal(np.asarray(out.ids[0, :in_bounds]), expected_ids)


_BUG15_CACHE: list[object] = []


@pt.forall(
    trials=20,
    with_paths=pt.booleans(),
    dx=pt.floats(-50.0, 50.0),
    dy=pt.floats(-50.0, 50.0),
    yaw=pt.floats(-math.pi, math.pi),
)
def test_bug_15_transform_observation_none_and_non_none_sdc_paths(
    with_paths: bool, dx: float, dy: float, yaw: float,
):
    """[V_MAXFX-BUG-15] transform_observation handles both sdc_paths=None and non-None without UnboundLocalError."""
    if not _BUG15_CACHE:
        st = _make_state(num_objects=4, num_timesteps=15, num_rg_points=32, num_path_points=300, timestep=10)
        obs_with = ov_obs.sdc_observation_from_state(st, obs_num_steps=3, roadgraph_top_k=16)
        obs_none = obs_with.replace(sdc_paths=None)
        j_tr = jax.jit(ov_obs.transform_observation)
        _BUG15_CACHE.append((obs_with, obs_none, j_tr))
    obs_with, obs_none, j_tr = _BUG15_CACHE[0]  # type: ignore[misc]
    obs = obs_with if with_paths else obs_none
    pose2d = ov_obs.ObjectPose2D.from_center_and_yaw(
        xy=jnp.array([[dx, dy]], jnp.float32),
        yaw=jnp.array([yaw], jnp.float32),
        valid=jnp.array([True], jnp.bool_),
    )
    out = j_tr(obs, pose2d)
    if with_paths:
        assert out.sdc_paths is not None
        assert out.sdc_paths.x.shape == obs.sdc_paths.x.shape
    else:
        assert out.sdc_paths is None


_BUG16_CACHE: dict[tuple[bool, bool, int, str], tuple[object, ...]] = {}


@pt.forall(
    trials=3,
    seed=pt.integers(0, 1000),
)
def test_bug_16_vec_extractor_immutability_and_direct_parity(seed: int):
    """[V_MAXFX-BUG-16] _build_roadgraph_features never mutates input; direct extract_features matches legacy."""
    presets = [
        (True, True, 2, "algo_exact"),
        (True, False, 1, "math_exact"),
        (False, True, 2, "math_exact"),
        (False, False, 1, "algo_exact"),
    ]
    for cfg_idx, ck in enumerate(presets):
        use_box, use_types, interval, pmode = ck
        if ck not in _BUG16_CACHE:
            rg_cfg: dict[str, object] = {
                "features": ["waypoints", "direction", "types", "valid"],
                "roadgraph_top_k": 16,
                "interval": interval,
                "max_meters": 50,
            }
            if use_box:
                rg_cfg["meters_box"] = {"front": 10, "back": 10, "left": 5, "right": 5}
            if use_types:
                rg_cfg["element_types"] = [2, 15]

            fe = vec_extractor.VecFeaturesExtractor(
                obs_past_num_steps=3,
                objects_config={
                    "features": ["waypoints", "velocity", "yaw", "size", "valid"],
                    "num_closest_objects": 2,
                },
                roadgraphs_config=rg_cfg,
                traffic_lights_config={"features": ["waypoints", "state", "valid"], "num_closest_traffic_lights": 2},
                path_target_config={"features": ["waypoints"], "num_points": 4, "points_gap": 3},
            )

            class _SubFE(vec_extractor.VecFeaturesExtractor):
                pass

            sub_fe = _SubFE(
                obs_past_num_steps=3,
                objects_config=fe._objects_config,
                roadgraphs_config=rg_cfg,
                traffic_lights_config=fe._traffic_light_config,
                path_target_config=fe._path_target_config,
            )
            with vmax.precision_mode(pmode):
                @jax.jit
                def _run_all(s):
                    sdc_obs = fe._get_sdc_observation(s)
                    orig_v = sdc_obs.roadgraph_static_points.valid
                    _ = fe._build_roadgraph_features(sdc_obs)
                    after_v = sdc_obs.roadgraph_static_points.valid
                    return (
                        sdc_obs.roadgraph_static_points.num_points,
                        orig_v,
                        after_v,
                        fe.extract_features(s),
                        sub_fe.extract_features(s),
                    )

                _BUG16_CACHE[ck] = (fe, _run_all)
        fe, run_all = _BUG16_CACHE[ck]
        n_rg = max(fe._roadgraph_top_k_prefilter + 20, 2020 if not use_box else 220)  # type: ignore[attr-defined]
        st = _make_state(
            num_objects=4, num_timesteps=15, num_rg_points=n_rg, num_path_points=300, timestep=10, seed=seed + cfg_idx,
        )

        with vmax.precision_mode(pmode):
            num_pts, orig_v, after_v, direct_out, legacy_out = run_all(st)  # type: ignore[operator]
        assert int(num_pts) == fe._roadgraph_top_k_prefilter  # type: ignore[attr-defined]
        np.testing.assert_array_equal(np.asarray(after_v), np.asarray(orig_v))
        for a, b in zip(direct_out, legacy_out, strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-6)


@pt.forall(trials=1, order_seed=pt.integers(0, 1000), max_shrinks=0)
def test_bug_22_cold_imports_without_matplotlib_pyplot(order_seed: int):
    """[V_MAXFX-BUG-22] Cold importing all 5 mpl.axes.Axes modules succeeds without prior matplotlib.pyplot import."""
    from concurrent.futures import ThreadPoolExecutor

    mods = [
        "vmax.simulator.features.extractor.abstract_extractor",
        "vmax.simulator.features.extractor.gt_extractor",
        "vmax.simulator.features.extractor.vec_extractor",
        "vmax.simulator.overrides.visualization.utils",
        "vmax.simulator.overrides.visualization.viz",
    ]
    rng = np.random.default_rng(order_seed)
    chosen = [str(m) for m in rng.permutation(mods)]

    def _cold(mod_name: str) -> str:
        return _run_py(f"import importlib; importlib.import_module({str(mod_name)!r}); print('COLD_IMPORT_OK')")

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(_cold, chosen))
    assert all("COLD_IMPORT_OK" in r for r in results)


_BUG43_CACHE: dict[str, tuple[object, object]] = {}


@pt.forall(
    trials=18,
    mask_dtype=pt.sampled_from(["bool", "float32", "int32"]),
    l_pts=pt.sampled_from([299, 300]),
    all_false=pt.booleans(),
    pmode=pt.sampled_from(["algo_exact", "math_exact"]),
    seed=pt.integers(0, 1000),
)
def test_bug_43_target_features_direct_non_bool_masks(
    mask_dtype: str, l_pts: int, all_false: bool, pmode: str, seed: int,
):
    """[V_MAXFX-BUG-43] _build_target_features_direct accepts bool/float32/int32 masks & matches legacy bit-exact."""
    st = _make_state(
        num_objects=4, num_timesteps=15, num_rg_points=64, num_paths=2, num_path_points=l_pts, timestep=10, seed=seed,
    )
    dtype = {"bool": jnp.bool_, "float32": jnp.float32, "int32": jnp.int32}[mask_dtype]
    sp = st.sdc_paths
    if all_false:
        sp = sp.replace(valid=jnp.zeros_like(sp.valid, dtype=dtype), on_route=jnp.zeros_like(sp.on_route, dtype=dtype))
    else:
        sp = sp.replace(valid=sp.valid.astype(dtype), on_route=sp.on_route.astype(dtype))
    st = st.replace(sdc_paths=sp)

    if pmode not in _BUG43_CACHE:
        fe = vec_extractor.VecFeaturesExtractor(
            obs_past_num_steps=3,
            objects_config={"features": ["waypoints", "valid"], "num_closest_objects": 2},
            roadgraphs_config={"features": ["waypoints", "valid"], "roadgraph_top_k": 16, "max_meters": 50},
            traffic_lights_config={"features": ["waypoints", "valid"], "num_closest_traffic_lights": 2},
            path_target_config={"features": ["waypoints"], "num_points": 6, "points_gap": 4},
        )
        with vmax.precision_mode(pmode):
            j_dir = jax.jit(lambda s, p: fe._build_target_features_direct(s, p, sdc_i=0).data)
            j_leg = jax.jit(lambda s: fe._build_target_features(fe._get_sdc_observation(s, roadgraph_top_k=32)).data)
        _BUG43_CACHE[pmode] = (j_dir, j_leg)
    j_dir, j_leg = _BUG43_CACHE[pmode]

    pose2d = ov_obs.ObjectPose2D.from_center_and_yaw(
        xy=jnp.array([st.sim_trajectory.x[0, 10], st.sim_trajectory.y[0, 10]], jnp.float32),
        yaw=st.sim_trajectory.yaw[0, 10],
        valid=jnp.bool_(not all_false),
    ).replace(valid=jnp.asarray(not all_false, dtype=dtype))
    with vmax.precision_mode(pmode):
        direct_data = j_dir(st, pose2d)  # type: ignore[operator]
        if mask_dtype == "bool" and not all_false:
            legacy_data = j_leg(st)  # type: ignore[operator]
            np.testing.assert_allclose(np.asarray(direct_data), np.asarray(legacy_data), rtol=0, atol=1e-6)
    assert direct_data.shape == (6, 2)
    assert np.all(np.isfinite(np.asarray(direct_data)))


_BUG49_CACHE: dict[int, object] = {}


@pt.forall(
    trials=25,
    num_pts=pt.sampled_from([0, 1, 64, 128, 256]),
    over=pt.sampled_from([-10, 0, 1, 50]),
)
def test_bug_49_filter_box_roadgraph_topk_guard(num_pts: int, over: int):
    """[V_MAXFX-BUG-49] filter_box_roadgraph_points raises NotImplementedError iff topk > roadgraph.num_points."""
    topk = max(1, num_pts + over)
    rg = _make_rg(num_pts) if num_pts > 0 else wm_dt.RoadgraphPoints(
        x=jnp.zeros((0,), jnp.float32), y=jnp.zeros((0,), jnp.float32), z=jnp.zeros((0,), jnp.float32),
        dir_x=jnp.zeros((0,), jnp.float32), dir_y=jnp.zeros((0,), jnp.float32), dir_z=jnp.zeros((0,), jnp.float32),
        ids=jnp.zeros((0,), jnp.int32), types=jnp.zeros((0,), jnp.int32), valid=jnp.zeros((0,), jnp.bool_),
    )
    rg_1 = jax.tree.map(lambda a: a[None, ...], rg)
    ref_pt = jnp.zeros((1, 2), jnp.float32)
    ref_yaw = jnp.zeros((1,), jnp.float32)
    box = {"front": 20, "back": 20, "left": 20, "right": 20}
    if topk > num_pts:
        with pytest.raises(NotImplementedError):
            ov_rg.filter_box_roadgraph_points(rg_1, ref_pt, ref_yaw, box, topk=topk)
    else:
        if topk not in _BUG49_CACHE:
            _BUG49_CACHE[topk] = jax.jit(
                lambda r, p, y, k=topk: ov_rg.filter_box_roadgraph_points(r, p, y, box, topk=k),
            )
        out = _BUG49_CACHE[topk](rg_1, ref_pt, ref_yaw)  # type: ignore[operator]
        assert out.num_points == topk


_BUG50_CACHE: dict[tuple[bool, int, int, str], object] = {}


@pt.forall(
    trials=16,
    use_types=pt.booleans(),
    interval=pt.sampled_from([1, 2]),
    top_k=pt.sampled_from([20, 100]),
    rg_n=pt.sampled_from([15, 40, 80]),
    pmode=pt.sampled_from(["algo_exact", "math_exact"]),
)
def test_bug_50_box_mode_prefilter_guard_and_clamped_boundary(
    use_types: bool, interval: int, top_k: int, rg_n: int, pmode: str,
):
    """[V_MAXFX-BUG-50] BOX-mode VecFeaturesExtractor raises NotImplementedError iff prefilter_k > rg.num_points."""
    ck = (use_types, interval, top_k, pmode)
    if ck not in _BUG50_CACHE:
        rg_cfg: dict[str, object] = {
            "features": ["waypoints", "valid"],
            "roadgraph_top_k": top_k,
            "interval": interval,
            "meters_box": {"front": 5, "back": 5, "left": 4, "right": 4},
        }
        if use_types:
            rg_cfg["element_types"] = [2, 15]
        fe = vec_extractor.VecFeaturesExtractor(
            obs_past_num_steps=2,
            objects_config={"features": ["waypoints", "valid"], "num_closest_objects": 2},
            roadgraphs_config=rg_cfg,
            traffic_lights_config={"features": ["waypoints", "valid"], "num_closest_traffic_lights": 2},
            path_target_config={"features": ["waypoints"], "num_points": 4, "points_gap": 3},
        )
        with vmax.precision_mode(pmode):
            _BUG50_CACHE[ck] = (fe, jax.jit(fe.extract_features))
    fe, j_ext = _BUG50_CACHE[ck]  # type: ignore[misc]
    prefilter_k = min(top_k, 80) if (not use_types and interval == 1) else 80
    st = _make_state(num_objects=4, num_timesteps=15, num_rg_points=rg_n, num_path_points=300, timestep=10)
    with vmax.precision_mode(pmode):
        if prefilter_k > rg_n:
            with pytest.raises(NotImplementedError):
                fe.extract_features(st)
        else:
            out = j_ext(st)
            assert out[2].shape[0] == min(top_k, prefilter_k)


# ===========================================================================
# Group C: Wrappers, SimFactory, Gym, Visualization (11 CPU-testable bugs)
# ===========================================================================


_BUG17_CACHE: dict[str, tuple[object, ...]] = {}


@pt.forall(
    trials=12,
    lat_dist=pt.floats(0.0, 9.0, special=(0.5, 1.8, 2.04, 2.06, 3.0, 4.9, 5.5)),
    accel=pt.floats(-0.3, 0.3),
    seed=pt.integers(0, 1000),
)
def test_bug_17_off_route_reward_uses_vmax_thresholds(lat_dist: float, accel: float, seed: int):
    """[V_MAXFX-BUG-17] BraxWrapper.step off_route reward matches RewardLinearWrapper & uses V-Max 2.05m/1.225m."""
    st = _make_state(
        num_objects=4, num_timesteps=15, num_rg_points=32, num_paths=2, num_path_points=300, timestep=10, seed=seed,
    )
    # Place road edges wide at y=-15 / y=+15 so offroad==0.0 across all lat_dist in [0, 9] m.
    rg = st.roadgraph_points
    is_edge = wm_dt.is_road_edge(rg.types)
    rg = rg.replace(y=jnp.where(is_edge, jnp.where(rg.y < 0.0, jnp.float32(-15.0), jnp.float32(15.0)), rg.y))

    t_arr = jnp.arange(15, dtype=jnp.float32) * 0.1
    # Update BOTH log_trajectory and sim_trajectory so brax_env.reset preserves lat_dist and yaw=0 keeps y constant.
    tr = st.log_trajectory.replace(
        x=st.log_trajectory.x.at[0].set(20.0 + 5.0 * t_arr),
        y=st.log_trajectory.y.at[0].set(jnp.float32(lat_dist)),
        vel_x=st.log_trajectory.vel_x.at[0].set(jnp.float32(5.0)),
        vel_y=st.log_trajectory.vel_y.at[0].set(jnp.float32(0.0)),
        yaw=st.log_trajectory.yaw.at[0].set(jnp.float32(0.0)),
    )
    sp_abs = st.sdc_paths.replace(y=st.sdc_paths.y.at[0].set(0.0).at[1].set(30.0))
    syn_abs = st.replace(sim_trajectory=tr, log_trajectory=tr, roadgraph_points=rg, sdc_paths=sp_abs)
    # Relative-threshold scenario: off-route path at y=2.0 so lat_dist in (1.65, 2.0) triggers V-Max 1.225m (< 2.0m).
    sp_rel = st.sdc_paths.replace(y=st.sdc_paths.y.at[0].set(0.0).at[1].set(2.0))
    syn_rel = syn_abs.replace(sdc_paths=sp_rel)
    act_vec = jnp.array([accel, 0.0], dtype=jnp.float32)

    for pmode in ("algo_exact", "math_exact"):
        if pmode not in _BUG17_CACHE:
            _ensure_vmax_metrics()
            cfg = wm_config.EnvironmentConfig(
                max_num_objects=4,
                metrics=wm_config.MetricsConfig(metrics_to_run=("offroad", "overlap", "sdc_off_route")),
                precision_mode=pmode,
            )
            base_env = wm_env.PlanningAgentEnvironment(
                dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True), config=cfg,
            )
            rew_env = wrappers.RewardLinearWrapper(base_env, reward_config={"offroad": -1.0, "off_route": -1.0})
            brax_env = wrappers.BraxWrapper(rew_env, termination_keys=("offroad", "overlap"))
            with vmax.precision_mode(pmode):
                j_off = jax.jit(reward_mod._compute_off_route_reward)
                j_wm_off = jax.jit(lambda s: wm_metrics.OffRouteMetric().compute(s).value)

                @jax.jit
                def _step_and_rew(s, a_vec):
                    tr0 = brax_env.reset(s, jax.random.PRNGKey(0))
                    act = wm_dt.Action(data=a_vec, valid=jnp.ones((1,), jnp.bool_))
                    tr1 = brax_env.step(tr0, act)
                    return tr1.reward, brax_env.env.reward(tr1.state, act), tr1.state

            _BUG17_CACHE[pmode] = (j_off, j_wm_off, _step_and_rew)

        j_off, j_wm_off, step_and_rew = _BUG17_CACHE[pmode]
        with vmax.precision_mode(pmode):
            r_step, r_standalone, next_st = step_and_rew(syn_abs, act_vec)  # type: ignore[operator]
            assert abs(float(next_st.sim_trajectory.y[0, 11]) - float(np.float32(lat_dist))) < 1e-4
            np.testing.assert_allclose(float(r_step), float(r_standalone), atol=1e-5)
            if 2.1 < lat_dist < 4.9:
                assert float(j_off(next_st)) == 1.0, f"Expected V-Max off-route penalty at d={lat_dist}m"
                assert float(j_wm_off(next_st)) == 0.0, f"Expected Waymax on-route at d={lat_dist}m"
                np.testing.assert_allclose(float(r_step), -1.0, atol=1e-5)
            elif lat_dist < 1.9:
                np.testing.assert_allclose(float(r_step), 0.0, atol=1e-5)
            elif lat_dist > 5.2:
                np.testing.assert_allclose(float(r_step), -1.0, atol=1e-5)

            if 1.65 < lat_dist < 1.95:
                r_rel, r_rel_ref, next_rel = step_and_rew(syn_rel, act_vec)  # type: ignore[operator]
                assert float(j_off(next_rel)) == 1.0
                assert float(j_wm_off(next_rel)) == 0.0
                np.testing.assert_allclose(float(r_rel), -1.0, atol=1e-5)
                np.testing.assert_allclose(float(r_rel), float(r_rel_ref), atol=1e-5)


@pt.forall(
    trials=10,
    order=pt.lists(pt.sampled_from(["base", "train", "eval", "multi"]), min_size=3, max_size=6),
)
def test_bug_18_idempotent_metric_registration_in_sim_factory(order: list[str]):
    """[V_MAXFX-BUG-18] Repeated calls to V-Max env factories in arbitrary order never raise duplicate metric error."""
    dyn = wm_dyn.InvertibleBicycleModel(normalize_actions=True)
    for kind in order:
        if kind == "base":
            e = make_env(max_num_objects=4, dynamics_model=dyn)
        elif kind == "train":
            e = make_env_for_training(max_num_objects=4, dynamics_model=dyn, observation_type=None)
        elif kind == "eval":
            e = make_env_for_evaluation(max_num_objects=4, dynamics_model=dyn, observation_type=None)
        else:
            e = sim_factory.make_multi_agent_env_for_evaluation(max_num_objects=4, dynamics_model=dyn)
        assert e is not None


_BUG19_CACHE: dict[str, object] = {}


@pt.forall(
    trials=4,
    global_mode=pt.sampled_from(["algo_exact", "math_exact"]),
    local_mode=pt.sampled_from(["algo_exact", "math_exact"]),
)
def test_bug_19_local_precision_mode_propagation(global_mode: str, local_mode: str):
    """[V_MAXFX-BUG-19] Local precision_mode=M evaluated under global!=M matches global=M across wrappers."""
    st = _make_state(num_objects=4, num_timesteps=18, num_rg_points=32, num_path_points=300, timestep=10)
    t = np.arange(18, dtype=np.float32) * 0.1
    tr = st.sim_trajectory.replace(
        vel_x=st.sim_trajectory.vel_x.at[0].set(jnp.asarray(12.0 * np.cos(0.5 * t))),
        vel_y=st.sim_trajectory.vel_y.at[0].set(jnp.asarray(12.0 * np.sin(0.5 * t))),
        yaw=st.sim_trajectory.yaw.at[0].set(jnp.asarray(0.5 * t)),
    )
    st = st.replace(sim_trajectory=tr, log_trajectory=tr)
    act = wm_dt.Action(data=jnp.zeros((2,), jnp.float32), valid=jnp.ones((1,), jnp.bool_))

    if local_mode not in _BUG19_CACHE:
        _ensure_vmax_metrics()
        cfg = wm_config.EnvironmentConfig(
            max_num_objects=4,
            metrics=wm_config.MetricsConfig(metrics_to_run=("comfort", "offroad", "overlap")),
            precision_mode=local_mode,
        )
        base_env = wm_env.PlanningAgentEnvironment(
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True), config=cfg,
        )
        obs_env = sim_factory._add_observation_wrapper(base_env, "vec", _OBS_CFG)
        rew_env = wrappers.RewardLinearWrapper(obs_env, reward_config={"offroad": -1.0, "overlap": -1.0})
        env_local = wrappers.BraxWrapper(rew_env, termination_keys=("offroad", "overlap"))

        @vmax.jit
        def _run_once(s, a):
            tr0 = env_local.reset(s, jax.random.PRNGKey(0))
            return env_local.step(tr0, a)

        _BUG19_CACHE[local_mode] = _run_once

    run_once = _BUG19_CACHE[local_mode]
    with vmax.precision_mode(global_mode):
        tr1_l = run_once(st, act)  # type: ignore[operator]
    with vmax.precision_mode(local_mode):
        tr1_r = run_once(st, act)  # type: ignore[operator]

    np.testing.assert_allclose(np.asarray(tr1_l.observation), np.asarray(tr1_r.observation), atol=1e-6)
    np.testing.assert_allclose(np.asarray(tr1_l.reward), np.asarray(tr1_r.reward), atol=1e-6)
    for k in tr1_r.metrics:
        np.testing.assert_allclose(np.asarray(tr1_l.metrics[k]), np.asarray(tr1_r.metrics[k]), atol=1e-6)


@pt.forall(
    trials=5,
    rows=pt.integers(2, 5),
    cols=pt.integers(2, 5),
    seed=pt.integers(0, 10_000),
)
def test_bug_21_viz_img_from_fig2_and_heatmap_contrast(rows: int, cols: int, seed: int):
    """[V_MAXFX-BUG-21] img_from_fig2 works on Matplotlib >=3.10; heatmap contrast (dark/white) & rects are exact."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    accel = jnp.linspace(-1.0, 1.0, cols)
    steer = jnp.linspace(-0.5, 0.5, rows)
    hi_x, hi_y = float(accel[cols // 2]), float(steer[rows // 2])
    orig_img = vmax_viz.img_from_fig2

    for grid_kind in ("normal", "constant", "with_nan", "wide_range"):
        if grid_kind == "constant":
            vals = np.full((rows, cols), float(rng.uniform(-5.0, 5.0)), dtype=np.float32)
        elif grid_kind == "wide_range":
            vals = np.linspace(-100.0, 100.0, rows * cols, dtype=np.float32).reshape(rows, cols)
        else:
            vals = rng.uniform(-5.0, 5.0, size=(rows, cols)).astype(np.float32)
            if grid_kind == "with_nan":
                vals[0, 0] = np.nan
                vals[-1, -1] = np.inf
                # Ensure at least two distinct finite values so bright & dark cells both appear.
                vals[0, 1] = -10.0
                vals[1, 0] = 10.0

        captured: list[tuple[list[tuple[str, str]], list[tuple[float, float]], list[str]]] = []

        def _spy_img(fig, _vals=vals):
            ax = fig.axes[0]
            im = ax.images[0]
            texts = [(t.get_text(), str(t.get_color())) for t in ax.texts]
            rects = [(float(p.get_x()), float(p.get_y())) for p in ax.patches if hasattr(p, "get_x")]
            expected_colors: list[str] = []
            for r in range(_vals.shape[0]):
                for c in range(_vals.shape[1]):
                    v = _vals[r, c]
                    if np.isfinite(v):
                        rgb = np.asarray(im.cmap(im.norm(v))[:3], dtype=np.float64)
                        lin = np.where(rgb <= 0.03928, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
                        lum = float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])
                        expected_colors.append(".15" if lum > 0.408 else "white")
                    else:
                        expected_colors.append("white")
            captured.append((texts, rects, expected_colors))
            return orig_img(fig)

        with mock.patch.object(vmax_viz, "img_from_fig2", side_effect=_spy_img):
            img = vmax_viz.plot_heatmap_q_values(vals.ravel(), accel, steer, [(hi_x, hi_y)], grid_size=(rows, cols))
        assert isinstance(img, np.ndarray) and img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
        assert img.flags.c_contiguous
        texts, rects, exp_colors = captured[0]
        got_colors = [c for _, c in texts]
        assert len(texts) == rows * cols
        assert got_colors == exp_colors, f"Contrast mismatch on {grid_kind}: {got_colors} != {exp_colors}"
        if grid_kind in ("wide_range", "normal", "with_nan"):
            assert ".15" in got_colors, f"Expected dark text '.15' on high-luminance cell ({grid_kind})"
            assert "white" in got_colors, f"Expected white text on low-luminance/non-finite cell ({grid_kind})"
        if grid_kind == "with_nan":
            assert texts[0][1] == "white" and texts[-1][1] == "white"
            assert texts[cols][1] == ".15"  # cell (1, 0) has max finite value 10.0
        assert rects == [(float(cols // 2) - 0.5, float(rows // 2) - 0.5)]
    plt.close("all")


_BUG35_CACHE: dict[str, object] = {}


@pt.forall(
    trials=12,
    wrap_kind=pt.sampled_from(["raw_planning", "obs_wrapped", "reward_wrapped", "custom_3arg"]),
    seed=pt.integers(0, 1000),
)
def test_bug_35_brax_wrapper_step_direct_planning_env(wrap_kind: str, seed: int):
    """[V_MAXFX-BUG-35] BraxWrapper.step works directly over PlanningAgentEnvironment and 3-arg reward_from_metrics."""
    if wrap_kind not in _BUG35_CACHE:
        env_cfg = wm_config.EnvironmentConfig(
            max_num_objects=4,
            metrics=wm_config.MetricsConfig(metrics_to_run=("offroad", "overlap", "log_divergence")),
        )
        base = wm_env.PlanningAgentEnvironment(
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            config=env_cfg,
        )

        class _Custom3ArgEnv:
            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def reward_from_metrics(self, state, action, metrics):
                del state, action
                return -metrics["offroad"].value - metrics["overlap"].value

            def reward(self, state, action):
                return self.reward_from_metrics(state, action, self._inner.metrics(state))

        if wrap_kind == "raw_planning":
            target: object = base
        elif wrap_kind == "obs_wrapped":
            target = sim_factory._add_observation_wrapper(base, "vec", _OBS_CFG)
        elif wrap_kind == "reward_wrapped":
            target = wrappers.RewardLinearWrapper(base, reward_config={"offroad": -1.0, "overlap": -1.0})
        else:
            target = _Custom3ArgEnv(base)

        brax_env = wrappers.BraxWrapper(target, termination_keys=("offroad", "overlap"))

        @jax.jit
        def _run(s):
            tr0 = brax_env.reset(s, jax.random.PRNGKey(0))
            act = wm_dt.Action(data=jnp.zeros((2,), jnp.float32), valid=jnp.ones((1,), jnp.bool_))
            tr1 = brax_env.step(tr0, act)
            return tr1.reward, target.reward(tr1.state, act)  # type: ignore[attr-defined]

        _BUG35_CACHE[wrap_kind] = _run

    st = _make_state(num_objects=4, num_timesteps=15, num_rg_points=64, num_path_points=300, timestep=10, seed=seed)
    got_rew, expected_rew = _BUG35_CACHE[wrap_kind](st)  # type: ignore[operator]
    np.testing.assert_allclose(float(got_rew), float(expected_rew), atol=1e-5)


_BUG60_CACHE: list[object] = []


@pt.forall(
    trials=8,
    steer0=pt.floats(-1.0, 1.0, special=(-0.9, 0.0, 0.9)),
    steer1=pt.floats(-1.0, 1.0, special=(-0.9, 0.0, 0.9)),
    seed=pt.integers(0, 1000),
    max_shrinks=8,
)
def test_bug_60_autoreset_lax_cond_parity(steer0: float, steer1: float, seed: int):
    """[V_MAXFX-BUG-60] AutoResetWrapper lax.cond reset matches unconditional reset 0-ULP on partial-done batches."""
    s0 = _make_state(num_objects=4, num_timesteps=20, num_rg_points=64, num_path_points=300, timestep=0, seed=seed)
    s1 = _make_state(num_objects=4, num_timesteps=20, num_rg_points=64, num_path_points=300, timestep=0, seed=seed + 1)
    s1_off = s1.replace(roadgraph_points=s1.roadgraph_points.replace(y=s1.roadgraph_points.y + 30.0))
    row0 = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), s0, s1)
    row1 = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), s1_off, s0)
    sc_buf = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), row0, row1)

    if not _BUG60_CACHE:
        _ensure_vmax_metrics()
        cfg = wm_config.EnvironmentConfig(
            max_num_objects=4,
            metrics=wm_config.MetricsConfig(metrics_to_run=("offroad", "overlap")),
        )
        base_t = wm_env.PlanningAgentEnvironment(
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True), config=cfg,
        )
        rew_t = wrappers.RewardLinearWrapper(base_t, reward_config={"offroad": -1.0, "overlap": -1.0})
        train_env = wrappers.AutoResetWrapper(wrappers.VmapWrapper(wrappers.BraxWrapper(rew_t, ("offroad", "overlap"))))

        @jax.jit
        def _run_both(buf_in, keys_in, act_in):
            tr0 = train_env.init_and_reset(buf_in, keys_in)
            inner = train_env.env
            buf_reset = train_env._scenario_buffer
            tot = train_env._total_scenarios

            def _cond_body(tr, _):
                nt = train_env.step(tr, act_in)
                return nt, (nt.done, nt.reward, nt.info["scenario_id"], nt.state.sim_trajectory.x)

            def _ref_body(tr, _):
                tr.info["rewards"] = tr.info["rewards"] * (1 - tr.done)
                tr.info["steps"] = tr.info["steps"] * (1 - tr.done)
                nt = inner.step(tr, act_in)
                sid = (nt.info["scenario_id"] + nt.done) % tot
                nt.info["scenario_id"] = sid
                next_buf = jax.vmap(
                    lambda b, i: jax.tree.map(lambda x: jax.lax.dynamic_index_in_dim(x, i, axis=0, keepdims=False), b),
                )(buf_reset.state, sid)
                upd_s = jax.tree.map(
                    lambda r, c: jnp.where(nt.done.reshape((-1,) + (1,) * (r.ndim - 1)), r, c),
                    next_buf,
                    nt.state,
                )
                out = nt.replace(state=upd_s, observation=upd_s)
                return out, (out.done, out.reward, out.info["scenario_id"], out.state.sim_trajectory.x)

            _, res_c = jax.lax.scan(_cond_body, tr0, None, length=4)
            _, res_r = jax.lax.scan(_ref_body, tr0, None, length=4)
            return res_c, res_r

        _BUG60_CACHE.append(_run_both)

    keys = jax.random.split(jax.random.PRNGKey(seed), (2, 2))
    act = wm_dt.Action(data=jnp.array([[0.2, steer0], [0.2, steer1]], jnp.float32), valid=jnp.ones((2, 1), jnp.bool_))
    res_c, res_r = _BUG60_CACHE[0](sc_buf, keys, act)  # type: ignore[operator]
    for a, b in zip(res_c, res_r, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pt.forall(trials=1, seed=pt.integers(0, 1000), max_shrinks=0)
def test_bug_103_standalone_make_gym_env_fresh_process(seed: int):
    """[V_MAXFX-BUG-103] Standalone make_gym_env in a fresh process registers all V-Max metrics idempotently."""
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(seed)
    combos = [
        (None, "linear", int(rng.choice([4, 8]))),
        ("none", "custom", int(rng.choice([4, 8]))),
    ]

    def _run_one(cfg: tuple[str | None, str, int]) -> str:
        obs_type, rew_type, max_obj = cfg
        code = f"""
import itertools, jax.numpy as jnp
from waymax import datatypes as wm_dt, dynamics as wm_dyn, metrics as wm_metrics
from vmax.simulator import make_gym_env, metrics as vm_metrics

def _tiny_state(n={max_obj}):
    z = jnp.zeros((n, 15), jnp.float32)
    tr = wm_dt.Trajectory(x=z, y=z, z=z, vel_x=z, vel_y=z, yaw=z,
        length=jnp.full((n, 15), 4.5, jnp.float32), width=jnp.full((n, 15), 2.0, jnp.float32),
        height=jnp.full((n, 15), 1.6, jnp.float32), valid=jnp.ones((n, 15), jnp.bool_),
        timestamp_micros=jnp.zeros((n, 15), jnp.int32))
    is_sdc = jnp.arange(n) == 0
    meta = wm_dt.ObjectMetadata(ids=jnp.arange(n, dtype=jnp.int32), object_types=jnp.ones((n,), jnp.int32),
        is_sdc=is_sdc, is_modeled=jnp.ones((n,), jnp.bool_), is_valid=jnp.ones((n,), jnp.bool_),
        objects_of_interest=jnp.zeros((n,), jnp.bool_), is_controlled=is_sdc)
    rg = wm_dt.RoadgraphPoints(
        x=jnp.zeros((8,), jnp.float32), y=jnp.zeros((8,), jnp.float32), z=jnp.zeros((8,), jnp.float32),
        dir_x=jnp.ones((8,), jnp.float32), dir_y=jnp.zeros((8,), jnp.float32), dir_z=jnp.zeros((8,), jnp.float32),
        ids=jnp.ones((8,), jnp.int32), types=jnp.full((8,), 2, jnp.int32), valid=jnp.ones((8,), jnp.bool_))
    sp = wm_dt.Paths(
        x=jnp.zeros((1, 8), jnp.float32), y=jnp.zeros((1, 8), jnp.float32), z=jnp.zeros((1, 8), jnp.float32),
        ids=jnp.ones((1, 8), jnp.int32), valid=jnp.ones((1, 8), jnp.bool_), arc_length=jnp.zeros((1, 8), jnp.float32),
        on_route=jnp.ones((1, 1), jnp.bool_))
    tl = wm_dt.TrafficLights(
        x=jnp.zeros((2, 15), jnp.float32), y=jnp.zeros((2, 15), jnp.float32), z=jnp.zeros((2, 15), jnp.float32),
        state=jnp.full((2, 15), 6, jnp.int32), lane_ids=jnp.ones((2, 15), jnp.int32),
        valid=jnp.ones((2, 15), jnp.bool_))
    return wm_dt.SimulatorState(sim_trajectory=tr, log_trajectory=tr, log_traffic_light=tl,
        object_metadata=meta, timestep=jnp.int32(0), roadgraph_points=rg, sdc_paths=sp)

env = make_gym_env(
    max_num_objects={max_obj},
    dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
    observation_type={obs_type!r},
    reward_type={rew_type!r},
    reward_config={{"offroad": -1.0, "overlap": -1.0}},
    data_generator=itertools.repeat(_tiny_state()),
)
reg = set(wm_metrics.get_metric_names())
assert set(vm_metrics._VMAX_METRICS_REGISTRY.keys()).issubset(reg)
obs, _ = env.reset()
assert obs is not None
print("FRESH_GYM_OK")
"""
        return _run_py(code)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outs = list(pool.map(_run_one, combos))
    assert all("FRESH_GYM_OK" in o for o in outs)


_BUG104_GYM_CACHE: list[object] = []


@pt.forall(
    trials=10,
    obs_type=pt.sampled_from([None, "none", "None", " NONE ", "  none  "]),
    obs_cfg=pt.sampled_from([None, {}]),
)
def test_bug_104_observation_type_none_leaves_env_unwrapped(obs_type: str | None, obs_cfg: dict | None):
    """[V_MAXFX-BUG-104] observation_type=None/'none' leaves env unwrapped and sets Gym observation_space=None."""
    st = _make_state(num_objects=4, num_timesteps=15, num_rg_points=32, num_path_points=30, timestep=0)
    dyn = wm_dyn.InvertibleBicycleModel(normalize_actions=True)
    raw = make_env(max_num_objects=4, dynamics_model=dyn)
    after = sim_factory._add_observation_wrapper(raw, obs_type, obs_cfg)
    assert after is raw

    gym_env = make_gym_env(
        max_num_objects=4,
        dynamics_model=dyn,
        observation_type=obs_type,
        observation_config=obs_cfg,
        data_generator=itertools.repeat(st),
    )
    assert gym_env.observation_space is None
    if not _BUG104_GYM_CACHE:
        _BUG104_GYM_CACHE.append(gym_env)
    cached_gym = _BUG104_GYM_CACHE[0]
    obs0, _ = cached_gym.reset()  # type: ignore[attr-defined]
    assert isinstance(obs0, wm_dt.SimulatorState)
    obs1, _, _, _, _ = cached_gym.step(np.zeros((2,), dtype=np.float32))  # type: ignore[attr-defined]
    assert isinstance(obs1, wm_dt.SimulatorState)


@pt.forall(
    trials=16,
    layers=pt.lists(pt.sampled_from(["obs", "pass", "rew_override"]), min_size=1, max_size=4),
    rew_kind=pt.sampled_from(["linear", "custom"]),
)
def test_bug_105_find_reward_config_arbitrary_wrapper_stack(layers: list[str], rew_kind: str):
    """[V_MAXFX-BUG-105] _find_reward_config walks pass-through wrappers and stops at custom reward() overrides."""
    base = make_env(max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True))
    cfg = {"offroad": -1.0, "comfort": 0.5}
    env: object = (
        wrappers.RewardLinearWrapper(base, cfg) if rew_kind == "linear" else wrappers.RewardCustomWrapper(base)
    )

    class _CustomRewardWrapper(Wrapper):
        def reward(self, state, action):
            del state, action
            return jnp.float32(0.0)

    has_override = False
    for layer in layers:
        if layer == "obs":
            env = sim_factory._add_observation_wrapper(env, "vec", _OBS_CFG)
        elif layer == "pass":
            env = Wrapper(env)
        else:
            env = _CustomRewardWrapper(env)
            has_override = True

    found = brax_mod._find_reward_config(env)
    if has_override or rew_kind == "custom":
        assert found is None
    else:
        assert found == cfg


_BUG106_JIT_ID = jax.jit(lambda x: x)
_BUG106_ENV_CACHE: dict[str | None, tuple[object, object]] = {}


@pt.forall(
    trials=6,
    obs_type=pt.sampled_from([None, "vec"]),
    seed=pt.integers(0, 1000),
)
def test_bug_106_env_transition_dedup_equality_mapping_and_autoreset(obs_type: str | None, seed: int):
    """[V_MAXFX-BUG-106] EnvTransition equality, 7-field Mapping contract, and obs is state preservation."""
    st = _make_state(num_objects=4, num_timesteps=15, num_rg_points=32, num_path_points=300, timestep=10, seed=seed)
    tr_alias = brax_mod.EnvTransition(
        state=st, observation=st, reward=jnp.float32(1.0), done=jnp.bool_(False), flag=jnp.bool_(True),
    )
    tr_copy = brax_mod.EnvTransition(
        state=st,
        observation=jax.tree.map(jnp.copy, st),
        reward=jnp.float32(1.0),
        done=jnp.bool_(False),
        flag=jnp.bool_(True),
    )
    assert tr_alias == tr_copy
    assert tr_alias != {"not": "transition"}
    assert tuple(tr_alias.keys()) == brax_mod._PUBLIC_TRANSITION_FIELDS
    assert len(tr_alias) == 7
    with pytest.raises(KeyError):
        _ = tr_alias["unknown_field"]

    tr_jitted = _BUG106_JIT_ID(tr_alias)
    assert tr_jitted.observation is tr_jitted.state

    st0 = st.replace(timestep=jnp.int32(0))
    sc_buf = jax.tree.map(lambda a: jnp.broadcast_to(a[None, None, ...], (2, 2, *a.shape)), st0)
    if obs_type not in _BUG106_ENV_CACHE:
        _ensure_vmax_metrics()
        cfg = wm_config.EnvironmentConfig(
            max_num_objects=4,
            metrics=wm_config.MetricsConfig(metrics_to_run=("offroad", "overlap")),
        )
        base_t = wm_env.PlanningAgentEnvironment(
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True), config=cfg,
        )
        inner: object = base_t
        if obs_type == "vec":
            inner = sim_factory._add_observation_wrapper(inner, "vec", _OBS_CFG)
        inner = wrappers.RewardLinearWrapper(inner, reward_config={"offroad": -1.0, "overlap": -1.0})
        train_env = wrappers.AutoResetWrapper(wrappers.VmapWrapper(wrappers.BraxWrapper(inner, ("offroad", "overlap"))))
        tr0_init = train_env.init_and_reset(sc_buf, jax.random.split(jax.random.PRNGKey(0), (2, 2)))
        _BUG106_ENV_CACHE[obs_type] = (tr0_init, jax.jit(train_env.step))
    tr0, j_step = _BUG106_ENV_CACHE[obs_type]
    act = wm_dt.Action(
        data=jnp.full((2, 2), jnp.float32((seed % 5 - 2) * 0.05)),
        valid=jnp.ones((2, 1), jnp.bool_),
    )
    tr1 = j_step(tr0, act)  # type: ignore[operator]
    if obs_type is None:
        assert tr0.observation is tr0.state  # type: ignore[attr-defined]
        assert tr1.observation is tr1.state
    else:
        assert isinstance(tr1.observation, jax.Array)


def _make_overridden_gym_cls(override_method: str, called: dict[str, bool]) -> type[gym_mod.GymWrapper]:
    class _SubGym(gym_mod.GymWrapper):
        pass

    if override_method == "none":
        return _SubGym

    def _make_hook(name: str):
        def _hook(self, *args, **kwargs):
            called["flag"] = True
            res = getattr(super(_SubGym, self), name)(*args, **kwargs)
            return (res + jnp.float32(3.0)) if name == "reward" else res

        return _hook

    setattr(_SubGym, override_method, _make_hook(override_method))
    return _SubGym


_BUG107_CACHE: dict[str, object] = {}


def _make_valid_dummy_grid_cache(st: wm_dt.SimulatorState) -> tuple[jax.Array, ...]:
    t_dim = int(st.sim_trajectory.x.shape[1])
    p_dim = int(st.roadgraph_points.x.shape[0])
    m_paths, l_pts = int(st.sdc_paths.x.shape[0]), int(st.sdc_paths.x.shape[1])
    c_ch = (l_pts + 31) // 32
    return (
        jnp.zeros((p_dim, 4), jnp.float32),
        jnp.zeros((p_dim, 2), jnp.float32),
        jnp.zeros((3, 1027), jnp.int32),
        jnp.zeros((1026,), jnp.uint8),
        jnp.zeros((3, 32), jnp.uint32),
        jnp.zeros((2,), jnp.float32),
        jnp.zeros((4,), jnp.int32),
        jnp.float32(0.0),
        jnp.zeros((t_dim,), jnp.float32),
        jnp.zeros((m_paths,), jnp.float32),
        jnp.zeros((m_paths,), jnp.float32),
        jnp.zeros((m_paths,), jnp.int32),
        jnp.zeros((2, m_paths, c_ch, 4), jnp.float32),
    )


@pt.forall(
    trials=4,
    accel=pt.floats(-0.2, 0.2),
    steer=pt.floats(-0.1, 0.1),
    seed=pt.integers(0, 1000),
)
def test_bug_107_gym_wrapper_fusion_subclass_grid_validation_and_ad(accel: float, steer: float, seed: int):
    """[V_MAXFX-BUG-107] Fused vs unfused GymWrapper, overrides, grid rejection, -1 wrap, & AD."""
    st = _make_state(num_objects=4, num_timesteps=20, num_rg_points=64, num_path_points=300, timestep=0, seed=seed)
    if "base" not in _BUG107_CACHE:
        _ensure_vmax_metrics()
        cfg = wm_config.EnvironmentConfig(
            max_num_objects=4,
            metrics=wm_config.MetricsConfig(metrics_to_run=("offroad", "overlap", "log_divergence")),
        )
        base_env = wm_env.PlanningAgentEnvironment(
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True), config=cfg,
        )
        stateless = wrappers.RewardLinearWrapper(
            sim_factory._add_observation_wrapper(base_env, "vec", _OBS_CFG),
            reward_config={"offroad": -1.0, "overlap": -1.0},
        )
        cell: list[object] = [st]
        g_fused = gym_mod.GymWrapper(
            stateless, iter(lambda: cell[0], None), termination_keys=("offroad", "overlap"),
        )
        j_metrics = jax.jit(
            lambda s: {k: v.value for k, v in vmax_metrics.compute_shared_metrics(base_env, s)[0].items()},
        )

        def _loss(dx, s):
            st_p = s.replace(sim_trajectory=s.sim_trajectory.replace(x=s.sim_trajectory.x + dx))
            return vmax_metrics.compute_shared_metrics(base_env, st_p)[0]["log_divergence"].value

        j_grad = jax.jit(jax.grad(_loss))
        _BUG107_CACHE["base"] = (base_env, stateless, cell, g_fused, j_metrics, j_grad)
    base_env, stateless, cell, g_fused, j_metrics, j_grad = _BUG107_CACHE["base"]  # type: ignore[misc]
    cell[0] = st
    assert g_fused._use_fused_step is True

    act = np.array([accel, steer], dtype=np.float32)
    o_fused, _ = g_fused.reset()
    s_fused = g_fused.step(act)

    # 1. All 5 subclass overrides disable fusion, invoke override, and match fused GymWrapper (unfused vs fused parity).
    for override_method in ("observe", "reward", "termination", "truncation", "metrics"):
        if override_method not in _BUG107_CACHE:
            called = {"flag": False}
            sub_cls = _make_overridden_gym_cls(override_method, called)
            g_sub = sub_cls(stateless, iter(lambda: cell[0], None), termination_keys=("offroad", "overlap"))
            _BUG107_CACHE[override_method] = (g_sub, called)
        g_sub, called = _BUG107_CACHE[override_method]  # type: ignore[misc]
        called["flag"] = False
        assert g_sub._use_fused_step is False

        o_sub, _ = g_sub.reset()
        np.testing.assert_allclose(np.asarray(o_sub), np.asarray(o_fused), atol=1e-6)
        s_sub = g_sub.step(act)
        assert called["flag"] is True, f"Override {override_method} was bypassed"
        np.testing.assert_allclose(np.asarray(s_sub[0]), np.asarray(s_fused[0]), atol=1e-6)
        if override_method == "reward":
            np.testing.assert_allclose(float(s_sub[1]), float(s_fused[1]) + 3.0, atol=1e-5)
        else:
            np.testing.assert_allclose(float(s_sub[1]), float(s_fused[1]), atol=1e-6)
        assert int(s_sub[2]) == int(s_fused[2])
        assert bool(s_sub[3]) == bool(s_fused[3])
        for mk in s_fused[4]:
            np.testing.assert_allclose(float(s_sub[4][mk]), float(s_fused[4][mk]), atol=1e-6)

    # 2. Grid cache validation (positive & all 3 negative cases) + rg_prior / return_max_rg_sq grid rejection.
    st_t10 = st.replace(timestep=jnp.int32(10))
    valid_gc = _make_valid_dummy_grid_cache(st_t10)
    bad_gc_map = {
        "short_tuple": valid_gc[:5],
        "bad_shape": (jnp.zeros((10, 4), jnp.float32), *valid_gc[1:]),
        "bad_dtype": (jnp.zeros((64, 4), jnp.int32), *valid_gc[1:]),
    }
    dummy_23 = tuple(jnp.bool_(False) if i in (1, 3, 6, 8, 10, 15) else jnp.float32(0.0) for i in range(23))
    rg = st_t10.roadgraph_points
    rg_prior = (rg.dir_x, rg.dir_y, rg.valid)
    with mock.patch.object(_ck, "can_use_cuda_ffi", return_value=True):
        assert vmax_metrics._grid_cache_valid_for_state(st_t10, valid_gc) is True
        for bad_k, bad_gc in bad_gc_map.items():
            assert vmax_metrics._grid_cache_valid_for_state(st_t10, bad_gc) is False, bad_k
        with (
            mock.patch.object(_ck, "all14_metrics_grid_cuda", return_value=dummy_23) as m_grid,
            mock.patch.object(_ck, "all14_metrics_algo_cuda", return_value=dummy_23) as m_algo,
        ):
            vmax_metrics._compute_all14_metrics_cuda(
                st_t10, ("offroad", "overlap", "log_divergence"),
                rg_prior=None, need_comfort_reward=False, need_prev_progression=False,
                return_max_rg_sq=False, grid_cache=valid_gc,
            )
            assert m_grid.call_count == 1 and m_algo.call_count == 0
            m_grid.reset_mock()
            m_algo.reset_mock()
            vmax_metrics._compute_all14_metrics_cuda(
                st_t10, ("offroad", "overlap", "log_divergence"),
                rg_prior=rg_prior, need_comfort_reward=False, need_prev_progression=False,
                return_max_rg_sq=False, grid_cache=valid_gc,
            )
            assert m_grid.call_count == 0 and m_algo.call_count == 1
            m_grid.reset_mock()
            m_algo.reset_mock()
            vmax_metrics._compute_all14_metrics_cuda(
                st_t10, ("offroad", "overlap", "log_divergence"),
                rg_prior=None, need_comfort_reward=False, need_prev_progression=False,
                return_max_rg_sq=True, grid_cache=valid_gc,
            )
            assert m_grid.call_count == 0 and m_algo.call_count == 1

    with vmax.precision_mode("math_exact"):
        assert brax_mod._try_build_grid_cache(stateless, st_t10, "math_exact") is None

    # 3. Negative timestep=-1 wraps to T-1 (distinct from t=0) and matches t=T-1 bit-for-bit; AD grad is finite.
    st_wrap = st.replace(
        sim_trajectory=st.sim_trajectory.replace(x=st.sim_trajectory.x.at[0, 19].add(jnp.float32(3.5))),
    )
    m_neg = j_metrics(st_wrap.replace(timestep=jnp.int32(-1)))  # type: ignore[operator]
    m_last = j_metrics(st_wrap.replace(timestep=jnp.int32(19)))  # type: ignore[operator]
    m_zero = j_metrics(st_wrap.replace(timestep=jnp.int32(0)))  # type: ignore[operator]
    assert float(m_last["log_divergence"]) != float(m_zero["log_divergence"])
    for mk in m_last:
        np.testing.assert_array_equal(np.asarray(m_neg[mk]), np.asarray(m_last[mk]))
    assert np.isfinite(float(j_grad(jnp.float32(0.05), st_t10)))


# ===========================================================================
# Group D: Mode, Networks, Distributions, Gradient, Pipeline, PDM, BC (14 bugs)
# ===========================================================================


@pt.forall(
    trials=15,
    seq=pt.lists(
        pt.tuples(pt.sampled_from(["algo_exact", "math_exact"]), pt.sampled_from(["float32", "bfloat16"])),
        min_size=3,
        max_size=6,
    ),
)
def test_bug_20_mode_dtype_jit_isolation_bound_method_and_viz_overlap_reuse(seq: list[tuple[str, str]]):
    """[V_MAXFX-BUG-20] @vmax.jit isolates (mode, dtype) caches, strips 'self', and reuses _OVERLAP_FN."""
    @vmax.jit
    def _mode_fn(x):
        dt = vmax.get_compute_dtype()
        bias = jnp.asarray(10.0 if vmax.is_math_exact() else 1.0, dtype=dt)
        return x.astype(dt) + bias

    class _BoundObj:
        def __init__(self, scale: float):
            self.scale = scale

        @vmax.jit(static_argnames=("self", "extra"))
        def run(self, x, extra: int = 1):
            dt = vmax.get_compute_dtype()
            return x.astype(dt) * jnp.asarray(self.scale + extra, dtype=dt)

    obj = _BoundObj(2.0)
    x0 = jnp.array([1.0, 2.0], jnp.float32)
    seen_keys: set[tuple[str, str]] = set()
    for pmode, cdtype in seq:
        seen_keys.add((pmode, cdtype))
        with vmax.precision_mode(pmode), vmax.compute_dtype(cdtype):
            out = _mode_fn(x0)
            exp_dt = jnp.bfloat16 if cdtype == "bfloat16" else jnp.float32
            assert out.dtype == exp_dt
            expected_bias = 10.0 if pmode == "math_exact" else 1.0
            np.testing.assert_allclose(np.asarray(out, np.float32), np.array([1.0, 2.0]) + expected_bias, atol=0.1)
            bout = obj.run(x0, extra=3)
            assert bout.dtype == exp_dt
            np.testing.assert_allclose(np.asarray(bout, np.float32), np.array([5.0, 10.0]), atol=0.1)
    assert len(_mode_fn._compiled_by_key) == len(seen_keys)

    # _OVERLAP_FN is hoisted and reused across repeated _plot_bounding_boxes calls (no per-frame jit leak).
    import matplotlib.pyplot as plt

    before_keys = len(ov_viz._OVERLAP_FN._compiled_by_key)
    fig, ax = plt.subplots()
    for _ in range(3):
        traj = np.zeros((3, 5, 5), dtype=np.float32)
        traj[:, :, 2] = 4.0
        traj[:, :, 3] = 2.0
        ov_viz._plot_bounding_boxes(
            ax, traj, 2, np.array([True, False, False]), np.array([1, 1, 2]), np.ones((3, 5), bool),
        )
    plt.close(fig)
    assert len(ov_viz._OVERLAP_FN._compiled_by_key) <= before_keys + 1


_BUG23_JIT = jax.jit(attention_utils.nearest_neighbors_jax, static_argnums=(2,))


@pt.forall(
    trials=30,
    k=pt.sampled_from([1, 2, 4]),
    seed=pt.integers(0, 10_000),
)
def test_bug_23_nearest_neighbors_jax_masked_no_nan(k: int, seed: int):
    """[V_MAXFX-BUG-23] nearest_neighbors_jax with mask_y avoids inf*False NaNs and returns exact k valid nearest."""
    n_q, n_ref, dim = 8, 16, 4
    rng = np.random.default_rng(seed)
    x = rng.uniform(-10.0, 10.0, size=(n_q, dim)).astype(np.float32)
    y = rng.uniform(-10.0, 10.0, size=(n_ref, dim)).astype(np.float32)
    y[0] = x[0]
    n_valid = int(rng.integers(k, n_ref + 1))
    mask = np.zeros((n_ref,), dtype=np.bool_)
    mask[rng.choice(n_ref, size=n_valid, replace=False)] = True

    idxs = np.asarray(_BUG23_JIT(jnp.asarray(x), jnp.asarray(y), k, jnp.asarray(mask)))
    assert idxs.shape == (n_q, k)
    assert np.all(mask[idxs])

    d2 = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    d2_masked = np.where(mask[None, :], d2, np.inf)
    got_d2 = np.sort(np.take_along_axis(d2_masked, idxs, axis=-1), axis=-1)
    ref_d2 = np.sort(d2_masked, axis=-1)[:, :k]
    np.testing.assert_allclose(got_d2, ref_d2, rtol=1e-5, atol=1e-5)


@pt.forall(
    trials=30,
    alpha=pt.sampled_from([0.3, 0.7, 1.0, 1.5, 4.0]),
    beta=pt.sampled_from([0.4, 0.8, 1.0, 2.0, 5.0]),
    x_val=pt.floats(
        -1.0,
        2.0,
        special=(-1.0, -1e-6, 0.0, 1e-6, 0.25, 0.5, 1.0 - 1e-6, 1.0, 1.0 + 1e-6, 2.0),
    ),
)
def test_bug_24_beta_log_prob_boundaries_and_oob_nan(alpha: float, beta: float, x_val: float):
    """[V_MAXFX-BUG-24] Pure-JAX Beta.log_prob handles x<0/x>1 -> NaN, alpha/beta==1 boundaries, and matches SciPy."""
    dist = distributions.Beta(jnp.float32(alpha), jnp.float32(beta))
    got = float(dist.log_prob(jnp.float32(x_val)))
    xf = float(np.float32(x_val))
    if xf < 0.0 or xf > 1.0:
        assert math.isnan(got), f"Expected NaN out-of-bounds for x={xf}, got {got}"
    elif xf == 0.0:
        if alpha == 1.0 and beta == 1.0:
            np.testing.assert_allclose(got, 0.0, atol=1e-5)
        elif alpha == 1.0:
            np.testing.assert_allclose(got, float(scipy_stats.beta.logpdf(0.0, alpha, beta)), atol=1e-4)
        elif alpha > 1.0:
            assert got == float("-inf")
        else:
            assert got == float("inf")
    elif xf == 1.0:
        if alpha == 1.0 and beta == 1.0:
            np.testing.assert_allclose(got, 0.0, atol=1e-5)
        elif beta == 1.0:
            np.testing.assert_allclose(got, float(scipy_stats.beta.logpdf(1.0, alpha, beta)), atol=1e-4)
        elif beta > 1.0:
            assert got == float("-inf")
        else:
            assert got == float("inf")
    else:
        ref = float(scipy_stats.beta.logpdf(xf, alpha, beta))
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


_BUG25_CACHE: dict[str, object] = {}


def _make_wayformer_unflatten(n_rg: int = 8):
    sizes = [1 * 2 * 2, 2 * 2 * 2, n_rg * 2, 1 * 2 * 2, 2 * 2]
    obs_dim = sum(sizes)

    def _unflatten(obs: jax.Array):
        bs = obs.shape[0]
        parts, off = [], 0
        for sz in sizes:
            parts.append(obs[:, off : off + sz])
            off += sz
        masks = (
            jnp.ones((bs, 1, 2), jnp.bool_),
            (jnp.arange(2)[None, :, None] < 1) & jnp.ones((bs, 2, 2), jnp.bool_),
            (jnp.arange(n_rg)[None, :] < max(1, n_rg - 2)) & jnp.ones((bs, n_rg), jnp.bool_),
            jnp.ones((bs, 1, 2), jnp.bool_),
        )
        return (
            parts[0].reshape(bs, 1, 2, 2),
            parts[1].reshape(bs, 2, 2, 2),
            parts[2].reshape(bs, n_rg, 2),
            parts[3].reshape(bs, 1, 2, 2),
            parts[4].reshape(bs, 2, 2),
        ), masks

    return _unflatten, obs_dim


def _randomize_rezero_scales(variables: dict, key: jax.Array) -> dict:
    return jax.tree.map_with_path(
        lambda p, leaf: (
            jax.random.uniform(key, leaf.shape, minval=0.2, maxval=0.8, dtype=leaf.dtype)
            if any(getattr(k, "key", None) == "scale" for k in p)
            else leaf
        ),
        variables,
    )


@pt.forall(
    trials=6,
    seed=pt.integers(0, 1000),
)
def test_bug_25_wayformer_bf16_dtype_softmax_f32_and_attention_mask_parity(seed: int):
    """[V_MAXFX-BUG-25] WayformerEncoder across all 3 fusions: FP32 params/heads, BF16 f32 softmax, fast/ref parity."""
    if "base" not in _BUG25_CACHE:
        attn = wayformer.WayformerAttention(depth=2, num_latents=4, num_heads=2, head_features=4, ff_mult=1)
        layer = attention_utils.AttentionLayer(heads=2, head_features=4, dropout=0.0)
        j_attn_init = jax.jit(attn.init)
        with vmax.compute_dtype("bfloat16"):
            j_attn_bf16 = jax.jit(attn.apply)
        j_layer_init = jax.jit(lambda k, q, c, mk, mq: layer.init(k, q, c, mask_k=mk, mask_q=mq, deterministic=True))

        @jax.jit
        def _layer_pair(v_att, q_in, c_in, mk, mq):
            y_got = layer.apply(v_att, q_in, c_in, mask_k=mk, mask_q=mq, deterministic=True)
            p = v_att["params"]
            q = jnp.dot(q_in, p["Dense_0"]["kernel"]).reshape(2, 4, 2, 4)
            k = jnp.dot(c_in, p["Dense_1"]["kernel"]).reshape(2, 6, 2, 4)
            v = jnp.dot(c_in, p["Dense_2"]["kernel"]).reshape(2, 6, 2, 4)
            sim = jnp.einsum("b i h d, b j h d -> b i j h", q, k) * jnp.asarray(4**-0.5, jnp.float32)
            big_neg = jnp.finfo(jnp.float32).min
            sim = jnp.where(mk[:, None, :, None], sim, big_neg)
            sim = jnp.where(mq[:, :, None, None], sim, big_neg)
            out = jnp.einsum("b i j h, b j h d -> b i h d", jax.nn.softmax(sim, axis=-2), v).reshape(2, 4, 8)
            y_ref = jnp.dot(out, p["Dense_3"]["kernel"]) + p["Dense_3"]["bias"]
            return y_got, y_ref

        _BUG25_CACHE["base"] = (j_attn_init, j_attn_bf16, j_layer_init, _layer_pair, [False])

    j_attn_init, j_attn_bf16, j_layer_init, layer_pair, hlo_done = _BUG25_CACHE["base"]  # type: ignore[misc]
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(seed), 4)
    x_f32 = jax.random.normal(k1, (2, 6, 8), dtype=jnp.float32)
    mask = jnp.arange(6)[None, :] < jnp.array([[5], [3]])
    with vmax.compute_dtype("float32"):
        variables = _randomize_rezero_scales(j_attn_init(k2, x_f32, mask), k3)
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(variables))
    with vmax.compute_dtype("bfloat16"):
        y_bf16 = j_attn_bf16(variables, x_f32, mask)
        assert y_bf16.dtype == jnp.bfloat16
        if not hlo_done[0]:
            hlo = j_attn_bf16.lower(variables, x_f32, mask).as_text()
            exp_lines = [ln for ln in hlo.splitlines() if "exponential" in ln]
            assert exp_lines and all("bf16" not in ln and "f32" in ln for ln in exp_lines)
            hlo_done[0] = True

    # WayformerEncoder + PolicyNetwork (final MLP head) across ALL 3 fusion types.
    for fusion_type in ("early", "late", "hierarchical"):
        ck = f"enc_{fusion_type}"
        if ck not in _BUG25_CACHE:
            unflat, obs_dim = _make_wayformer_unflatten(n_rg=6)
            enc = wayformer.WayformerEncoder(
                unflatten_fn=unflat,
                embedding_layer_sizes=(4,),
                attention_depth=2,
                dk=4,
                num_latents=3,
                latent_num_heads=2,
                latent_head_features=4,
                ff_mult=1,
                fusion_type=fusion_type,
            )
            pol = network_factory.PolicyNetwork(
                encoder_layer=enc,
                fully_connected_layer=decoders.MLP(layer_sizes=(6, 4)),
                output_size=2,
            )
            with vmax.compute_dtype("float32"):
                j_enc_init_f32 = jax.jit(enc.init)
                j_pol_init = jax.jit(pol.init)

                @jax.jit
                def _enc_pair_f32(v, x, _e=enc):
                    with jax.default_matmul_precision("highest"):
                        yr, _ = _e.apply(v, x, capture_intermediates=True)
                        yf = _e.apply(v, x)
                        gr = jax.grad(lambda p: jnp.mean(_e.apply(p, x, capture_intermediates=True)[0] ** 2))(v)
                        gf = jax.grad(lambda p: jnp.mean(_e.apply(p, x) ** 2))(v)
                        return yr, yf, gr, gf

            with vmax.compute_dtype("bfloat16"):
                j_enc_init_bf16 = jax.jit(enc.init)
                j_enc_fast_bf16 = jax.jit(enc.apply)
                j_enc_ref_bf16 = jax.jit(lambda v, x, _e=enc: _e.apply(v, x, capture_intermediates=True)[0])
                j_pol_bf16 = jax.jit(pol.apply)

            _BUG25_CACHE[ck] = (
                obs_dim, j_enc_init_f32, j_enc_init_bf16, _enc_pair_f32,
                j_enc_fast_bf16, j_enc_ref_bf16, j_pol_init, j_pol_bf16, [False],
            )

        (
            obs_dim, j_enc_init_f32, j_enc_init_bf16, enc_pair_f32,
            j_enc_fast_bf16, j_enc_ref_bf16, j_pol_init, j_pol_bf16, enc_hlo_done,
        ) = _BUG25_CACHE[ck]  # type: ignore[misc]
        obs = jax.random.normal(k4, (2, obs_dim), dtype=jnp.float32)

        with vmax.compute_dtype("bfloat16"):
            v_init_bf16 = j_enc_init_bf16(k2, obs)
        assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(v_init_bf16))

        with vmax.compute_dtype("float32"):
            v_enc = _randomize_rezero_scales(j_enc_init_f32(k2, obs), k3)
            y_ref, y_fast, g_ref, g_fast = enc_pair_f32(v_enc, obs)
        assert float(jnp.max(jnp.abs(y_ref - y_fast))) < 1e-6
        max_gd = max(
            float(jnp.max(jnp.abs(a - b)))
            for a, b in zip(jax.tree.leaves(g_ref), jax.tree.leaves(g_fast), strict=True)
        )
        assert max_gd < 1e-6

        with vmax.compute_dtype("bfloat16"):
            y_fast_bf = j_enc_fast_bf16(v_enc, obs)
            y_ref_bf = j_enc_ref_bf16(v_enc, obs)
            assert y_fast_bf.dtype == jnp.bfloat16 and y_ref_bf.dtype == jnp.bfloat16
            if not enc_hlo_done[0]:
                hlo_enc = j_enc_fast_bf16.lower(v_enc, obs).as_text()
                exp_enc = [ln for ln in hlo_enc.splitlines() if "exponential" in ln]
                assert exp_enc and all("bf16" not in ln and "f32" in ln for ln in exp_enc)
                enc_hlo_done[0] = True

            v_pol = _randomize_rezero_scales(j_pol_init(k2, obs), k3)
            assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(v_pol))
            pol_out = j_pol_bf16(v_pol, obs)
            assert pol_out.dtype == jnp.float32, f"Final MLP head leaked {pol_out.dtype} under BF16 ({fusion_type})"

    # Arbitrary randomized (mask_k, mask_q) AttentionLayer parity against (b, i, j, h) reference.
    q_in = jax.random.normal(k1, (2, 4, 8), jnp.float32)
    c_in = jax.random.normal(k2, (2, 6, 8), jnp.float32)
    rng = np.random.default_rng(seed)
    mk_np = rng.integers(0, 2, size=(2, 6), dtype=np.bool_)
    mk_np[:, 0] = True
    mq_np = rng.integers(0, 2, size=(2, 4), dtype=np.bool_)
    mq_np[:, 0] = True
    mk = jnp.asarray(mk_np)
    mq = jnp.asarray(mq_np)
    v_att = j_layer_init(k3, q_in, c_in, mk, mq)
    y_got, y_ref = layer_pair(v_att, q_in, c_in, mk, mq)
    np.testing.assert_allclose(np.asarray(y_got), np.asarray(y_ref), atol=1e-5)


def test_bug_26_compile_data_parallel_single_device_on_multi_device_host():
    """[V_MAXFX-BUG-26] compile_data_parallel(..., num_devices=1) bypasses pmean cleanly on 2-device CPU hosts."""
    code = """
import jax, jax.numpy as jnp, numpy as np, optax
from vmax.agents.networks import gradient
from vmax.agents.pipeline import pmap

assert jax.device_count() == 2
def loss_fn(p, x):
    return jnp.mean((p["w"] * x - p["b"]) ** 2)

opt = optax.adam(1e-2)
upd_pmap = gradient.gradient_update_fn(loss_fn, opt, pmap_axis_name="batch")
upd_ref = gradient.gradient_update_fn(loss_fn, opt, pmap_axis_name=None)
fn1 = pmap.compile_data_parallel(lambda p, o, x: upd_pmap(p, x, optimizer_state=o), axis_name="batch", num_devices=1)
fn2 = pmap.compile_data_parallel(lambda p, o, x: upd_pmap(p, x, optimizer_state=o), axis_name="batch", num_devices=2)

rng = np.random.default_rng(42)
for _ in range(10):
    p0 = {"w": jnp.asarray(rng.normal(size=(4,)), jnp.float32), "b": jnp.asarray(rng.normal(size=(4,)), jnp.float32)}
    os0 = opt.init(p0)
    x0 = jnp.asarray(rng.normal(size=(4,)), jnp.float32)
    x1 = jnp.asarray(rng.normal(size=(4,)), jnp.float32)

    l1, p1, _ = fn1(pmap.bcast_local_devices(p0, 1), pmap.bcast_local_devices(os0, 1), x0[None])
    l_ref, p_ref, _ = upd_ref(p0, x0, optimizer_state=os0)
    np.testing.assert_allclose(np.asarray(l1[0]), np.asarray(l_ref), atol=1e-6)
    np.testing.assert_allclose(np.asarray(p1["w"][0]), np.asarray(p_ref["w"]), atol=1e-6)

    l2, p2, _ = fn2(pmap.bcast_local_devices(p0, 2), pmap.bcast_local_devices(os0, 2), jnp.stack([x0, x1], axis=0))
    _, g0 = jax.value_and_grad(loss_fn)(p0, x0)
    _, g1 = jax.value_and_grad(loss_fn)(p0, x1)
    g_mean = jax.tree.map(lambda a, b: 0.5 * (a + b), g0, g1)
    upd_m, _ = opt.update(g_mean, os0)
    p_exp = optax.apply_updates(p0, upd_m)
    np.testing.assert_allclose(np.asarray(p2["w"][0]), np.asarray(p_exp["w"]), atol=1e-5)
    np.testing.assert_allclose(np.asarray(p2["w"][1]), np.asarray(p_exp["w"]), atol=1e-5)
print("MULTI_DEV_BYPASS_OK")
"""
    assert "MULTI_DEV_BYPASS_OK" in _run_py(code, extra_env={"XLA_FLAGS": "--xla_force_host_platform_device_count=2"})


@flax.struct.dataclass
class _Bug27Params:
    policy: jax.Array


@flax.struct.dataclass
class _Bug27TS:
    params: _Bug27Params


_BUG27_OBS_DTYPES: list[jnp.dtype] = []


def _bug27_make_pol(p, deterministic=True):
    del deterministic

    def _pol(obs, key=None):
        del key
        dt = vmax.get_compute_dtype()
        _BUG27_OBS_DTYPES.append(dt)
        bs = obs.shape[0] if isinstance(obs, jax.Array) else obs.timestep.shape[0]
        a = jnp.zeros((bs, 2), dtype=dt) + p.astype(dt)
        return a, {}

    return _pol


_BUG27_CACHE: list[object] = []


@pt.forall(trials=3, seed=pt.integers(0, 1000))
def test_bug_27_bf16_training_compute_dtype_does_not_leak_into_eval(tmp_path: Path, seed: int):
    """[V_MAXFX-BUG-27] pipeline & evaluate run_evaluation force float32 even under compute_dtype('bfloat16')."""
    st = _make_state(num_objects=4, num_timesteps=14, num_rg_points=32, num_path_points=300, timestep=0, seed=seed)
    sc_train = jax.tree.map(lambda a: jnp.broadcast_to(a[None, None, ...], (1, 1, *a.shape)), st)

    if not _BUG27_CACHE:
        _ensure_vmax_metrics()
        cfg = wm_config.EnvironmentConfig(
            max_num_objects=4,
            metrics=wm_config.MetricsConfig(metrics_to_run=("offroad", "overlap")),
        )
        base_t = wm_env.PlanningAgentEnvironment(
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True), config=cfg,
        )
        train_env = wrappers.AutoResetWrapper(
            wrappers.VmapWrapper(
                wrappers.BraxWrapper(
                    wrappers.RewardLinearWrapper(base_t, reward_config={"offroad": -1.0, "overlap": -1.0}),
                    ("offroad", "overlap"),
                ),
            ),
        )
        j_pipe = vmax.jit(
            lambda sc, ts_in: pipeline.run_evaluation(
                sc, ts_in, train_env, _bug27_make_pol, pipeline.policy_step, scan_length=2,
            ),
        )
        eval_env = make_env_for_evaluation(
            max_num_objects=4,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec",
            observation_config=_OBS_CFG,
        )
        eval_dtypes: list[jnp.dtype] = []

        def _eval_pol(obs, key):
            del key
            eval_dtypes.append(vmax.get_compute_dtype())
            return jnp.zeros((obs.shape[0], 2), dtype=jnp.float32), {}

        step_fn = eval_utils.make_step_fn(eval_env, "ai", policy_fn=_eval_pol)
        real_runner = eval_script._build_eval_runner(eval_env, step_fn, False, False)
        _BUG27_CACHE.append((j_pipe, eval_env, step_fn, real_runner, eval_dtypes))

    j_pipe, eval_env, step_fn, real_runner, eval_dtypes = _BUG27_CACHE[0]  # type: ignore[misc]
    ts = _Bug27TS(params=_Bug27Params(policy=jnp.float32(0.05 + (seed % 7) * 0.01)))
    with vmax.compute_dtype("float32"):
        m_fp32 = j_pipe(sc_train, ts)
    with vmax.compute_dtype("bfloat16"):
        m_bf16 = j_pipe(sc_train, ts)
    assert _BUG27_OBS_DTYPES and all(dt == jnp.float32 for dt in _BUG27_OBS_DTYPES)
    for k in m_fp32:
        np.testing.assert_array_equal(np.asarray(m_bf16[k]), np.asarray(m_fp32[k]))

    sc_eval = jax.tree.map(lambda a: a[None, None, ...], st)
    out_dir = tmp_path / f"ev27_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (
        vmax.compute_dtype("bfloat16"),
        mock.patch.object(eval_script, "_build_eval_runner", return_value=real_runner),
    ):
        _ = eval_script.run_evaluation(eval_env, [(sc_eval, 1)], step_fn, run_path=str(out_dir), batch_size=1)
    assert eval_dtypes and all(dt == jnp.float32 for dt in eval_dtypes)


@pt.forall(
    trials=20,
    shape_a=pt.tuples(pt.integers(1, 5), pt.integers(1, 4)),
    scalar_i=pt.integers(-100, 100),
    scalar_f=pt.floats(-50.0, 50.0),
    seed=pt.integers(0, 10_000),
)
def test_bug_28_bcast_local_devices_modern_jax(shape_a: tuple[int, int], scalar_i: int, scalar_f: float, seed: int):
    """[V_MAXFX-BUG-28] bcast_local_devices replicates arbitrary nested pytrees cleanly on modern JAX >= 0.6."""
    @flax.struct.dataclass
    class _LeafBox:
        arr: jax.Array
        tag: int

    rng = np.random.default_rng(seed)
    arr = jnp.asarray(rng.standard_normal(shape_a), dtype=jnp.float32)
    tree = {"box": _LeafBox(arr=arr, tag=scalar_i), "f": scalar_f, "z": jnp.zeros((2, 2, 2), jnp.int32)}
    n_dev = min(1, jax.local_device_count())
    rep = vmax_pmap.bcast_local_devices(tree, local_devices_to_use=n_dev)
    assert rep["box"].arr.shape == (n_dev, *shape_a)
    np.testing.assert_array_equal(np.asarray(rep["box"].arr[0]), np.asarray(arr))
    assert int(rep["box"].tag[0]) == scalar_i
    np.testing.assert_allclose(float(rep["f"][0]), scalar_f, rtol=1e-5, atol=1e-5)


_BUG29_JIT = jax.jit(pdm.compute_offroad_score)


@pt.forall(
    trials=25,
    seed=pt.integers(0, 10_000),
)
def test_bug_29_pdm_compute_offroad_score_2d_cross_product(seed: int):
    """[V_MAXFX-BUG-29] pdm.compute_offroad_score computes exact 2D scalar cross product without jnp.cross crash."""
    n_traj, n_steps = 3, 8
    rng = np.random.default_rng(seed)
    trajs = rng.uniform(-5.0, 20.0, size=(n_traj, n_steps, 2)).astype(np.float32)
    yaws = rng.uniform(-0.5, 0.5, size=(n_traj, n_steps)).astype(np.float32)
    sdc_feats = jnp.array([4.5, 2.0, 5.0, 0.0], dtype=jnp.float32)
    rg = _make_rg(40, seed=seed)

    score = _BUG29_JIT(jnp.asarray(trajs), jnp.asarray(yaws), sdc_feats, rg)
    assert score.shape == (n_traj,)
    assert np.all(np.isfinite(np.asarray(score)))
    assert np.all((np.asarray(score) >= 0.0) & (np.asarray(score) <= (n_steps - 1) * 0.1 + 1e-5))

    rg_one = wm_dt.RoadgraphPoints(
        x=jnp.linspace(-20.0, 40.0, 16, dtype=jnp.float32),
        y=jnp.zeros((16,), dtype=jnp.float32),
        z=jnp.zeros((16,), dtype=jnp.float32),
        dir_x=jnp.ones((16,), dtype=jnp.float32),
        dir_y=jnp.zeros((16,), dtype=jnp.float32),
        dir_z=jnp.zeros((16,), dtype=jnp.float32),
        ids=jnp.ones((16,), dtype=jnp.int32),
        types=jnp.full((16,), 15, dtype=jnp.int32),
        valid=jnp.ones((16,), dtype=jnp.bool_),
    )
    t_neg = jnp.broadcast_to(jnp.array([[[5.0, -3.0]]], dtype=jnp.float32), (1, n_steps, 2))
    y_zero = jnp.zeros((1, n_steps), dtype=jnp.float32)
    s_pos = float(_BUG29_JIT(t_neg, y_zero, sdc_feats, rg_one)[0])
    s_flip = float(_BUG29_JIT(t_neg, y_zero, sdc_feats, rg_one.replace(dir_x=-rg_one.dir_x))[0])
    assert sorted([round(s_pos, 4), round(s_flip, 4)]) == [0.0, round((n_steps - 1) * 0.1, 4)]


def test_bug_55_zero_jax_import_gate_and_lazy_exports():
    """[V_MAXFX-BUG-55] Importing vmax/hardware/mode never imports JAX, dataloader, or _cpu_eval_c."""
    from concurrent.futures import ThreadPoolExecutor

    def _run_mode(mode_env: str) -> str:
        code = f"""
import sys
import vmax, vmax.hardware, vmax.mode
assert vmax.get_precision_mode() == {mode_env!r}
hw = vmax.detect_hardware()
rec = vmax.recommend_vmax_runtime_config(hardware=hw, workload="eval")
_ = vmax.hardware._has_vmax_cpu_eval_accelerator()
@vmax.jit
def add1(x):
    return x + 1
@vmax.pmap
def id_fn(x):
    return x
assert "jax" not in sys.modules, "jax imported eagerly!"
assert "waymax.dataloader" not in sys.modules, "waymax.dataloader imported eagerly!"
assert "vmax._cpu_eval_c" not in sys.modules, "_cpu_eval_c imported eagerly!"
for name in ("BatchedEvalSession", "evaluate_policy", "recommend_external_eval_config"):
    assert name in vmax.__all__
    assert getattr(vmax, name) is not None
import jax.numpy as jnp
assert int(add1(jnp.int32(4))) == 5
print("ZERO_JAX_GATE_OK")
"""
        return _run_py(code, extra_env={"VMAX_PRECISION_MODE": mode_env})

    with ThreadPoolExecutor(max_workers=2) as pool:
        outs = list(pool.map(_run_mode, ["algo_exact", "math_exact"]))
    assert all("ZERO_JAX_GATE_OK" in o for o in outs)


_BUG58_CACHE: dict[tuple[bool, str], object] = {}


@pt.forall(
    trials=16,
    norm_act=pt.booleans(),
    pmode=pt.sampled_from(["algo_exact", "math_exact"]),
    seed=pt.integers(0, 10_000),
)
def test_bug_58_infer_sdc_expert_action_batched_multi_sdc_slot(
    norm_act: bool, pmode: str, seed: int,
):
    """[V_MAXFX-BUG-58] _infer_sdc_expert_action_data matches full infer_expert_action 0-ULP for batched (B, N, T)."""
    batch_size, n_obj = 3, 6
    rng = np.random.default_rng(seed)
    sdc_slots = [int(rng.integers(0, n_obj)) for _ in range(batch_size)]
    states = [
        _make_state(
            num_objects=n_obj, num_timesteps=15, num_rg_points=16, num_path_points=16,
            sdc_idx=slot, timestep=10, seed=seed + i,
        )
        for i, slot in enumerate(sdc_slots)
    ]
    batched = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *states)
    ck = (norm_act, pmode)
    if ck not in _BUG58_CACHE:
        dyn = wm_dyn.InvertibleBicycleModel(normalize_actions=norm_act)
        with vmax.precision_mode(pmode):
            @jax.jit
            def _pair(b):
                return vmax_inf._infer_sdc_expert_action_data(b, dyn), wm_expert.infer_expert_action(b, dyn).data

            _BUG58_CACHE[ck] = _pair
    with vmax.precision_mode(pmode):
        got, full = _BUG58_CACHE[ck](batched)  # type: ignore[operator]
    sdc_idx = jnp.asarray(sdc_slots, dtype=jnp.int32)
    ref = jnp.take_along_axis(full, sdc_idx[:, None, None], axis=-2)[:, 0, :]
    np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))


_BUG61_CACHE: dict[tuple[str, int, int], tuple[object, object, object, int, list[bool]]] = {}


@pt.forall(
    trials=6,
    num_latents=pt.sampled_from([3, 4]),
    head_features=pt.sampled_from([4, 6]),
    seed=pt.integers(0, 1000),
    max_shrinks=5,
)
def test_bug_61_wayformer_mvo_reassoc_forward_and_grad_parity(
    num_latents: int, head_features: int, seed: int,
):
    """[V_MAXFX-BUG-61] Wayformer M_vo reassociation runs & matches Flax ref forward/grad on all 3 fusions."""
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    for fusion_type in ("early", "late", "hierarchical"):
        ck = (fusion_type, num_latents, head_features)
        if ck not in _BUG61_CACHE:
            unflat, obs_dim = _make_wayformer_unflatten(n_rg=12)
            enc = wayformer.WayformerEncoder(
                unflatten_fn=unflat,
                embedding_layer_sizes=(6,),
                attention_depth=1,
                dk=6,
                num_latents=num_latents,
                latent_num_heads=2,
                latent_head_features=head_features,
                ff_mult=1,
                fusion_type=fusion_type,
            )
            j_init = jax.jit(enc.init)
            mvo_seen: list[bool] = []
            orig_mvo = wayformer._use_mvo_reassoc

            def _spy_mvo(*args, _orig=orig_mvo, _seen=mvo_seen):
                res = _orig(*args)
                _seen.append(res)
                return res

            @jax.jit
            def _eval_pair(v, x, _enc=enc, _spy=_spy_mvo):
                with (
                    mock.patch.object(wayformer, "_use_mvo_reassoc", side_effect=_spy),
                    jax.default_matmul_precision("highest"),
                ):
                    yr, _ = _enc.apply(v, x, capture_intermediates=True)
                    yf = _enc.apply(v, x)
                    gr = jax.grad(lambda p: jnp.mean(_enc.apply(p, x, capture_intermediates=True)[0] ** 2))(v)
                    gf = jax.grad(lambda p: jnp.mean(_enc.apply(p, x) ** 2))(v)
                    return yr, yf, gr, gf

            j_dtype = vmax.jit(enc.apply)

            _BUG61_CACHE[ck] = (j_init, _eval_pair, j_dtype, obs_dim, mvo_seen)

        j_init, eval_pair, j_dtype, obs_dim, mvo_seen = _BUG61_CACHE[ck]
        obs = jax.random.normal(k1, (2, obs_dim), jnp.float32)
        with vmax.compute_dtype("float32"):
            variables = _randomize_rezero_scales(j_init(k2, obs), k3)  # type: ignore[operator]
            y_ref, y_fast, g_ref, g_fast = eval_pair(variables, obs)  # type: ignore[operator]
        assert any(mvo_seen), f"_use_mvo_reassoc never returned True for {ck}: {mvo_seen}"
        if fusion_type in ("late", "hierarchical") and head_features == 4:
            assert not all(mvo_seen), f"Expected both True and False _use_mvo_reassoc paths for {ck}: {mvo_seen}"
        assert float(jnp.max(jnp.abs(y_ref - y_fast))) < 1e-6
        max_gd = max(
            float(jnp.max(jnp.abs(a - b)))
            for a, b in zip(jax.tree.leaves(g_ref), jax.tree.leaves(g_fast), strict=True)
        )
        assert max_gd < 1e-6

        with vmax.compute_dtype("bfloat16"):
            y_bf = j_dtype(variables, obs)  # type: ignore[operator]
            assert y_bf.dtype == jnp.bfloat16 and bool(jnp.all(jnp.isfinite(y_bf)))
        with vmax.compute_dtype("float16"):
            y_fp = j_dtype(variables, obs)  # type: ignore[operator]
            assert y_fp.dtype == jnp.float16 and bool(jnp.all(jnp.isfinite(y_fp)))


@pt.forall(
    trials=20,
    use_schedule=pt.booleans(),
    lr=pt.floats(1e-4, 1e-2),
    seed=pt.integers(0, 10_000),
)
def test_bug_70_flat_adam_parity_legacy_state_overflow_and_guards(use_schedule: bool, lr: float, seed: int):
    """[V_MAXFX-BUG-70] FlatAdam matches optax (flat & legacy state), saturates INT32_MAX, guards non-FP32/empty."""
    rng = np.random.default_rng(seed)
    params = {
        "a": jnp.asarray(rng.standard_normal((4, 3)), jnp.float32),
        "b": {"c": jnp.asarray(rng.standard_normal((5,)), jnp.float32)},
    }
    grads = {
        "a": jnp.asarray(rng.standard_normal((4, 3)), jnp.float32),
        "b": {"c": jnp.asarray(rng.standard_normal((5,)), jnp.float32)},
    }
    lr_spec = (lambda step: jnp.asarray(lr, jnp.float32) / (1.0 + 0.01 * step)) if use_schedule else lr
    fopt = gradient.flat_adam(lr_spec)
    oopt = optax.adam(lr_spec)

    # 1. Parity across multi-step updates with FlatAdamState.
    fs = fopt.init(params)
    os_ref = oopt.init(params)
    pf, po = params, params
    for _ in range(4):
        uf, fs = fopt.update(grads, fs, pf)
        uo, os_ref = oopt.update(grads, os_ref, po)
        pf = optax.apply_updates(pf, uf)
        po = optax.apply_updates(po, uo)
    for a, b in zip(jax.tree.leaves(pf), jax.tree.leaves(po), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=5e-6)

    # 2. Legacy optax.adam state fallback matches optax exactly.
    legacy_s = oopt.init(params)
    u_leg, _ = fopt.update(grads, legacy_s, params)
    u_ref, _ = oopt.update(grads, legacy_s, params)
    for a, b in zip(jax.tree.leaves(u_leg), jax.tree.leaves(u_ref), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)

    # 3. INT32_MAX saturation prevents overflow wraparound.
    max_i32 = jnp.int32(jnp.iinfo(jnp.int32).max)
    s_sat = gradient.FlatAdamState(count=max_i32, mu=fs.mu, nu=fs.nu)
    u_sat, s_next = fopt.update(grads, s_sat, params)
    assert int(s_next.count) == int(max_i32)
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree.leaves(u_sat))

    # 4. Guards reject empty pytrees, non-FP32 leaves, and non-FlatAdamState.
    assert gradient.can_use_flat_adam(fopt, fs, params) is True
    assert gradient.can_use_flat_adam(fopt, fs, {}) is False
    assert gradient.can_use_flat_adam(fopt, fs, {"bf16": jnp.ones((2,), jnp.bfloat16)}) is False
    assert gradient.can_use_flat_adam(fopt, legacy_s, params) is False

    # 5. flat_adam_step with target EMA updates target cleanly.
    flat_p, _ = jax.flatten_util.ravel_pytree(params)
    flat_g, _ = jax.flatten_util.ravel_pytree(grads)
    p_new, t_new, s_step = gradient.flat_adam_step(
        flat_p, flat_g, fopt.init(params), lr_spec, target_flat_params=flat_p, tau=0.05,
    )
    assert int(s_step.count) == 1
    np.testing.assert_allclose(np.asarray(t_new), np.asarray(0.05 * p_new + 0.95 * flat_p), atol=1e-6)


@pt.forall(
    trials=32,
    alias=pt.sampled_from(["float32", "fp32", "f32", "float16", "fp16", "f16", "bfloat16", "bf16"]),
    bad=pt.sampled_from(["float64", "int32", "fp8", "invalid_dtype"]),
)
def test_bug_71_float16_compute_dtype_parsing_and_jit_isolation(alias: str, bad: str):
    """[V_MAXFX-BUG-71] float32/float16/bfloat16 aliases parse cleanly, isolate caches, and reject invalid dtypes."""
    expected_map = {
        "float32": jnp.float32, "fp32": jnp.float32, "f32": jnp.float32,
        "float16": jnp.float16, "fp16": jnp.float16, "f16": jnp.float16,
        "bfloat16": jnp.bfloat16, "bf16": jnp.bfloat16,
    }
    @vmax.jit
    def _cast_fn(x):
        return x.astype(vmax.get_compute_dtype())

    x = jnp.array([1.25, -2.5], jnp.float32)
    with vmax.compute_dtype(alias):
        y = _cast_fn(x)
    assert y.dtype == expected_map[alias]

    for dt_name in ("float32", "float16", "bfloat16"):
        with vmax.compute_dtype(dt_name):
            assert _cast_fn(x).dtype == expected_map[dt_name]
    assert len(_cast_fn._compiled_by_key) == 3

    with pytest.raises(ValueError):
        vmax_mode._parse_dtype(bad)


@pt.forall(
    trials=10,
    act_size=pt.integers(1, 4),
    hidden=pt.sampled_from([8, 16]),
    det_arg=pt.booleans(),
    seed=pt.integers(0, 10_000),
)
def test_bug_89_bc_inference_policy_has_deterministic_flag(act_size: int, hidden: int, det_arg: bool, seed: int):
    """[V_MAXFX-BUG-89] BC policy sets _deterministic=True & emits key-independent actions."""
    rng = np.random.default_rng(seed)

    class _LinearPolicyNet:
        def apply(self, params, obs):
            return jnp.dot(obs, params["w"]) + params["b"]

    bc_net = bc_factory.BCNetwork(policy_network=_LinearPolicyNet(), optimizer=None)
    make_pol = bc_factory.make_inference_fn(bc_net)
    params = {
        "w": jnp.asarray(rng.standard_normal((hidden, act_size)), jnp.float32),
        "b": jnp.asarray(rng.standard_normal((act_size,)), jnp.float32),
    }
    pol = make_pol(params, deterministic=det_arg)
    assert getattr(pol, "_deterministic", False) is True
    assert eval_utils._is_policy_deterministic(pol) is True

    obs = jnp.asarray(rng.standard_normal((3, hidden)), jnp.float32)
    act1, _ = pol(obs, jax.random.PRNGKey(seed))
    act2, _ = pol(obs, jax.random.PRNGKey(seed + 99991))
    expected = jnp.dot(obs, params["w"]) + params["b"]
    np.testing.assert_array_equal(np.asarray(act1), np.asarray(act2))
    np.testing.assert_allclose(np.asarray(act1), np.asarray(expected), atol=1e-6)
