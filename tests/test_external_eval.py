# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Tests for external custom-model evaluation, EnvTransition dedup, 2D-grid step kernels, and GymWrapper fusion."""

from __future__ import annotations

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from waymax import datatypes, dynamics
from waymax.hardware import GIB, GpuDeviceInfo, HardwareProfile

import vmax
from vmax import _cuda_kernels as _ck
from vmax import hardware as vmax_hw
from vmax import mode as vmax_mode
from vmax.scripts.evaluate.external import (
    BatchedEvalSession,
    StateWindow,
    StepBatch,
    evaluate_policy,
    recommend_external_eval_config,
)
from vmax.scripts.evaluate.reporting import append_episode_metrics
from vmax.simulator import make_env_for_evaluation, wrappers
from vmax.simulator.metrics import compute_shared_metrics
from vmax.simulator.wrappers.interfaces.brax import EnvTransition, _try_build_grid_cache


_OBS_CFG = {
    "obs_past_num_steps": 5,
    "objects": {"features": ["waypoints", "velocity", "yaw", "size", "valid"], "num_closest_objects": 4},
    "roadgraphs": {"features": ["waypoints", "direction", "types", "valid"], "roadgraph_top_k": 32, "max_meters": 50},
    "traffic_lights": {"features": ["waypoints", "state", "valid"], "num_closest_traffic_lights": 3},
    "path_target": {"features": ["waypoints"], "num_points": 5, "points_gap": 4},
}


def _make_synthetic_scenario(
    *,
    num_objects: int = 8,
    num_timesteps: int = 25,
    num_rg_points: int = 320,
    num_paths: int = 3,
    num_path_points: int = 300,
    num_tl: int = 4,
    seed: int = 0,
    inject_nan_z: bool = False,
    inject_nan_rg: bool = False,
    empty_rg: bool = False,
    no_sdc: bool = False,
    overflow_rg: bool = False,
) -> datatypes.SimulatorState:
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

    # Ego at slot 0 moves along +x at 8 m/s; other agents offset cleanly.
    x[0] = 8.0 * t + rng.uniform(-0.5, 0.5)
    y[0] = 0.2 * np.sin(0.5 * t)
    vx[0] = 8.0
    vy[0] = 0.1 * np.cos(0.5 * t)
    yaw[0] = np.arctan2(vy[0], vx[0])
    for i in range(1, num_objects):
        x[i] = 15.0 + 12.0 * i + 6.0 * t
        y[i] = ((-1) ** i) * (4.0 + 2.0 * i)
        vx[i] = 6.0
        vy[i] = 0.0
        yaw[i] = 0.0

    traj = datatypes.Trajectory(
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
        is_sdc[0] = True
    obj_meta = datatypes.ObjectMetadata(
        ids=jnp.arange(num_objects, dtype=jnp.int32),
        object_types=jnp.ones((num_objects,), dtype=jnp.int32),
        is_sdc=jnp.asarray(is_sdc),
        is_modeled=jnp.ones((num_objects,), dtype=jnp.bool_),
        is_valid=jnp.ones((num_objects,), dtype=jnp.bool_),
        objects_of_interest=jnp.zeros((num_objects,), dtype=jnp.bool_),
        is_controlled=jnp.asarray(is_sdc),
    )

    # Roadgraph: lane centers (type 2), oncoming lane centers, road edges (type 15), and other (type 6)
    rg_x = np.zeros((num_rg_points,), dtype=np.float32)
    rg_y = np.zeros((num_rg_points,), dtype=np.float32)
    rg_z = np.zeros((num_rg_points,), dtype=np.float32)
    rg_dx = np.ones((num_rg_points,), dtype=np.float32)
    rg_dy = np.zeros((num_rg_points,), dtype=np.float32)
    rg_ids = np.ones((num_rg_points,), dtype=np.int32)
    rg_types = np.full((num_rg_points,), 2, dtype=np.int32)
    rg_valid = np.ones((num_rg_points,), dtype=np.bool_)

    q = num_rg_points // 4
    xs = np.linspace(-20.0, 200.0, q, dtype=np.float32)
    # 0..q: forward lane center at y=0
    rg_x[:q] = xs
    rg_y[:q] = 0.0
    rg_dx[:q] = 1.0
    rg_ids[:q] = 10
    rg_types[:q] = 2
    # q..2q: oncoming lane center at y=4.0
    rg_x[q : 2 * q] = xs[::-1]
    rg_y[q : 2 * q] = 4.0
    rg_dx[q : 2 * q] = -1.0
    rg_ids[q : 2 * q] = 11
    rg_types[q : 2 * q] = 2
    # 2q..3q: right/left road edges at y=-5.0 and y=9.0
    h = q // 2
    rg_x[2 * q : 2 * q + h] = np.linspace(-20.0, 200.0, h, dtype=np.float32)
    rg_y[2 * q : 2 * q + h] = -5.0
    rg_dx[2 * q : 2 * q + h] = 1.0
    rg_ids[2 * q : 2 * q + h] = 20
    rg_types[2 * q : 2 * q + h] = 15
    rg_x[2 * q + h : 3 * q] = np.linspace(200.0, -20.0, q - h, dtype=np.float32)
    rg_y[2 * q + h : 3 * q] = 9.0
    rg_dx[2 * q + h : 3 * q] = -1.0
    rg_ids[2 * q + h : 3 * q] = 21
    rg_types[2 * q + h : 3 * q] = 15
    # 3q..: lane markings (other category, type 6)
    rem = num_rg_points - 3 * q
    rg_x[3 * q :] = np.linspace(-20.0, 200.0, rem, dtype=np.float32)
    rg_y[3 * q :] = 2.0
    rg_dx[3 * q :] = 1.0
    rg_ids[3 * q :] = 30
    rg_types[3 * q :] = 6

    if overflow_rg:
        rg_x[0] = 650.0
        rg_y[0] = -650.0
        rg_x[2 * q] = -700.0
        rg_y[2 * q] = 700.0
    if inject_nan_z:
        rg_z[1] = np.nan
    if inject_nan_rg:
        rg_z[1] = np.nan
        rg_x[2 * q + 1] = np.nan
    if empty_rg:
        rg_valid[:] = False

    rg = datatypes.RoadgraphPoints(
        x=jnp.asarray(rg_x),
        y=jnp.asarray(rg_y),
        z=jnp.asarray(rg_z),
        dir_x=jnp.asarray(rg_dx),
        dir_y=jnp.asarray(rg_dy),
        dir_z=jnp.zeros((num_rg_points,), dtype=jnp.float32),
        ids=jnp.asarray(rg_ids),
        types=jnp.asarray(rg_types),
        valid=jnp.asarray(rg_valid),
    )

    sp_x = np.zeros((num_paths, num_path_points), dtype=np.float32)
    sp_y = np.zeros((num_paths, num_path_points), dtype=np.float32)
    sp_z = np.zeros((num_paths, num_path_points), dtype=np.float32)
    sp_ids = np.full((num_paths, num_path_points), 10, dtype=np.int32)
    sp_valid = np.ones((num_paths, num_path_points), dtype=np.bool_)
    sp_arc = np.zeros((num_paths, num_path_points), dtype=np.float32)
    sp_onr = np.zeros((num_paths, 1), dtype=np.bool_)
    for p in range(num_paths):
        px = np.linspace(-5.0, 145.0, num_path_points, dtype=np.float32)
        sp_x[p] = px
        sp_y[p] = 0.0 if p == 0 else (3.5 * p)
        sp_arc[p] = px - px[0]
        sp_ids[p] = 10 + p
        if p == 0:
            sp_onr[p, 0] = True

    sdc_paths = datatypes.Paths(
        x=jnp.asarray(sp_x),
        y=jnp.asarray(sp_y),
        z=jnp.asarray(sp_z),
        ids=jnp.asarray(sp_ids),
        valid=jnp.asarray(sp_valid),
        arc_length=jnp.asarray(sp_arc),
        on_route=jnp.asarray(sp_onr),
    )

    tl_x = np.full((num_tl, num_timesteps), 50.0, dtype=np.float32)
    tl_y = np.linspace(-3.0, 3.0, num_tl, dtype=np.float32)[:, None] * np.ones((1, num_timesteps), dtype=np.float32)
    tl_z = np.zeros((num_tl, num_timesteps), dtype=np.float32)
    tl_state = np.full((num_tl, num_timesteps), 6, dtype=np.int32)  # green
    tl_ids = np.arange(10, 10 + num_tl, dtype=np.int32)[:, None] * np.ones((1, num_timesteps), dtype=np.int32)
    tl_valid = np.ones((num_tl, num_timesteps), dtype=np.bool_)
    tl = datatypes.TrafficLights(
        x=jnp.asarray(tl_x),
        y=jnp.asarray(tl_y),
        z=jnp.asarray(tl_z),
        state=jnp.asarray(tl_state),
        lane_ids=jnp.asarray(tl_ids),
        valid=jnp.asarray(tl_valid),
    )

    return datatypes.SimulatorState(
        sim_trajectory=traj,
        log_trajectory=traj,
        log_traffic_light=tl,
        object_metadata=obj_meta,
        timestep=jnp.int32(0),
        roadgraph_points=rg,
        sdc_paths=sdc_paths,
    )


def _stack_scenarios(
    scenarios: list[datatypes.SimulatorState],
    with_extra_dim: bool = True,
) -> datatypes.SimulatorState:
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *scenarios)
    if with_extra_dim:
        stacked = jax.tree.map(lambda x: x[:, jnp.newaxis], stacked)
    return stacked


# ---------------------------------------------------------------------------
# 1. Zero-JAX import gate + lazy exports
# ---------------------------------------------------------------------------


def test_zero_jax_import_gate_preserved_with_lazy_external_exports():
    code = (
        "import sys, vmax, vmax.hardware, vmax._build_cuda; "
        "assert 'jax' not in sys.modules, 'jax imported eagerly!'; "
        "assert 'BatchedEvalSession' in vmax.__all__ and 'evaluate_policy' in vmax.__all__"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert vmax.BatchedEvalSession is BatchedEvalSession
    assert vmax.evaluate_policy is evaluate_policy
    assert vmax.StateWindow is StateWindow
    assert vmax.StepBatch is StepBatch
    assert vmax.recommend_external_eval_config is recommend_external_eval_config


# ---------------------------------------------------------------------------
# 2. EnvTransition custom PyTree dedup + _grid_cache invariants + AutoReset
# ---------------------------------------------------------------------------


def test_env_transition_obs_is_state_dedup_and_grid_cache_invariants():
    env_noobs = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    env_vec = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=_OBS_CFG,
        termination_keys=("offroad", "overlap"),
    )
    sc = _stack_scenarios([_make_synthetic_scenario(seed=i) for i in range(4)], with_extra_dim=False)
    rk = jax.random.split(jax.random.PRNGKey(0), 4)

    tr_no = jax.jit(env_noobs.reset)(sc, rk)
    assert tr_no.observation is tr_no.state
    assert list(tr_no.keys()) == ["state", "observation", "reward", "done", "flag", "metrics", "info"]
    assert len(tr_no) == 7
    with pytest.raises(KeyError):
        _ = tr_no["_grid_cache"]

    # Step preserves obs_is_state identity across jit + lax.scan
    act = datatypes.Action(data=jnp.zeros((4, 2), dtype=jnp.float32), valid=jnp.ones((4, 1), dtype=jnp.bool_))
    tr_step = jax.jit(env_noobs.step)(tr_no, act)
    assert tr_step.observation is tr_step.state

    def _scan_body(carry, _):
        nxt = env_noobs.step(carry, act)
        return nxt, nxt.done

    tr_scanned, _ = jax.jit(lambda init: jax.lax.scan(_scan_body, init, None, length=3))(tr_no)
    assert tr_scanned.observation is tr_scanned.state

    # Equality ignores obs_is_state representation (aliased vs copied observation)
    tr_copied_obs = EnvTransition(
        state=tr_no.state,
        observation=jax.tree.map(jnp.copy, tr_no.state),
        reward=tr_no.reward,
        done=tr_no.done,
        flag=tr_no.flag,
        metrics=tr_no.metrics,
        info=tr_no.info,
    )
    assert tr_copied_obs.observation is not tr_copied_obs.state
    assert tr_no == tr_copied_obs

    # Verify explicit grid_cache passed to BraxWrapper._step_impl produces exact parity
    tr_v = jax.jit(env_vec.reset)(sc, rk)
    gc_b = jax.vmap(lambda s: _try_build_grid_cache(env_vec.env.env, s, None, require_vec_obs=False))(tr_v.state)
    if _ck.is_available():
        assert gc_b is not None
        tr_g = jax.jit(lambda t, a, g: jax.vmap(env_vec.env._step_impl)(t, a, grid_cache=g))(tr_v, act, gc_b)
        tr_ng = jax.jit(env_vec.step)(tr_v, act)
        assert tr_g == tr_ng


def test_autoreset_swaps_grid_cache_and_preserves_obs_is_state():
    # Scenario 0 starts on-road; scenario 1 has roadgraph shifted +50m so ego is offroad.
    s0 = _make_synthetic_scenario(seed=0)
    s1 = _make_synthetic_scenario(seed=1)
    s1 = s1.replace(
        roadgraph_points=s1.roadgraph_points.replace(y=s1.roadgraph_points.y + 50.0),
    )
    buf = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), s0, s1)  # (2,)
    buf_2d = jax.tree.map(lambda x: x[jnp.newaxis, ...], buf)  # (1, 2)

    for obs_type, obs_cfg in [("vec", _OBS_CFG), (None, None)]:
        env = make_env_for_evaluation(
            max_num_objects=8,
            dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type=obs_type,
            observation_config=obs_cfg,
            termination_keys=("offroad", "overlap"),
        )
        ar = wrappers.AutoResetWrapper(env)
        rk = jax.random.split(jax.random.PRNGKey(0), 2).reshape((1, 2, -1))
        tr = ar.init_and_reset(buf_2d, rk)
        if obs_type is None:
            assert tr.observation is tr.state

        # Force immediate termination by steering hard, or run inside lax.scan
        act = datatypes.Action(data=jnp.zeros((1, 2), dtype=jnp.float32), valid=jnp.ones((1, 1), dtype=jnp.bool_))

        def _body(c, _):
            nxt = ar.step(c, act)
            return nxt, nxt.metrics["offroad"]

        tr_final, _ = jax.jit(lambda init: jax.lax.scan(_body, init, None, length=4))(tr)
        if obs_type is None:
            assert tr_final.observation is tr_final.state


# ---------------------------------------------------------------------------
# 3. 2D-grid step kernels (metrics + VecObs) parity, hostile inputs, AD, math_exact
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"overflow_rg": True},
        {"inject_nan_z": True},
        {"inject_nan_rg": True, "num_rg_points": 4200},
        {"empty_rg": True},
        {"no_sdc": True},
    ],
)
def test_grid_metrics_and_vec_obs_parity_on_hostile_cases(kwargs):
    sc = _make_synthetic_scenario(seed=3, **kwargs)
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=_OBS_CFG,
        termination_keys=("offroad", "overlap"),
    )
    brax_env = env.env
    tr = jax.jit(brax_env.reset)(sc, jax.random.PRNGKey(0))
    # Mutate a non-SDC object in sim_trajectory to verify sim_trajectory (not log_trajectory) is read
    st = tr.state.sim_trajectory
    mut_sim = st.replace(
        x=st.x.at[1, 11].set(st.x[0, 10] + 0.5),
        y=st.y.at[1, 11].set(st.y[0, 10]),
    )
    state_mut = tr.state.replace(sim_trajectory=mut_sim, timestep=jnp.int32(11))
    gc = _try_build_grid_cache(brax_env.env, tr.state, None, require_vec_obs=False)

    # Compare grid metrics (including comfort_reward & prev_progression) vs no-grid metrics
    m_grid, e_grid = compute_shared_metrics(
        brax_env.env, state_mut, need_comfort_reward=True, need_prev_progression=True, grid_cache=gc,
    )
    m_nogrid, e_nogrid = compute_shared_metrics(
        brax_env.env, state_mut, need_comfort_reward=True, need_prev_progression=True, grid_cache=None,
    )
    for k in m_nogrid:
        np.testing.assert_allclose(
            np.asarray(m_grid[k].value), np.asarray(m_nogrid[k].value), rtol=0, atol=1e-5, equal_nan=True,
        )
        assert bool(m_grid[k].valid) == bool(m_nogrid[k].valid), f"valid mask mismatch on {k}"
    np.testing.assert_allclose(
        np.asarray(e_grid["comfort_reward"]), np.asarray(e_nogrid["comfort_reward"]), rtol=0, atol=1e-5, equal_nan=True,
    )
    np.testing.assert_allclose(
        np.asarray(e_grid["prev_progression"]),
        np.asarray(e_nogrid["prev_progression"]),
        rtol=0,
        atol=1e-5,
        equal_nan=True,
    )

    # Compare grid VecObs vs pure VecObs
    obs_grid = brax_env._observe_with_grid_cache(state_mut, gc)
    obs_pure = brax_env.observe(state_mut)
    np.testing.assert_allclose(np.asarray(obs_grid), np.asarray(obs_pure), rtol=0, atol=1e-5, equal_nan=True)


def test_grid_metrics_negative_timestep_and_autodiff_and_math_exact():
    sc = _make_synthetic_scenario(seed=5)
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=_OBS_CFG,
        termination_keys=("offroad", "overlap"),
    )
    brax_env = env.env
    tr = jax.jit(brax_env.reset)(sc, jax.random.PRNGKey(0))
    gc = _try_build_grid_cache(brax_env.env, tr.state, None, require_vec_obs=False)

    # Negative timestep wrap (-1 -> T-1)
    s_neg = tr.state.replace(timestep=jnp.int32(-1))
    m_g, _ = compute_shared_metrics(brax_env.env, s_neg, grid_cache=gc)
    m_ng, _ = compute_shared_metrics(brax_env.env, s_neg, grid_cache=None)
    for k in m_ng:
        np.testing.assert_allclose(np.asarray(m_g[k].value), np.asarray(m_ng[k].value), rtol=0, atol=1e-5)

    # AD fallback through grid metrics and grid VecObs
    def _loss(delta_x):
        s_pert = tr.state.replace(
            sim_trajectory=tr.state.sim_trajectory.replace(x=tr.state.sim_trajectory.x + delta_x),
        )
        m, _ = compute_shared_metrics(brax_env.env, s_pert, grid_cache=gc)
        o = brax_env._observe_with_grid_cache(s_pert, gc)
        return m["log_divergence"].value + jnp.sum(o)

    g_val = jax.grad(_loss)(jnp.float32(0.01))
    assert jnp.isfinite(g_val)

    # math_exact disables _try_build_grid_cache
    with vmax_mode.precision_mode("math_exact"):
        assert _try_build_grid_cache(brax_env.env, tr.state, None, require_vec_obs=False) is None


@pytest.mark.skipif(not _ck.is_available(), reason="CUDA FFI kernels not active")
def test_new_cuda_ffi_error_guards_and_empty_batch():
    sc = _stack_scenarios([_make_synthetic_scenario(seed=0)], with_extra_dim=False)
    lt, rg, sp, tl = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    sp_onr = sp.on_route[:, :, 0]
    gp = _ck.rg_grid_build_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, sc.object_metadata.is_sdc,
        rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.types, rg.valid,
        sp.x, sp.y, sp.arc_length, sp.valid, sp_onr,
        init_steps=11, build_other=True,
    )

    # B=0 empty batch succeeds cleanly
    sc0 = jax.tree.map(lambda x: x[:0], sc)
    gp0 = _ck.rg_grid_build_cuda(
        sc0.log_trajectory.x, sc0.log_trajectory.y, sc0.log_trajectory.vel_x, sc0.log_trajectory.vel_y,
        sc0.object_metadata.is_sdc,
        sc0.roadgraph_points.x, sc0.roadgraph_points.y, sc0.roadgraph_points.z,
        sc0.roadgraph_points.dir_x, sc0.roadgraph_points.dir_y,
        sc0.roadgraph_points.types, sc0.roadgraph_points.valid,
        sc0.sdc_paths.x,
        sc0.sdc_paths.y,
        sc0.sdc_paths.arc_length,
        sc0.sdc_paths.valid,
        sc0.sdc_paths.on_route[:, :, 0],
        init_steps=11, build_other=True,
    )
    assert gp0[0].shape[0] == 0

    # Invalid obs_mode in ext_init_cuda raises JaxRuntimeError
    with pytest.raises(Exception):
        jax.block_until_ready(
            _ck.ext_init_cuda(
                lt.x, lt.y, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.object_types,
                rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
                sp.x, sp.y, sp.ids, sp.valid, sp_onr,
                tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
                gp[0], gp[2], gp[4], gp[5], gp[6], gp[8], gp[11], gp[12],
                init_steps=11, obs_mode=9, win_steps=5,
            ),
        )

    # Invalid dynamics_mode in ext_step_cuda raises JaxRuntimeError
    init_bufs = _ck.ext_init_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc.object_metadata.object_types,
        rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
        sp.x, sp.y, sp.ids, sp.valid, sp_onr,
        tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
        gp[0], gp[2], gp[4], gp[5], gp[6], gp[8], gp[11], gp[12],
        init_steps=11, obs_mode=0, win_steps=1,
    )
    sdc_b, obs_b, wv_b, wm_b, ws_b, pmax_b, prl_b = init_bufs
    with pytest.raises(Exception):
        jax.block_until_ready(
            _ck.ext_step_cuda(
                sdc_b, obs_b, wv_b, wm_b, ws_b,
                jnp.zeros((1,), dtype=jnp.bool_), jnp.zeros((1,), dtype=jnp.int32),
                pmax_b, prl_b, jnp.full((14, 1, 14), -2.0, dtype=jnp.float32),
                jnp.zeros((1, 2), dtype=jnp.float32), jnp.int32(0),
                lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.is_sdc, sc.object_metadata.object_types,
                rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
                sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr,
                tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
                gp,
                init_steps=11, num_steps=14, dynamics_mode=7, obs_mode=0, win_steps=1,
                dt=0.1, max_accel=6.0, max_steering=0.3, normalize_actions=True, allow_injection=True, term_mask=6,
            ),
        )


# ---------------------------------------------------------------------------
# 4. GymWrapper fused reset/step parity + subclass override safety
# ---------------------------------------------------------------------------


def test_gym_wrapper_fused_step_parity_and_subclass_override():
    sc = _make_synthetic_scenario(seed=9)
    base_env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=_OBS_CFG,
        termination_keys=("offroad", "overlap"),
    ).env.env  # ObservationWrapper(PlanningAgentEnvironment)

    class _UnfusedGym(wrappers.GymWrapper):
        def observe(self, state):
            return super().observe(state)

    g_fused = wrappers.GymWrapper(base_env, iter([sc, sc]), termination_keys=("offroad", "overlap"))
    g_unfused = _UnfusedGym(base_env, iter([sc, sc]), termination_keys=("offroad", "overlap"))
    assert g_fused._use_fused_step is True
    assert g_unfused._use_fused_step is False

    o1, _ = g_fused.reset()
    o2, _ = g_unfused.reset()
    np.testing.assert_allclose(np.asarray(o1), np.asarray(o2), rtol=0, atol=1e-5)

    for s in range(5):
        a = np.array([0.05 * (s - 2), 0.01], dtype=np.float32)
        r1 = g_fused.step(a)
        r2 = g_unfused.step(a)
        np.testing.assert_allclose(np.asarray(r1[0]), np.asarray(r2[0]), rtol=0, atol=1e-5)
        np.testing.assert_allclose(np.asarray(r1[1]), np.asarray(r2[1]), rtol=0, atol=1e-5)
        assert int(r1[2]) == int(r2[2]) and bool(r1[3]) == bool(r2[3])
        for k in r2[4]:
            np.testing.assert_allclose(np.asarray(r1[4][k]), np.asarray(r2[4][k]), rtol=0, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. BatchedEvalSession & evaluate_policy parity, edge cases, and fallbacks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dyn_kind", "obs_mode", "framework"),
    [
        ("bicycle", "vec", "jax"),
        ("bicycle", "state_window", "jax"),
        ("bicycle", "none", "numpy"),
        ("state", "state_window", "jax"),
        ("state", "vec", "numpy"),
    ],
)
def test_batched_eval_session_parity_vs_fallback(dyn_kind, obs_mode, framework):
    dyn = dynamics.InvertibleBicycleModel(normalize_actions=True) if dyn_kind == "bicycle" else dynamics.StateDynamics()
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dyn,
        sdc_paths_from_data=True,
        observation_type="vec" if obs_mode == "vec" else None,
        observation_config=_OBS_CFG if obs_mode == "vec" else None,
        termination_keys=("offroad", "overlap"),
    )
    sc_batch = _stack_scenarios([_make_synthetic_scenario(seed=i, num_timesteps=25) for i in range(4)])

    sess_main = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=6, framework=framework)
    sess_fb = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=6, framework="jax")

    b_main = sess_main.reset(sc_batch, rng_key=jax.random.PRNGKey(0))
    if _ck.is_available():
        assert sess_main.backend == "cuda_ext"
    else:
        assert sess_main.backend == "jax_fallback"

    old_disable = os.environ.get("VMAX_DISABLE_CUDA_KERNELS")
    os.environ["VMAX_DISABLE_CUDA_KERNELS"] = "1"
    try:
        b_fb = sess_fb.reset(sc_batch, rng_key=jax.random.PRNGKey(0))
    finally:
        if old_disable is None:
            os.environ.pop("VMAX_DISABLE_CUDA_KERNELS", None)
        else:
            os.environ["VMAX_DISABLE_CUDA_KERNELS"] = old_disable
    assert sess_fb.backend == "jax_fallback"

    rng = np.random.default_rng(123)
    sc_sq = jax.tree.map(lambda x: x[:, 0], sc_batch)
    for step_i in range(sess_main.num_steps):
        if obs_mode == "vec":
            np.testing.assert_allclose(np.asarray(b_main.obs), np.asarray(b_fb.obs), rtol=0, atol=1e-4)
        elif obs_mode == "state_window":
            np.testing.assert_allclose(
                np.asarray(b_main.state_window.hist_vals),
                np.asarray(b_fb.state_window.hist_vals),
                rtol=0,
                atol=1e-4,
            )
            np.testing.assert_array_equal(
                np.asarray(b_main.state_window.hist_valid), np.asarray(b_fb.state_window.hist_valid),
            )
            np.testing.assert_array_equal(
                np.asarray(b_main.state_window.win_start), np.asarray(b_fb.state_window.win_start),
            )
        else:
            assert b_main.obs is None and b_main.state_window is None

        if dyn_kind == "bicycle":
            acts_np = rng.uniform(-0.15, 0.15, size=(4, 2)).astype(np.float32)
        else:
            t_next = 11 + step_i
            lt = sc_sq.log_trajectory
            acts_np = np.stack(
                [
                    np.asarray(lt.x[:, 0, t_next]),
                    np.asarray(lt.y[:, 0, t_next]),
                    np.asarray(lt.yaw[:, 0, t_next]),
                    np.asarray(lt.vel_x[:, 0, t_next]),
                    np.asarray(lt.vel_y[:, 0, t_next]),
                ],
                axis=-1,
            )
        acts_in = acts_np if framework == "numpy" else jnp.asarray(acts_np)
        b_main = sess_main.step(acts_in)

        os.environ["VMAX_DISABLE_CUDA_KERNELS"] = "1"
        try:
            b_fb = sess_fb.step(jnp.asarray(acts_np))
        finally:
            if old_disable is None:
                os.environ.pop("VMAX_DISABLE_CUDA_KERNELS", None)
            else:
                os.environ["VMAX_DISABLE_CUDA_KERNELS"] = old_disable

        # Mid-episode finalize() must not corrupt subsequent steps
        if step_i == 3:
            mid_ep, mid_st = sess_main.finalize()
            assert int(np.max(np.asarray(mid_st))) <= 4
            assert len(mid_ep) >= 14

    ep_m, st_m = sess_main.finalize()
    ep_f, st_f = sess_fb.finalize()
    np.testing.assert_array_equal(np.asarray(st_m), np.asarray(st_f))
    for k in ep_f:
        np.testing.assert_allclose(np.asarray(ep_m[k]), np.asarray(ep_f[k]), rtol=0, atol=1e-4)

    # Verify sdc_trajectory property matches
    np.testing.assert_allclose(
        np.asarray(sess_main.sdc_trajectory), np.asarray(sess_fb.sdc_trajectory), rtol=0, atol=1e-4,
    )


def test_evaluate_policy_padded_tail_early_stop_and_error_guards():
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=_OBS_CFG,
        termination_keys=("offroad", "overlap"),
    )
    b1 = _stack_scenarios([_make_synthetic_scenario(seed=i, num_timesteps=25) for i in range(4)])
    b2 = _stack_scenarios([_make_synthetic_scenario(seed=10 + i, num_timesteps=25) for i in range(4)])
    # Second batch is padded with valid_count=2 -> total evaluated must be 6!
    data_gen = [(b1, 4), (b2, 2)]

    def _custom_policy(batch: StepBatch):
        assert batch.obs is not None
        return np.zeros((batch.batch_size, 2), dtype=np.float32)

    res = evaluate_policy(
        _custom_policy,
        env.env,  # plain BraxWrapper (no VmapWrapper!) also accepted
        data_gen,
        obs_mode="auto",
        framework="numpy",
        check_done_every=5,
    )
    assert len(res["episode_length"]) == 6
    assert len(res["nuplan_aggregate_score"]) == 6
    assert len(res["vmax_aggregate_score"]) == 6

    # Verify error guards on BatchedEvalSession
    sess = BatchedEvalSession(env, obs_mode="vec")
    with pytest.raises(RuntimeError):
        sess.step(jnp.zeros((4, 2), dtype=jnp.float32))
    sess.reset(b1)
    with pytest.raises(ValueError):
        sess.step(jnp.zeros((4, 5), dtype=jnp.float32))  # wrong action dim
    for _ in range(sess.num_steps):
        sess.step(jnp.zeros((4, 2), dtype=jnp.float32))
    with pytest.raises(RuntimeError):
        sess.step(jnp.zeros((4, 2), dtype=jnp.float32))  # past horizon

    with pytest.raises(ValueError):
        BatchedEvalSession(env, obs_mode="bad_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BatchedEvalSession(env, framework="bad_fw")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BatchedEvalSession(env, window_steps=0)


def test_dlpack_action_interop_and_numpy_reporting_fast_path():
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    b1 = _stack_scenarios([_make_synthetic_scenario(seed=i, num_timesteps=25) for i in range(2)])
    sess = BatchedEvalSession(env, obs_mode="state_window", window_steps=5, framework="jax")
    sess.reset(b1)

    # Generic __dlpack__ wrapper around a JAX array tests the official jax.dlpack.from_dlpack path
    raw_act = jnp.zeros((2, 2), dtype=jnp.float32)

    class _DlpackBox:
        def __dlpack__(self, **kwargs):
            return raw_act.__dlpack__(**kwargs)

        def __dlpack_device__(self):
            return raw_act.__dlpack_device__()

    sb = sess.step(_DlpackBox())
    assert sb.step_index == 1
    assert sb.state_window is not None and sb.state_window.hist_vals.shape == (2, 7, 8, 5)
    ep_jax, st_jax = sess.finalize()

    # Compare GPU/JAX append_episode_metrics vs host NumPy fast path
    ep_np = {k: np.asarray(v) for k, v in ep_jax.items()}
    st_np = np.asarray(st_jax)
    m_jax = append_episode_metrics(st_jax, {"episode_length": [], "accuracy": []}, ep_jax, ["offroad", "overlap"], 2)
    m_np = append_episode_metrics(st_np, {"episode_length": [], "accuracy": []}, ep_np, ["offroad", "overlap"], 2)
    assert set(m_jax.keys()) == set(m_np.keys())
    for k in m_jax:
        np.testing.assert_allclose(np.asarray(m_jax[k]), np.asarray(m_np[k]), rtol=0, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. Hardware-adaptive external eval config (GPU tiers + CPU fallback + overrides)
# ---------------------------------------------------------------------------


def test_recommend_external_eval_config_tiers_cpu_fallback_and_overrides():
    hw_24g = HardwareProfile(
        logical_cpus=32,
        physical_cores=16,
        effective_cores=32.0,
        cgroup_cpu_limit=None,
        total_ram_bytes=128 * GIB,
        available_ram_bytes=96 * GIB,
        cgroup_memory_limit_bytes=None,
        gpus=(GpuDeviceInfo(index=0, name="RTX 4090", total_vram_bytes=24 * GIB, free_vram_bytes=22 * GIB),),
        jax_gpu_available=True,
    )
    hw_8g = HardwareProfile(
        logical_cpus=16,
        physical_cores=8,
        effective_cores=16.0,
        cgroup_cpu_limit=None,
        total_ram_bytes=32 * GIB,
        available_ram_bytes=24 * GIB,
        cgroup_memory_limit_bytes=None,
        gpus=(GpuDeviceInfo(index=0, name="RTX 4060", total_vram_bytes=8 * GIB, free_vram_bytes=7 * GIB),),
        jax_gpu_available=True,
    )
    hw_cpu = HardwareProfile(
        logical_cpus=16,
        physical_cores=8,
        effective_cores=16.0,
        cgroup_cpu_limit=None,
        total_ram_bytes=32 * GIB,
        available_ram_bytes=24 * GIB,
        cgroup_memory_limit_bytes=None,
        gpus=(),
        jax_gpu_available=False,
    )

    c24 = vmax_hw.recommend_vmax_runtime_config(hardware=hw_24g, policy_type="external", max_num_objects=128)
    c8 = vmax_hw.recommend_vmax_runtime_config(hardware=hw_8g, policy_type="external", max_num_objects=128)
    ccpu = vmax_hw.recommend_vmax_runtime_config(hardware=hw_cpu, policy_type="external", max_num_objects=128)

    assert c24.backend == "gpu" and 64 <= c24.eval_batch_size <= 384
    assert c8.backend == "gpu" and 16 <= c8.eval_batch_size < c24.eval_batch_size
    if vmax_hw._has_vmax_cpu_eval_accelerator():
        assert ccpu.backend == "cpu" and ccpu.eval_batch_size == 16
        old_dis = os.environ.get("VMAX_DISABLE_CPU_KERNELS")
        os.environ["VMAX_DISABLE_CPU_KERNELS"] = "1"
        try:
            ccpu_fb = vmax_hw.recommend_vmax_runtime_config(
                hardware=hw_cpu, policy_type="external", max_num_objects=128,
            )
            assert ccpu_fb.backend == "cpu" and 1 <= ccpu_fb.eval_batch_size <= 4
        finally:
            if old_dis is None:
                os.environ.pop("VMAX_DISABLE_CPU_KERNELS", None)
            else:
                os.environ["VMAX_DISABLE_CPU_KERNELS"] = old_dis
    else:
        assert ccpu.backend == "cpu" and 1 <= ccpu.eval_batch_size <= 4

    # Explicit manual overrides always win
    c_man = recommend_external_eval_config(batch_size=77, num_workers=3, prefetch_size=5, backend="cpu")
    assert c_man.backend == "cpu"
    assert c_man.eval_batch_size == 77
    assert c_man.num_workers == 3
    assert c_man.prefetch_size == 5
    assert "eval_batch_size" in c_man.overrides


# ---------------------------------------------------------------------------
# 7. Regression tests: wide state_window, early-termination freeze, wrappers,
#    GymWrapper(observation_type=None), and real PyTorch CUDA DLPack interop
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("window_steps", [22, 40])
def test_state_window_wide_horizon_no_wrap_and_no_future_leakage(window_steps):
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    sc_b = _stack_scenarios(
        [_make_synthetic_scenario(seed=i, num_timesteps=30) for i in range(2)], with_extra_dim=False,
    )
    eff_win = min(window_steps, 30)

    sess_c = BatchedEvalSession(env, obs_mode="state_window", window_steps=window_steps, framework="jax")
    sb_c = sess_c.reset(sc_b)

    old_disable = os.environ.get("VMAX_DISABLE_CUDA_KERNELS")
    os.environ["VMAX_DISABLE_CUDA_KERNELS"] = "1"
    try:
        sess_f = BatchedEvalSession(env, obs_mode="state_window", window_steps=window_steps, framework="jax")
        sb_f = sess_f.reset(sc_b)
    finally:
        if old_disable is None:
            os.environ.pop("VMAX_DISABLE_CUDA_KERNELS", None)
        else:
            os.environ["VMAX_DISABLE_CUDA_KERNELS"] = old_disable

    # At t_cur=10 with window_steps >= 12, win_start must clamp to 0 (never wrap to end of episode)
    assert np.asarray(sb_c.state_window.win_start).tolist() == [0, 0]
    assert np.asarray(sb_f.state_window.win_start).tolist() == [0, 0]
    assert sb_c.state_window.hist_vals.shape == (2, 7, 8, eff_win)
    # Causal check: timesteps > 10 must be strictly invalid (-1.0 / False) for BOTH SDC and non-SDC
    hv_c = np.asarray(sb_c.state_window.hist_vals)
    hm_c = np.asarray(sb_c.state_window.hist_valid)
    assert np.all(hm_c[:, :, 11:] == False)
    assert np.all(hv_c[:, :, :, 11:] == -1.0)
    np.testing.assert_allclose(hv_c, np.asarray(sb_f.state_window.hist_vals), rtol=0, atol=1e-5)
    np.testing.assert_array_equal(hm_c, np.asarray(sb_f.state_window.hist_valid))

    # Step across the t_cur < eff_win - 1 -> t_cur >= eff_win - 1 boundary
    for k in range(15):
        act = jnp.full((2, 2), 0.02 * (k % 3 - 1), dtype=jnp.float32)
        sb_c = sess_c.step(act)
        os.environ["VMAX_DISABLE_CUDA_KERNELS"] = "1"
        try:
            sb_f = sess_f.step(act)
        finally:
            if old_disable is None:
                os.environ.pop("VMAX_DISABLE_CUDA_KERNELS", None)
            else:
                os.environ["VMAX_DISABLE_CUDA_KERNELS"] = old_disable
        t_cur = 11 + k
        exp_start = max(0, min(t_cur - eff_win + 1, 30 - eff_win))
        assert np.asarray(sb_c.state_window.win_start).tolist() == [exp_start, exp_start]
        assert np.asarray(sb_f.state_window.win_start).tolist() == [exp_start, exp_start]
        np.testing.assert_allclose(
            np.asarray(sb_c.state_window.hist_vals), np.asarray(sb_f.state_window.hist_vals), rtol=0, atol=1e-4,
        )
        np.testing.assert_array_equal(
            np.asarray(sb_c.state_window.hist_valid), np.asarray(sb_f.state_window.hist_valid),
        )


@pytest.mark.parametrize(
    ("obs_mode", "donate_outputs"),
    [("state_window", False), ("state_window", True), ("vec", False)],
)
def test_early_termination_freezes_timestep_window_and_obs_parity(obs_mode, donate_outputs):
    s_off = _make_synthetic_scenario(seed=0, num_timesteps=25)
    s_off = s_off.replace(roadgraph_points=s_off.roadgraph_points.replace(y=s_off.roadgraph_points.y + 20.0))
    s_ok = _make_synthetic_scenario(seed=1, num_timesteps=25)
    sc_b = _stack_scenarios([s_off, s_ok], with_extra_dim=False)

    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec" if obs_mode == "vec" else None,
        observation_config=_OBS_CFG if obs_mode == "vec" else None,
        termination_keys=("offroad", "overlap"),
    )
    win_h = 11
    sess_c = BatchedEvalSession(
        env, obs_mode=obs_mode, window_steps=win_h, framework="jax", donate_outputs=donate_outputs,
    )
    sess_c.reset(sc_b)

    old_disable = os.environ.get("VMAX_DISABLE_CUDA_KERNELS")
    os.environ["VMAX_DISABLE_CUDA_KERNELS"] = "1"
    try:
        sess_f = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=win_h, framework="jax")
        sess_f.reset(sc_b)
    finally:
        if old_disable is None:
            os.environ.pop("VMAX_DISABLE_CUDA_KERNELS", None)
        else:
            os.environ["VMAX_DISABLE_CUDA_KERNELS"] = old_disable

    frozen_obs0 = None
    frozen_hv0 = None
    for k in range(6):
        act = jnp.full((2, 2), 0.1 * (k + 1), dtype=jnp.float32)
        sb_c = sess_c.step(act)
        os.environ["VMAX_DISABLE_CUDA_KERNELS"] = "1"
        try:
            sb_f = sess_f.step(act)
        finally:
            if old_disable is None:
                os.environ.pop("VMAX_DISABLE_CUDA_KERNELS", None)
            else:
                os.environ["VMAX_DISABLE_CUDA_KERNELS"] = old_disable

        # Scenario 0 terminates at step 1 (timestep=11) and must stay frozen while scenario 1 advances
        assert np.asarray(sb_c.done).tolist() == [True, False]
        assert np.asarray(sb_c.steps).tolist() == [1, k + 1]
        assert np.asarray(sb_c.timestep).tolist() == [11, 11 + k]
        assert np.asarray(sb_f.timestep).tolist() == [11, 11 + k]
        assert np.asarray(sb_f.steps).tolist() == [1, k + 1]
        if obs_mode == "state_window":
            ws_c = np.asarray(sb_c.state_window.win_start)
            ts_c = np.asarray(sb_c.state_window.timestep)
            t_loc = ts_c - ws_c
            assert np.all((t_loc >= 0) & (t_loc < win_h))
            hv_c = np.asarray(sb_c.state_window.hist_vals)
            hv_f = np.asarray(sb_f.state_window.hist_vals)
            np.testing.assert_allclose(hv_c, hv_f, rtol=0, atol=1e-4)
            np.testing.assert_array_equal(
                np.asarray(sb_c.state_window.hist_valid), np.asarray(sb_f.state_window.hist_valid),
            )
            if k == 0:
                frozen_hv0 = hv_c[0].copy()
            else:
                np.testing.assert_array_equal(hv_c[0], frozen_hv0)
        else:
            o_c = np.asarray(sb_c.obs)
            o_f = np.asarray(sb_f.obs)
            np.testing.assert_allclose(o_c, o_f, rtol=0, atol=1e-4)
            if k == 0:
                frozen_obs0 = o_c[0].copy()
            else:
                np.testing.assert_array_equal(o_c[0], frozen_obs0)

    np.testing.assert_allclose(
        np.asarray(sess_c.sdc_trajectory), np.asarray(sess_f.sdc_trajectory), rtol=0, atol=1e-4,
    )


def test_batched_eval_session_wrapper_chains_and_termination_keys_override():
    sc_b = _stack_scenarios(
        [_make_synthetic_scenario(seed=i, num_timesteps=25) for i in range(2)], with_extra_dim=False,
    )

    # 1. NoisyInitWrapper and SDCPathWrapper inside VmapWrapper fall back cleanly without crashing
    for kw in (
        {"noisy_init": True, "sdc_paths_from_data": True},
        {"noisy_init": False, "sdc_paths_from_data": False},
    ):
        env_w = make_env_for_evaluation(
            max_num_objects=8,
            dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
            observation_type=None,
            termination_keys=("offroad", "overlap"),
            **kw,
        )
        sess = BatchedEvalSession(env_w, obs_mode="state_window", window_steps=6)
        sb0 = sess.reset(sc_b, rng_key=jax.random.PRNGKey(0))
        assert sess.backend == "jax_fallback"
        assert sb0.state_window is not None and sb0.state_window.hist_vals.shape == (2, 7, 8, 6)
        sb1 = sess.step(jnp.zeros((2, 2), dtype=jnp.float32))
        # With default donate_outputs=False, sb0's JAX buffers must remain alive after step()
        assert np.asarray(sb0.done).tolist() == [False, False]
        assert np.asarray(sb0.steps).tolist() == [0, 0]
        assert sb1.step_index == 1
        ep, st = sess.finalize()
        assert len(ep) >= 14 and st.shape == (2, 1)

    # 2. Explicit termination_keys override is honored without mutating caller's env
    env_std = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    sess_ov = BatchedEvalSession(env_std, obs_mode="none", termination_keys=("offroad", "overlap", "run_red_light"))
    assert sess_ov.termination_keys == ("offroad", "overlap", "run_red_light")
    assert tuple(env_std.env._termination_keys) == ("offroad", "overlap")
    sess_ov.reset(sc_b)
    sess_ov.step(jnp.zeros((2, 2), dtype=jnp.float32))

    # 3. evaluate_policy rejects max_steps < 1
    with pytest.raises(ValueError):
        evaluate_policy(lambda b: np.zeros((b.batch_size, 2), dtype=np.float32), env_std, [sc_b], max_steps=0)


def test_make_gym_env_without_observation_wrapper():
    from vmax.simulator import make_gym_env

    sc0 = _make_synthetic_scenario(seed=0)
    sc1 = _make_synthetic_scenario(seed=1)
    g = make_gym_env(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        observation_type=None,
        data_generator=iter([sc0, sc1]),
    )
    assert g.observation_space is None
    obs0, _ = g.reset()
    assert isinstance(obs0, datatypes.SimulatorState)
    obs1, rew, term, trunc, info = g.step(np.zeros((2,), dtype=np.float32))
    assert isinstance(obs1, datatypes.SimulatorState)
    assert jnp.isfinite(rew) and "offroad" in info and not bool(term) and not bool(trunc)


def test_torch_dlpack_interop_and_donate_outputs_safety():
    torch = pytest.importorskip("torch")
    if jax.default_backend() == "gpu" and not torch.cuda.is_available():
        pytest.skip("PyTorch CUDA not available alongside JAX GPU")
    dev = "cuda" if (jax.default_backend() == "gpu" and torch.cuda.is_available()) else "cpu"

    s_off = _make_synthetic_scenario(seed=0, num_timesteps=25)
    s_off = s_off.replace(roadgraph_points=s_off.roadgraph_points.replace(y=s_off.roadgraph_points.y + 20.0))
    s_ok = _make_synthetic_scenario(seed=1, num_timesteps=25)
    sc_b = _stack_scenarios([s_off, s_ok], with_extra_dim=False)

    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    # donate_outputs=True with framework="torch" must NOT crash with PJRT external-reference error
    sess_t = BatchedEvalSession(env, obs_mode="state_window", window_steps=22, framework="torch", donate_outputs=True)
    sess_j = BatchedEvalSession(env, obs_mode="state_window", window_steps=22, framework="jax", donate_outputs=False)
    sb_t = sess_t.reset(sc_b)
    sb_j = sess_j.reset(sc_b)
    assert isinstance(sb_t.state_window.hist_vals, torch.Tensor)
    assert sb_t.state_window.hist_vals.device.type == dev
    assert sb_t.done.dtype == torch.bool and sb_t.timestep.dtype == torch.int32

    hv0_snap = sb_t.state_window.hist_vals.detach().cpu().numpy().copy()
    kept_refs = [sb_t]
    for k in range(4):
        act_t = torch.full((2, 2), 0.05 * (k + 1), dtype=torch.float16 if k == 1 else torch.float32, device=dev)
        if k == 2:
            act_t = act_t.t().contiguous().t()  # non-contiguous
        sb_t = sess_t.step(act_t)
        kept_refs.append(sb_t)
        sb_j = sess_j.step(jnp.full((2, 2), 0.05 * (k + 1), dtype=jnp.float32))
        np.testing.assert_allclose(
            sb_t.state_window.hist_vals.detach().cpu().numpy(),
            np.asarray(sb_j.state_window.hist_vals),
            rtol=0,
            atol=1e-4,
        )
        np.testing.assert_array_equal(sb_t.done.cpu().numpy(), np.asarray(sb_j.done))
        np.testing.assert_array_equal(sb_t.timestep.cpu().numpy(), np.asarray(sb_j.timestep))
        np.testing.assert_array_equal(sb_t.steps.cpu().numpy(), np.asarray(sb_j.steps))

    # Prior exported views remain intact because PyTorch outputs are never donated
    np.testing.assert_array_equal(kept_refs[0].state_window.hist_vals.detach().cpu().numpy(), hv0_snap)
    assert kept_refs[0].timestep.cpu().tolist() == [10, 10]
    assert kept_refs[-1].timestep.cpu().tolist() == [11, 14]

    # Fallback path (e.g. noisy_init=True) with framework="torch" must also avoid PJRT donation crash
    env_noisy = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        noisy_init=True,
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    sess_fb_t = BatchedEvalSession(
        env_noisy, obs_mode="state_window", window_steps=11, framework="torch", donate_outputs=True,
    )
    fb_sb0 = sess_fb_t.reset(sc_b, rng_key=jax.random.PRNGKey(0))
    assert sess_fb_t.backend == "jax_fallback"
    fb_hv0_snap = fb_sb0.state_window.hist_vals.detach().cpu().numpy().copy()
    fb_sb1 = sess_fb_t.step(torch.zeros((2, 2), dtype=torch.float32, device=dev))
    # Under NoisyInitWrapper (init_steps=1): s_off terminates on every noisy rollout and falls back
    # to the unperturbed reset at t=0 (done=False, steps=0), while s_ok completes 10 noisy steps to t=10.
    # Prior DLPack views must remain intact despite donate_outputs=True.
    np.testing.assert_array_equal(fb_sb0.state_window.hist_vals.detach().cpu().numpy(), fb_hv0_snap)
    assert fb_sb0.timestep.cpu().tolist() == [0, 10]
    assert fb_sb0.done.cpu().tolist() == [False, False]
    assert fb_sb0.steps.cpu().tolist() == [0, 0]
    assert fb_sb1.step_index == 1
    assert fb_sb1.timestep.cpu().tolist() == [1, 11]
    assert fb_sb1.done.cpu().tolist() == [True, False]
    assert fb_sb1.steps.cpu().tolist() == [1, 1]
    assert fb_sb1.state_window.hist_vals.device.type == dev


# ---------------------------------------------------------------------------
# 8. Direct CUDA stream launcher, PyTree obs export, self-pool VRAM, wrapper order
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("obs_mode", ["vec", "state_window", "none"])
@pytest.mark.parametrize("dyn_kind", ["bicycle", "state"])
def test_direct_torch_cuda_stream_bitexact_parity_and_lifecycle(obs_mode, dyn_kind):
    torch = pytest.importorskip("torch")
    if not (_ck.is_available() and torch.cuda.is_available()):
        pytest.skip("Requires CUDA FFI + PyTorch CUDA")

    dyn = dynamics.InvertibleBicycleModel(normalize_actions=True) if dyn_kind == "bicycle" else dynamics.StateDynamics()
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dyn,
        sdc_paths_from_data=True,
        observation_type="vec" if obs_mode == "vec" else None,
        observation_config=_OBS_CFG if obs_mode == "vec" else None,
        termination_keys=("offroad", "overlap"),
    )
    s_off = _make_synthetic_scenario(seed=0, num_timesteps=25)
    s_off = s_off.replace(roadgraph_points=s_off.roadgraph_points.replace(y=s_off.roadgraph_points.y + 20.0))
    s_ok = _make_synthetic_scenario(seed=1, num_timesteps=25)
    sc_b = _stack_scenarios([s_off, s_ok], with_extra_dim=False)

    sess_t = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=22, framework="torch")
    sess_j = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=22, framework="jax")
    sb_t = sess_t.reset(sc_b)
    sb_j = sess_j.reset(sc_b)
    assert sess_t.using_direct_cuda is True
    assert sess_j.using_direct_cuda is False

    kept = [sb_t]
    alt_stream = torch.cuda.Stream()
    for k in range(5):
        if dyn_kind == "bicycle":
            act_np = np.full((2, 2), 0.06 * (k - 1), dtype=np.float32)
        else:
            lt = sc_b.log_trajectory
            t_next = 11 + k
            act_np = np.stack(
                [
                    lt.x[:, 0, t_next],
                    lt.y[:, 0, t_next],
                    lt.yaw[:, 0, t_next],
                    lt.vel_x[:, 0, t_next],
                    lt.vel_y[:, 0, t_next],
                ],
                axis=-1,
            ).astype(np.float32)
        act_in = act_np if k == 3 else torch.as_tensor(act_np, device="cuda")
        if k == 2:
            with torch.cuda.stream(alt_stream):
                sb_t = sess_t.step(act_in)
        else:
            sb_t = sess_t.step(act_in)
        kept.append(sb_t)
        sb_j = sess_j.step(jnp.asarray(act_np))

        assert sess_t.all_done() == sess_j.all_done()
        np.testing.assert_array_equal(sb_t.done.cpu().numpy(), np.asarray(sb_j.done))
        np.testing.assert_array_equal(sb_t.steps.cpu().numpy(), np.asarray(sb_j.steps))
        np.testing.assert_array_equal(sb_t.timestep.cpu().numpy(), np.asarray(sb_j.timestep))
        if obs_mode == "vec":
            np.testing.assert_array_equal(sb_t.obs.cpu().numpy(), np.asarray(sb_j.obs))
        elif obs_mode == "state_window":
            np.testing.assert_array_equal(
                sb_t.state_window.hist_vals.cpu().numpy(), np.asarray(sb_j.state_window.hist_vals),
            )
            np.testing.assert_array_equal(
                sb_t.state_window.hist_valid.cpu().numpy(), np.asarray(sb_j.state_window.hist_valid),
            )
            np.testing.assert_array_equal(
                sb_t.state_window.win_start.cpu().numpy(), np.asarray(sb_j.state_window.win_start),
            )
        if k == 1:
            mid_ep, mid_st = sess_t.finalize()
            assert int(np.max(np.asarray(mid_st))) <= 2 and len(mid_ep) >= 14
            np.testing.assert_array_equal(
                sess_t.sdc_trajectory.cpu().numpy(), np.asarray(sess_j.sdc_trajectory),
            )

    ep_t, st_t = sess_t.finalize()
    ep_j, st_j = sess_j.finalize()
    np.testing.assert_array_equal(np.asarray(st_t), np.asarray(st_j))
    for k in ep_j:
        np.testing.assert_array_equal(np.asarray(ep_t[k]), np.asarray(ep_j[k]))

    # Re-reset with different batch size without finalize() must sync cleanly
    sess_t.reset(_stack_scenarios([s_ok], with_extra_dim=False))
    assert sess_t.using_direct_cuda is True and sess_t.batch_size == 1
    act_1 = torch.zeros((1, 2 if dyn_kind == "bicycle" else 5), dtype=torch.float32, device="cuda")
    sb_1 = sess_t.step(act_1)
    assert sb_1.steps.cpu().tolist() == [1]

    # CPU target device disables direct CUDA cleanly while remaining functional
    sess_cpu = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=6, framework="torch", torch_device="cpu")
    sess_cpu.reset(_stack_scenarios([s_ok], with_extra_dim=False))
    assert sess_cpu.using_direct_cuda is False
    sb_cpu = sess_cpu.step(torch.zeros((1, 2 if dyn_kind == "bicycle" else 5), dtype=torch.float32))
    assert sb_cpu.timestep.device.type == "cpu"


def test_obs_mode_vec_validation_and_pytree_obs_export():
    env_raw = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    with pytest.raises(ValueError, match="obs_mode='vec' requires"):
        BatchedEvalSession(env_raw, obs_mode="vec", framework="jax")

    # Unflattened tuple/dict observation exports cleanly to numpy & torch without crashing
    env_unflat = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=_OBS_CFG,
        termination_keys=("offroad", "overlap"),
    )
    env_unflat.env.env._flatten_observation = False
    sc_b = _stack_scenarios(
        [_make_synthetic_scenario(seed=i, num_timesteps=20) for i in range(2)], with_extra_dim=False,
    )
    sess_np = BatchedEvalSession(env_unflat, obs_mode="vec", framework="numpy")
    sb_np = sess_np.reset(sc_b)
    assert isinstance(sb_np.obs, tuple) and all(isinstance(x, np.ndarray) for x in jax.tree.leaves(sb_np.obs))
    sb_np2 = sess_np.step(np.zeros((2, 2), dtype=np.float32))
    assert isinstance(sb_np2.obs, tuple)

    torch = pytest.importorskip("torch")
    sess_t = BatchedEvalSession(env_unflat, obs_mode="vec", framework="torch")
    sb_t = sess_t.reset(sc_b)
    assert isinstance(sb_t.obs, tuple) and all(isinstance(x, torch.Tensor) for x in jax.tree.leaves(sb_t.obs))


def test_self_allocator_vram_credit_and_reversed_reward_wrapper_order(monkeypatch):
    # 1. Self-allocator credit restores batch size when JAX BFC pool holds free VRAM,
    #    while still respecting foreign GPU memory usage and active bytes_in_use.
    hw_prealloc = HardwareProfile(
        logical_cpus=32,
        physical_cores=16,
        effective_cores=32.0,
        cgroup_cpu_limit=None,
        total_ram_bytes=128 * GIB,
        available_ram_bytes=96 * GIB,
        cgroup_memory_limit_bytes=None,
        gpus=(GpuDeviceInfo(index=0, name="RTX 4090", total_vram_bytes=24 * GIB, free_vram_bytes=5 * GIB),),
        jax_gpu_available=True,
    )
    monkeypatch.setattr(vmax_hw, "_self_jax_pool_free_bytes", lambda n: [18 * GIB] * n)
    monkeypatch.setattr(vmax_hw, "_self_torch_cache_free_bytes", lambda n: [0] * n)
    adj = vmax_hw._adjust_hardware_for_self_allocators(hw_prealloc)
    assert adj.gpus[0].free_vram_bytes == 23 * GIB
    rec = vmax_hw.recommend_vmax_runtime_config(hardware=adj, policy_type="external", max_num_objects=128)
    assert rec.eval_batch_size >= 192

    # Foreign process occupies 16 GiB (free=2 GiB, own pool free=6 GiB) -> clamped to 8 GiB, NOT 24 GiB!
    hw_foreign = HardwareProfile(
        logical_cpus=32,
        physical_cores=16,
        effective_cores=32.0,
        cgroup_cpu_limit=None,
        total_ram_bytes=128 * GIB,
        available_ram_bytes=96 * GIB,
        cgroup_memory_limit_bytes=None,
        gpus=(GpuDeviceInfo(index=0, name="RTX 4090", total_vram_bytes=24 * GIB, free_vram_bytes=2 * GIB),),
        jax_gpu_available=True,
    )
    monkeypatch.setattr(vmax_hw, "_self_jax_pool_free_bytes", lambda n: [6 * GIB] * n)
    adj_f = vmax_hw._adjust_hardware_for_self_allocators(hw_foreign)
    assert adj_f.gpus[0].free_vram_bytes == 8 * GIB

    # 2. ObservationWrapper wrapping RewardLinearWrapper still locates _reward_config
    base_env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    ).env.env
    rew_cfg = {"comfort": 1.0, "progression": 1.0}
    stacked = wrappers.ObservationWrapper(wrappers.RewardLinearWrapper(base_env, rew_cfg), "vec", **_OBS_CFG)
    from vmax.simulator.wrappers.interfaces.brax import _find_reward_config

    assert _find_reward_config(stacked) == rew_cfg


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="CUDA GPU required")
def test_direct_torch_finalize_after_jax_session_no_cudagraph_error():
    """Regression: reusing _unpack_finalize_cuda across jax then direct-torch sessions."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("PyTorch CUDA not available")

    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    sc_b = _stack_scenarios(
        [_make_synthetic_scenario(seed=i, num_timesteps=25) for i in range(8)],
        with_extra_dim=False,
    )
    act_np = np.full((8, 2), 0.05, dtype=np.float32)

    # First compile & run _unpack_finalize_cuda via a JAX session at B=8.
    sess_j = BatchedEvalSession(env, obs_mode="state_window", window_steps=6, framework="jax")
    sess_j.reset(sc_b)
    act_j = jnp.asarray(act_np)
    for _ in range(5):
        sess_j.step(act_j)
    ep_j, st_j = sess_j.finalize()

    # Then run a direct-CUDA PyTorch session at the exact same B=8 and finalize().
    # Previously passing non-zero-offset PyTorch slice meta_i32[1] via DLPack triggered
    # CUDA_ERROR_INVALID_VALUE on cuGraphExecMemcpyNodeSetParams.
    sess_t = BatchedEvalSession(env, obs_mode="state_window", window_steps=6, framework="torch")
    sess_t.reset(sc_b)
    assert sess_t.using_direct_cuda is True
    act_t = torch.as_tensor(act_np, device="cuda")
    for _ in range(5):
        sess_t.step(act_t)
    ep_t, st_t = sess_t.finalize()

    np.testing.assert_array_equal(np.asarray(st_t), np.asarray(st_j))
    for k in ep_j:
        np.testing.assert_array_equal(np.asarray(ep_t[k]), np.asarray(ep_j[k]))
    sess_t.close()
    sess_j.close()


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="CUDA GPU required")
@pytest.mark.parametrize("obs_mode", ["vec", "state_window", "none"])
def test_direct_torch_dynamic_batch_nondefault_stream_parity(obs_mode):
    """Regression: direct-torch reset/step/all_done/finalize across dynamic B on non-default stream."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("PyTorch CUDA not available")

    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec" if obs_mode == "vec" else None,
        observation_config=_OBS_CFG if obs_mode == "vec" else None,
        termination_keys=("offroad", "overlap"),
    )
    sess_t = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=6, framework="torch")
    sess_j = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=6, framework="jax")
    rng = np.random.default_rng(77)
    s_nd = torch.cuda.Stream()

    for b_dim in (4, 1, 8, 2):
        sc_b = _stack_scenarios(
            [_make_synthetic_scenario(seed=100 + b_dim * 10 + i, num_timesteps=22) for i in range(b_dim)],
            with_extra_dim=False,
        )
        with torch.cuda.stream(s_nd):
            sb_t = sess_t.reset(sc_b)
        sb_j = sess_j.reset(sc_b)
        assert sess_t.using_direct_cuda is True
        s_nd.synchronize()
        np.testing.assert_array_equal(sb_t.done.cpu().numpy(), np.asarray(sb_j.done))
        np.testing.assert_array_equal(sb_t.steps.cpu().numpy(), np.asarray(sb_j.steps))

        # Step-0 finalize parity
        ep0_t, st0_t = sess_t.finalize()
        ep0_j, st0_j = sess_j.finalize()
        np.testing.assert_array_equal(np.asarray(st0_t), np.asarray(st0_j))
        for k in ep0_j:
            np.testing.assert_array_equal(np.asarray(ep0_t[k]), np.asarray(ep0_j[k]))

        for step_i in range(6):
            act_np = rng.uniform(-0.2, 0.2, size=(b_dim, 2)).astype(np.float32)
            with torch.cuda.stream(s_nd):
                if step_i == 2:
                    # Also verify passing a jax.Array action into direct-torch session.
                    sb_t = sess_t.step(jnp.asarray(act_np))
                else:
                    sb_t = sess_t.step(torch.as_tensor(act_np, device="cuda"))
            sb_j = sess_j.step(jnp.asarray(act_np))
            # Calling all_done() outside s_nd (on default stream) must sync cleanly.
            assert sess_t.all_done() == sess_j.all_done()
            s_nd.synchronize()
            np.testing.assert_array_equal(sb_t.done.cpu().numpy(), np.asarray(sb_j.done))
            np.testing.assert_array_equal(sb_t.steps.cpu().numpy(), np.asarray(sb_j.steps))
            if obs_mode == "vec":
                np.testing.assert_array_equal(sb_t.obs.cpu().numpy(), np.asarray(sb_j.obs))
            elif obs_mode == "state_window":
                np.testing.assert_array_equal(
                    sb_t.state_window.hist_vals.cpu().numpy(), np.asarray(sb_j.state_window.hist_vals),
                )
            if step_i == 2:
                epm_t, stm_t = sess_t.finalize()
                epm_j, stm_j = sess_j.finalize()
                np.testing.assert_array_equal(np.asarray(stm_t), np.asarray(stm_j))
                for k in epm_j:
                    np.testing.assert_array_equal(np.asarray(epm_t[k]), np.asarray(epm_j[k]))

        ep_t, st_t = sess_t.finalize()
        ep_j, st_j = sess_j.finalize()
        np.testing.assert_array_equal(np.asarray(st_t), np.asarray(st_j))
        for k in ep_j:
            np.testing.assert_array_equal(np.asarray(ep_t[k]), np.asarray(ep_j[k]))

    sess_t.close()
    sess_j.close()


# ---------------------------------------------------------------------------
# 9. PyTree StepBatch/StateWindow, jit_scan fusion, direct-host NumPy & reducer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("obs_mode", ["vec", "state_window"])
def test_step_batch_pytree_and_jit_scan_parity_and_fallback(obs_mode):
    """Verifies StepBatch/StateWindow PyTree, jit_scan='auto'/True parity, and safe fallback."""
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec" if obs_mode == "vec" else None,
        observation_config=_OBS_CFG if obs_mode == "vec" else None,
        termination_keys=("offroad", "overlap"),
    )
    s_off = _make_synthetic_scenario(seed=10, num_timesteps=22)
    s_off = s_off.replace(roadgraph_points=s_off.roadgraph_points.replace(y=s_off.roadgraph_points.y + 20.0))
    s_ok = _make_synthetic_scenario(seed=11, num_timesteps=22)
    sc_b1 = _stack_scenarios([s_off, s_ok], with_extra_dim=True)
    sc_b = _stack_scenarios([s_off, s_ok], with_extra_dim=False)

    # 1. Verify StateWindow & StepBatch work cleanly as JAX PyTrees inside @jax.jit.
    compile_count = 0

    @jax.jit
    def _jitted_policy(sb: StepBatch):
        nonlocal compile_count
        compile_count += 1
        if obs_mode == "vec":
            s = jnp.mean(jnp.nan_to_num(sb.obs, nan=0.0), axis=-1, keepdims=True)
        else:
            assert sb.state_window is not None
            s = jnp.mean(jnp.nan_to_num(sb.state_window.hist_vals, nan=0.0), axis=(1, 2, 3))[:, None]
        return jnp.tanh(jnp.concatenate([s, -0.5 * s], axis=-1)) * 0.1

    sess_chk = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=6, framework="jax")
    sb0 = sess_chk.reset(sc_b)
    a0 = _jitted_policy(sb0)
    sb1 = sess_chk.step(a0)
    _ = _jitted_policy(sb1)
    assert compile_count == 1  # No recompile when step_index increments 0 -> 1!
    sess_chk.close()

    # 2. evaluate_policy jit_scan='auto' vs jit_scan=False parity on both (B, 1) and (B,) shapes.
    for batch_sc in (sc_b1, sc_b):
        m_ref = evaluate_policy(
            _jitted_policy, env, [batch_sc], obs_mode=obs_mode, window_steps=6,
            framework="jax", max_steps=7, jit_scan=False,
        )
        m_auto = evaluate_policy(
            _jitted_policy, env, [batch_sc], obs_mode=obs_mode, window_steps=6,
            framework="jax", max_steps=7, jit_scan="auto",
        )
        assert set(m_ref.keys()) == set(m_auto.keys())
        for k in m_ref:
            np.testing.assert_allclose(
                np.asarray(m_auto[k], dtype=np.float64),
                np.asarray(m_ref[k], dtype=np.float64),
                rtol=0, atol=1e-6, equal_nan=True,
            )

    # 3. jit_scan=True with an impure/Python-branching policy falls back cleanly without error.
    seen_steps: list[int] = []

    def _impure_policy(sb: StepBatch):
        seen_steps.append(int(sb.step_index))
        return jnp.full((sb.batch_size, 2), 0.05 if int(sb.steps[0]) == 0 else -0.05, dtype=jnp.float32)

    m_imp_scan = evaluate_policy(
        _impure_policy, env, [sc_b], obs_mode=obs_mode, window_steps=6,
        framework="jax", max_steps=5, jit_scan=True,
    )
    assert len(seen_steps) == 5
    seen_steps.clear()
    m_imp_ref = evaluate_policy(
        _impure_policy, env, [sc_b], obs_mode=obs_mode, window_steps=6,
        framework="jax", max_steps=5, jit_scan=False,
    )
    for k in m_imp_ref:
        np.testing.assert_allclose(
            np.asarray(m_imp_scan[k], dtype=np.float64),
            np.asarray(m_imp_ref[k], dtype=np.float64),
            rtol=0, atol=1e-6, equal_nan=True,
        )

    # 4. Invalid jit_scan raises ValueError.
    with pytest.raises(ValueError, match="jit_scan"):
        evaluate_policy(_jitted_policy, env, [sc_b], obs_mode=obs_mode, framework="jax", jit_scan="bad")  # type: ignore[arg-type]


@pytest.mark.parametrize("obs_mode", ["vec", "state_window", "none"])
@pytest.mark.parametrize("dyn_kind", ["bicycle", "state"])
def test_direct_host_numpy_and_direct_metric_reducer_parity(obs_mode, dyn_kind):
    """Tests direct pinned-host NumPy GPU path, VmaxDirectReduceEpisodeMetrics, and (B,1)/() reset."""
    dyn = dynamics.InvertibleBicycleModel(normalize_actions=True) if dyn_kind == "bicycle" else dynamics.StateDynamics()
    act_dim = 2 if dyn_kind == "bicycle" else 5
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dyn,
        sdc_paths_from_data=True,
        observation_type="vec" if obs_mode == "vec" else None,
        observation_config=_OBS_CFG if obs_mode == "vec" else None,
        termination_keys=("offroad", "overlap"),
    )
    s_off = _make_synthetic_scenario(seed=20, num_timesteps=24)
    s_off = s_off.replace(roadgraph_points=s_off.roadgraph_points.replace(y=s_off.roadgraph_points.y + 20.0))
    s_ok0 = _make_synthetic_scenario(seed=21, num_timesteps=24)
    s_ok1 = _make_synthetic_scenario(seed=22, num_timesteps=24)

    sess_np = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=8, framework="numpy")
    sess_jx = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=8, framework="jax")
    rng = np.random.default_rng(505 + act_dim)

    # Multi-reset across (B=3, 1), () scalar, and (B=2,) shapes + lazy .static_scenario check
    batch_specs = [
        _stack_scenarios([s_off, s_ok0, s_ok1], with_extra_dim=True),
        s_ok0,
        _stack_scenarios([s_off, s_ok1], with_extra_dim=False),
    ]
    for sc_in in batch_specs:
        sb_n0 = sess_np.reset(sc_in)
        sess_jx.reset(sc_in)
        if jax.default_backend() == "gpu" and _ck.is_available():
            assert sess_np.using_direct_cuda is True
        # Lazy .static_scenario materialization must work identically for (B,1), (), and (B,)
        assert sess_np.static_scenario.shape == (sb_n0.batch_size,)
        # Step-0 _try_finalize_reduced must return None cleanly (steps==0 falls back to finalize)
        assert sess_np._try_finalize_reduced() is None

        # Snapshot step-0 NumPy outputs to verify immutability across later steps
        obs0_snap = sb_n0.obs.copy() if obs_mode == "vec" else None
        hv0_snap = sb_n0.state_window.hist_vals.copy() if obs_mode == "state_window" else None
        done0_snap = sb_n0.done.copy()
        steps0_snap = sb_n0.steps.copy()

        b_sz = sb_n0.batch_size
        for k in range(5):
            act_np = rng.uniform(-0.15, 0.15, size=(b_sz, act_dim)).astype(np.float32)
            sb_n = sess_np.step(act_np)
            sb_j = sess_jx.step(jnp.asarray(act_np))
            assert isinstance(sb_n.done, np.ndarray)
            assert isinstance(sb_n.steps, np.ndarray)
            assert sess_np.all_done() == sess_jx.all_done()
            np.testing.assert_array_equal(sb_n.done, np.asarray(sb_j.done))
            np.testing.assert_array_equal(sb_n.steps, np.asarray(sb_j.steps))
            np.testing.assert_array_equal(sb_n.timestep, np.asarray(sb_j.timestep))
            if obs_mode == "vec":
                np.testing.assert_array_equal(sb_n.obs, np.asarray(sb_j.obs))
            elif obs_mode == "state_window":
                np.testing.assert_array_equal(sb_n.state_window.hist_vals, np.asarray(sb_j.state_window.hist_vals))
                np.testing.assert_array_equal(sb_n.state_window.hist_valid, np.asarray(sb_j.state_window.hist_valid))
                np.testing.assert_array_equal(sb_n.state_window.win_start, np.asarray(sb_j.state_window.win_start))

        # Step-0 snapshots must be completely intact
        np.testing.assert_array_equal(sb_n0.done, done0_snap)
        np.testing.assert_array_equal(sb_n0.steps, steps0_snap)
        if obs0_snap is not None:
            np.testing.assert_array_equal(sb_n0.obs, obs0_snap)
        if hv0_snap is not None:
            np.testing.assert_array_equal(sb_n0.state_window.hist_vals, hv0_snap)

        ep_n, st_n = sess_np.finalize()
        ep_j, st_j = sess_jx.finalize()
        np.testing.assert_array_equal(np.asarray(st_n), np.asarray(st_j))
        for mk in ep_j:
            np.testing.assert_array_equal(np.asarray(ep_n[mk]), np.asarray(ep_j[mk]))

    sess_np.close()
    sess_jx.close()

    # End-to-end evaluate_policy parity exercising VmaxDirectReduceEpisodeMetrics vs append_episode_metrics
    sc_eval = _stack_scenarios([s_off, s_ok0, s_ok1], with_extra_dim=True)
    m_np = evaluate_policy(
        lambda sb: np.zeros((sb.batch_size, act_dim), dtype=np.float32),
        env, [(sc_eval, 2)], obs_mode=obs_mode, window_steps=8, framework="numpy", max_steps=6,
    )
    m_jx = evaluate_policy(
        lambda sb: jnp.zeros((sb.batch_size, act_dim), dtype=jnp.float32),
        env, [(sc_eval, 2)], obs_mode=obs_mode, window_steps=8, framework="jax", max_steps=6, jit_scan=False,
    )
    assert set(m_np.keys()) == set(m_jx.keys())
    for k in m_jx:
        np.testing.assert_allclose(
            np.asarray(m_np[k], dtype=np.float64),
            np.asarray(m_jx[k], dtype=np.float64),
            rtol=0, atol=1e-6, equal_nan=True,
        )


def test_lazy_rng_key_fallback_determinism():
    """Verifies _LazyRngKey preserves exact seed determinism on jax_fallback (NoisyInitWrapper)."""
    env_noisy = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        noisy_init=True,
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    sc0 = _stack_scenarios([_make_synthetic_scenario(seed=30, num_timesteps=25)], with_extra_dim=False)
    sc1 = _stack_scenarios([_make_synthetic_scenario(seed=31, num_timesteps=25)], with_extra_dim=False)

    def pol(sb: StepBatch) -> np.ndarray:
        return np.zeros((sb.batch_size, 2), dtype=np.float32)

    r1 = evaluate_policy(pol, env_noisy, [sc0, sc1], obs_mode="none", framework="numpy", seed=42, max_steps=4)
    r2 = evaluate_policy(pol, env_noisy, [sc0, sc1], obs_mode="none", framework="numpy", seed=42, max_steps=4)
    for k in r1:
        np.testing.assert_allclose(
            np.asarray(r1[k], dtype=np.float64),
            np.asarray(r2[k], dtype=np.float64),
            rtol=0, atol=0, equal_nan=True,
        )


def test_direct_metric_reducer_adversarial_nans_and_boundaries():
    """Adversarially tests VmaxDirectReduceEpisodeMetrics on NaN/+inf/-inf/steps=1/32/33/80."""
    import ctypes

    from vmax.scripts.evaluate._cuda_episode import _ALL14_ORDERED_KEYS
    from vmax.scripts.evaluate.reporting import _finalize_gpu_reduced_metrics, append_episode_metrics

    if not (jax.default_backend() == "gpu" and _ck.is_available()):
        pytest.skip("Requires CUDA GPU FFI")
    lib = _ck.get_direct_lib()
    if lib is None or getattr(lib, "VmaxDirectReduceEpisodeMetrics", None) is None:
        pytest.skip("Requires VmaxDirectReduceEpisodeMetrics")

    rng = np.random.default_rng(707)
    b_sz, s_len = 12, 80
    ep_np = rng.uniform(-1.0, 5.0, size=(14, b_sz, s_len)).astype(np.float32)
    steps_np = np.array([1, 2, 3, 5, 10, 31, 32, 33, 63, 64, 79, 80], dtype=np.int32)
    for m in range(14):
        ep_np[m, 2, 1] = np.nan   # NaN inside active window -> must propagate
        ep_np[m, 3, 7] = np.nan   # NaN after active window -> must NOT leak
        ep_np[m, 4, 0] = np.inf
        ep_np[m, 5, 0] = -np.inf
    ep_np[7, 6, :32] = 0.95
    ep_np[7, 7, 32] = 0.9499999
    ep_np[11, 8, :63] = 0.0
    ep_np[11, 8, 62] = 1e-6

    ep_j = jnp.asarray(ep_np)
    st_j = jnp.asarray(steps_np)
    jax.block_until_ready((ep_j, st_j))

    red_dev = ctypes.c_void_p(0)
    assert lib.VmaxDirectAllocDevice(0, 18 * b_sz * 4, ctypes.byref(red_dev)) == 0
    try:
        st_host = np.empty((b_sz,), dtype=np.int32)
        red_host = np.empty((18, b_sz), dtype=np.float32)
        ep_ptr = int(ep_j.__cuda_array_interface__["data"][0])
        st_ptr = int(st_j.__cuda_array_interface__["data"][0])
        err = int(
            lib.VmaxDirectReduceEpisodeMetrics(
                0, ctypes.c_void_p(0),
                ctypes.c_void_p(ep_ptr), ctypes.c_void_p(st_ptr), red_dev,
                ctypes.c_void_p(int(st_host.ctypes.data)), ctypes.c_void_p(int(red_host.ctypes.data)),
                b_sz, s_len,
            ),
        )
        assert err == 0
    finally:
        lib.VmaxDirectFreeDevice(0, red_dev)

    ep_dict = {k: ep_j[i] for i, k in enumerate(_ALL14_ORDERED_KEYS)}
    term_keys = ["offroad", "overlap"]
    m_dir = _finalize_gpu_reduced_metrics(
        st_host, red_host, _ALL14_ORDERED_KEYS, {"episode_length": [], "accuracy": []}, term_keys, b_sz,
    )
    m_ref = append_episode_metrics(st_j[:, None], {"episode_length": [], "accuracy": []}, ep_dict, term_keys, b_sz)
    assert set(m_dir.keys()) == set(m_ref.keys())
    for k in m_ref:
        a = np.asarray(m_dir[k], dtype=np.float64)
        b = np.asarray(m_ref[k], dtype=np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN mismatch in {k}"
        assert np.array_equal(np.isinf(a), np.isinf(b)), f"Inf mismatch in {k}"
        fin = np.isfinite(a) & np.isfinite(b)
        if np.any(fin):
            np.testing.assert_allclose(a[fin], b[fin], rtol=1e-5, atol=1e-5, err_msg=f"Mismatch in {k}")


def test_jit_scan_edge_cases_and_weakref_eviction():
    """Tests jit_scan obs_mode='none', max_steps>T, dur==0, and weakref cache eviction."""
    import functools
    import gc

    from vmax.scripts.evaluate import external as ext_mod

    env_vec = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=_OBS_CFG,
        termination_keys=("offroad", "overlap"),
    )
    sc = _stack_scenarios(
        [_make_synthetic_scenario(seed=41, num_timesteps=22), _make_synthetic_scenario(seed=42, num_timesteps=22)],
        with_extra_dim=False,
    )

    # 1. functools.partial(jax.jit) + obs_mode='none' + max_steps > num_steps + max_steps=1 (dur==0)
    @jax.jit
    def _pol_p(bias, sb: StepBatch):
        return jnp.full((sb.batch_size, 2), bias + jnp.float32(sb.step_index) * 0.01, dtype=jnp.float32)

    pol_partial = functools.partial(_pol_p, jnp.float32(0.03))
    for om, m_steps in (("none", 999), ("vec", 1)):
        m_s = evaluate_policy(
            pol_partial, env_vec, [sc], obs_mode=om, framework="jax", max_steps=m_steps, jit_scan="auto",
        )
        m_r = evaluate_policy(
            pol_partial, env_vec, [sc], obs_mode=om, framework="jax", max_steps=m_steps, jit_scan=False,
        )
        for k in m_r:
            np.testing.assert_allclose(
                np.asarray(m_s[k], dtype=np.float64),
                np.asarray(m_r[k], dtype=np.float64),
                rtol=0, atol=1e-6, equal_nan=True,
            )

    # 2. Weakref cache eviction across >10 distinct policy closures
    ext_mod._SCAN_RUNNER_CACHE.clear()
    for i in range(12):
        w = jnp.full((1,), float(i) * 0.005, dtype=jnp.float32)

        @jax.jit
        def _closure_pol(sb: StepBatch, _w=w):
            return jnp.broadcast_to(_w, (sb.batch_size, 2))

        evaluate_policy(_closure_pol, env_vec, [sc], obs_mode="vec", framework="jax", max_steps=2, jit_scan="auto")
        del _closure_pol, w
    gc.collect()
    assert len(ext_mod._SCAN_RUNNER_CACHE) <= ext_mod._SCAN_RUNNER_MAX_POLICIES
    if not (os.environ.get("NVTX_INJECTION64_PATH") or os.environ.get("CUDA_INJECTION64_PATH")):
        assert len(ext_mod._SCAN_RUNNER_CACHE) == 0


def test_direct_host_mid_finalize_and_multigpu_reuse():
    """Tests mid-episode finalize(), sdc_trajectory parity, shutdown-safe __del__, and multi-GPU reuse."""
    env_vec = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=_OBS_CFG,
        termination_keys=("offroad", "overlap"),
    )
    sc = _stack_scenarios(
        [_make_synthetic_scenario(seed=41, num_timesteps=22), _make_synthetic_scenario(seed=42, num_timesteps=22)],
        with_extra_dim=False,
    )

    # 1. Mid-episode finalize() + continued stepping + sdc_trajectory parity + shutdown-safe __del__
    rng = np.random.default_rng(515)
    s_np = BatchedEvalSession(env_vec, obs_mode="vec", framework="numpy")
    s_jx = BatchedEvalSession(env_vec, obs_mode="vec", framework="jax")
    s_np.reset(sc)
    s_jx.reset(sc)
    np.testing.assert_array_equal(s_np.sdc_trajectory, np.asarray(s_jx.sdc_trajectory))
    for _ in range(3):
        a = rng.uniform(-0.2, 0.2, size=(2, 2)).astype(np.float32)
        s_np.step(a)
        s_jx.step(jnp.asarray(a))
    ep_mid_n, st_mid_n = s_np.finalize()
    ep_mid_j, st_mid_j = s_jx.finalize()
    np.testing.assert_array_equal(np.asarray(st_mid_n), np.asarray(st_mid_j))
    for mk in ep_mid_j:
        np.testing.assert_array_equal(np.asarray(ep_mid_n[mk]), np.asarray(ep_mid_j[mk]))
    for _ in range(3):
        a = rng.uniform(-0.2, 0.2, size=(2, 2)).astype(np.float32)
        s_np.step(a)
        s_jx.step(jnp.asarray(a))
    np.testing.assert_array_equal(s_np.sdc_trajectory, np.asarray(s_jx.sdc_trajectory))
    ep_end_n, st_end_n = s_np.finalize()
    ep_end_j, st_end_j = s_jx.finalize()
    np.testing.assert_array_equal(np.asarray(st_end_n), np.asarray(st_end_j))
    for mk in ep_end_j:
        np.testing.assert_array_equal(np.asarray(ep_end_n[mk]), np.asarray(ep_end_j[mk]))
    s_np.close()
    s_np.__del__()
    s_jx.close()

    # 2. Multi-GPU session reuse (gpu:0 -> gpu:1) when >=2 GPUs are visible
    gpu_devs = [d for d in jax.devices() if d.platform == "gpu"]
    if len(gpu_devs) >= 2:
        sc0 = jax.device_put(sc, gpu_devs[0])
        sc1 = jax.device_put(sc, gpu_devs[1])
        for fw in ("jax", "numpy"):
            sess_mg = BatchedEvalSession(env_vec, obs_mode="vec", framework=fw)
            sess_mg.reset(sc0)
            a0 = (
                np.zeros((2, 2), dtype=np.float32)
                if fw == "numpy"
                else jnp.zeros((2, 2), dtype=jnp.float32, device=gpu_devs[0])
            )
            sess_mg.step(a0)
            sess_mg.reset(sc1)
            a1 = (
                np.zeros((2, 2), dtype=np.float32)
                if fw == "numpy"
                else jnp.zeros((2, 2), dtype=jnp.float32, device=gpu_devs[1])
            )
            sess_mg.step(a1)
            sess_mg.finalize()
            sess_mg.close()
        try:
            import torch
        except ImportError:
            torch = None
        if torch is not None and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            sess_t = BatchedEvalSession(env_vec, obs_mode="vec", framework="torch")
            sb0 = sess_t.reset(sc0)
            assert sess_t.using_direct_cuda is True and sb0.done.device == torch.device("cuda:0")
            sess_t.step(torch.zeros((2, 2), dtype=torch.float32, device="cuda:0"))
            r0 = sess_t._try_finalize_reduced()
            assert r0 is not None and sess_t.sdc_trajectory.device == torch.device("cuda:0")
            sb1 = sess_t.reset(sc1)
            assert sess_t.using_direct_cuda is True and sb1.done.device == torch.device("cuda:1")
            sess_t.step(torch.zeros((2, 2), dtype=torch.float32, device="cuda:1"))
            r1 = sess_t._try_finalize_reduced()
            assert r1 is not None and sess_t.sdc_trajectory.device == torch.device("cuda:1")
            np.testing.assert_allclose(r0[1], r1[1], rtol=0, atol=0, equal_nan=True)
            sess_t.close()


def test_noisy_init_fallback_horizon_parity_with_run_scenario_jit():
    """Verifies NoisyInitWrapper fallback scenarios run full unperturbed horizon matching run_scenario_jit."""
    import functools

    from vmax.scripts.evaluate import utils as eval_utils

    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        noisy_init=True,
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    reset_fn = jax.jit(env.reset)
    step_fn = functools.partial(eval_utils._inference.constant_step, env=env)
    zero_pol = lambda sb: jnp.zeros((sb.batch_size, 2), dtype=jnp.float32)  # noqa: E731

    # 1. Normal on-road batch without fallback keeps tight 14-step horizon (no extra no-op steps)
    s_ok = _make_synthetic_scenario(seed=1, num_timesteps=25)
    sc_ok = _stack_scenarios([s_ok], with_extra_dim=False)
    sess = BatchedEvalSession(env, obs_mode="none", framework="jax")
    sb_ok = sess.reset(sc_ok, rng_key=jax.random.PRNGKey(0))
    assert np.asarray(sb_ok.timestep).tolist() == [10]
    assert sess.num_steps == 14

    # 2. Narrow-corridor scenario fails all 8 steered noisy rollouts (falls back to t=0)
    #    yet survives all 24 straight zero-action steps to t=24; mixed batch [s_corridor, s_ok]
    #    must match run_scenario_jit bit-for-bit on both episodes.
    st = s_ok.log_trajectory
    sdc_i = int(np.argmax(np.asarray(s_ok.object_metadata.is_sdc)))
    x_arr = np.asarray(st.x).copy()
    y_arr = np.asarray(st.y).copy()
    l_arr = np.asarray(st.length).copy()
    w_arr = np.asarray(st.width).copy()
    v_arr = np.asarray(st.valid).copy()
    vx_arr = np.asarray(st.vel_x).copy()
    vy_arr = np.asarray(st.vel_y).copy()
    yaw_arr = np.asarray(st.yaw).copy()
    sdc_x0, sdc_y0 = float(x_arr[sdc_i, 0]), float(y_arr[sdc_i, 0])
    other_idxs = [i for i in range(st.x.shape[0]) if i != sdc_i]
    for oi, side in zip(other_idxs[:2], (+1.0, -1.0)):
        x_arr[oi, :] = sdc_x0 + 8.0
        y_arr[oi, :] = sdc_y0 + side * 2.5
        l_arr[oi, :] = 18.0
        w_arr[oi, :] = 2.4
        vx_arr[oi, :] = 0.0
        vy_arr[oi, :] = 0.0
        yaw_arr[oi, :] = 0.0
        v_arr[oi, :] = True
    s_corridor = s_ok.replace(
        log_trajectory=st.replace(
            x=jnp.asarray(x_arr), y=jnp.asarray(y_arr),
            length=jnp.asarray(l_arr), width=jnp.asarray(w_arr),
            vel_x=jnp.asarray(vx_arr), vel_y=jnp.asarray(vy_arr),
            yaw=jnp.asarray(yaw_arr), valid=jnp.asarray(v_arr),
        ),
    )
    sc_mix = _stack_scenarios([s_corridor, s_ok], with_extra_dim=False)
    sb_mix = sess.reset(sc_mix, rng_key=jax.random.PRNGKey(0))
    assert np.asarray(sb_mix.timestep).tolist() == [0, 10]
    assert sess.num_steps == 24

    m_ext = evaluate_policy(zero_pol, env, [sc_mix], obs_mode="none", framework="jax", seed=0)
    # Match exact per-batch RNG key split used by evaluate_policy(seed=0) -> split(PRNGKey(0))[1] -> split(..., 2)
    _, batch_key = jax.random.split(jax.random.PRNGKey(0))
    per_sc_keys = jax.random.split(batch_key, 2)

    @jax.jit
    def _run_ref_with_key(sc_1, reset_key):
        def _fixed_reset(s, _rk):
            return env.reset(s, reset_key[None, :])

        _fixed_reset.env = env  # type: ignore[attr-defined]
        return eval_utils.run_scenario_jit(sc_1, jax.random.PRNGKey(0), step_fn, _fixed_reset)

    m_ref: dict[str, list] = {"episode_length": [], "accuracy": []}
    for sc_single, sk in zip([s_corridor, s_ok], per_sc_keys):
        sc_1 = _stack_scenarios([sc_single], with_extra_dim=False)
        ep_1, st_1 = _run_ref_with_key(sc_1, sk)
        m_ref = append_episode_metrics(
            st_1[None, :], m_ref, {k: v[None, :] for k, v in ep_1.items()}, ["offroad", "overlap"], 1,
        )
    assert m_ext["episode_length"][0] == 24
    assert 1 <= m_ext["episode_length"][1] <= 14
    assert m_ext["episode_length"] == m_ref["episode_length"]
    for k in m_ref:
        np.testing.assert_allclose(
            np.asarray(m_ext[k], dtype=np.float64),
            np.asarray(m_ref[k], dtype=np.float64),
            rtol=1e-6, atol=1e-6, equal_nan=True,
        )

    # 3. Short horizon T=11: all noisy attempts reach t=10 (done=True), fallback to t=0 needs 10 steps
    s_short = _make_synthetic_scenario(seed=1, num_timesteps=11)
    sc_short = _stack_scenarios([s_short], with_extra_dim=False)
    ep_s, st_s = eval_utils.run_scenario_jit(sc_short, jax.random.PRNGKey(0), step_fn, reset_fn)
    m_s_ref = append_episode_metrics(
        st_s[None, :], {"episode_length": [], "accuracy": []},
        {k: v[None, :] for k, v in ep_s.items()}, ["offroad", "overlap"], 1,
    )
    m_s_ext = evaluate_policy(zero_pol, env, [sc_short], obs_mode="none", framework="jax", seed=0)
    assert m_s_ext["episode_length"] == [10]
    assert m_s_ext["episode_length"] == m_s_ref["episode_length"]
    for k in m_s_ref:
        np.testing.assert_allclose(
            np.asarray(m_s_ext[k], dtype=np.float64),
            np.asarray(m_s_ref[k], dtype=np.float64),
            rtol=1e-6, atol=1e-6, equal_nan=True,
        )
    sess.close()
