# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Parity and isolation tests covering route/collision metrics, mode propagation, distributions, and FP32 eval."""

from __future__ import annotations

import inspect
import itertools

import flax.struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from waymax import config as wm_config
from waymax import dataloader as wm_dl
from waymax import datatypes as wm_dt
from waymax import dynamics as wm_dyn
from waymax import env as wm_env
from waymax import metrics as wm_metrics
from waymax.utils import test_utils

import vmax
from vmax.agents import datatypes as vmax_dt
from vmax.agents import pipeline
from vmax.agents.networks import distributions
from vmax.simulator import make_env_for_evaluation, make_env_for_training, make_gym_env, wrappers
from vmax.simulator.metrics import at_fault_collision as afc_mod
from vmax.simulator.metrics import route as vmax_route
from vmax.simulator.sim_factory import make_multi_agent_env_for_evaluation
from vmax.simulator.wrappers import reward as reward_mod


OBS_CFG = {
    "obs_past_num_steps": 5,
    "objects": {"features": ["waypoints", "velocity", "yaw", "size", "valid"], "num_closest_objects": 8},
    "roadgraphs": {
        "features": ["waypoints", "direction", "types", "valid"],
        "roadgraph_top_k": 100,
        "interval": 1,
        "max_meters": 50,
    },
    "traffic_lights": {"features": ["waypoints", "state", "valid"], "num_closest_traffic_lights": 5},
    "path_target": {"features": ["waypoints"], "num_points": 10, "points_gap": 5},
}

REW_CFG_WITH_OFF_ROUTE = {
    "offroad": -1.0,
    "overlap": -1.0,
    "off_route": -1.0,
    "comfort": 0.5,
    "below_ttc": -0.5,
    "red_light": -1.0,
    "overspeed": -0.5,
    "lane_deviation": -0.5,
    "progression": 0.2,
}


@flax.struct.dataclass
class _DummyParams:
    policy: jax.Array


def _load_padded_route_state(batch_dims: tuple[int, ...] = (2,)) -> wm_dt.SimulatorState:
    cfg = wm_config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        max_num_objects=32,
        max_num_rg_points=30000,
        include_sdc_paths=True,
        num_paths=test_utils.ROUTE_NUM_PATHS,
        num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
        batch_dims=batch_dims,
        repeat=None,
    )
    state = next(wm_dl.simulator_state_generator(cfg))
    pad_n = 200

    def _pad_path(arr):
        if arr.ndim == len(batch_dims) + 2 and arr.shape[-1] == test_utils.ROUTE_NUM_POINTS_PER_PATH:
            pw = [(0, 0)] * (arr.ndim - 1) + [(0, pad_n)]
            val = False if arr.dtype == jnp.bool_ else (-1 if jnp.issubdtype(arr.dtype, jnp.integer) else -1.0)
            return jnp.pad(arr, pw, constant_values=val)
        return arr

    return state.replace(sdc_paths=jax.tree.map(_pad_path, state.sdc_paths))


def test_off_route_math_exact_shape_and_jump_isolation():
    """OffRouteMetric squeezes on_route and honors sdc_paths.ids in math_exact."""
    state = _load_padded_route_state(batch_dims=())
    metric = vmax_route.OffRouteMetric()

    with vmax.precision_mode("math_exact"):
        res = metric.compute(state)
        rew = reward_mod._compute_off_route_reward(state)
    assert res.value.shape == ()
    assert res.valid.shape == ()
    assert jnp.isfinite(res.value)
    assert rew.shape == ()
    assert jnp.isfinite(rew)

    # Synthetic multi-ID jump: id=1 ends at x=0, id=2 starts at x=40; SDC at (20, 0).
    # Without ids filtering, the phantom chord (0,0)-(40,0) would give dist=0.
    sdc_idx = int(jnp.argmax(state.object_metadata.is_sdc))
    t_idx = int(state.timestep)
    sim_traj = state.sim_trajectory.replace(
        x=state.sim_trajectory.x.at[sdc_idx, t_idx].set(20.0),
        y=state.sim_trajectory.y.at[sdc_idx, t_idx].set(0.0),
        valid=state.sim_trajectory.valid.at[sdc_idx, t_idx].set(True),
    )
    num_paths, num_pts = 2, 4
    px = jnp.array([[-10.0, 0.0, 40.0, 50.0], [100.0, 110.0, 120.0, 130.0]], jnp.float32)
    py = jnp.zeros((num_paths, num_pts), jnp.float32)
    pz = jnp.zeros((num_paths, num_pts), jnp.float32)
    pids = jnp.array([[1, 1, 2, 2], [3, 3, 3, 3]], jnp.int32)
    pvalid = jnp.ones((num_paths, num_pts), jnp.bool_)
    pon = jnp.array([[True], [False]], jnp.bool_)
    paths = wm_dt.Paths(
        x=px,
        y=py,
        z=pz,
        ids=pids,
        valid=pvalid,
        arc_length=jnp.zeros((num_paths, num_pts), jnp.float32),
        on_route=pon,
    )
    syn_state = state.replace(sim_trajectory=sim_traj, sdc_paths=paths)
    with vmax.precision_mode("math_exact"):
        res_jump = metric.compute(syn_state)
    # Closest true distance to valid segments [-10,0] and [40,50] is 20.0 m (> 2.05 m -> value=20.0).
    assert res_jump.value.shape == ()
    np.testing.assert_allclose(float(res_jump.value), 20.0, atol=1e-5)


def test_off_route_reward_uses_vmax_thresholds_not_waymax():
    """RewardLinearWrapper off_route uses V-Max thresholds (2.05 m / 1.225 m)."""
    state = _load_padded_route_state(batch_dims=())
    sdc_idx = int(jnp.argmax(state.object_metadata.is_sdc))
    t_idx = int(state.timestep)
    # Place SDC at y=3.0 m from the only on-route path (y=0) and off-route path at y=20.
    # Waymax OffRouteMetric returns 0.0 (threshold 5.0 m / 2.0 m), while V-Max OffRouteMetric returns 3.0.
    sim_traj = state.sim_trajectory.replace(
        x=state.sim_trajectory.x.at[sdc_idx, t_idx].set(10.0),
        y=state.sim_trajectory.y.at[sdc_idx, t_idx].set(3.0),
        valid=state.sim_trajectory.valid.at[sdc_idx, t_idx].set(True),
    )
    px = jnp.array([[0.0, 5.0, 10.0, 15.0], [0.0, 5.0, 10.0, 15.0]], jnp.float32)
    py = jnp.array([[0.0, 0.0, 0.0, 0.0], [20.0, 20.0, 20.0, 20.0]], jnp.float32)
    paths = wm_dt.Paths(
        x=px,
        y=py,
        z=jnp.zeros((2, 4), jnp.float32),
        ids=jnp.array([[1, 1, 1, 1], [2, 2, 2, 2]], jnp.int32),
        valid=jnp.ones((2, 4), jnp.bool_),
        arc_length=jnp.zeros((2, 4), jnp.float32),
        on_route=jnp.array([[True], [False]], jnp.bool_),
    )
    syn_state = state.replace(sim_trajectory=sim_traj, sdc_paths=paths)

    wm_off_route = float(wm_metrics.OffRouteMetric().compute(syn_state).value)
    vm_off_route = float(vmax_route.OffRouteMetric().compute(syn_state).value)
    rew_val = float(reward_mod._compute_off_route_reward(syn_state))
    assert wm_off_route == 0.0
    np.testing.assert_allclose(vm_off_route, 3.0, atol=1e-5)
    assert rew_val == 1.0

    # Verify BraxWrapper.step() with off_route reward matches standalone RewardLinearWrapper.reward().
    batch_state = _load_padded_route_state(batch_dims=(2,))
    for mode in ("algo_exact", "math_exact"):
        with vmax.precision_mode(mode):
            env = make_env_for_evaluation(
                max_num_objects=32,
                dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
                sdc_paths_from_data=True,
                observation_type="vec",
                observation_config=OBS_CFG,
                reward_type="linear",
                reward_config=REW_CFG_WITH_OFF_ROUTE,
                precision_mode=mode,
            )
            keys = jax.random.split(jax.random.PRNGKey(0), 2)
            tr0 = vmax.jit(env.reset)(batch_state, keys)
            act = wm_dt.Action(data=jnp.zeros((2, 2), jnp.float32), valid=jnp.ones((2, 1), jnp.bool_))
            tr1 = vmax.jit(env.step)(tr0, act)
            standalone = jax.vmap(env.env.reward)(tr1.state, act)
            np.testing.assert_allclose(np.asarray(tr1.reward), np.asarray(standalone), atol=1e-5)


def _upstream_waymax_has_overlap_jax(box_a: jax.Array, box_b: jax.Array) -> bool:
    """Exact JAX float32 replica of upstream waymax.utils.geometry.has_overlap."""

    def _corners(b: jax.Array) -> jax.Array:
        c, s = jnp.cos(b[4]), jnp.sin(b[4])
        lc, ls = b[2] / 2 * c, b[2] / 2 * s
        wc, ws = b[3] / 2 * c, b[3] / 2 * s
        pts = jnp.array(
            [
                [lc + ws, ls - wc],
                [lc - ws, ls + wc],
                [-lc - ws, -ls + wc],
                [-lc + ws, -ls - wc],
            ],
            dtype=jnp.float32,
        )
        return pts + b[jnp.newaxis, :2]

    def _ov_one(first: jax.Array, second: jax.Array) -> jax.Array:
        c, s = jnp.cos(first[4]), jnp.sin(first[4])
        normals_t = jnp.stack([jnp.stack([c, -s], axis=-1), jnp.stack([s, c], axis=-1)], axis=-2)
        pa = jnp.matmul(_corners(first), normals_t, precision="float32")
        pb = jnp.matmul(_corners(second), normals_t, precision="float32")
        dist = jnp.minimum(jnp.max(pa, axis=-2), jnp.max(pb, axis=-2)) - jnp.maximum(
            jnp.min(pa, axis=-2),
            jnp.min(pb, axis=-2),
        )
        return jnp.all(dist > 0, axis=-1)

    return bool(_ov_one(box_a, box_b) & _ov_one(box_b, box_a))


def test_at_fault_collision_algo_exact_parity_and_math_exact_invariance():
    """algo_exact matches upstream corner SAT; math_exact is rotation-invariant & sdc_index!=0 safe."""
    base = _load_padded_route_state(batch_dims=())
    t_idx = int(base.timestep)
    n_obj = base.sim_trajectory.x.shape[0]
    sdc_idx = 2
    is_sdc = jnp.arange(n_obj) == sdc_idx
    obj_meta = base.object_metadata.replace(is_sdc=is_sdc)

    angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    math_results = []
    for theta in angles:
        c, s = float(np.cos(theta)), float(np.sin(theta))
        sdc_l, sdc_w = 4.0, 2.0
        tgt_x, tgt_y = 3.5 * c, 3.5 * s
        bumper = jnp.array([2.0 * c, 2.0 * s, 0.0, sdc_w, theta], dtype=jnp.float32)
        target = jnp.array([tgt_x, tgt_y, 4.0, 2.0, theta], dtype=jnp.float32)

        boxes = jnp.stack([bumper, target], axis=0)
        algo_ov = bool(afc_mod._upstream_corner_overlap_one_to_all(boxes[0], boxes)[1])
        ref_ov = _upstream_waymax_has_overlap_jax(bumper, target)
        assert algo_ov == ref_ov, f"Mismatch at theta={theta}: algo={algo_ov} ref={ref_ov}"

        valid = jnp.zeros_like(base.sim_trajectory.valid)
        valid = valid.at[sdc_idx, t_idx].set(True).at[0, t_idx].set(True)
        x = jnp.zeros_like(base.sim_trajectory.x).at[0, t_idx].set(tgt_x)
        y = jnp.zeros_like(base.sim_trajectory.y).at[0, t_idx].set(tgt_y)
        yaw = jnp.zeros_like(base.sim_trajectory.yaw).at[sdc_idx, t_idx].set(theta).at[0, t_idx].set(theta)
        length = jnp.full_like(base.sim_trajectory.length, sdc_l)
        width = jnp.full_like(base.sim_trajectory.width, sdc_w)
        vx = jnp.zeros_like(base.sim_trajectory.vel_x).at[sdc_idx, t_idx].set(5.0 * c)
        vy = jnp.zeros_like(base.sim_trajectory.vel_y).at[sdc_idx, t_idx].set(5.0 * s)
        sim_traj = base.sim_trajectory.replace(
            x=x,
            y=y,
            yaw=yaw,
            length=length,
            width=width,
            vel_x=vx,
            vel_y=vy,
            valid=valid,
        )
        syn = base.replace(sim_trajectory=sim_traj, object_metadata=obj_meta)
        with vmax.precision_mode("math_exact"):
            res = afc_mod.AtFaultCollisionMetric().compute(syn)
            math_results.append(float(res.value))

    assert all(v == 1.0 for v in math_results), f"Rotation variance detected: {math_results}"


def test_gym_wrapper_cross_mode_jit_isolation():
    """GymWrapper uses mode-aware JIT and never reuses stale XLA caches across modes."""
    state = _load_padded_route_state(batch_dims=())
    env = make_gym_env(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        observation_type="vec",
        observation_config=OBS_CFG,
        reward_type="linear",
        reward_config=REW_CFG_WITH_OFF_ROUTE,
        data_generator=itertools.repeat(state),
    )
    act = np.zeros((2,), dtype=np.float32)

    with vmax.precision_mode("algo_exact"):
        obs_a1, _ = env.reset()
        obs_a1_s, rew_a1, _, _, info_a1 = env.step(act)
    with vmax.precision_mode("math_exact"):
        obs_m1, _ = env.reset()
        obs_m1_s, rew_m1, _, _, info_m1 = env.step(act)
    with vmax.precision_mode("algo_exact"):
        obs_a2, _ = env.reset()
        obs_a2_s, rew_a2, _, _, info_a2 = env.step(act)

    assert len(env._jitted_stateless_env_reset._compiled_by_key) == 2
    assert len(env._jitted_stateless_env_step._compiled_by_key) == 2
    np.testing.assert_allclose(np.asarray(obs_a1), np.asarray(obs_a2), atol=0.0)
    np.testing.assert_allclose(np.asarray(obs_a1_s), np.asarray(obs_a2_s), atol=0.0)
    np.testing.assert_allclose(float(rew_a1), float(rew_a2), atol=0.0)
    assert np.all(np.isfinite(obs_m1)) and np.all(np.isfinite(obs_m1_s)) and np.isfinite(float(rew_m1))
    assert set(info_a1.keys()) == set(info_m1.keys()) == set(info_a2.keys())


def test_local_precision_mode_propagation_under_global_algo_exact():
    """Local precision_mode='math_exact' governs observe/metrics/reward under global algo_exact."""
    state = _load_padded_route_state(batch_dims=(2,))
    act = wm_dt.Action(data=jnp.zeros((2, 2), jnp.float32), valid=jnp.ones((2, 1), jnp.bool_))
    keys = jax.random.split(jax.random.PRNGKey(0), 2)

    with vmax.precision_mode("algo_exact"):
        local_math_env = make_env_for_evaluation(
            max_num_objects=32,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec",
            observation_config=OBS_CFG,
            reward_type="linear",
            reward_config=REW_CFG_WITH_OFF_ROUTE,
            precision_mode="math_exact",
        )
        tr_local_0 = vmax.jit(local_math_env.reset)(state, keys)
        tr_local_1 = vmax.jit(local_math_env.step)(tr_local_0, act)
        obs_local = jax.vmap(local_math_env.observe)(tr_local_1.state)
        rew_local = jax.vmap(local_math_env.env.reward)(tr_local_1.state, act)

    with vmax.precision_mode("math_exact"):
        global_math_env = make_env_for_evaluation(
            max_num_objects=32,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec",
            observation_config=OBS_CFG,
            reward_type="linear",
            reward_config=REW_CFG_WITH_OFF_ROUTE,
            precision_mode="math_exact",
        )
        tr_glob_0 = vmax.jit(global_math_env.reset)(state, keys)
        tr_glob_1 = vmax.jit(global_math_env.step)(tr_glob_0, act)
        obs_glob = jax.vmap(global_math_env.observe)(tr_glob_1.state)
        rew_glob = jax.vmap(global_math_env.env.reward)(tr_glob_1.state, act)

    np.testing.assert_allclose(np.asarray(tr_local_1.observation), np.asarray(tr_glob_1.observation), atol=1e-6)
    np.testing.assert_allclose(np.asarray(obs_local), np.asarray(obs_glob), atol=1e-6)
    np.testing.assert_allclose(np.asarray(tr_local_1.reward), np.asarray(tr_glob_1.reward), atol=1e-6)
    np.testing.assert_allclose(np.asarray(rew_local), np.asarray(rew_glob), atol=1e-6)
    for k in tr_glob_1.metrics:
        np.testing.assert_allclose(np.asarray(tr_local_1.metrics[k]), np.asarray(tr_glob_1.metrics[k]), atol=1e-6)

    # Verify precision_mode parameter on make_multi_agent_env_for_evaluation, MultiAgentBraxWrapper, and make_gym_env.
    assert "precision_mode" in inspect.signature(make_multi_agent_env_for_evaluation).parameters
    base_env = wm_env.BaseEnvironment(
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        config=wm_config.EnvironmentConfig(max_num_objects=32, precision_mode="math_exact"),
    )
    ma_wrapped = wrappers.MultiAgentBraxWrapper(base_env)
    assert ma_wrapped._precision_mode == "math_exact"

    single_state = _load_padded_route_state(batch_dims=())
    gym_env = make_gym_env(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        observation_type="vec",
        observation_config=OBS_CFG,
        data_generator=itertools.repeat(single_state),
        precision_mode="math_exact",
    )
    assert gym_env._precision_mode == "math_exact"


def test_beta_log_prob_matches_distrax_boundaries():
    """Beta.log_prob has no silent clamping and matches distrax at boundaries."""
    xs = jnp.array([-0.1, 0.0, 1e-8, 0.5, 1.0 - 1e-7, 1.0, 1.1], dtype=jnp.float32)

    lp_23 = np.asarray(distributions.Beta(jnp.float32(2.0), jnp.float32(3.0)).log_prob(xs))
    assert np.isnan(lp_23[0]) and np.isnan(lp_23[-1])
    assert lp_23[1] == -np.inf and lp_23[5] == -np.inf
    np.testing.assert_allclose(lp_23[2], -15.93577, atol=1e-3)
    np.testing.assert_allclose(lp_23[3], np.log(1.5), atol=1e-5)

    lp_11 = np.asarray(distributions.Beta(jnp.float32(1.0), jnp.float32(1.0)).log_prob(xs))
    assert np.isnan(lp_11[0]) and np.isnan(lp_11[-1])
    np.testing.assert_allclose(lp_11[1:6], 0.0, atol=1e-5)

    lp_half = np.asarray(distributions.Beta(jnp.float32(0.5), jnp.float32(0.5)).log_prob(xs))
    assert np.isnan(lp_half[0]) and np.isnan(lp_half[-1])
    assert lp_half[1] == np.inf and lp_half[5] == np.inf
    np.testing.assert_allclose(lp_half[2], 8.06561, atol=1e-3)


def test_inline_evaluation_enforces_fp32_under_bf16_training():
    """pipeline.run_evaluation enforces float32 even when VMAX compute_dtype is bfloat16."""
    state = _load_padded_route_state(batch_dims=(1, 1, 2))
    env = make_env_for_training(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=OBS_CFG,
        reward_type="linear",
        reward_config=REW_CFG_WITH_OFF_ROUTE,
    )

    observed_dtypes: list[jnp.dtype] = []

    def spy_policy_fn(_params, deterministic=True):
        observed_dtypes.append(vmax.get_compute_dtype())

        def _policy(obs, _key):
            observed_dtypes.append(vmax.get_compute_dtype())
            act = jnp.zeros((obs.shape[0], 2), dtype=vmax.get_compute_dtype())
            return act.astype(jnp.float32), {}

        return _policy

    dummy_ts = vmax_dt.TrainingState(
        params=_DummyParams(policy=jnp.zeros((1, 1), jnp.float32)),
        env_steps=jnp.zeros((1,), jnp.int32),
    )
    eval_fn = vmax.pmap(
        lambda sc, ts: pipeline.run_evaluation(
            sc,
            ts,
            env=env,
            policy_fn=spy_policy_fn,
            step_fn=pipeline.policy_step,
            scan_length=2,
        ),
        axis_name="batch",
    )

    with vmax.compute_dtype("bfloat16"):
        metrics_under_bf16 = eval_fn(state, dummy_ts)
    with vmax.compute_dtype("float32"):
        metrics_under_fp32 = eval_fn(state, dummy_ts)

    assert observed_dtypes
    assert all(dt == jnp.float32 for dt in observed_dtypes), f"BF16 leaked into eval: {observed_dtypes}"
    for k in metrics_under_fp32:
        np.testing.assert_allclose(
            np.asarray(metrics_under_bf16[k]),
            np.asarray(metrics_under_fp32[k]),
            atol=0.0,
        )


def test_append_episode_metrics_vectorized_parity():
    """Vectorized reporting.append_episode_metrics matches legacy per-item reduction across all 27 metrics."""
    from vmax.scripts.evaluate import reporting

    rng = np.random.default_rng(11)
    bs, max_t = 8, 80
    steps_done = jnp.asarray(rng.integers(1, max_t + 1, size=(bs, 1), dtype=np.int32))
    steps_done = steps_done.at[0, 0].set(1)  # duration == 0 edge case
    steps_done = steps_done.at[1, 0].set(60)
    ep_metrics = {
        "log_divergence": jnp.asarray(rng.uniform(0, 5, (bs, max_t)).astype(np.float32)),
        "offroad": jnp.asarray((rng.uniform(0, 1, (bs, max_t)) > 0.98).astype(np.float32)),
        "overlap": jnp.asarray((rng.uniform(0, 1, (bs, max_t)) > 0.98).astype(np.float32)),
        "sdc_off_route": jnp.asarray(rng.uniform(0, 2, (bs, max_t)).astype(np.float32)),
        "sdc_progression": jnp.asarray(rng.uniform(0, 1, (bs, max_t)).astype(np.float32)),
        "progress_ratio_nuplan": jnp.asarray(rng.uniform(0, 1.2, (bs, max_t)).astype(np.float32)),
        "sdc_wrongway": jnp.asarray(rng.uniform(0, 1, (bs, max_t)).astype(np.float32)),
        "run_red_light": jnp.asarray((rng.uniform(0, 1, (bs, max_t)) > 0.99).astype(np.float32)),
        "ttc": jnp.asarray(rng.uniform(0.5, 5.0, (bs, max_t)).astype(np.float32)),
        "at_fault_collision": jnp.asarray((rng.uniform(0, 1, (bs, max_t)) > 0.98).astype(np.float32)),
        "comfort": jnp.asarray((rng.uniform(0, 1, (bs, max_t)) > 0.1).astype(np.float32)),
        "speed_limit": jnp.asarray(np.maximum(0.0, rng.normal(0.5, 1.5, (bs, max_t))).astype(np.float32)),
        "on_multiple_lanes": jnp.asarray(np.maximum(0.0, rng.normal(-0.5, 1.0, (bs, max_t))).astype(np.float32)),
        "driving_direction_compliance": jnp.asarray(
            np.maximum(0.0, rng.normal(-1.0, 1.0, (bs, max_t))).astype(np.float32),
        ),
    }
    # Explicitly test multiple_lanes_aggregator overlap window 3.0 < t <= 3.4 (32 steps = 3.2 s).
    ep_metrics["on_multiple_lanes"] = ep_metrics["on_multiple_lanes"].at[1, :32].set(1.0).at[1, 32:].set(0.0)
    term_keys = ["overlap", "offroad", "run_red_light"]

    ref_em = {"episode_length": [], "accuracy": []}
    s_np = np.asarray(steps_done)
    m_np = {k: np.asarray(v) for k, v in ep_metrics.items()}
    for idx in range(bs):
        bm = {}
        st = s_np[idx][0]
        ref_em["episode_length"].append(st)
        bm["episode_length"] = st
        for k, v in m_np.items():
            ref_em, bm = reporting._process_metric(k, v, reporting._metrics_operands[k], idx, st, ref_em, bm)
        acc = reporting._check_episode_success(bm, term_keys)
        ref_em["accuracy"].append(acc)
        bm["accuracy"] = acc
        ref_em.setdefault("nuplan_aggregate_score", []).append(reporting.nuplan_aggregate_score(bm))
        ref_em.setdefault("vmax_aggregate_score", []).append(reporting.vmax_aggregate_score(bm))

    fast_em = reporting.append_episode_metrics(
        steps_done,
        {"episode_length": [], "accuracy": []},
        ep_metrics,
        term_keys,
        bs,
    )
    assert set(fast_em.keys()) == set(ref_em.keys())
    for k in ref_em:
        np.testing.assert_allclose(np.asarray(fast_em[k]), np.asarray(ref_em[k]), atol=1e-5, rtol=1e-6)


def test_vec_extractor_direct_target_and_shared_metrics_parity():
    """Direct 10-point path target extraction and shared V-Max metrics match legacy paths exactly."""
    from vmax.simulator.features.extractor.vec_extractor import VecFeaturesExtractor

    class _LegacyVecExtractor(VecFeaturesExtractor):
        pass

    state = _load_padded_route_state(batch_dims=(2,))
    act = wm_dt.Action(data=jnp.zeros((2, 2), jnp.float32), valid=jnp.ones((2, 1), jnp.bool_))
    keys = jax.random.split(jax.random.PRNGKey(3), 2)

    ref_fe = _LegacyVecExtractor(
        obs_past_num_steps=OBS_CFG["obs_past_num_steps"],
        objects_config=OBS_CFG["objects"],
        roadgraphs_config=OBS_CFG["roadgraphs"],
        traffic_lights_config=OBS_CFG["traffic_lights"],
        path_target_config=OBS_CFG["path_target"],
    )

    for mode in ("algo_exact", "math_exact"):
        with vmax.precision_mode(mode):
            eval_env = make_env_for_evaluation(
                max_num_objects=32,
                dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
                sdc_paths_from_data=True,
                observation_type="vec",
                observation_config=OBS_CFG,
                reward_type="",
                termination_keys=("overlap", "offroad", "run_red_light"),
                precision_mode=mode,
            )
            tr0 = eval_env.reset(state, keys)
            tr1 = eval_env.step(tr0, act)
            fe = eval_env.get_wrapper_attr("features_extractor")

            fast_f = jax.vmap(fe.extract_features)(tr1.state)
            ref_f = jax.vmap(ref_fe.extract_features)(tr1.state)
            for a, b in zip(fast_f, ref_f, strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=0.0, rtol=0.0)

            base_obs_env = eval_env.env.env
            standalone_m = jax.vmap(base_obs_env.metrics)(tr1.state)
            for k, mr in standalone_m.items():
                np.testing.assert_allclose(np.asarray(tr1.metrics[k]), np.asarray(mr.value), atol=1e-6)
            base_penv = base_obs_env.env
            ref_r = jax.vmap(
                lambda s, a: wm_dt.select_by_onehot(
                    base_penv._reward_function.compute(s, a, s.object_metadata.is_sdc),
                    s.object_metadata.is_sdc,
                    keepdims=False,
                ),
            )(tr1.state, act)
            np.testing.assert_allclose(np.asarray(tr1.reward), np.asarray(ref_r), atol=0.0, rtol=0.0)


def test_brax_wrapper_direct_planning_env_step():
    """BraxWrapper directly wrapping PlanningAgentEnvironment must not crash on step()."""
    state = _load_padded_route_state(batch_dims=())
    penv = wm_env.PlanningAgentEnvironment(
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        config=wm_config.EnvironmentConfig(
            max_num_objects=32,
            compute_reward=True,
            metrics=wm_config.MetricsConfig(
                metrics_to_run=("log_divergence", "overlap", "offroad"),
            ),
        ),
    )
    brax_env = wrappers.BraxWrapper(penv, termination_keys=("overlap", "offroad"))
    tr0 = brax_env.reset(state, jax.random.PRNGKey(0))
    act = wm_dt.Action(data=jnp.zeros((2,), jnp.float32), valid=jnp.ones((1,), jnp.bool_))
    tr1 = brax_env.step(tr0, act)
    ref_rew = penv.reward(tr1.state, act)
    ref_metrics = penv.metrics(tr1.state)
    np.testing.assert_allclose(np.asarray(tr1.reward), np.asarray(ref_rew), atol=1e-6)
    for k, mr in ref_metrics.items():
        np.testing.assert_allclose(np.asarray(tr1.metrics[k]), np.asarray(mr.value), atol=1e-6)


def test_compute_shared_metrics_respects_custom_wrapper_and_env_precision_mode():
    """compute_shared_metrics must not bypass custom metrics() wrappers or ignore env precision_mode."""
    from waymax.metrics import abstract_metric

    from vmax.simulator import metrics as vmax_metrics
    from vmax.simulator.wrappers.base import Wrapper

    class _CustomMetricsWrapper(Wrapper):
        def metrics(self, state):
            base = self.env.metrics(state)
            base["custom_flag"] = abstract_metric.MetricResult.create_and_validate(
                jnp.float32(42.0),
                jnp.bool_(True),
            )
            return base

    state = _load_padded_route_state(batch_dims=())
    act = wm_dt.Action(data=jnp.zeros((2,), jnp.float32), valid=jnp.ones((1,), jnp.bool_))
    keys = jax.random.PRNGKey(5)

    # 1. Intermediate wrapper overriding metrics() must be honored.
    eval_env = make_env_for_evaluation(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=OBS_CFG,
        reward_type="",
        termination_keys=("overlap", "offroad", "run_red_light"),
        precision_mode="algo_exact",
    )
    inner_env = eval_env.env.env  # ObservationWrapper(PlanningAgentEnvironment)
    custom_wrapped = _CustomMetricsWrapper(inner_env)
    custom_brax = wrappers.BraxWrapper(custom_wrapped, termination_keys=("overlap", "offroad"))
    tr0 = custom_brax.reset(state, keys)
    tr1 = custom_brax.step(tr0, act)
    assert "custom_flag" in tr1.metrics
    np.testing.assert_allclose(float(tr1.metrics["custom_flag"]), 42.0, atol=0.0)
    shared_m, extras = vmax_metrics.compute_shared_metrics(custom_wrapped, tr1.state)
    assert "custom_flag" in shared_m and extras == {}
    np.testing.assert_allclose(float(shared_m["custom_flag"].value), 42.0, atol=0.0)

    # 2. Direct compute_shared_metrics on math_exact env under global algo_exact must match math_exact.
    with vmax.precision_mode("algo_exact"):
        math_eval = make_env_for_evaluation(
            max_num_objects=32,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec",
            observation_config=OBS_CFG,
            reward_type="",
            termination_keys=("overlap", "offroad", "run_red_light"),
            precision_mode="math_exact",
        )
        math_inner = math_eval.env.env
        st_m0 = math_inner.reset(state, keys)
        st_m = math_inner.step(st_m0, act)
        direct_shared, _ = vmax_metrics.compute_shared_metrics(math_inner, st_m)
        ref_math = math_inner.metrics(st_m)
    with vmax.precision_mode("math_exact"):
        ref_global_math = math_inner.metrics(st_m)
    for k, mr in ref_global_math.items():
        np.testing.assert_allclose(np.asarray(direct_shared[k].value), np.asarray(mr.value), atol=1e-6)
        np.testing.assert_allclose(np.asarray(ref_math[k].value), np.asarray(mr.value), atol=1e-6)


def test_driving_direction_compliance_nan_associativity_and_x64():
    """_argmin_2way is associative on NaN, matches jnp.argmin, and supports float64 (x64)."""
    import os
    import subprocess
    import sys

    from vmax.simulator.metrics import driving_direction_compliance as ddc

    vals = [jnp.float32(0.5), jnp.float32(1.0), jnp.float32(jnp.inf), jnp.float32(jnp.nan)]
    elems = [(v, jnp.int32(i), v, jnp.int32(i)) for i, v in enumerate(vals)]
    max_i32 = jnp.int32(jnp.iinfo(jnp.int32).max)
    init = (jnp.float32(jnp.inf), max_i32, jnp.float32(jnp.inf), max_i32)

    # Verify identity and associativity over all triples.
    for a in elems:
        _, ia_l, _, _ = ddc._argmin_2way(init, a)
        _, ia_r, _, _ = ddc._argmin_2way(a, init)
        assert int(ia_l) == int(a[1]) and int(ia_r) == int(a[1])
    for a in elems:
        for b in elems:
            for c in elems:
                lhs = ddc._argmin_2way(ddc._argmin_2way(a, b), c)
                rhs = ddc._argmin_2way(a, ddc._argmin_2way(b, c))
                assert int(lhs[1]) == int(rhs[1]) and int(lhs[3]) == int(rhs[3])

    # Verify NaN roadgraph point matches jnp.argmin exactly.
    state = _load_padded_route_state(batch_dims=())
    rg = state.roadgraph_points
    valid_lane_indices = np.flatnonzero(np.asarray(((rg.types == 1) | (rg.types == 2)) & rg.valid))
    assert len(valid_lane_indices) >= 2
    nan_idx = int(valid_lane_indices[1])
    rg_nan = rg.replace(x=rg.x.at[nan_idx].set(jnp.nan))
    sdc_idx = int(jnp.argmax(state.object_metadata.is_sdc))
    t = int(state.timestep)
    st_nan = state.replace(roadgraph_points=rg_nan)
    ego_yaw = st_nan.sim_trajectory.yaw[sdc_idx, t]
    ego_z = st_nan.sim_trajectory.z[sdc_idx, t]
    ego_5dof = jnp.array(
        [
            st_nan.sim_trajectory.x[sdc_idx, t],
            st_nan.sim_trajectory.y[sdc_idx, t],
            st_nan.sim_trajectory.length[sdc_idx, t],
            st_nan.sim_trajectory.width[sdc_idx, t],
            ego_yaw,
        ],
    )
    from waymax.utils import geometry as wm_geom

    corners = wm_geom.corners_from_bbox(ego_5dof)
    ego_dir_x, ego_dir_y = jnp.cos(ego_yaw), jnp.sin(ego_yaw)
    is_lc = ((rg_nan.types == 1) | (rg_nan.types == 2)) & rg_nan.valid
    dot_ge = (rg_nan.dir_x * ego_dir_x + rg_nan.dir_y * ego_dir_y) >= 0
    dx = rg_nan.x[None, :] - corners[:, 0:1]
    dy = rg_nan.y[None, :] - corners[:, 1:2]
    dz = (rg_nan.z[None, :] - ego_z) * 2.0
    sq = dx * dx + dy * dy + dz * dz
    d_al = jnp.where((is_lc & dot_ge)[None, :], sq, jnp.inf)
    d_mi = jnp.where((is_lc & (~dot_ge))[None, :], sq, jnp.inf)
    idx_grid = jnp.broadcast_to(jnp.arange(rg_nan.x.shape[0], dtype=jnp.int32)[None, :], d_al.shape)
    _, idx_al, _, idx_mi = jax.lax.reduce((d_al, idx_grid, d_mi, idx_grid), init, ddc._argmin_2way, dimensions=(1,))
    np.testing.assert_array_equal(np.asarray(idx_al), np.asarray(jnp.argmin(d_al, axis=1)))
    np.testing.assert_array_equal(np.asarray(idx_mi), np.asarray(jnp.argmin(d_mi, axis=1)))

    # Verify float64 (JAX_ENABLE_X64=1) execution in an isolated subprocess.
    env_x64 = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    code = (
        "import jax.numpy as jnp; from waymax import datatypes; "
        "from vmax.simulator.metrics import driving_direction_compliance as ddc; "
        "rg = datatypes.RoadgraphPoints("
        "x=jnp.array([0.0, 1.0, 2.0], jnp.float64), y=jnp.array([0.0, 0.0, 5.0], jnp.float64), "
        "z=jnp.zeros(3, jnp.float64), dir_x=jnp.array([1.0, -1.0, 1.0], jnp.float64), "
        "dir_y=jnp.zeros(3, jnp.float64), dir_z=jnp.zeros(3, jnp.float64), "
        "types=jnp.array([1, 1, 1], jnp.int32), ids=jnp.array([1, 2, 3], jnp.int32), "
        "valid=jnp.array([True, True, True], jnp.bool_)); "
        "corners = jnp.array([[1.0, 0.1], [1.0, -0.1], [0.5, 0.1], [0.5, -0.1]], jnp.float64); "
        "res = ddc._is_ego_driving_into_oncoming_from_ego(corners, jnp.float64(0.0), jnp.float64(0.0), rg); "
        "assert res.shape == () and res.dtype == jnp.bool_"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env_x64, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"x64 test failed: {proc.stderr}"


def test_append_episode_metrics_key_order_and_nan_speed_limit_parity():
    """append_episode_metrics preserves non-alphabetical key order and NaN speed_limit semantics."""
    from vmax.scripts.evaluate import reporting

    bs, max_t = 4, 10
    steps_done = jnp.array([[1], [5], [6], [8]], dtype=jnp.int32)
    # Intentionally non-alphabetical key order.
    ep_metrics = {
        "ttc": jnp.full((bs, max_t), 2.0, dtype=jnp.float32),
        "speed_limit": jnp.zeros((bs, max_t), dtype=jnp.float32),
        "overlap": jnp.zeros((bs, max_t), dtype=jnp.float32),
        "offroad": jnp.zeros((bs, max_t), dtype=jnp.float32),
        "comfort": jnp.ones((bs, max_t), dtype=jnp.float32),
        "at_fault_collision": jnp.zeros((bs, max_t), dtype=jnp.float32),
        "run_red_light": jnp.zeros((bs, max_t), dtype=jnp.float32),
        "progress_ratio_nuplan": jnp.ones((bs, max_t), dtype=jnp.float32),
        "on_multiple_lanes": jnp.zeros((bs, max_t), dtype=jnp.float32),
        "driving_direction_compliance": jnp.zeros((bs, max_t), dtype=jnp.float32),
    }
    # Row 0: dur==0 with NaN at step 0 -> speed compliance 1.0
    # Row 1: valid-step NaN at step 2 -> speed compliance 0.0 (matching Python max(0.0, nan) == 0.0)
    # Row 2: post-episode NaN at step 7 (>= steps_done=6) -> ignored, speed compliance 1.0
    sl = ep_metrics["speed_limit"].at[0, 0].set(jnp.nan).at[1, 2].set(jnp.nan).at[2, 7].set(jnp.nan)
    ep_metrics["speed_limit"] = sl
    term_keys = ["overlap", "offroad", "run_red_light"]

    ref_em = {"episode_length": [], "accuracy": []}
    s_np = np.asarray(steps_done)
    m_np = {k: np.asarray(v) for k, v in ep_metrics.items()}
    for idx in range(bs):
        bm = {}
        st = s_np[idx][0]
        ref_em["episode_length"].append(st)
        bm["episode_length"] = st
        for k, v in m_np.items():
            ref_em, bm = reporting._process_metric(k, v, reporting._metrics_operands[k], idx, st, ref_em, bm)
        acc = reporting._check_episode_success(bm, term_keys)
        ref_em["accuracy"].append(acc)
        bm["accuracy"] = acc
        ref_em.setdefault("nuplan_aggregate_score", []).append(reporting.nuplan_aggregate_score(bm))
        ref_em.setdefault("vmax_aggregate_score", []).append(reporting.vmax_aggregate_score(bm))

    fast_em = reporting.append_episode_metrics(
        steps_done,
        {"episode_length": [], "accuracy": []},
        ep_metrics,
        term_keys,
        bs,
    )
    assert list(fast_em.keys()) == list(ref_em.keys())
    for k in ref_em:
        np.testing.assert_allclose(np.asarray(fast_em[k]), np.asarray(ref_em[k]), atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(np.asarray(fast_em["nuplan_speed_compliance"]), [1.0, 0.0, 1.0, 1.0], atol=0.0)


def test_vec_extractor_direct_target_float32_valid_paths():
    """VecFeaturesExtractor._build_target_features_direct handles float32 sdc_paths.valid."""
    from vmax.simulator.features.extractor.vec_extractor import VecFeaturesExtractor

    class _LegacyVecExtractor(VecFeaturesExtractor):
        pass

    state = _load_padded_route_state(batch_dims=())
    fe = VecFeaturesExtractor(
        obs_past_num_steps=OBS_CFG["obs_past_num_steps"],
        objects_config=OBS_CFG["objects"],
        roadgraphs_config=OBS_CFG["roadgraphs"],
        traffic_lights_config=OBS_CFG["traffic_lights"],
        path_target_config=OBS_CFG["path_target"],
    )
    ref_fe = _LegacyVecExtractor(
        obs_past_num_steps=OBS_CFG["obs_past_num_steps"],
        objects_config=OBS_CFG["objects"],
        roadgraphs_config=OBS_CFG["roadgraphs"],
        traffic_lights_config=OBS_CFG["traffic_lights"],
        path_target_config=OBS_CFG["path_target"],
    )

    # Test both num_points_per_path > 299 and == 299 with float32 valid masks.
    f32_paths_full = state.sdc_paths.replace(valid=state.sdc_paths.valid.astype(jnp.float32))
    f32_paths_299 = jax.tree.map(lambda x: x[..., :299] if x.ndim == 2 and x.shape[-1] > 299 else x, f32_paths_full)
    for paths in (f32_paths_full, f32_paths_299):
        st = state.replace(sdc_paths=paths)
        for mode in ("algo_exact", "math_exact"):
            with vmax.precision_mode(mode):
                fast_f = fe.extract_features(st)
                ref_f = ref_fe.extract_features(st)
                for a, b in zip(fast_f, ref_f, strict=True):
                    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=0.0, rtol=0.0)


def test_vec_extractor_direct_box_interval_and_no_paths_parity():
    """Direct VecFeaturesExtractor matches legacy observation path on box+interval+types and sdc_paths=None."""
    from vmax.simulator.features.extractor.vec_extractor import VecFeaturesExtractor
    from vmax.simulator.overrides.datatypes import roadgraph as vmax_rg

    class _LegacyVecExtractor(VecFeaturesExtractor):
        pass

    state = _load_padded_route_state(batch_dims=())
    box_rg_cfg = {
        "features": ["waypoints", "direction", "types", "valid"],
        "element_types": [15, 16],
        "interval": 2,
        "max_meters": 70,
        "roadgraph_top_k": 100,
        "meters_box": {"front": 70, "back": 5, "left": 20, "right": 20},
    }
    for rg_cfg in (box_rg_cfg, OBS_CFG["roadgraphs"]):
        kwargs = {
            "obs_past_num_steps": OBS_CFG["obs_past_num_steps"],
            "objects_config": OBS_CFG["objects"],
            "roadgraphs_config": rg_cfg,
            "traffic_lights_config": OBS_CFG["traffic_lights"],
            "path_target_config": OBS_CFG["path_target"],
        }
        fe = VecFeaturesExtractor(**kwargs)
        ref_fe = _LegacyVecExtractor(**kwargs)
        for mode in ("algo_exact", "math_exact"):
            with vmax.precision_mode(mode):
                fast_f = jax.jit(fe.extract_features)(state)
                ref_f = jax.jit(ref_fe.extract_features)(state)
                for a, b in zip(fast_f, ref_f, strict=True):
                    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-5, rtol=1e-5)

        # Also check sdc_paths=None branch cleanly produces finite zero target features.
        st_no_paths = state.replace(sdc_paths=None)
        fast_np = jax.jit(fe.extract_features)(st_no_paths)
        assert fast_np[-1].shape == (OBS_CFG["path_target"]["num_points"], 2)
        np.testing.assert_array_equal(np.asarray(fast_np[-1]), np.zeros_like(np.asarray(fast_np[-1])))

    # Verify filter_box_roadgraph_points with topk=3000 (sort_key_val path) is bit-exact with lax.top_k.
    rg_1 = jax.tree.map(lambda x: x[None, :], state.roadgraph_points)
    sdc_i = int(jnp.argmax(state.object_metadata.is_sdc))
    t_i = int(state.timestep)
    ref_xy = jnp.array([[state.sim_trajectory.x[sdc_i, t_i], state.sim_trajectory.y[sdc_i, t_i]]], jnp.float32)
    ref_yaw = jnp.array([state.sim_trajectory.yaw[sdc_i, t_i]], jnp.float32)
    mbox = box_rg_cfg["meters_box"]
    out_sort = jax.jit(lambda r, p, y: vmax_rg.filter_box_roadgraph_points(r, p, y, mbox, 3000))(rg_1, ref_xy, ref_yaw)
    new_v, sq_d = vmax_rg._box_roadgraph_mask_and_sq_dist(rg_1, ref_xy, ref_yaw, mbox)
    _, idx_ref = jax.lax.top_k(-jnp.where(new_v, sq_d, jnp.inf), 3000)
    idx_ref = jnp.sort(idx_ref, axis=-1)
    out_ref = jax.tree.map(lambda f: jnp.take_along_axis(f, idx_ref, axis=-1), rg_1.replace(valid=new_v))
    for a, b in zip(jax.tree.leaves(out_sort), jax.tree.leaves(out_ref), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # Guard: topk > roadgraph.num_points must raise NotImplementedError (both <256 and >=256).
    for n_pts, topk in ((128, 129), (300, 301)):
        rg_small = jax.tree.map(lambda x, n=n_pts: x[..., :n], rg_1)
        with pytest.raises(NotImplementedError, match="Not enough points"):
            vmax_rg.filter_box_roadgraph_points(rg_small, ref_xy, ref_yaw, mbox, topk)


def test_r11_box_prefilter_clamp_ddc_canon_and_fused_prev_progression_parity():
    """R11 BOX prefilter clamp, DDC _argmin_2way_canon NaN parity, and fused prev_progression match references."""
    from waymax import datatypes, dynamics
    from waymax import metrics as waymax_metrics

    from vmax.simulator import make_env_for_evaluation
    from vmax.simulator import metrics as vmax_metrics
    from vmax.simulator.features.extractor.vec_extractor import VecFeaturesExtractor
    from vmax.simulator.metrics.driving_direction_compliance import (
        DrivingDirectionComplianceMetric,
        _argmin_2way,
        _argmin_2way_canon,
    )

    class _LegacyVecExtractor(VecFeaturesExtractor):
        pass

    state = _load_padded_route_state(batch_dims=())

    # 1. BOX mode with element_types=None and interval=1 clamps prefilter_k to roadgraph_top_k (200 vs 3000).
    box_unfiltered_cfg = {
        "features": ["waypoints", "direction", "types", "valid"],
        "interval": 1,
        "max_meters": 70,
        "roadgraph_top_k": 200,
        "meters_box": {"front": 70, "back": 5, "left": 20, "right": 20},
    }
    kw = {
        "obs_past_num_steps": OBS_CFG["obs_past_num_steps"],
        "objects_config": OBS_CFG["objects"],
        "roadgraphs_config": box_unfiltered_cfg,
        "traffic_lights_config": OBS_CFG["traffic_lights"],
        "path_target_config": OBS_CFG["path_target"],
    }
    fe = VecFeaturesExtractor(**kw)
    ref_fe = _LegacyVecExtractor(**kw)
    for mode in ("algo_exact", "math_exact"):
        with vmax.precision_mode(mode):
            fast_f = jax.jit(fe.extract_features)(state)
            ref_f = jax.jit(ref_fe.extract_features)(state)
            for a, b in zip(fast_f, ref_f, strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-5, rtol=1e-5)

    # Guard: prefilter_k > rg.num_points raises NotImplementedError in BOX mode.
    tiny_rg = jax.tree.map(lambda x: x[..., :100], state.roadgraph_points)
    with pytest.raises(NotImplementedError, match="Not enough points"):
        fe.extract_features(state.replace(roadgraph_points=tiny_rg))

    # 2. Fused (cur, prev) sdc_paths scan in compute_shared_metrics matches unfused ProgressionMetric across t=0 & t>0.
    rew_cfg = {
        "overlap": -1.0,
        "offroad": -1.0,
        "progression": 0.2,
        "comfort": 0.5,
        "red_light": -1.0,
    }
    for mode in ("algo_exact", "math_exact"):
        with vmax.precision_mode(mode):
            env = make_env_for_evaluation(
                max_num_objects=state.num_objects,
                dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
                sdc_paths_from_data=True,
                observation_type="vec",
                observation_config=OBS_CFG,
                reward_type="linear",
                reward_config=rew_cfg,
                termination_keys=("overlap", "offroad", "run_red_light"),
                precision_mode=mode,
            )
            inner_env = env.env.env  # BraxWrapper passes self.env into compute_shared_metrics
            for t_val in (0, 1, 10, 15):
                st_t = state.replace(timestep=jnp.int32(t_val))
                fused_m, fused_ex = jax.jit(
                    lambda s: vmax_metrics.compute_shared_metrics(
                        inner_env, s, need_comfort_reward=True, need_prev_progression=True,
                    ),
                )(st_t)
                unfused_m, _ = jax.jit(
                    lambda s: vmax_metrics.compute_shared_metrics(
                        inner_env, s, need_comfort_reward=True, need_prev_progression=False,
                    ),
                )(st_t)
                assert "prev_progression" in fused_ex
                prev_ref = jax.jit(waymax_metrics.ProgressionMetric().compute)(
                    st_t.replace(timestep=st_t.timestep - 1),
                ).value
                np.testing.assert_allclose(np.asarray(fused_ex["prev_progression"]), np.asarray(prev_ref), atol=1e-6)
                for k in ("sdc_wrongway", "sdc_progression", "sdc_off_route"):
                    if k in unfused_m:
                        np.testing.assert_allclose(
                            np.asarray(fused_m[k].value), np.asarray(unfused_m[k].value), atol=1e-6,
                        )

            # Multi-step BraxWrapper.step + reward parity (including t=0 boundary).
            st_b = jax.tree.map(lambda a: jnp.stack([a, a], axis=0), state)
            keys_b = jax.random.split(jax.random.PRNGKey(7), 2)
            tr0 = jax.jit(env.reset)(st_b, keys_b)
            act_b = datatypes.Action(
                data=jnp.broadcast_to(jnp.array([0.2, 0.05], jnp.float32), (2, 2)),
                valid=jnp.ones((2, 1), jnp.bool_),
            )
            tr1 = jax.jit(env.step)(tr0, act_b)
            tr2 = jax.jit(env.step)(tr1, act_b)
            assert np.all(np.isfinite(np.asarray(tr1.reward)))
            assert np.all(np.isfinite(np.asarray(tr2.reward)))

    # 3. DrivingDirectionComplianceMetric _argmin_2way_canon NaN handling matches jnp.argmin identically.
    d_al = jnp.array([[5.0, jnp.nan, 1.0, jnp.inf]], dtype=jnp.float32)
    d_mi = jnp.array([[3.0, 2.0, jnp.nan, 0.5]], dtype=jnp.float32)
    idx = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32)[None, :], (1, 4))
    init = (jnp.float32(jnp.inf), jnp.int32(jnp.iinfo(jnp.int32).max)) * 2
    _, ia_raw, _, im_raw = jax.lax.reduce((d_al, idx, d_mi, idx), init, _argmin_2way, dimensions=(1,))
    _, ia_can, _, im_can = jax.lax.reduce(
        (jnp.where(jnp.isnan(d_al), -jnp.inf, d_al), idx, jnp.where(jnp.isnan(d_mi), -jnp.inf, d_mi), idx),
        init,
        _argmin_2way_canon,
        dimensions=(1,),
    )
    np.testing.assert_array_equal(np.asarray(ia_can), np.asarray(ia_raw))
    np.testing.assert_array_equal(np.asarray(im_can), np.asarray(im_raw))
    np.testing.assert_array_equal(np.asarray(ia_can), np.asarray(jnp.argmin(d_al, axis=-1)))
    np.testing.assert_array_equal(np.asarray(im_can), np.asarray(jnp.argmin(d_mi, axis=-1)))
    # Also run full DrivingDirectionComplianceMetric with a NaN roadgraph coordinate.
    rg_nan = state.roadgraph_points.replace(x=state.roadgraph_points.x.at[0].set(jnp.nan))
    ddc_val = jax.jit(DrivingDirectionComplianceMetric().compute)(state.replace(roadgraph_points=rg_nan)).value
    assert ddc_val.shape == ()
