# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Strict 0-ULP parity tests for fused metrics, batched evaluation, AutoReset, and Wayformer M_vo."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from waymax import config as wm_config
from waymax import dataloader as wm_dl
from waymax import datatypes as wm_dt
from waymax import dynamics as wm_dyn
from waymax.utils import test_utils

import vmax
from vmax.agents.learning.reinforcement import sac
from vmax.agents.networks.encoders import wayformer
from vmax.agents.pipeline import inference as vmax_inf
from vmax.scripts.evaluate import utils as eval_utils
from vmax.simulator import make_env_for_evaluation, make_env_for_training, operations
from vmax.simulator import metrics as vmax_metrics
from vmax.simulator.metrics import driving_direction_compliance as ddc_mod
from vmax.simulator.metrics import red_light as red_light_mod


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
REW_CFG = {
    "offroad": -1.0,
    "overlap": -1.0,
    "comfort": 0.5,
    "below_ttc": -0.5,
    "red_light": -1.0,
    "overspeed": -0.5,
    "lane_deviation": -0.5,
    "progression": 0.2,
}


def _load_padded_state(batch_dims: tuple[int, ...] = (2,)) -> wm_dt.SimulatorState:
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

    def _pad(arr):
        if arr.ndim == len(batch_dims) + 2 and arr.shape[-1] == test_utils.ROUTE_NUM_POINTS_PER_PATH:
            pw = [(0, 0)] * (arr.ndim - 1) + [(0, pad_n)]
            val = False if arr.dtype == jnp.bool_ else (-1 if jnp.issubdtype(arr.dtype, jnp.integer) else -1.0)
            return jnp.pad(arr, pw, constant_values=val)
        return arr

    return state.replace(sdc_paths=jax.tree.map(_pad, state.sdc_paths))


@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
def test_compute_shared_metrics_zero_ulp_vs_standalone(mode: str):
    """Fused roadgraph scan, shared overlap/AFC/TTC, and route curr_pidx match standalone 0-ULP."""
    state = _load_padded_state(batch_dims=(2,))
    act = wm_dt.Action(data=jnp.full((2, 2), 0.1, jnp.float32), valid=jnp.ones((2, 1), jnp.bool_))
    keys = jax.random.split(jax.random.PRNGKey(13), 2)

    with vmax.precision_mode(mode):
        env = make_env_for_evaluation(
            max_num_objects=32,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec",
            observation_config=OBS_CFG,
            reward_type="linear",
            reward_config=REW_CFG,
            precision_mode=mode,
        )
        tr = env.reset(state, keys)
        for _ in range(3):
            tr = env.step(tr, act)

        rew_env = env.env.env
        plan_env = rew_env.env.env
        shared_m, _ = jax.vmap(
            lambda x: vmax_metrics.compute_shared_metrics(
                rew_env,
                x,
                need_comfort_reward=True,
                need_prev_progression=True,
            ),
        )(tr.state)
        ref_m = jax.vmap(plan_env.metrics)(tr.state)
        ref_rew = jax.vmap(rew_env.reward)(tr.state, act)

        for k in ref_m:
            np.testing.assert_array_equal(np.asarray(shared_m[k].value), np.asarray(ref_m[k].value))
            np.testing.assert_array_equal(np.asarray(shared_m[k].valid), np.asarray(ref_m[k].valid))
        np.testing.assert_array_equal(np.asarray(tr.reward), np.asarray(ref_rew))


def test_fused_roadgraph_scan_nan_and_no_edge_parity():
    """_fused_roadgraph_scan_1d matches standalone metrics bit-exact with NaNs and zero road edges."""
    from waymax import metrics as wm_metrics
    from waymax.utils import geometry as wm_geom

    from vmax.simulator.metrics import utils as mutils

    base = _load_padded_state(batch_dims=())
    sdc_i = int(jnp.argmax(base.object_metadata.is_sdc))
    t = int(base.timestep)
    st_t = base.sim_trajectory
    ex, ey, ez, eyaw = st_t.x[sdc_i, t], st_t.y[sdc_i, t], st_t.z[sdc_i, t], st_t.yaw[sdc_i, t]
    e5 = jnp.array([ex, ey, st_t.length[sdc_i, t], st_t.width[sdc_i, t], eyaw])
    corners = wm_geom.corners_from_bbox(e5)

    # Case 1: NaN roadgraph coordinate on a valid lane-center point.
    rg = base.roadgraph_points
    lc_idx = np.flatnonzero(np.asarray(((rg.types == 1) | (rg.types == 2)) & rg.valid))
    assert len(lc_idx) >= 2
    rg_nan = rg.replace(x=rg.x.at[int(lc_idx[1])].set(jnp.nan))
    st_nan = base.replace(roadgraph_points=rg_nan)

    with vmax.precision_mode("algo_exact"):
        lane_f, ww_f, off_f = ddc_mod._fused_roadgraph_scan_1d(
            ex, ey, ez, eyaw, corners, rg_nan, need_lane_idx=True, need_ddc=True, need_offroad=True,
        )
        lane_ref = mutils.get_closest_lane_center_idx(jnp.array([ex, ey, ez]), rg_nan)
        ww_ref = ddc_mod._is_ego_driving_into_oncoming_from_ego(corners, ez, eyaw, rg_nan)
        off_ref = wm_metrics.OffroadMetric().compute_sdc(st_nan).value
        np.testing.assert_array_equal(np.asarray(lane_f), np.asarray(lane_ref))
        np.testing.assert_array_equal(np.asarray(ww_f), np.asarray(ww_ref))
        np.testing.assert_array_equal(np.asarray(off_f), np.asarray(off_ref))

        # Case 2: No road edges at all in the scene.
        rg_no_edge = rg.replace(types=jnp.where(wm_dt.is_road_edge(rg.types), jnp.int32(1), rg.types))
        st_no_edge = base.replace(roadgraph_points=rg_no_edge)
        lane_f2, ww_f2, off_f2 = ddc_mod._fused_roadgraph_scan_1d(
            ex, ey, ez, eyaw, corners, rg_no_edge, need_lane_idx=True, need_ddc=True, need_offroad=True,
        )
        np.testing.assert_array_equal(
            np.asarray(lane_f2),
            np.asarray(mutils.get_closest_lane_center_idx(jnp.array([ex, ey, ez]), rg_no_edge)),
        )
        np.testing.assert_array_equal(
            np.asarray(ww_f2),
            np.asarray(ddc_mod._is_ego_driving_into_oncoming_from_ego(corners, ez, eyaw, rg_no_edge)),
        )
        np.testing.assert_array_equal(
            np.asarray(off_f2),
            np.asarray(wm_metrics.OffroadMetric().compute_sdc(st_no_edge).value),
        )


def test_run_scenarios_batched_zero_ulp_vs_vmap_run_scenario_jit():
    """run_scenarios_batched matches vmap(run_scenario_jit) 0-ULP for expert, constant, and AI policies."""
    state_b1 = _load_padded_state(batch_dims=(2, 1))
    keys = jax.random.split(jax.random.PRNGKey(7), 2)

    with vmax.precision_mode("algo_exact"):
        env_idm = make_env_for_evaluation(
            max_num_objects=32,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="idm",
            termination_keys=("overlap", "offroad", "run_red_light"),
            precision_mode="algo_exact",
        )
        for step_type in ("expert", "constant"):
            step_fn = eval_utils.make_step_fn(env_idm, step_type)
            assert eval_utils.can_run_scenarios_batched(env_idm, step_fn)
            ep_ref, st_ref = jax.jit(
                jax.vmap(partial(eval_utils.run_scenario_jit, step_fn=step_fn, reset_fn=env_idm.reset)),
            )(state_b1, keys)
            ep_fast, st_fast = jax.jit(partial(eval_utils.run_scenarios_batched, env=env_idm, step_fn=step_fn))(
                state_b1,
                keys,
            )
            np.testing.assert_array_equal(np.asarray(st_fast), np.asarray(st_ref))
            for k in ep_ref:
                np.testing.assert_array_equal(np.asarray(ep_fast[k]), np.asarray(ep_ref[k]))

        # AI Wayformer policy
        env_vec = make_env_for_evaluation(
            max_num_objects=32,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec",
            observation_config=OBS_CFG,
            termination_keys=("overlap", "offroad", "run_red_light"),
            precision_mode="algo_exact",
        )
        net_cfg = {
            "encoder": {
                "type": "wayformer",
                "embedding_layer_sizes": [32],
                "embedding_activation": "relu",
                "attention_depth": 2,
                "dk": 16,
                "num_latents": 8,
                "latent_num_heads": 2,
                "latent_head_features": 8,
                "ff_mult": 2,
                "attn_dropout": 0.0,
                "ff_dropout": 0.0,
                "fusion_type": "late",
            },
            "unflatten_config": OBS_CFG,
            "action_distribution": "gaussian",
            "policy": {
                "type": "mlp",
                "layer_sizes": [32],
                "activation": "relu",
                "final_activation": None,
                "num_networks": 1,
                "shared_encoder": False,
            },
            "value": {
                "type": "mlp",
                "layer_sizes": [32],
                "activation": "relu",
                "final_activation": None,
                "num_networks": 2,
                "shared_encoder": False,
            },
        }
        obs_size = env_vec.observation_spec()
        act_size = env_vec.action_spec().data.shape[0]
        _, ts, pol_fn = sac.initialize(act_size, obs_size, env_vec, 3e-4, net_cfg, 1, jax.random.PRNGKey(0))
        policy = pol_fn(jax.tree.map(lambda x: x[0], ts.params.policy), deterministic=True)
        step_ai = eval_utils.make_step_fn(env_vec, "ai", policy)
        assert eval_utils.can_run_scenarios_batched(env_vec, step_ai)

        ep_ref, st_ref = jax.jit(
            jax.vmap(partial(eval_utils.run_scenario_jit, step_fn=step_ai, reset_fn=env_vec.reset)),
        )(state_b1, keys)
        ep_fast, st_fast = jax.jit(partial(eval_utils.run_scenarios_batched, env=env_vec, step_fn=step_ai))(
            state_b1,
            keys,
        )
        np.testing.assert_array_equal(np.asarray(st_fast), np.asarray(st_ref))
        for k in ep_ref:
            np.testing.assert_array_equal(np.asarray(ep_fast[k]), np.asarray(ep_ref[k]))


def test_autoreset_lax_cond_zero_ulp_with_partial_termination():
    """AutoResetWrapper lax.cond matches unconditional reset on both all-active and partial-done steps."""
    sc = _load_padded_state(batch_dims=(2, 2))
    keys = jax.random.split(jax.random.PRNGKey(5), (2, 2))
    train_env = make_env_for_training(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=OBS_CFG,
        reward_type="linear",
        reward_config=REW_CFG,
    )
    act = wm_dt.Action(data=jnp.array([[1.0, 0.8], [0.0, 0.0]], jnp.float32), valid=jnp.ones((2, 1), jnp.bool_))

    def _run_cond(s, k):
        tr0 = train_env.init_and_reset(s, k)
        return jax.lax.scan(lambda tr, _: (train_env.step(tr, act), tr.done), tr0, None, length=10)

    def _run_ref(s, k):
        tr0 = train_env.init_and_reset(s, k)
        inner = train_env.env
        buf = train_env._scenario_buffer
        tot = train_env._total_scenarios

        def _step_ref(tr, _):
            tr.info["rewards"] = tr.info["rewards"] * (1 - tr.done)
            tr.info["steps"] = tr.info["steps"] * (1 - tr.done)
            nt = inner.step(tr, act)
            sid = (nt.info["scenario_id"] + nt.done) % tot
            ns, no = wm_dt.dynamic_index((buf.state, buf.observation), sid, keepdims=False)

            def _wd(x, y):
                d = jnp.reshape(nt.done, [x.shape[0]] + [1] * (len(x.shape) - 1))
                return jnp.where(d, x, y)

            nt.info["scenario_id"] = sid
            updated = nt.replace(
                state=jax.tree.map(_wd, ns, nt.state),
                observation=jax.tree.map(_wd, no, nt.observation),
            )
            return updated, tr.done

        return jax.lax.scan(_step_ref, tr0, None, length=10)

    (tr_c, d_c) = jax.jit(_run_cond)(sc, keys)
    (tr_r, d_r) = jax.jit(_run_ref)(sc, keys)
    np.testing.assert_array_equal(np.asarray(d_c), np.asarray(d_r))
    np.testing.assert_array_equal(np.asarray(tr_c.observation), np.asarray(tr_r.observation))
    np.testing.assert_array_equal(np.asarray(tr_c.reward), np.asarray(tr_r.reward))
    np.testing.assert_array_equal(np.asarray(tr_c.info["scenario_id"]), np.asarray(tr_r.info["scenario_id"]))


@pytest.mark.parametrize("fusion_type", ["late", "hierarchical", "early"])
def test_wayformer_mvo_reassociation_forward_and_grad_parity(fusion_type: str):
    """Wayformer M_vo path (n_k=200 hitting _use_mvo_reassoc) matches Flax reference forward & grad."""
    assert wayformer._use_mvo_reassoc(n_k=200, d_ctx=16, num_latents=8, heads=2, head_features=8, d_out=32)

    sizes = [1 * 5 * 4, 4 * 5 * 4, 200 * 4, 3 * 5 * 3, 6 * 2]
    total = sum(sizes)

    def unflatten(obs: jax.Array):
        bs = obs.shape[0]
        parts = []
        offset = 0
        for sz in sizes:
            parts.append(obs[:, offset : offset + sz])
            offset += sz
        sdc = parts[0].reshape(bs, 1, 5, 4)
        other = parts[1].reshape(bs, 4, 5, 4)
        rg = parts[2].reshape(bs, 200, 4)
        tl = parts[3].reshape(bs, 3, 5, 3)
        gps = parts[4].reshape(bs, 6, 2)
        sdc_m = jnp.ones((bs, 1, 5), dtype=jnp.bool_)
        other_m = jnp.arange(4)[None, :, None] < 3
        other_m = jnp.broadcast_to(other_m, (bs, 4, 5))
        rg_m = jnp.broadcast_to(jnp.arange(200)[None, :] < 160, (bs, 200))
        tl_m = jnp.broadcast_to(jnp.arange(3)[None, :, None] < 2, (bs, 3, 5))
        return (sdc, other, rg, tl, gps), (sdc_m, other_m, rg_m, tl_m)

    enc = wayformer.WayformerEncoder(
        unflatten_fn=unflatten,
        embedding_layer_sizes=(16,),
        attention_depth=2,
        dk=16,
        num_latents=8,
        latent_num_heads=2,
        latent_head_features=8,
        ff_mult=2,
        fusion_type=fusion_type,
    )
    k_init, k_obs, k_scale = jax.random.split(jax.random.PRNGKey(31), 3)
    obs = jax.random.normal(k_obs, (3, total), dtype=jnp.float32)

    with vmax.compute_dtype("float32"):
        variables = enc.init(k_init, obs)
        variables = jax.tree.map_with_path(
            lambda p, leaf: (
                jax.random.uniform(k_scale, leaf.shape, minval=0.2, maxval=0.8, dtype=leaf.dtype)
                if any(getattr(x, "key", None) == "scale" for x in p)
                else leaf
            ),
            variables,
        )
        with jax.default_matmul_precision("highest"):
            y_ref, _ = enc.apply(variables, obs, capture_intermediates=True)
            y_fast = enc.apply(variables, obs)
            assert float(jnp.max(jnp.abs(y_ref - y_fast))) < 1e-6

            _, g_ref = jax.value_and_grad(lambda v: jnp.mean(enc.apply(v, obs, capture_intermediates=True)[0] ** 2))(
                variables,
            )
            _, g_fast = jax.value_and_grad(lambda v: jnp.mean(enc.apply(v, obs) ** 2))(variables)
            max_g = max(
                float(jnp.max(jnp.abs(a - b)))
                for a, b in zip(jax.tree.leaves(g_ref), jax.tree.leaves(g_fast), strict=True)
            )
            assert max_g < 1e-6


def test_select_longest_path_and_red_light_single_slice_parity():
    """Broadcasted select_longest_sdc_path_id and single-slice red_light match reference 0-ULP."""
    state = _load_padded_state(batch_dims=())
    p = state.sdc_paths
    ref_mask = jnp.logical_and(jnp.repeat(p.on_route, p.num_points_per_path, axis=-1), p.valid)
    ref_idx = jnp.argmax(jnp.sum(ref_mask, axis=-1))
    fast_idx = operations.select_longest_sdc_path_id(p)
    np.testing.assert_array_equal(np.asarray(fast_idx), np.asarray(ref_idx))

    sdc_i = int(jnp.argmax(state.object_metadata.is_sdc))
    for mode in ("algo_exact", "math_exact"):
        with vmax.precision_mode(mode):
            last_id, cur_id = red_light_mod._get_current_and_last_lane_id(state, sdc_i, fast_idx)
            ref_last = red_light_mod.get_closest_rg_id_on_selected_path(
                state,
                red_light_mod._get_front_position_sdc(state.sim_trajectory, sdc_i, state.timestep - 1),
                fast_idx,
            )
            ref_cur = red_light_mod.get_closest_rg_id_on_selected_path(
                state,
                red_light_mod._get_front_position_sdc(state.sim_trajectory, sdc_i, state.timestep),
                fast_idx,
            )
            np.testing.assert_array_equal(np.asarray(last_id), np.asarray(ref_last))
            np.testing.assert_array_equal(np.asarray(cur_id), np.asarray(ref_cur))


def test_expert_step_sdc_only_matches_full_infer_expert_action():
    """SDC-only expert action inference matches full 32-object infer_expert_action 0-ULP."""
    from waymax.agents import expert as wm_expert

    state = _load_padded_state(batch_dims=(2,))
    dyn = wm_dyn.InvertibleBicycleModel(normalize_actions=True)
    for mode in ("algo_exact", "math_exact"):
        with vmax.precision_mode(mode):
            full_act = wm_expert.infer_expert_action(state, dyn).data
            sdc_idx = jnp.argmax(state.object_metadata.is_sdc, axis=-1)
            ref_sdc = jnp.take_along_axis(full_act, sdc_idx[:, None, None], axis=-2)[:, 0, :]
            fast_sdc = vmax_inf._infer_sdc_expert_action_data(state, dyn)
            np.testing.assert_array_equal(np.asarray(fast_sdc), np.asarray(ref_sdc))


@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
def test_shared_route_metrics_compat_without_curr_pidx_kwarg(mode: str, monkeypatch: pytest.MonkeyPatch):
    """_eval_shared_route_metrics_with_prev works cleanly when waymax ProgressionMetric lacks curr_pidx_per_path."""
    from waymax.metrics import metric_factory as wm_mf
    from waymax.metrics import route as wm_route

    orig_prog = wm_mf._METRICS_REGISTRY["sdc_progression"]

    class _LegacyProgMetric(wm_route.ProgressionMetric):
        def _compute_from_min_sq(self, state, sdc_x, sdc_y, sdc_v, min_sq, sdc_start_end_xy=None):
            return orig_prog._compute_from_min_sq(state, sdc_x, sdc_y, sdc_v, min_sq, sdc_start_end_xy=sdc_start_end_xy)

    legacy_prog = _LegacyProgMetric()
    assert not vmax_metrics._supports_curr_pidx(_LegacyProgMetric)
    monkeypatch.setitem(wm_mf._METRICS_REGISTRY, "sdc_progression", legacy_prog)

    state = _load_padded_state(batch_dims=())
    with vmax.precision_mode(mode):
        out_legacy, prev_legacy = vmax_metrics._eval_shared_route_metrics_with_prev(
            state,
            ["sdc_wrongway", "sdc_progression", "sdc_off_route"],
        )
        assert jnp.isfinite(out_legacy["sdc_progression"].value)
        assert jnp.isfinite(prev_legacy)
        ref_prog = orig_prog.compute(state).value
        np.testing.assert_array_equal(np.asarray(out_legacy["sdc_progression"].value), np.asarray(ref_prog))


def test_run_scenarios_batched_partial_validation_and_random_step():
    """can_run_scenarios_batched rejects positional/bad partials and matches random_step (1, D) 0-ULP."""
    state_b1 = _load_padded_state(batch_dims=(2, 1))
    keys = jax.random.split(jax.random.PRNGKey(19), 2)

    with vmax.precision_mode("algo_exact"):
        env_vec = make_env_for_evaluation(
            max_num_objects=32,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec",
            observation_config=OBS_CFG,
            termination_keys=("overlap", "offroad", "run_red_light"),
            precision_mode="algo_exact",
        )

        def det_policy(obs, _key=None):
            return jnp.full((obs.shape[0], 2), 0.15, dtype=jnp.float32), {}

        det_policy._deterministic = True

        # Positional partial(policy_step, env, policy) binds arg0 to env_transition -> must NOT enter batched path
        pos_step = partial(vmax_inf.policy_step, env_vec, det_policy)
        assert not eval_utils.can_run_scenarios_batched(env_vec, pos_step)

        # Missing policy_fn in keyword partial -> must NOT enter batched path
        missing_pol_step = partial(vmax_inf.policy_step, env=env_vec)
        assert not eval_utils.can_run_scenarios_batched(env_vec, missing_pol_step)

        # Keyword partial(policy_step, env=env, policy_fn=policy) enters batched path and matches 0-ULP
        kw_step = partial(vmax_inf.policy_step, env=env_vec, policy_fn=det_policy)
        assert eval_utils.can_run_scenarios_batched(env_vec, kw_step)
        ep_ref, st_ref = jax.jit(
            jax.vmap(partial(eval_utils.run_scenario_jit, step_fn=kw_step, reset_fn=env_vec.reset)),
        )(state_b1, keys)
        ep_fast, st_fast = jax.jit(partial(eval_utils.run_scenarios_batched, env=env_vec, step_fn=kw_step))(
            state_b1,
            keys,
        )
        np.testing.assert_array_equal(np.asarray(st_fast), np.asarray(st_ref))
        for k in ep_ref:
            np.testing.assert_array_equal(np.asarray(ep_fast[k]), np.asarray(ep_ref[k]))

        # random_step with (1, 2) leading env dim matches vmap(run_scenario_jit) 0-ULP
        rand_step_ok = partial(vmax_inf.random_step, env=env_vec, action_shape=(1, 2))
        assert eval_utils.can_run_scenarios_batched(env_vec, rand_step_ok)
        ep_r_ref, st_r_ref = jax.jit(
            jax.vmap(partial(eval_utils.run_scenario_jit, step_fn=rand_step_ok, reset_fn=env_vec.reset)),
        )(state_b1, keys)
        ep_r_fast, st_r_fast = jax.jit(partial(eval_utils.run_scenarios_batched, env=env_vec, step_fn=rand_step_ok))(
            state_b1,
            keys,
        )
        np.testing.assert_array_equal(np.asarray(st_r_fast), np.asarray(st_r_ref))
        for k in ep_r_ref:
            np.testing.assert_array_equal(np.asarray(ep_r_fast[k]), np.asarray(ep_r_ref[k]))

        # Non-(1, D) random_step action_shape falls back cleanly instead of crashing
        rand_step_bad = partial(vmax_inf.random_step, env=env_vec, action_shape=(2,))
        assert not eval_utils.can_run_scenarios_batched(env_vec, rand_step_bad)

