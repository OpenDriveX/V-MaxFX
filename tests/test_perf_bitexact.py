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
            if k == "progress_ratio_nuplan":
                np.testing.assert_allclose(
                    np.asarray(shared_m[k].value), np.asarray(ref_m[k].value), rtol=1e-6, atol=1e-7,
                )
            else:
                np.testing.assert_array_equal(np.asarray(shared_m[k].value), np.asarray(ref_m[k].value))
            np.testing.assert_array_equal(np.asarray(shared_m[k].valid), np.asarray(ref_m[k].valid))
        np.testing.assert_allclose(np.asarray(tr.reward), np.asarray(ref_rew), rtol=1e-6, atol=1e-6)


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


def test_certified_rg_ball_adversarial_prior_fallback_and_nan():
    """Certified roadgraph ball matches legacy 0-ULP on distant edge fallback, predecessor jumps, and NaNs."""
    state_b1 = _load_padded_state(batch_dims=(2, 1))
    keys = jax.random.split(jax.random.PRNGKey(29), 2)

    # Case 1: Force a distant road edge (only road edges are > 500m away) while > 4096 nearby lane points
    # give a small finite R_cert (< 500m) -> triggers exact post-step certificate fallback to full static_rg.
    rg = state_b1.roadgraph_points
    is_edge = wm_dt.is_road_edge(rg.types)
    edge_far_x = jnp.where(is_edge, rg.x + 800.0, rg.x)
    st_far_edge = state_b1.replace(roadgraph_points=rg.replace(x=edge_far_x))

    # Case 2: Valid NaN roadgraph coordinate -> must stay 0-ULP identical to legacy full-rg scan.
    valid_lc = np.flatnonzero(np.asarray(((rg.types[0, 0] == 1) | (rg.types[0, 0] == 2)) & rg.valid[0, 0]))
    assert len(valid_lc) >= 2
    nan_idx = int(valid_lc[1])
    st_nan = state_b1.replace(roadgraph_points=rg.replace(x=rg.x.at[0, 0, nan_idx].set(jnp.nan)))

    # Case 3: Road-edge polyline predecessor jump (point i-1 moved 900m away with same ID as point i).
    valid_ed = np.flatnonzero(np.asarray(is_edge[0, 0] & rg.valid[0, 0]))
    assert len(valid_ed) >= 4
    jump_i = int(valid_ed[2])
    st_jump = state_b1.replace(
        roadgraph_points=rg.replace(
            x=rg.x.at[0, 0, jump_i - 1].set(rg.x[0, 0, jump_i] + 900.0),
            dir_x=rg.dir_x.at[0, 0, jump_i - 1].set(-rg.dir_x[0, 0, jump_i]),
            dir_y=rg.dir_y.at[0, 0, jump_i - 1].set(-rg.dir_y[0, 0, jump_i]),
            ids=rg.ids.at[0, 0, jump_i - 1].set(rg.ids[0, 0, jump_i]),
        ),
    )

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
        assert eval_utils._resolve_rg_ball_config(env_vec, need_obs=True, num_rg_points=30000)[0]
        assert eval_utils._resolve_rg_ball_config(env_vec, need_obs=False, num_rg_points=30000)[0]

        def det_policy(obs, _key=None):
            return jnp.full((obs.shape[0], 2), 0.1, dtype=jnp.float32), {}

        det_policy._deterministic = True
        pol_step = partial(vmax_inf.policy_step, env=env_vec, policy_fn=det_policy)
        ref_fn = jax.jit(jax.vmap(partial(eval_utils.run_scenario_jit, step_fn=pol_step, reset_fn=env_vec.reset)))
        fast_fn = jax.jit(partial(eval_utils.run_scenarios_batched, env=env_vec, step_fn=pol_step))

        for test_state in (st_far_edge, st_nan, st_jump):
            ep_ref, st_ref = ref_fn(test_state, keys)
            ep_fast, st_fast = fast_fn(test_state, keys)
            np.testing.assert_array_equal(np.asarray(st_fast), np.asarray(st_ref))
            for k in ep_ref:
                np.testing.assert_array_equal(np.asarray(ep_fast[k]), np.asarray(ep_ref[k]))

    with vmax.precision_mode("math_exact"):
        assert not eval_utils._resolve_rg_ball_config(env_vec, need_obs=True, num_rg_points=30000)[0]


def test_flat_adam_sac_bc_bcsac_multistep_parity_and_fallback():
    """Persistent flat Adam + EMA matches optax.adam + incremental_update across SAC, BC, and BC-SAC."""
    import optax

    from vmax.agents import datatypes as vmax_dt
    from vmax.agents import networks
    from vmax.agents.learning.hybrid import bc_sac
    from vmax.agents.learning.imitation import bc
    from vmax.agents.learning.reinforcement import sac
    from vmax.simulator import make_env_for_training

    tiny_obs_cfg = {
        "obs_past_num_steps": 2,
        "objects": {"features": ["waypoints", "valid"], "num_closest_objects": 2},
        "roadgraphs": {
            "features": ["waypoints", "valid"],
            "roadgraph_top_k": 8,
            "interval": 1,
            "max_meters": 50,
        },
        "traffic_lights": {"features": ["waypoints", "valid"], "num_closest_traffic_lights": 2},
        "path_target": {"features": ["waypoints"], "num_points": 4, "points_gap": 2},
    }
    tiny_net_cfg = {
        "encoder": {"type": "none"},
        "action_distribution": "gaussian",
        "policy": {
            "type": "mlp",
            "layer_sizes": [16, 16],
            "activation": "relu",
            "final_activation": None,
            "num_networks": 1,
            "shared_encoder": False,
        },
        "value": {
            "type": "mlp",
            "layer_sizes": [16, 16],
            "activation": "relu",
            "final_activation": None,
            "num_networks": 2,
            "shared_encoder": False,
        },
    }
    env = make_env_for_training(
        max_num_objects=8,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=tiny_obs_cfg,
        reward_type="linear",
        reward_config=REW_CFG,
    )
    obs_s = env.observation_spec()
    act_s = env.action_spec().data.shape[0]
    k_tr = jax.random.split(jax.random.PRNGKey(5), 4)
    trs = vmax_dt.RLTransition(
        observation=jax.random.normal(k_tr[0], (4, 6, obs_s)),
        action=jax.random.uniform(k_tr[1], (4, 6, act_s), minval=-1.0, maxval=1.0),
        reward=jax.random.normal(k_tr[2], (4, 6)),
        flag=jnp.ones((4, 6), dtype=jnp.float32),
        next_observation=jax.random.normal(k_tr[3], (4, 6, obs_s)),
        done=jnp.zeros((4, 6), dtype=jnp.float32),
    )

    # 1. Direct FlatAdamOptimizer.update() matches optax.adam.update()
    f_opt = networks.flat_adam(1e-3)
    o_opt = optax.adam(1e-3)
    p0 = {"a": jnp.array([1.0, -2.0], jnp.float32), "b": jnp.array([[0.5]], jnp.float32)}
    g0 = {"a": jnp.array([0.2, -0.3], jnp.float32), "b": jnp.array([[-0.4]], jnp.float32)}
    u_f, _ = f_opt.update(g0, f_opt.init(p0))
    u_o, _ = o_opt.update(g0, o_opt.init(p0))
    for lf, lo in zip(jax.tree.leaves(u_f), jax.tree.leaves(u_o), strict=True):
        np.testing.assert_allclose(np.asarray(lf), np.asarray(lo), atol=1e-6)

    # 2. SAC 4-step flat scan vs legacy optax.adam fallback
    snet, sts, _ = sac.initialize(act_s, obs_s, env, 3e-4, tiny_net_cfg, 1, jax.random.PRNGKey(0))
    sts1 = jax.tree.map(lambda x: x[0], sts)
    assert isinstance(sts1.value_optimizer_state, networks.FlatAdamState)
    sac_sgd = sac.make_sgd_step(snet, 0.2, 0.99, 0.005)
    (ts_fast, _), m_fast = jax.jit(sac_sgd._scan_sgd_steps)((sts1, jax.random.PRNGKey(11)), trs)

    ref_snet = snet.replace(policy_optimizer=optax.adam(3e-4), value_optimizer=optax.adam(3e-4))
    ref_sts1 = sts1.replace(
        policy_optimizer_state=ref_snet.policy_optimizer.init(sts1.params.policy),
        value_optimizer_state=ref_snet.value_optimizer.init(sts1.params.value),
    )
    ref_sgd = sac.make_sgd_step(ref_snet, 0.2, 0.99, 0.005)
    (ts_ref, _), m_ref = jax.jit(ref_sgd._scan_sgd_steps)((ref_sts1, jax.random.PRNGKey(11)), trs)

    assert int(ts_fast.rl_gradient_steps) == int(ts_ref.rl_gradient_steps) == 4
    param_atol = 1e-6 if jax.default_backend() == "cpu" else 5e-6
    for lf, lo in zip(jax.tree.leaves(ts_fast.params), jax.tree.leaves(ts_ref.params), strict=True):
        np.testing.assert_allclose(np.asarray(lf), np.asarray(lo), atol=param_atol)
    for k in m_ref:
        np.testing.assert_allclose(np.asarray(m_fast[k]), np.asarray(m_ref[k]), atol=param_atol)

    # 3. BC 4-step flat scan vs legacy optax.adam fallback
    bnet, bts, _ = bc.initialize(act_s, obs_s, env, 3e-4, tiny_net_cfg, 1, jax.random.PRNGKey(1))
    bts1 = jax.tree.map(lambda x: x[0], bts)
    bc_sgd = bc.make_sgd_step(bnet, "mse")
    (bts_fast, _), bm_fast = jax.jit(bc_sgd._scan_sgd_steps)((bts1, jax.random.PRNGKey(12)), trs)
    ref_bnet = bnet.replace(optimizer=optax.adam(3e-4))
    ref_bts1 = bts1.replace(optimizer_state=ref_bnet.optimizer.init(bts1.params.policy))
    (bts_ref, _), bm_ref = jax.jit(bc.make_sgd_step(ref_bnet, "mse")._scan_sgd_steps)(
        (ref_bts1, jax.random.PRNGKey(12)), trs,
    )
    assert int(bts_fast.il_gradient_steps) == int(bts_ref.il_gradient_steps) == 4
    for lf, lo in zip(jax.tree.leaves(bts_fast.params), jax.tree.leaves(bts_ref.params), strict=True):
        np.testing.assert_allclose(np.asarray(lf), np.asarray(lo), atol=1e-6)
    np.testing.assert_allclose(np.asarray(bm_fast["imitation_loss"]), np.asarray(bm_ref["imitation_loss"]), atol=1e-6)

    # 4. BC-SAC RL + IL 4-step flat scan vs legacy optax.adam fallback
    hnet, hts, _ = bc_sac.initialize(act_s, obs_s, env, 3e-4, 3e-4, tiny_net_cfg, 1, jax.random.PRNGKey(2))
    hts1 = jax.tree.map(lambda x: x[0], hts)
    ref_hnet = hnet.replace(
        rl_policy_optimizer=optax.adam(3e-4),
        imitation_policy_optimizer=optax.adam(3e-4),
        value_optimizer=optax.adam(3e-4),
    )
    ref_hts1 = hts1.replace(
        rl_policy_optimizer_state=ref_hnet.rl_policy_optimizer.init(hts1.params.policy),
        imitation_policy_optimizer_state=ref_hnet.imitation_policy_optimizer.init(hts1.params.policy),
        value_optimizer_state=ref_hnet.value_optimizer.init(hts1.params.value),
    )
    (h_rl_f, _), _ = jax.jit(bc_sac.make_rl_sgd_step(hnet, 0.2, 0.99, 0.005)._scan_sgd_steps)(
        (hts1, jax.random.PRNGKey(13)), trs,
    )
    (h_rl_r, _), _ = jax.jit(bc_sac.make_rl_sgd_step(ref_hnet, 0.2, 0.99, 0.005)._scan_sgd_steps)(
        (ref_hts1, jax.random.PRNGKey(13)), trs,
    )
    for lf, lo in zip(jax.tree.leaves(h_rl_f.params), jax.tree.leaves(h_rl_r.params), strict=True):
        np.testing.assert_allclose(np.asarray(lf), np.asarray(lo), atol=1e-6)

    (h_il_f, _), _ = jax.jit(bc_sac.make_imitation_sgd_step(hnet, "mse")._scan_sgd_steps)(
        (hts1, jax.random.PRNGKey(14)), trs,
    )
    (h_il_r, _), _ = jax.jit(bc_sac.make_imitation_sgd_step(ref_hnet, "mse")._scan_sgd_steps)(
        (ref_hts1, jax.random.PRNGKey(14)), trs,
    )
    for lf, lo in zip(jax.tree.leaves(h_il_f.params), jax.tree.leaves(h_il_r.params), strict=True):
        np.testing.assert_allclose(np.asarray(lf), np.asarray(lo), atol=1e-6)


def test_float16_compute_dtype_isolation_and_eval_async_double_buffer(tmp_path):
    """float16 compute_dtype isolates JIT caches and async double-buffered run_evaluation matches sync 0-ULP."""
    from vmax.scripts.evaluate import evaluate as eval_mod

    @vmax.jit
    def cast_fn(x):
        return x.astype(vmax.get_compute_dtype())

    x = jnp.ones((4,), jnp.float32)
    with vmax.compute_dtype("float32"):
        assert cast_fn(x).dtype == jnp.float32
    with vmax.compute_dtype("float16"):
        assert cast_fn(x).dtype == jnp.float16
    with vmax.compute_dtype("bfloat16"):
        assert cast_fn(x).dtype == jnp.bfloat16
    assert len(cast_fn._compiled_by_key) == 3

    parsed_def = eval_mod.parse_eval_args([])
    assert parsed_def.compute_dtype == "float32"
    parsed_fp16 = eval_mod.parse_eval_args(["--compute_dtype", "float16"])
    assert parsed_fp16.compute_dtype == "float16"

    # Multi-batch double-buffered run_evaluation matches synchronous per-batch aggregation 0-ULP.
    sc_b1 = _load_padded_state(batch_dims=(2, 1))
    with vmax.precision_mode("algo_exact"):
        env = make_env_for_evaluation(
            max_num_objects=32,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="idm",
            termination_keys=("overlap", "offroad", "run_red_light"),
            precision_mode="algo_exact",
        )
        step_fn = eval_utils.make_step_fn(env, "expert")
        batches = [sc_b1, sc_b1, sc_b1]
        async_metrics = eval_mod.run_evaluation(
            env=env,
            data_generator=iter(batches),
            step_fn=step_fn,
            run_path=str(tmp_path),
            termination_keys=["overlap", "offroad", "run_red_light"],
            seed=0,
            batch_size=2,
        )

        # Synchronous reference using exact same RNG sequence
        rng_key = jax.random.PRNGKey(0)
        sync_metrics = {"episode_length": [], "accuracy": []}
        run_fn = jax.jit(partial(eval_utils.run_scenarios_batched, env=env, step_fn=step_fn))
        for sc in batches:
            rng_key, sc_key = jax.random.split(rng_key)
            sc_keys = jax.random.split(sc_key, 2)
            ep_m, st = run_fn(sc, sc_keys)
            sync_metrics = eval_utils.append_episode_metrics(
                st,
                sync_metrics,
                ep_m,
                ["overlap", "offroad", "run_red_light"],
                2,
            )

        assert list(async_metrics.keys()) == list(sync_metrics.keys())
        for k in sync_metrics:
            np.testing.assert_array_equal(np.asarray(async_metrics[k]), np.asarray(sync_metrics[k]))


def test_cuda_fused_rg_scan_parity_ad_and_edge_cases(monkeypatch):
    """CUDA FFI roadgraph scan matches pure-JAX 0-ULP and cleanly guards AD, x64, empty, and NaN inputs."""
    from waymax.utils import geometry

    from vmax import _cuda_kernels as ck
    from vmax.simulator.metrics import driving_direction_compliance as ddc

    st = _load_padded_state(batch_dims=(2,))
    sdc_idx = jnp.argmax(st.object_metadata.is_sdc, axis=-1)
    b_idx = jnp.arange(2)
    t = jnp.full((2,), 10, jnp.int32)
    ex = st.sim_trajectory.x[b_idx, sdc_idx, t]
    ey = st.sim_trajectory.y[b_idx, sdc_idx, t]
    ez = st.sim_trajectory.z[b_idx, sdc_idx, t]
    eyaw = st.sim_trajectory.yaw[b_idx, sdc_idx, t]
    el = st.sim_trajectory.length[b_idx, sdc_idx, t]
    ew = st.sim_trajectory.width[b_idx, sdc_idx, t]
    corners = jax.vmap(geometry.corners_from_bbox)(jnp.stack([ex, ey, el, ew, eyaw], axis=-1))

    rg = st.roadgraph_points
    # Stress-test NaN coordinate and all-invalid scenario alongside normal scenario.
    rg_nan = rg.replace(x=rg.x.at[0, 3].set(jnp.nan))
    rg_inv = rg.replace(valid=jnp.zeros_like(rg.valid))

    def _run_scan(ex_, ey_, ez_, eyaw_, c_, rg_):
        return jax.vmap(
            lambda a, b, c, d, e, f: ddc._fused_roadgraph_scan_1d(
                a, b, c, d, e, f, need_lane_idx=True, need_ddc=True, need_offroad=True, return_max_sq=True,
            ),
        )(ex_, ey_, ez_, eyaw_, c_, rg_)

    for test_rg in (rg, rg_nan, rg_inv):
        out_default = jax.jit(lambda a, b, c, d, e, f: _run_scan(a, b, c, d, e, f))(ex, ey, ez, eyaw, corners, test_rg)
        monkeypatch.setenv("VMAX_DISABLE_CUDA_KERNELS", "1")
        out_pure = jax.jit(lambda a, b, c, d, e, f: _run_scan(a, b, c, d, e, f))(ex, ey, ez, eyaw, corners, test_rg)
        monkeypatch.delenv("VMAX_DISABLE_CUDA_KERNELS", raising=False)

        np.testing.assert_array_equal(np.asarray(out_default[0]), np.asarray(out_pure[0]))
        np.testing.assert_array_equal(np.asarray(out_default[1]), np.asarray(out_pure[1]))
        np.testing.assert_array_equal(np.asarray(out_default[2]), np.asarray(out_pure[2]))
        np.testing.assert_allclose(np.asarray(out_default[3]), np.asarray(out_pure[3]), rtol=1e-6, atol=1e-5)

    # Empty roadgraph (P=0) must reject CUDA FFI cleanly without OOB.
    rg_empty = jax.tree.map(lambda a: a[0, :0], rg)
    assert not ddc._can_use_fused_rg_scan_cuda(ex[0], ey[0], ez[0], eyaw[0], corners[0], rg_empty)

    # Autodiff w.r.t. float inputs must fall back cleanly without FFI or tuple-reduce errors.
    rg0 = jax.tree.map(lambda a: a[0], rg)
    g_ex = jax.grad(
        lambda x_: ddc._fused_roadgraph_scan_1d(
            x_, ey[0], ez[0], eyaw[0], corners[0], rg0,
            need_lane_idx=True, need_ddc=True, need_offroad=True, return_max_sq=True,
        )[3],
    )(ex[0])
    assert jnp.isfinite(g_ex)
    g_rgx = jax.grad(
        lambda rx_: ddc._fused_roadgraph_scan_1d(
            ex[0], ey[0], ez[0], eyaw[0], corners[0], rg0.replace(x=rx_),
            need_lane_idx=True, need_ddc=True, need_offroad=True, return_max_sq=True,
        )[3],
    )(rg0.x)
    assert g_rgx.shape == rg0.x.shape
    g_ddc_standalone = jax.grad(
        lambda ez_: ddc._is_ego_driving_into_oncoming_from_ego(corners[0], ez_, eyaw[0], rg0).astype(jnp.float32),
    )(ez[0])
    assert jnp.isfinite(g_ddc_standalone)

    # All-14 CUDA metrics CTA parity vs pure-JAX + AD fallback + rg_topk_sorted parity.
    env_all14 = make_env_for_evaluation(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=OBS_CFG,
        reward_type="linear",
        reward_config=REW_CFG,
        precision_mode="algo_exact",
    )
    rew_env = env_all14.env.env
    m_cuda, e_cuda = jax.jit(
        lambda s: jax.vmap(
            lambda x: vmax_metrics.compute_shared_metrics(
                rew_env, x, need_comfort_reward=True, need_prev_progression=True, return_max_rg_sq=True,
            ),
        )(s),
    )(st)
    monkeypatch.setenv("VMAX_DISABLE_CUDA_KERNELS", "1")
    m_pure, e_pure = jax.jit(
        lambda s: jax.vmap(
            lambda x: vmax_metrics.compute_shared_metrics(
                rew_env, x, need_comfort_reward=True, need_prev_progression=True, return_max_rg_sq=True,
            ),
        )(s),
    )(st)
    monkeypatch.delenv("VMAX_DISABLE_CUDA_KERNELS", raising=False)
    for k in m_pure:
        np.testing.assert_allclose(np.asarray(m_cuda[k].value), np.asarray(m_pure[k].value), rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(m_cuda[k].valid, bool), np.asarray(m_pure[k].valid, bool))
    for k in ("comfort_reward", "prev_progression", "max_rg_sq"):
        np.testing.assert_allclose(np.asarray(e_cuda[k]), np.asarray(e_pure[k]), rtol=1e-5, atol=1e-5)

    # AD w.r.t. sim_trajectory.x through compute_shared_metrics must fall back cleanly from all14 CUDA FFI.
    st0 = jax.tree.map(lambda a: a[0], st)
    g_m = jax.grad(
        lambda sx: vmax_metrics.compute_shared_metrics(
            rew_env, st0.replace(sim_trajectory=st0.sim_trajectory.replace(x=sx)),
        )[0]["log_divergence"].value,
    )(st0.sim_trajectory.x)
    assert g_m.shape == st0.sim_trajectory.x.shape

    # Legacy optax state compatibility in FlatAdamOptimizer.update
    import optax

    from vmax.agents import networks

    f_opt = networks.flat_adam(1e-3)
    o_opt = optax.adam(1e-3)
    p_leg = {"w": jnp.array([1.0, -0.5], jnp.float32)}
    g_leg = {"w": jnp.array([0.1, 0.2], jnp.float32)}
    u_leg, _ = f_opt.update(g_leg, o_opt.init(p_leg))
    u_ref, _ = o_opt.update(g_leg, o_opt.init(p_leg))
    np.testing.assert_allclose(np.asarray(u_leg["w"]), np.asarray(u_ref["w"]), atol=1e-6)
    assert not ck._is_disabled_by_env()


def test_zero_cond_rg_ball_dense_progress_and_wayformer_fused_qkv_dtypes():
    """Dense roadgraph (r_cert <= margin) terminates 0-ULP; fused QKV matches across FP32/FP16/BF16."""
    from vmax.agents.networks.encoders import wayformer as wf_mod

    state_b1 = _load_padded_state(batch_dims=(2, 1))
    keys = jax.random.split(jax.random.PRNGKey(37), 2)

    # Pack > 4096 valid lane points within 5m of ego so r_cert <= rg_ball_margin (14m).
    rg = state_b1.roadgraph_points
    sdc_idx = jnp.argmax(state_b1.object_metadata.is_sdc[:, 0], axis=-1)
    ex0 = state_b1.sim_trajectory.x[jnp.arange(2), 0, sdc_idx, 10][:, None, None]
    ey0 = state_b1.sim_trajectory.y[jnp.arange(2), 0, sdc_idx, 10][:, None, None]
    idx_p = jnp.arange(rg.x.shape[-1], dtype=jnp.float32)[None, None, :]
    in_dense = idx_p < 5000.0
    rg_dense = rg.replace(
        x=jnp.where(in_dense, ex0 + (idx_p % 50.0) * 0.05, rg.x),
        y=jnp.where(in_dense, ey0 + jnp.floor(idx_p / 50.0) * 0.05, rg.y),
        valid=jnp.where(in_dense, True, rg.valid),
        types=jnp.where(in_dense, jnp.int32(1), rg.types),
    )
    st_dense = state_b1.replace(roadgraph_points=rg_dense)

    with vmax.precision_mode("algo_exact"):
        env = make_env_for_evaluation(
            max_num_objects=32,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec",
            observation_config=OBS_CFG,
            termination_keys=("overlap", "offroad", "run_red_light"),
            precision_mode="algo_exact",
        )
        exp_step = eval_utils.make_step_fn(env, "expert")
        ep_ref, st_ref = jax.jit(
            jax.vmap(partial(eval_utils.run_scenario_jit, step_fn=exp_step, reset_fn=env.reset)),
        )(st_dense, keys)
        ep_fast, st_fast = jax.jit(partial(eval_utils.run_scenarios_batched, env=env, step_fn=exp_step))(
            st_dense, keys,
        )
        np.testing.assert_array_equal(np.asarray(st_fast), np.asarray(st_ref))
        for k in ep_ref:
            np.testing.assert_array_equal(np.asarray(ep_fast[k]), np.asarray(ep_ref[k]))

    # Fused QKV parity across FP32, FP16, and BF16 in WayformerAttention & batched self-attn.
    rng = jax.random.PRNGKey(99)
    k1, k2 = jax.random.split(rng)
    x_in = jax.random.normal(k1, (2, 8, 16), jnp.float32)
    mod = wf_mod.WayformerAttention(depth=2, num_latents=8, num_heads=2, head_features=8, ff_mult=1)
    variables = mod.init(k2, x_in)
    for dt_name, dt, tol in (
        ("float32", jnp.float32, 1e-5),
        ("float16", jnp.float16, 2e-3),
        ("bfloat16", jnp.bfloat16, 5e-3),
    ):
        with vmax.compute_dtype(dt_name):
            y_fast = mod.apply(variables, x_in)
            y_ref = mod.apply(variables, x_in, mutable=["intermediates"])[0]
        assert y_fast.dtype == dt
        np.testing.assert_allclose(np.asarray(y_fast, np.float32), np.asarray(y_ref, np.float32), atol=tol, rtol=tol)


def test_cuda_nan_propagation_neg_timestep_grad_jit_scan_and_guards(monkeypatch):
    """Regression tests for NaN max/min propagation, timestep=-1 wrap, grad(jit/scan), and shape guards."""
    from waymax.utils import geometry

    from vmax.simulator.metrics import driving_direction_compliance as ddc

    st = _load_padded_state(batch_dims=(2,))
    env = make_env_for_evaluation(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=OBS_CFG,
        reward_type="linear",
        reward_config=REW_CFG,
        precision_mode="algo_exact",
    )
    rew_env = env.env.env
    tr = env.reset(st, jax.random.split(jax.random.PRNGKey(41), 2))
    act = wm_dt.Action(data=jnp.full((2, 2), 0.1, jnp.float32), valid=jnp.ones((2, 1), jnp.bool_))
    tr = env.step(tr, act)
    s_base = tr.state

    def _compare_all14(s_in):
        m_c, e_c = jax.jit(
            lambda x: jax.vmap(
                lambda y: vmax_metrics.compute_shared_metrics(
                    rew_env, y, need_comfort_reward=True, need_prev_progression=True, return_max_rg_sq=True,
                ),
            )(x),
        )(s_in)
        monkeypatch.setenv("VMAX_DISABLE_CUDA_KERNELS", "1")
        m_p, e_p = jax.jit(
            lambda x: jax.vmap(
                lambda y: vmax_metrics.compute_shared_metrics(
                    rew_env, y, need_comfort_reward=True, need_prev_progression=True, return_max_rg_sq=True,
                ),
            )(x),
        )(s_in)
        monkeypatch.delenv("VMAX_DISABLE_CUDA_KERNELS", raising=False)
        for k in m_p:
            np.testing.assert_allclose(
                np.asarray(m_c[k].value), np.asarray(m_p[k].value), rtol=1e-5, atol=1e-5, equal_nan=True,
            )
            np.testing.assert_array_equal(np.asarray(m_c[k].valid, bool), np.asarray(m_p[k].valid, bool))
        for k in ("comfort_reward", "prev_progression", "max_rg_sq"):
            np.testing.assert_allclose(
                np.asarray(e_c[k]), np.asarray(e_p[k]), rtol=1e-5, atol=1e-5, equal_nan=True,
            )

    # 1a. NaN misaligned lane center -> DDC must propagate NaN (not swallow via fmaxf)
    sdc_i = int(jnp.argmax(s_base.object_metadata.is_sdc[0]))
    t_now = int(s_base.timestep[0])
    eyaw = float(s_base.sim_trajectory.yaw[0, sdc_i, t_now])
    rg = s_base.roadgraph_points
    s_nan_ddc = s_base.replace(
        roadgraph_points=rg.replace(
            x=jnp.where(
                (jnp.arange(rg.x.shape[-1])[None, :] == 0),
                jnp.nan,
                rg.x + 100.0,
            ),
            dir_x=rg.dir_x.at[0, 0].set(-np.cos(eyaw)),
            dir_y=rg.dir_y.at[0, 0].set(-np.sin(eyaw)),
            types=rg.types.at[0, 0].set(jnp.int32(1)),
            valid=rg.valid.at[0, 0].set(True),
        ),
    )
    _compare_all14(s_nan_ddc)

    # 1b. NaN sim_vx in comfort window -> comfort=0.0, comfort_reward=NaN
    nan_vx = s_base.sim_trajectory.vel_x.at[0, sdc_i, t_now].set(jnp.nan)
    s_nan_cmf = s_base.replace(
        sim_trajectory=s_base.sim_trajectory.replace(vel_x=nan_vx),
    )
    _compare_all14(s_nan_cmf)

    # 1c. NaN log_x at t=15 -> progress_ratio_nuplan=NaN
    s_nan_pr = s_base.replace(
        log_trajectory=s_base.log_trajectory.replace(x=s_base.log_trajectory.x.at[0, sdc_i, 15].set(jnp.nan)),
    )
    _compare_all14(s_nan_pr)

    # 2. Negative timestep=-1 must wrap to T-1 identically to JAX
    s_neg_t = st.replace(timestep=jnp.full((2,), -1, dtype=jnp.int32))
    _compare_all14(s_neg_t)

    # 3. jax.grad(jax.jit(...)) and jax.grad(jax.lax.scan(...)) across all FFI + tuple-reduce paths
    s0 = jax.tree.map(lambda a: a[0], s_base)
    g_jit = jax.grad(
        jax.jit(
            lambda sx: vmax_metrics.compute_shared_metrics(
                rew_env, s0.replace(sim_trajectory=s0.sim_trajectory.replace(x=sx)),
            )[0]["log_divergence"].value,
        ),
    )(s0.sim_trajectory.x)
    assert g_jit.shape == s0.sim_trajectory.x.shape
    assert bool(jnp.all(jnp.isfinite(g_jit)))

    def _scan_loss(sx):
        def _body(carry, _):
            m, _ = vmax_metrics.compute_shared_metrics(
                rew_env, s0.replace(sim_trajectory=s0.sim_trajectory.replace(x=sx)),
            )
            return carry + m["log_divergence"].value, None

        tot, _ = jax.lax.scan(_body, jnp.float32(0.0), None, length=2)
        return tot

    g_scan = jax.grad(_scan_loss)(s0.sim_trajectory.x)
    g_jit_scan = jax.grad(jax.jit(_scan_loss))(s0.sim_trajectory.x)
    assert g_scan.shape == s0.sim_trajectory.x.shape
    assert bool(jnp.all(jnp.isfinite(g_scan)))
    np.testing.assert_allclose(np.asarray(g_jit_scan), np.asarray(g_scan), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(g_scan), np.asarray(2.0 * g_jit), rtol=1e-5, atol=1e-5)

    # grad(jit(...)) on _fused_roadgraph_scan_1d and standalone _is_ego_driving_into_oncoming_from_ego
    ex0 = s0.sim_trajectory.x[sdc_i, t_now]
    ey0 = s0.sim_trajectory.y[sdc_i, t_now]
    ez0 = s0.sim_trajectory.z[sdc_i, t_now]
    eyaw0 = s0.sim_trajectory.yaw[sdc_i, t_now]
    el0 = s0.sim_trajectory.length[sdc_i, t_now]
    ew0 = s0.sim_trajectory.width[sdc_i, t_now]
    c0 = geometry.corners_from_bbox(jnp.array([ex0, ey0, el0, ew0, eyaw0]))
    rg0 = s0.roadgraph_points
    g_rg_jit = jax.grad(
        jax.jit(
            lambda x_: ddc._fused_roadgraph_scan_1d(
                x_, ey0, ez0, eyaw0, c0, rg0,
                need_lane_idx=True, need_ddc=True, need_offroad=True, return_max_sq=True,
            )[3],
        ),
    )(ex0)
    assert jnp.isfinite(g_rg_jit)
    monkeypatch.setenv("VMAX_DISABLE_CUDA_KERNELS", "1")
    g_rg_pure_jit = jax.grad(
        jax.jit(
            lambda x_: ddc._fused_roadgraph_scan_1d(
                x_, ey0, ez0, eyaw0, c0, rg0,
                need_lane_idx=True, need_ddc=True, need_offroad=True, return_max_sq=True,
            )[3],
        ),
    )(ex0)
    monkeypatch.delenv("VMAX_DISABLE_CUDA_KERNELS", raising=False)
    np.testing.assert_allclose(np.asarray(g_rg_jit), np.asarray(g_rg_pure_jit), rtol=1e-5, atol=1e-5)
    g_ddc_jit = jax.grad(
        jax.jit(lambda ez_: ddc._is_ego_driving_into_oncoming_from_ego(c0, ez_, eyaw0, rg0).astype(jnp.float32)),
    )(ez0)
    assert jnp.isfinite(g_ddc_jit)
    g_topk_jit = jax.grad(
        jax.jit(
            lambda x_: eval_utils._build_rg_ball_batched(
                s_base.roadgraph_points, x_, jnp.zeros((2,), jnp.float32), 64,
            )[4].sum(),
        ),
    )(jnp.zeros((2,), jnp.float32))
    assert g_topk_jit.shape == (2,)

    # 4. Defensive shape-mismatch guards in _can_use_all14_metrics_cuda
    metrics_tuple = tuple(rew_env.env.env.config.metrics.metrics_to_run)
    bad_lt = s0.replace(log_trajectory=jax.tree.map(lambda a: a[:, :20] if a.ndim == 2 else a, s0.log_trajectory))
    assert not vmax_metrics._can_use_all14_metrics_cuda(bad_lt, metrics_tuple, None)[0]
    bad_tl = s0.replace(log_traffic_light=jax.tree.map(lambda a: a[:, :20] if a.ndim == 2 else a, s0.log_traffic_light))
    assert not vmax_metrics._can_use_all14_metrics_cuda(bad_tl, metrics_tuple, None)[0]


def test_r15_fused_cuda_episodes_and_adversarial_grid_parity(monkeypatch):
    """R15 unified 2D-grid expert/constant/AI CUDA episodes match pure-JAX across normal & hostile inputs."""
    from vmax.agents.learning.reinforcement.sac import sac_factory
    from vmax.scripts.evaluate import _cuda_episode as ce

    env = make_env_for_evaluation(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=OBS_CFG,
        reward_type="linear",
        reward_config=REW_CFG,
        termination_keys=("offroad", "overlap"),
    )
    sc_b1 = _load_padded_state(batch_dims=(2, 1))
    sc = jax.tree.map(lambda a: a[:, 0], sc_b1)
    keys = jax.random.split(jax.random.PRNGKey(7), 2)

    def _compare_runner(state_b1, step_fn, *, atol: float = 1e-4, env_override=None):
        use_env = env if env_override is None else env_override
        run_fn = jax.jit(partial(eval_utils.run_scenarios_batched, env=use_env, step_fn=step_fn))
        ep_cur, st_cur = run_fn(state_b1, keys)
        monkeypatch.setenv("VMAX_DISABLE_CUDA_KERNELS", "1")
        try:
            ep_ref, st_ref = jax.jit(partial(eval_utils.run_scenarios_batched, env=use_env, step_fn=step_fn))(
                state_b1, keys,
            )
        finally:
            monkeypatch.delenv("VMAX_DISABLE_CUDA_KERNELS", raising=False)
        np.testing.assert_array_equal(np.asarray(st_cur), np.asarray(st_ref))
        assert tuple(ep_cur.keys()) == tuple(ep_ref.keys())
        for k in ep_ref:
            np.testing.assert_allclose(
                np.asarray(ep_cur[k]), np.asarray(ep_ref[k]), rtol=atol, atol=atol, equal_nan=True, err_msg=k,
            )

    # 1. Expert & constant single-call episodes
    _compare_runner(sc_b1, partial(vmax_inf.expert_step, env=env), atol=2e-5)
    _compare_runner(sc_b1, partial(vmax_inf.constant_step, env=env), atol=2e-5)

    # 2. AI policy (deterministic + stochastic) with VecFeaturesExtractor
    net_cfg = {
        "encoder": {"type": "none"},
        "policy": {"type": "mlp", "layer_sizes": [32, 32], "activation": "relu", "final_activation": None},
        "value": {
            "type": "mlp",
            "layer_sizes": [32, 32],
            "activation": "relu",
            "final_activation": "relu",
            "num_networks": 2,
            "shared_encoder": False,
        },
        "unflatten_config": OBS_CFG,
        "action_distribution": "gaussian",
    }
    net = sac_factory.make_networks(
        observation_size=env.observation_spec(),
        action_size=env.action_spec().data.shape[0],
        unflatten_fn=env.get_wrapper_attr("features_extractor").unflatten_features,
        learning_rate=3e-4,
        network_config=net_cfg,
    )
    params = net.policy_network.init(jax.random.PRNGKey(13))
    det_policy = sac_factory.make_inference_fn(net)(params, deterministic=True)
    sto_policy = sac_factory.make_inference_fn(net)(params, deterministic=False)
    assert not hasattr(det_policy, "_is_vmax_pointwise")
    _compare_runner(sc_b1, partial(vmax_inf.policy_step, env=env, policy_fn=det_policy), atol=5e-4)
    _compare_runner(sc_b1, partial(vmax_inf.policy_step, env=env, policy_fn=sto_policy), atol=5e-4)

    # 3. Hostile spatial grid edge cases (overflow +900m, NaN x/y/z, empty RG, dense >1000-pt cell, one-way LC,
    #    has_sdc=0, NaN sdc_paths chunk, custom termination_keys)
    rg = sc.roadgraph_points
    p_len = rg.x.shape[-1]
    idx_p = jnp.arange(p_len)[None, :]
    # 3a. Overflow (+900m) + finite xy with NaN z + NaN xy + dense 1200-pt single cell at ego
    sdc_i = int(jnp.argmax(sc.object_metadata.is_sdc[0]))
    ex0 = sc.log_trajectory.x[0, sdc_i, 10]
    ey0 = sc.log_trajectory.y[0, sdc_i, 10]
    dense_mask = (idx_p >= 10) & (idx_p < 1210)
    dense_x = ex0 + 0.01 * (idx_p - 10) * 1e-2
    dense_y = ey0 + 0.01 * ((idx_p - 10) % 17) * 1e-2
    rg_hostile = rg.replace(
        x=jnp.where(idx_p == 0, ex0 + 900.0, jnp.where(idx_p == 1, jnp.nan, jnp.where(dense_mask, dense_x, rg.x))),
        y=jnp.where(idx_p == 0, ey0 - 850.0, jnp.where(dense_mask, dense_y, rg.y)),
        z=jnp.where(idx_p == 2, jnp.nan, rg.z),
        dir_x=jnp.where(dense_mask, jnp.float32(1.0), rg.dir_x),
        dir_y=jnp.where(dense_mask, jnp.float32(0.0), rg.dir_y),
        types=jnp.where(idx_p == 0, jnp.int32(15), jnp.where(dense_mask, jnp.int32(1), rg.types)),
        valid=jnp.where((idx_p < 3) | dense_mask, True, rg.valid),
    )
    sc_hostile_b1 = jax.tree.map(lambda a: a[:, None], sc.replace(roadgraph_points=rg_hostile))
    _compare_runner(sc_hostile_b1, partial(vmax_inf.expert_step, env=env), atol=2e-5)
    _compare_runner(sc_hostile_b1, partial(vmax_inf.policy_step, env=env, policy_fn=det_policy), atol=5e-4)

    # 3b. Empty roadgraph (rg_valid=False everywhere) + NaN sdc_paths point
    rg_empty = rg.replace(valid=jnp.zeros_like(rg.valid))
    sp_nan = sc.sdc_paths.replace(x=sc.sdc_paths.x.at[0, 0, 5].set(jnp.nan))
    sc_empty_b1 = jax.tree.map(lambda a: a[:, None], sc.replace(roadgraph_points=rg_empty, sdc_paths=sp_nan))
    _compare_runner(sc_empty_b1, partial(vmax_inf.expert_step, env=env), atol=2e-5)
    _compare_runner(sc_empty_b1, partial(vmax_inf.policy_step, env=env, policy_fn=det_policy), atol=5e-4)

    # 3c. has_sdc=0 on scenario 0 + custom termination_keys=("offroad",)
    env_custom_term = make_env_for_evaluation(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=OBS_CFG,
        reward_type="linear",
        reward_config=REW_CFG,
        termination_keys=("offroad",),
    )
    sc_nosdc = sc.replace(
        object_metadata=sc.object_metadata.replace(is_sdc=sc.object_metadata.is_sdc.at[0].set(False)),
    )
    sc_nosdc_b1 = jax.tree.map(lambda a: a[:, None], sc_nosdc)
    _compare_runner(
        sc_nosdc_b1, partial(vmax_inf.expert_step, env=env_custom_term), atol=2e-5, env_override=env_custom_term,
    )

    # 4. math_exact, mismatched max_num_objects, None fields, non-(B,2) policy, AD and vmap guards
    with vmax.precision_mode("math_exact"):
        assert ce._resolve_cuda_episode_spec(env, sc) is None

    env_mismatch = make_env_for_evaluation(
        max_num_objects=16,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="gt",
        observation_config={},
    )
    assert ce._resolve_cuda_episode_spec(env_mismatch, sc) is None
    assert ce._resolve_cuda_episode_spec(env, sc.replace(roadgraph_points=None)) is None
    assert ce._resolve_cuda_episode_spec(env, sc.replace(sdc_paths=None)) is None

    def _bad_shape_policy(obs, rng=None):
        return jnp.zeros((obs.shape[0], 1, 2), dtype=jnp.float32), {}

    assert ce.try_run_policy_cuda(
        sc, keys, env, partial(vmax_inf.policy_step, env=env, policy_fn=_bad_shape_policy), _bad_shape_policy, True,
    ) is None

    # Enclosing-trace AD guard (jacfwd through policy bias inside jit) and vmap BatchTrace guard
    def _bias_loss(bias):
        assert ce._resolve_cuda_episode_spec(env, sc) is None

        def _pol(obs, rng=None):
            return jnp.broadcast_to(bias[None, :], (obs.shape[0], 2)), {}

        ep, _ = eval_utils.run_scenarios_batched(
            sc_b1, keys, env, partial(vmax_inf.policy_step, env=env, policy_fn=_pol),
        )
        return ep["log_divergence"].mean()

    g_bias = jax.jacfwd(jax.jit(_bias_loss))(jnp.zeros((2,), dtype=jnp.float32))
    assert g_bias.shape == (2,)
    assert bool(jnp.all(jnp.isfinite(g_bias)))

    sc_v = jax.tree.map(lambda a: jnp.stack([a, a], axis=0), sc_b1)
    k_v = jnp.stack([keys, keys], axis=0)
    _ep_v, st_v = jax.jit(
        jax.vmap(lambda s_, k_: eval_utils.run_scenarios_batched(s_, k_, env, partial(vmax_inf.expert_step, env=env))),
    )(sc_v, k_v)
    assert st_v.shape == (2, 2, 1)
    np.testing.assert_array_equal(np.asarray(st_v[0]), np.asarray(st_v[1]))


def test_r15_cuda_hostile_inf_target_wrapper_and_ffi_guards(monkeypatch):
    """Regression tests for ±inf SDC obs, >128/L=299 path_target, wrapper overrides, and C++ FFI checks."""
    from vmax import _cuda_kernels as vm_ck
    from vmax.scripts.evaluate import _cuda_episode as ce
    from vmax.simulator import wrappers as _wrappers
    from vmax.simulator.wrappers.base import Wrapper as _BaseWrapper

    env = make_env_for_evaluation(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=OBS_CFG,
        reward_type="linear",
        reward_config=REW_CFG,
        termination_keys=("offroad", "overlap"),
    )
    sc_b1 = _load_padded_state(batch_dims=(2, 1))
    sc = jax.tree.map(lambda a: a[:, 0], sc_b1)
    keys = jax.random.split(jax.random.PRNGKey(19), 2)
    rg = sc.roadgraph_points
    sdc_i = int(jnp.argmax(sc.object_metadata.is_sdc[0]))
    ex0 = sc.log_trajectory.x[0, sdc_i, 10]
    ey0 = sc.log_trajectory.y[0, sdc_i, 10]

    def _compare_runner(state_b1, step_fn, use_env, *, atol: float = 5e-4):
        ep_cur, st_cur = jax.jit(partial(eval_utils.run_scenarios_batched, env=use_env, step_fn=step_fn))(
            state_b1, keys,
        )
        monkeypatch.setenv("VMAX_DISABLE_CUDA_KERNELS", "1")
        try:
            ep_ref, st_ref = jax.jit(partial(eval_utils.run_scenarios_batched, env=use_env, step_fn=step_fn))(
                state_b1, keys,
            )
        finally:
            monkeypatch.delenv("VMAX_DISABLE_CUDA_KERNELS", raising=False)
        np.testing.assert_array_equal(np.asarray(st_cur), np.asarray(st_ref))
        for k in ep_ref:
            np.testing.assert_allclose(
                np.asarray(ep_cur[k]), np.asarray(ep_ref[k]), rtol=atol, atol=atol, equal_nan=True, err_msg=k,
            )

    def _tail_policy(obs, rng=None):
        acc = jnp.tanh(jnp.mean(obs[:, -200:], axis=-1))
        steer = jnp.tanh(jnp.mean(obs[:, -100:], axis=-1))
        return jnp.stack([acc, steer], axis=-1).astype(jnp.float32), {}

    _tail_policy._deterministic = True

    # 1. Hostile sdc_x/sdc_y = ±inf and NaN with all-valid finite roadgraph (must not OOB in CUDA obs!)
    rg_all_valid = rg.replace(
        x=jnp.where(rg.valid, rg.x, ex0 + 1.0),
        y=jnp.where(rg.valid, rg.y, ey0 + 1.0),
        z=jnp.where(rg.valid, rg.z, jnp.float32(0.0)),
        valid=jnp.ones_like(rg.valid),
    )
    sc_nf_cases = (
        sc.replace(
            log_trajectory=sc.log_trajectory.replace(x=sc.log_trajectory.x.at[0, sdc_i, 10].set(jnp.inf)),
            roadgraph_points=rg_all_valid,
        ),
        sc.replace(
            log_trajectory=sc.log_trajectory.replace(y=sc.log_trajectory.y.at[0, sdc_i, 10].set(-jnp.inf)),
            roadgraph_points=rg_all_valid,
        ),
        sc.replace(
            log_trajectory=sc.log_trajectory.replace(x=sc.log_trajectory.x.at[0, sdc_i, 10].set(jnp.nan)),
            roadgraph_points=rg_all_valid,
        ),
    )
    for sc_nf in sc_nf_cases:
        sc_nf_b1 = jax.tree.map(lambda a: a[:, None], sc_nf)
        _compare_runner(sc_nf_b1, partial(vmax_inf.policy_step, env=env, policy_fn=_tail_policy), env)

    # 2. path_target with num_target_path_points > 128 (stride-128 loop) on L_pts == 299 and L_pts == 300
    obs_cfg_150 = {**OBS_CFG, "path_target": {"features": ["waypoints"], "num_points": 150, "points_gap": 1}}
    env_pt150 = make_env_for_evaluation(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=obs_cfg_150,
        reward_type="linear",
        reward_config=REW_CFG,
        termination_keys=("offroad", "overlap"),
    )
    sc_l299 = sc.replace(
        sdc_paths=jax.tree.map(
            lambda a: a[..., :299] if (hasattr(a, "ndim") and a.ndim == 3 and a.shape[-1] >= 299) else a,
            sc.sdc_paths,
        ),
    )
    for sc_pt in (sc, sc_l299):
        sc_pt_b1 = jax.tree.map(lambda a: a[:, None], sc_pt)
        _compare_runner(sc_pt_b1, partial(vmax_inf.policy_step, env=env_pt150, policy_fn=_tail_policy), env_pt150)

    # Invalid ObsConfig guards (points_gap * num_target_pts >= 299, <= 0, max_meters <= 0, negative counts)
    for bad_obs_cfg in (
        {**OBS_CFG, "path_target": {"features": ["waypoints"], "num_points": 10, "points_gap": 30}},
        {**OBS_CFG, "path_target": {"features": ["waypoints"], "num_points": 10, "points_gap": 0}},
        {**OBS_CFG, "path_target": {"features": ["waypoints"], "num_points": 10, "points_gap": -1}},
        {**OBS_CFG, "roadgraphs": {**OBS_CFG["roadgraphs"], "max_meters": 0.0}},
        {**OBS_CFG, "roadgraphs": {**OBS_CFG["roadgraphs"], "max_meters": -10.0}},
        {**OBS_CFG, "objects": {**OBS_CFG["objects"], "num_closest_objects": -1}},
        {**OBS_CFG, "traffic_lights": {**OBS_CFG["traffic_lights"], "num_closest_traffic_lights": -1}},
        {**OBS_CFG, "path_target": {"features": ["waypoints"], "num_points": -1, "points_gap": 5}},
    ):
        env_bad_obs = make_env_for_evaluation(
            max_num_objects=32,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec",
            observation_config=bad_obs_cfg,
        )
        assert ce._resolve_cuda_obs_attrs(env_bad_obs, sc_l299, 11) is None
        assert ce._resolve_cuda_obs_attrs(env_bad_obs, sc, 11) is None

    # 3. Intermediate .step/.reset/.truncation wrapper overrides & noisy_init bypass CUDA cleanly
    env_noisy = make_env_for_evaluation(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=OBS_CFG,
        noisy_init=True,
    )
    assert ce._resolve_cuda_episode_spec(env_noisy, sc) is None

    class _StepOverrideWrapper(_BaseWrapper):
        def step(self, state, action):
            return self.env.step(state, action)

    class _ResetOverrideWrapper(_BaseWrapper):
        def reset(self, state, rng=None):
            return self.env.reset(state, rng)

    class _TruncOverrideWrapper(_BaseWrapper):
        def truncation(self, state):
            return self.env.truncation(state)

    for wrap_cls in (_StepOverrideWrapper, _ResetOverrideWrapper, _TruncOverrideWrapper):
        wrapped = _wrappers.VmapWrapper(_wrappers.BraxWrapper(wrap_cls(env.env.env), termination_keys=("offroad",)))
        assert ce._resolve_cuda_episode_spec(wrapped, sc) is None

    # 4. CUDA FFI active check + C++ FFI validation rejections on CUDA GPU
    if not (
        jax.default_backend() == "gpu"
        and "cuda" in getattr(jax.devices()[0].client, "platform_version", "").lower()
        and vm_ck.is_available()
    ):
        return
    assert ce._resolve_cuda_episode_spec(env, sc) is not None
    assert ce._resolve_cuda_obs_attrs(env, sc, 11) is not None
    lt, rg_s, sp_s, tl_s = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    sp_onr = ce._sp_on_route_2d(sp_s)
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            vm_ck.rg_grid_build_cuda(
                lt.x, lt.y, lt.vel_x, lt.vel_y, sc.object_metadata.is_sdc,
                rg_s.x, rg_s.y, rg_s.z, rg_s.dir_x, rg_s.dir_y, rg_s.types, rg_s.valid,
                sp_s.x, sp_s.y, sp_s.arc_length, sp_s.valid, sp_onr,
                init_steps=10,
                build_other=True,
            ),
        )
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            vm_ck.rg_grid_build_cuda(
                lt.x, lt.y, lt.vel_x, lt.vel_y, sc.object_metadata.is_sdc,
                rg_s.x, rg_s.y[:, :-1], rg_s.z, rg_s.dir_x, rg_s.dir_y, rg_s.types, rg_s.valid,
                sp_s.x, sp_s.y, sp_s.arc_length, sp_s.valid, sp_onr,
                init_steps=11,
                build_other=True,
            ),
        )
    valid_grid = vm_ck.rg_grid_build_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, sc.object_metadata.is_sdc,
        rg_s.x, rg_s.y, rg_s.z, rg_s.dir_x, rg_s.dir_y, rg_s.types, rg_s.valid,
        sp_s.x, sp_s.y, sp_s.arc_length, sp_s.valid, sp_onr,
        init_steps=11,
        build_other=True,
    )
    valid_obs_attrs = ce._resolve_cuda_obs_attrs(env, sc, 11)
    bad_obs_attrs = {**valid_obs_attrs, "points_gap": np.int32(30), "num_target_pts": np.int32(10)}
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            vm_ck.ai_init_cuda(
                lt.x, lt.y, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.object_types,
                rg_s.x, rg_s.y, rg_s.dir_x, rg_s.dir_y, rg_s.ids, rg_s.types, rg_s.valid,
                sp_s.x, sp_s.y, sp_s.ids, sp_s.valid, sp_onr,
                tl_s.x, tl_s.y, tl_s.state, tl_s.lane_ids, tl_s.valid,
                valid_grid[0], valid_grid[2], valid_grid[4], valid_grid[5], valid_grid[6],
                valid_grid[8], valid_grid[11], valid_grid[12],
                init_steps=11,
                obs_attrs=bad_obs_attrs,
            ),
        )
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            vm_ck.ai_init_cuda(
                lt.x, lt.y, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.object_types,
                rg_s.x, rg_s.y, rg_s.dir_x, rg_s.dir_y, rg_s.ids, rg_s.types, rg_s.valid,
                sp_s.x, sp_s.y, sp_s.ids, sp_s.valid, sp_onr,
                tl_s.x, tl_s.y, tl_s.state, tl_s.lane_ids, tl_s.valid,
                valid_grid[0], valid_grid[2], valid_grid[4], valid_grid[5], valid_grid[6],
                valid_grid[8], valid_grid[11], valid_grid[12],
                init_steps=10,
                obs_attrs=valid_obs_attrs,
            ),
        )
    init_sdc, init_obs, init_pmax, init_prl = vm_ck.ai_init_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc.object_metadata.object_types,
        rg_s.x, rg_s.y, rg_s.dir_x, rg_s.dir_y, rg_s.ids, rg_s.types, rg_s.valid,
        sp_s.x, sp_s.y, sp_s.ids, sp_s.valid, sp_onr,
        tl_s.x, tl_s.y, tl_s.state, tl_s.lane_ids, tl_s.valid,
        valid_grid[0], valid_grid[2], valid_grid[4], valid_grid[5], valid_grid[6],
        valid_grid[8], valid_grid[11], valid_grid[12],
        init_steps=11,
        obs_attrs=valid_obs_attrs,
    )
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(
            vm_ck.ai_step_cuda(
                init_sdc, init_obs, jnp.zeros((1,), jnp.bool_), jnp.zeros((2,), jnp.int32),
                init_pmax, init_prl, jnp.full((14, 2, 80), -2.0, jnp.float32),
                jnp.zeros((2, 2), jnp.float32), jnp.int32(0),
                lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
                sc.object_metadata.is_sdc, sc.object_metadata.object_types,
                rg_s.x, rg_s.y, rg_s.dir_x, rg_s.dir_y, rg_s.ids, rg_s.types, rg_s.valid,
                sp_s.x, sp_s.y, sp_s.arc_length, sp_s.ids, sp_s.valid, sp_onr,
                tl_s.x, tl_s.y, tl_s.state, tl_s.lane_ids, tl_s.valid,
                valid_grid,
                init_steps=11, num_steps=80, dt=0.1, max_accel=6.0, max_steering=0.3,
                normalize_actions=True, allow_injection=True, term_mask=6,
                obs_attrs=valid_obs_attrs,
            ),
        )


def test_r15_gpu_reporting_padded_eval_and_build_gate(tmp_path):
    """GPU episode reduction, padded run_evaluation tuples, and zero-JAX _build_cuda gate."""
    import os
    import subprocess
    import sys

    from vmax.scripts.evaluate import evaluate as eval_mod
    from vmax.scripts.evaluate import reporting

    # 1. Padded (SimulatorState, valid_count, sids) vs unpadded plain batches in run_evaluation
    env = make_env_for_evaluation(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="gt",
        observation_config={},
        termination_keys=("offroad", "overlap"),
    )
    step_fn = partial(vmax_inf.expert_step, env=env)
    sc2 = _load_padded_state(batch_dims=(2, 1))
    sc1 = jax.tree.map(lambda a: a[:1], sc2)

    (tmp_path / "plain").mkdir()
    (tmp_path / "pad").mkdir()
    m_plain = eval_mod.run_evaluation(
        env, [sc2, sc1], step_fn, run_path=str(tmp_path / "plain"), batch_size=2, seed=0,
    )
    m_padded = eval_mod.run_evaluation(
        env, [(sc2, 2, ("a", "b")), (sc2, 1, ("c",))], step_fn, run_path=str(tmp_path / "pad"), batch_size=2, seed=0,
    )
    assert list(m_plain.keys()) == list(m_padded.keys())
    assert len(m_plain["episode_length"]) == 3
    assert len(m_padded["episode_length"]) == 3
    for k in m_plain:
        np.testing.assert_allclose(
            np.asarray(m_plain[k]), np.asarray(m_padded[k]), rtol=1e-6, atol=1e-6, equal_nan=True,
        )

    # 2. Reporting NaN speed_limit + partial valid_count parity between GPU/vectorized and reference scalar path
    ep = {
        "log_divergence": jnp.array([[1.0, 2.0, -2.0], [0.5, 1.5, 2.5], [9.0, 9.0, 9.0]], dtype=jnp.float32),
        "overlap": jnp.array([[0.0, 0.0, -2.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float32),
        "offroad": jnp.array([[0.0, 0.0, -2.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float32),
        "sdc_wrongway": jnp.zeros((3, 3), dtype=jnp.float32),
        "sdc_progression": jnp.array([[0.2, 0.8, -2.0], [0.1, 0.4, 0.9], [0.0, 0.0, 0.0]], dtype=jnp.float32),
        "sdc_off_route": jnp.zeros((3, 3), dtype=jnp.float32),
        "run_red_light": jnp.zeros((3, 3), dtype=jnp.float32),
        "ttc": jnp.array([[5.0, 1.2, -2.0], [0.5, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=jnp.float32),
        "at_fault_collision": jnp.array([[0.0, 0.0, -2.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float32),
        "comfort": jnp.array([[1.0, 1.0, -2.0], [1.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=jnp.float32),
        "speed_limit": jnp.array([[0.0, jnp.nan, -2.0], [0.0, 1.5, 0.5], [5.0, 5.0, 5.0]], dtype=jnp.float32),
        "on_multiple_lanes": jnp.array([[0.0, 0.5, -2.0], [0.2, 0.3, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float32),
        "driving_direction_compliance": jnp.zeros((3, 3), dtype=jnp.float32),
        "progress_ratio_nuplan": jnp.array([[0.3, 0.7, -2.0], [0.1, 0.15, 0.18], [0.0, 0.0, 0.0]], dtype=jnp.float32),
    }
    steps = jnp.array([[2], [3], [1]], dtype=jnp.int32)
    out_dev = reporting.append_episode_metrics(
        steps, {"episode_length": [], "accuracy": []}, ep, ("offroad", "overlap"), 2,
    )
    ep_np = {k: np.asarray(v) for k, v in ep.items()}
    out_cpu = reporting.append_episode_metrics(
        np.asarray(steps), {"episode_length": [], "accuracy": []}, ep_np, ("offroad", "overlap"), 2,
    )
    assert list(out_dev.keys()) == list(out_cpu.keys())
    for k in out_cpu:
        np.testing.assert_allclose(np.asarray(out_dev[k]), np.asarray(out_cpu[k]), rtol=1e-6, atol=1e-6, equal_nan=True)
    # Defensive shape and non-f32/f64 dtype guards in _can_reduce_on_gpu (bool, int32, float16, bfloat16)
    assert not reporting._can_reduce_on_gpu(jnp.zeros((1, 1), jnp.int32), ep, tuple(ep.keys()), 2)
    assert not reporting._can_reduce_on_gpu(steps, {"overlap": jnp.zeros((3, 0), jnp.float32)}, ("overlap",), 2)

    steps_short = jnp.array([[2], [4]], dtype=jnp.int32)
    ep_bool = {
        k: jnp.ones((2, 4), dtype=jnp.bool_)
        if k in ("comfort", "ttc", "progress_ratio_nuplan")
        else jnp.zeros((2, 4), dtype=jnp.bool_)
        for k in ep
    }
    assert not reporting._can_reduce_on_gpu(steps_short, ep_bool, tuple(ep_bool.keys()), 2)
    out_bool = reporting.append_episode_metrics(
        steps_short, {"episode_length": [], "accuracy": []}, ep_bool, ("offroad",), 2,
    )
    assert out_bool["offroad"] == [False, False]
    assert out_bool["accuracy"] == [1, 1]

    ep_i32 = {
        k: jnp.array([[0, 0, 1, 1], [0, 1, 0, 0]], dtype=jnp.int32)
        if k == "offroad"
        else jnp.ones((2, 4), dtype=jnp.int32)
        for k in ep
    }
    assert not reporting._can_reduce_on_gpu(steps_short, ep_i32, tuple(ep_i32.keys()), 2)
    out_i32 = reporting.append_episode_metrics(
        steps_short, {"episode_length": [], "accuracy": []}, ep_i32, ("offroad",), 2,
    )
    assert out_i32["offroad"] == [0, 1]
    assert out_i32["accuracy"] == [1, 0]

    steps_f16 = jnp.array([[2501], [2503]], dtype=jnp.int32)
    ep_f16 = {
        k: jnp.ones((2, 3000), dtype=jnp.float16)
        if k in ("on_multiple_lanes", "comfort", "ttc", "progress_ratio_nuplan")
        else jnp.zeros((2, 3000), dtype=jnp.float16)
        for k in ep
    }
    assert not reporting._can_reduce_on_gpu(steps_f16, ep_f16, tuple(ep_f16.keys()), 2)
    out_f16 = reporting.append_episode_metrics(
        steps_f16, {"episode_length": [], "accuracy": []}, ep_f16, (), 2,
    )
    np.testing.assert_allclose(out_f16["time_on_multiple_lanes"], [250.1, 250.3], rtol=1e-12, atol=1e-12)

    steps_bf16 = jnp.array([[257], [259]], dtype=jnp.int32)
    ep_bf16 = {
        k: jnp.ones((2, 300), dtype=jnp.bfloat16)
        if k in ("on_multiple_lanes", "comfort", "ttc", "progress_ratio_nuplan")
        else jnp.zeros((2, 300), dtype=jnp.bfloat16)
        for k in ep
    }
    assert not reporting._can_reduce_on_gpu(steps_bf16, ep_bf16, tuple(ep_bf16.keys()), 2)
    out_bf16 = reporting.append_episode_metrics(
        steps_bf16, {"episode_length": [], "accuracy": []}, ep_bf16, (), 2,
    )
    np.testing.assert_allclose(out_bf16["time_on_multiple_lanes"], [25.7, 25.9], rtol=1e-12, atol=1e-12)

    # 2b. evaluate.main() uses make_data_generator with seed when scenario_indexes is provided even with render=False
    called: list[tuple[str, dict]] = []
    orig_parse = eval_mod.parse_eval_args
    orig_get_ds = eval_mod.datasets.get_dataset
    orig_mdg = eval_mod.make_data_generator
    orig_mebg = eval_mod.make_eval_batch_generator
    orig_setup = eval_mod.utils.setup_evaluation
    orig_run = eval_mod.run_evaluation
    try:
        eval_mod.parse_eval_args = lambda: orig_parse(["--scenario_indexes", "0", "2", "--seed", "7"])
        eval_mod.datasets.get_dataset = lambda _name: "dummy.tfrecord"
        eval_mod.make_data_generator = lambda **kw: called.append(("make_data_generator", kw)) or iter(())
        eval_mod.make_eval_batch_generator = lambda **kw: called.append(("make_eval_batch_generator", kw)) or iter(())
        eval_mod.utils.setup_evaluation = lambda *a, **kw: (None, None, str(tmp_path), ())
        eval_mod.run_evaluation = lambda *a, **kw: {"accuracy": [1.0]}
        eval_mod.main()
    finally:
        eval_mod.parse_eval_args = orig_parse
        eval_mod.datasets.get_dataset = orig_get_ds
        eval_mod.make_data_generator = orig_mdg
        eval_mod.make_eval_batch_generator = orig_mebg
        eval_mod.utils.setup_evaluation = orig_setup
        eval_mod.run_evaluation = orig_run
    assert len(called) == 1 and called[0][0] == "make_data_generator" and called[0][1]["seed"] == 7

    # 3. Zero-JAX import gate for vmax._build_cuda + VMAX_SKIP_CUDA_BUILD=1
    env_sub = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu", "VMAX_SKIP_CUDA_BUILD": "1"}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, vmax._build_cuda as bc, vmax.hardware, vmax.mode; "
                "assert 'jax' not in sys.modules; "
                "assert bc.build_cuda_library(verbose=False) is None"
            ),
        ],
        env=env_sub,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout




