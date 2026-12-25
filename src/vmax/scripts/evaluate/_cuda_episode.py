# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""R15 fused CUDA episode runners (exact 2D spatial roadgraph grid + single-launch steps)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from waymax import config as wm_config
from waymax import datatypes as wm_datatypes
from waymax import dynamics as wm_dynamics
from waymax import env as wm_env
from waymax.env.planning_agent_types import PlanningAgentDynamics
from waymax.metrics import metric_factory as _wm_metric_factory

from vmax import _cuda_kernels as _ck
from vmax import mode as _mode
from vmax.agents.pipeline import inference as _inference
from vmax.simulator import metrics as _vmax_metrics
from vmax.simulator import wrappers
from vmax.simulator.features.extractor.vec_extractor import VecFeaturesExtractor
from vmax.simulator.wrappers.base import Wrapper as _BaseWrapper
from vmax.simulator.wrappers.observation import ObservationWrapper as _ObsWrapper


_ALL14_ORDERED_KEYS = (
    "log_divergence",
    "overlap",
    "offroad",
    "sdc_wrongway",
    "sdc_progression",
    "sdc_off_route",
    "run_red_light",
    "ttc",
    "at_fault_collision",
    "comfort",
    "speed_limit",
    "on_multiple_lanes",
    "driving_direction_compliance",
    "progress_ratio_nuplan",
)
_ALL14_KEY_TO_IDX = {k: i for i, k in enumerate(_ALL14_ORDERED_KEYS)}

_OBJ_FEAT_CODES = {
    "xy": (1, 2),
    "vel_xy": (2, 2),
    "yaw": (3, 1),
    "length": (4, 1),
    "width": (5, 1),
    "object_types": (6, 4),
    "valid": (7, 1),
}
_RG_FEAT_CODES = {"xy": (1, 2), "dir_xy": (2, 2), "types": (3, 8), "ids": (4, 1), "valid": (5, 1)}
_TL_FEAT_CODES = {"xy": (1, 2), "state": (2, 8), "ids": (3, 1), "valid": (4, 1)}


@dataclass(frozen=True)
class _CudaEpisodeSpec:
    metric_keys: tuple[str, ...]
    term_mask: int
    init_steps: int
    num_steps: int
    dt: float
    max_accel: float
    max_steering: float
    normalize_actions: bool
    allow_injection: bool


def _find_obs_wrapper(inner_env: Any) -> _ObsWrapper | None:
    cur = inner_env
    while cur is not None:
        if isinstance(cur, _ObsWrapper):
            return cur if type(cur).observe is _ObsWrapper.observe else None
        if isinstance(cur, _BaseWrapper) and type(cur).observe is _BaseWrapper.observe:
            cur = cur.env
        else:
            return None
    return None


def _unwrap_cuda_planning_env(env: Any) -> wm_env.PlanningAgentEnvironment | None:
    cur = env
    while hasattr(cur, "env"):
        if not (
            isinstance(cur, _BaseWrapper)
            and type(cur).metrics is _BaseWrapper.metrics
            and type(cur).step is _BaseWrapper.step
            and type(cur).reset is _BaseWrapper.reset
            and type(cur).truncation is _BaseWrapper.truncation
        ):
            return None
        cur = cur.env
    if (
        isinstance(cur, wm_env.PlanningAgentEnvironment)
        and type(cur).metrics is wm_env.PlanningAgentEnvironment.metrics
        and type(cur).step is wm_env.PlanningAgentEnvironment.step
        and type(cur).reset is wm_env.PlanningAgentEnvironment.reset
        and type(cur).truncation is wm_env.PlanningAgentEnvironment.truncation
        and hasattr(cur, "config")
        and hasattr(cur, "_compute_metrics_impl")
    ):
        return cur
    return None


def _pack_feature_codes(keys: list[str], table: dict[str, tuple[int, int]]) -> tuple[int, int] | None:
    if len(keys) > 15:
        return None
    packed = 0
    total_dim = 0
    for i, key in enumerate(keys):
        entry = table.get(key)
        if entry is None:
            return None
        code, dim = entry
        packed |= code << (4 * i)
        total_dim += dim
    return packed, total_dim


def _check_base_env_for_cuda(env: Any) -> tuple[Any, Any, int, tuple[str, ...]] | None:
    env_pm = _mode.resolve_env_precision_mode(env)
    if _mode.is_math_exact() or _mode.is_math_exact(env_pm):
        return None
    if not (
        isinstance(env, wrappers.VmapWrapper)
        and type(env).step is wrappers.VmapWrapper.step
        and type(env).reset is wrappers.VmapWrapper.reset
        and isinstance(env.env, wrappers.BraxWrapper)
        and type(env.env).step is wrappers.BraxWrapper.step
        and type(env.env).reset is wrappers.BraxWrapper.reset
        and type(env.env).termination is wrappers.BraxWrapper.termination
        and type(env.env).metrics is wrappers.BraxWrapper.metrics
        and type(env.env).truncation is _BaseWrapper.truncation
    ):
        return None
    base_env = _unwrap_cuda_planning_env(env.env.env)
    if (
        base_env is None
        or base_env._sim_agent_actors
        or base_env.config.init_steps != 11
        or base_env.config.controlled_object != wm_config.ObjectType.SDC
        or not base_env.config.allow_new_objects_after_warmup
    ):
        return None
    pad = base_env._planning_agent_dynamics
    wdyn = getattr(pad, "wrapped_dynamics", None)
    if not (
        type(pad) is PlanningAgentDynamics
        and type(wdyn) is wm_dynamics.InvertibleBicycleModel
        and "compute_update" not in pad.__dict__
        and "compute_update" not in wdyn.__dict__
    ):
        return None
    metric_keys = tuple(base_env.config.metrics.metrics_to_run)
    for name in metric_keys:
        exp_cls = _vmax_metrics._ALL14_METRIC_CLASSES.get(name)
        if exp_cls is None or type(_wm_metric_factory._METRICS_REGISTRY.get(name)) is not exp_cls:
            return None
    term_mask = 0
    metric_set = set(metric_keys)
    for tk in env.env._termination_keys:
        idx = _ALL14_KEY_TO_IDX.get(tk)
        if idx is None or tk not in metric_set:
            return None
        term_mask |= 1 << idx
    return base_env, wdyn, term_mask, metric_keys


def _check_state_arrays_for_cuda(
    sc: wm_datatypes.SimulatorState,
    init_steps: int,
    max_num_objects: int,
) -> int | None:
    if _ck._has_active_batch_trace():
        return None
    if sc.sdc_paths is None or sc.log_traffic_light is None or sc.roadgraph_points is None:
        return None
    lt, rg, sp, tl = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    if (
        lt.x.ndim != 3
        or lt.x.shape[1] < 1
        or lt.x.shape[1] != max_num_objects
        or not (12 <= lt.x.shape[2] <= 128)
        or (lt.x.shape[2] - init_steps) != 80
        or rg.x.ndim != 2
        or rg.x.shape[0] != lt.x.shape[0]
        or rg.x.shape[1] < 1
        or sp.x.ndim != 3
        or sp.x.shape[0] != lt.x.shape[0]
        or not (1 <= sp.x.shape[1] <= 128)
        or sp.x.shape[2] < 1
        or tl.state.ndim != 3
        or tl.state.shape[0] != lt.x.shape[0]
        or tl.state.shape[1] < 1
        or tl.state.shape[2] != lt.x.shape[2]
    ):
        return None
    lt_shape = lt.x.shape
    bn_shape = (lt_shape[0], lt_shape[1])
    rg_shape = rg.x.shape
    sp_shape = sp.x.shape
    tl_shape = tl.state.shape
    sp_onr = _sp_on_route_2d(sp)
    if (
        any(a.shape != lt_shape for a in (lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid))
        or sc.object_metadata.is_sdc.shape != bn_shape
        or sc.object_metadata.object_types.shape != bn_shape
        or any(a.shape != rg_shape for a in (rg.y, rg.z, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid))
        or any(a.shape != sp_shape for a in (sp.y, sp.arc_length, sp.ids, sp.valid))
        or sp_onr.shape != (sp_shape[0], sp_shape[1])
        or any(a.shape != tl_shape for a in (tl.x, tl.y, tl.lane_ids, tl.valid))
    ):
        return None
    f32_arrs = (
        lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width,
        rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y,
        sp.x, sp.y, sp.arc_length,
        tl.x, tl.y,
    )
    if any(a.dtype != jnp.float32 for a in f32_arrs):
        return None
    i32_arrs = (sc.object_metadata.object_types, rg.ids, rg.types, sp.ids, tl.state, tl.lane_ids)
    if any(a.dtype != jnp.int32 for a in i32_arrs):
        return None
    b8_arrs = (lt.valid, sc.object_metadata.is_sdc, rg.valid, sp.valid, sp_onr, tl.valid)
    if any(a.dtype != jnp.bool_ for a in b8_arrs):
        return None
    if not _ck.can_use_cuda_ffi(*f32_arrs):
        return None
    return int(lt.x.shape[2] - init_steps)


def _resolve_cuda_episode_spec(env: Any, sc: wm_datatypes.SimulatorState) -> _CudaEpisodeSpec | None:
    checked = _check_base_env_for_cuda(env)
    if checked is None:
        return None
    base_env, wdyn, term_mask, metric_keys = checked
    init_steps = int(base_env.config.init_steps)
    num_steps = _check_state_arrays_for_cuda(sc, init_steps, int(base_env.config.max_num_objects))
    if num_steps is None:
        return None
    return _CudaEpisodeSpec(
        metric_keys=metric_keys,
        term_mask=term_mask,
        init_steps=init_steps,
        num_steps=num_steps,
        dt=float(wdyn._dt),
        max_accel=float(wdyn._max_accel),
        max_steering=float(wdyn._max_steering),
        normalize_actions=bool(wdyn._normalize_actions),
        allow_injection=bool(base_env.config.allow_new_objects_after_warmup),
    )


def _resolve_cuda_obs_attrs(
    env: Any,
    sc: wm_datatypes.SimulatorState,
    init_steps: int,
) -> dict[str, Any] | None:
    obs_wrapper = _find_obs_wrapper(env.env.env)
    if obs_wrapper is None or not obs_wrapper._flatten_observation:
        return None
    fe = obs_wrapper.features_extractor
    if (
        type(fe) is not VecFeaturesExtractor
        or fe._meters_box is not None
        or fe._roadgraph_interval != 1
        or fe._roadgraph_element_types is not None
    ):
        return None
    n_obj = int(sc.log_trajectory.x.shape[1])
    p_rg = int(sc.roadgraph_points.x.shape[1])
    l_pts = int(sc.sdc_paths.x.shape[2])
    n_tl = int(sc.log_traffic_light.state.shape[1])
    max_meters = float(fe._max_meters)
    if (
        n_obj > 256
        or n_tl > 256
        or not (math.isfinite(max_meters) and max_meters > 0.0)
        or not (1 <= fe._obs_past_num_steps <= init_steps)
        or fe._num_closest_objects < 0
        or (fe._num_closest_objects + 1) > n_obj
        or not (0 <= fe._roadgraph_top_k <= min(256, p_rg))
        or fe._num_closest_traffic_lights < 0
        or fe._num_closest_traffic_lights > n_tl
        or fe._num_target_path_points < 0
        or fe._points_gap < 0
        or (fe._path_target_features_key and l_pts < 299)
        or (
            fe._path_target_features_key
            and fe._num_target_path_points > 0
            and (fe._points_gap < 1 or fe._points_gap * fe._num_target_path_points >= 299)
        )
    ):
        return None
    obj_pack = _pack_feature_codes(fe._object_features_key, _OBJ_FEAT_CODES)
    rg_pack = _pack_feature_codes(fe._roadgraph_features_key, _RG_FEAT_CODES)
    tl_pack = _pack_feature_codes(fe._traffic_lights_features_key, _TL_FEAT_CODES)
    if obj_pack is None or rg_pack is None or tl_pack is None:
        return None
    has_pt = 0
    if fe._path_target_features_key:
        if fe._path_target_features_key != ["xy"]:
            return None
        has_pt = 1
    obs_dim = int(obs_wrapper.observation_spec())
    calc_dim = (
        (fe._num_closest_objects + 1) * fe._obs_past_num_steps * obj_pack[1]
        + fe._roadgraph_top_k * rg_pack[1]
        + fe._num_closest_traffic_lights * fe._obs_past_num_steps * tl_pack[1]
        + (fe._num_target_path_points * 2 if has_pt else 0)
    )
    if calc_dim != obs_dim or obs_dim <= 0:
        return None
    return {
        "past_steps": np.int32(fe._obs_past_num_steps),
        "num_closest_obj": np.int32(fe._num_closest_objects),
        "rg_top_k": np.int32(fe._roadgraph_top_k),
        "num_closest_tl": np.int32(fe._num_closest_traffic_lights),
        "num_target_pts": np.int32(fe._num_target_path_points),
        "points_gap": np.int32(fe._points_gap),
        "max_meters": np.float32(fe._max_meters),
        "obj_feat_packed": np.int64(obj_pack[0]),
        "rg_feat_packed": np.int32(rg_pack[0]),
        "tl_feat_packed": np.int32(tl_pack[0]),
        "has_path_target": np.int32(has_pt),
        "obj_feat_dim": np.int32(obj_pack[1]),
        "rg_feat_dim": np.int32(rg_pack[1]),
        "tl_feat_dim": np.int32(tl_pack[1]),
        "obs_dim": np.int32(obs_dim),
    }


def _sp_on_route_2d(sp: wm_datatypes.Paths) -> jax.Array:
    return sp.on_route[..., 0] if sp.on_route.ndim == 3 else sp.on_route


def _unpack_ep_metrics(ep_stack: jax.Array, metric_keys: tuple[str, ...]) -> dict[str, jax.Array]:
    return {k: ep_stack[_ALL14_KEY_TO_IDX[k]] for k in metric_keys}


def try_run_expert_or_constant_cuda(
    sc: wm_datatypes.SimulatorState,
    env: Any,
    step_fn: partial,
) -> tuple[dict[str, jax.Array], jax.Array] | None:
    """Single-call fused CUDA episode runner for expert and constant actors."""
    if step_fn.func is _inference.expert_step:
        action_mode = 0
    elif step_fn.func is _inference.constant_step:
        action_mode = 1
    else:
        return None
    spec = _resolve_cuda_episode_spec(env, sc)
    if spec is None:
        return None
    lt, rg, sp, tl = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    sp_onr = _sp_on_route_2d(sp)
    grid_pack = _ck.rg_grid_build_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, sc.object_metadata.is_sdc,
        rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.types, rg.valid,
        sp.x, sp.y, sp.arc_length, sp.valid, sp_onr,
        init_steps=spec.init_steps,
        build_other=False,
    )
    ep_stack, steps_done = _ck.expert_episode_cuda(
        lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc.object_metadata.is_sdc, sc.object_metadata.object_types,
        rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types,
        sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr,
        tl.state, tl.lane_ids,
        grid_pack,
        action_mode=action_mode,
        init_steps=spec.init_steps,
        num_steps=spec.num_steps,
        dt=spec.dt,
        max_accel=spec.max_accel,
        max_steering=spec.max_steering,
        normalize_actions=spec.normalize_actions,
        allow_injection=spec.allow_injection,
        term_mask=spec.term_mask,
    )
    return _unpack_ep_metrics(ep_stack, spec.metric_keys), steps_done[:, jnp.newaxis]


def _eval_policy_for_cuda_step(
    policy_fn: Any,
    is_det: bool,
    obs: jax.Array,
    step_keys: jax.Array,
) -> jax.Array:
    if is_det:
        act_data, _ = policy_fn(obs, None)
    else:
        act_data = jax.vmap(lambda o, k: policy_fn(o[jnp.newaxis], k)[0][0])(obs, step_keys)
    return jnp.asarray(act_data, dtype=jnp.float32)


def try_run_policy_cuda(
    sc: wm_datatypes.SimulatorState,
    rng_carry: jax.Array,
    env: Any,
    step_fn: partial,
    policy_fn: Any,
    is_det: bool,
) -> tuple[dict[str, jax.Array], jax.Array] | None:
    """Fused 2D-grid CUDA episode runner for policy_step with VecFeaturesExtractor."""
    if step_fn.func is not _inference.policy_step:
        return None
    spec = _resolve_cuda_episode_spec(env, sc)
    if spec is None:
        return None
    obs_attrs = _resolve_cuda_obs_attrs(env, sc, spec.init_steps)
    if obs_attrs is None:
        return None

    batch_size = int(sc.log_trajectory.x.shape[0])
    try:
        act_spec = jax.eval_shape(
            lambda o, k: _eval_policy_for_cuda_step(policy_fn, is_det, o, k),
            jax.ShapeDtypeStruct((batch_size, int(obs_attrs["obs_dim"])), jnp.float32),
            jax.ShapeDtypeStruct(rng_carry.shape, rng_carry.dtype),
        )
    except Exception:
        return None
    if act_spec.shape != (batch_size, 2):
        return None
    lt, rg, sp, tl = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    sp_onr = _sp_on_route_2d(sp)

    grid_pack = _ck.rg_grid_build_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, sc.object_metadata.is_sdc,
        rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.types, rg.valid,
        sp.x, sp.y, sp.arc_length, sp.valid, sp_onr,
        init_steps=spec.init_steps,
        build_other=True,
    )
    (
        g_xyzi,
        _,
        cell_offs,
        _,
        occ_bits,
        grid_origin,
        sdc_info,
        _,
        exp_cum,
        _,
        _,
        sp_last_valid,
        sp_chunk_bbox,
    ) = grid_pack
    init_sdc_buf, init_obs, init_prog_max, init_prev_rl = _ck.ai_init_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc.object_metadata.object_types,
        rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
        sp.x, sp.y, sp.ids, sp.valid, sp_onr,
        tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
        g_xyzi, cell_offs, occ_bits, grid_origin, sdc_info, exp_cum, sp_last_valid, sp_chunk_bbox,
        init_steps=spec.init_steps,
        obs_attrs=obs_attrs,
    )
    init_done = jnp.zeros((batch_size,), dtype=jnp.bool_)
    init_steps_arr = jnp.zeros((batch_size,), dtype=jnp.int32)
    init_ep = jnp.full((14, batch_size, spec.num_steps), -2.0, dtype=jnp.float32)

    def _step_once(step_s, c_sdc, c_obs, c_done, c_steps, c_pmax, c_prl, c_ep, c_rng):
        if not is_det:
            splits = jax.vmap(lambda k: jax.random.split(k, 2))(c_rng)
            next_rng, step_keys = splits[:, 0], splits[:, 1]
        else:
            next_rng, step_keys = c_rng, c_rng

        act_data = _eval_policy_for_cuda_step(policy_fn, is_det, c_obs, step_keys)
        n_sdc, n_obs, n_done, n_steps, n_pmax, n_prl, n_ep = _ck.ai_step_cuda(
            c_sdc, c_obs, c_done, c_steps, c_pmax, c_prl, c_ep,
            act_data, step_s,
            lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
            sc.object_metadata.is_sdc, sc.object_metadata.object_types,
            rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
            sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr,
            tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
            grid_pack,
            init_steps=spec.init_steps,
            num_steps=spec.num_steps,
            dt=spec.dt,
            max_accel=spec.max_accel,
            max_steering=spec.max_steering,
            normalize_actions=spec.normalize_actions,
            allow_injection=spec.allow_injection,
            term_mask=spec.term_mask,
            obs_attrs=obs_attrs,
        )
        return n_sdc, n_obs, n_done, n_steps, n_pmax, n_prl, n_ep, next_rng

    if batch_size >= 64:
        # At B >= 64 virtually every batch has >= 1 full-length scenario; fixed-trip
        # lax.scan eliminates per-step while-loop condition reductions and enables
        # cleaner XLA CUDA command-buffer lowering (ai_step_cuda still early-exits
        # terminated scenarios per block).
        carry0 = (
            init_sdc_buf,
            init_obs,
            init_done,
            init_steps_arr,
            init_prog_max,
            init_prev_rl,
            init_ep,
            rng_carry,
        )

        def _scan_body(carry, step_s):
            return _step_once(step_s, *carry), None

        final_carry, _ = jax.lax.scan(_scan_body, carry0, jnp.arange(spec.num_steps, dtype=jnp.int32))
        return _unpack_ep_metrics(final_carry[6], spec.metric_keys), final_carry[3][:, jnp.newaxis]

    def _cond(carry):
        return jnp.any(jnp.logical_not(carry[3]))

    def _while_body(carry):
        step_s = carry[0]
        return (step_s + jnp.int32(1), *_step_once(step_s, *carry[1:]))

    out = jax.lax.while_loop(
        _cond,
        _while_body,
        (
            jnp.int32(0),
            init_sdc_buf,
            init_obs,
            init_done,
            init_steps_arr,
            init_prog_max,
            init_prev_rl,
            init_ep,
            rng_carry,
        ),
    )
    return _unpack_ep_metrics(out[7], spec.metric_keys), out[4][:, jnp.newaxis]
