# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""R15 fused CUDA episode runners (exact 2D spatial roadgraph grid + single-launch steps)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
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
from vmax.simulator.wrappers.base import Wrapper as _BaseWrapper
from vmax.simulator.wrappers.observation import ObservationWrapper as _ObsWrapper
from vmax.simulator.wrappers.observation import pack_vec_obs_cuda_attrs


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


def _resolve_dyn_cfg(
    base_env: Any, allow_state_dynamics: bool,
) -> tuple[Any, tuple[int, int, float, float, float, bool]] | None:
    pad = base_env._planning_agent_dynamics
    wdyn = getattr(pad, "wrapped_dynamics", None)
    if type(pad) is not PlanningAgentDynamics or "compute_update" in pad.__dict__:
        return None
    if type(wdyn) is wm_dynamics.InvertibleBicycleModel and "compute_update" not in wdyn.__dict__:
        return wdyn, (
            0, 2, float(wdyn._dt), float(wdyn._max_accel), float(wdyn._max_steering), bool(wdyn._normalize_actions),
        )
    if allow_state_dynamics and type(wdyn) is wm_dynamics.StateDynamics and "compute_update" not in wdyn.__dict__:
        return wdyn, (1, 5, 0.1, 6.0, 0.3, False)
    return None


def _resolve_metric_term_mask(base_env: Any, brax_env: Any) -> tuple[int, tuple[str, ...]] | None:
    metric_keys = tuple(base_env.config.metrics.metrics_to_run)
    for name in metric_keys:
        exp_cls = _vmax_metrics._ALL14_METRIC_CLASSES.get(name)
        if exp_cls is None or type(_wm_metric_factory._METRICS_REGISTRY.get(name)) is not exp_cls:
            return None
    term_mask = 0
    metric_set = set(metric_keys)
    for tk in brax_env._termination_keys:
        idx = _ALL14_KEY_TO_IDX.get(tk)
        if idx is None or tk not in metric_set:
            return None
        term_mask |= 1 << idx
    return term_mask, metric_keys


def _check_base_env_common(
    env: Any,
    *,
    require_vmap: bool,
    allow_math_exact: bool,
    allow_state_dynamics: bool,
) -> tuple[Any, Any, tuple[int, int, float, float, float, bool], int, tuple[str, ...], bool] | None:
    env_pm = _mode.resolve_env_precision_mode(env)
    is_math = _mode.is_math_exact(env_pm)
    if not allow_math_exact and (_mode.is_math_exact() or is_math):
        return None
    brax_env = env.env if require_vmap and isinstance(env, wrappers.VmapWrapper) else (None if require_vmap else env)
    if require_vmap and not (
        isinstance(env, wrappers.VmapWrapper)
        and type(env).step is wrappers.VmapWrapper.step
        and type(env).reset is wrappers.VmapWrapper.reset
    ):
        return None
    if not (
        isinstance(brax_env, wrappers.BraxWrapper)
        and type(brax_env).step is wrappers.BraxWrapper.step
        and type(brax_env).reset is wrappers.BraxWrapper.reset
        and type(brax_env).termination is wrappers.BraxWrapper.termination
        and type(brax_env).metrics is wrappers.BraxWrapper.metrics
        and type(brax_env).truncation is _BaseWrapper.truncation
    ):
        return None
    base_env = _unwrap_cuda_planning_env(brax_env.env)
    if (
        base_env is None
        or base_env._sim_agent_actors
        or int(base_env.config.init_steps) != 11
        or base_env.config.controlled_object != wm_config.ObjectType.SDC
        or not base_env.config.allow_new_objects_after_warmup
    ):
        return None
    dyn_res = _resolve_dyn_cfg(base_env, allow_state_dynamics)
    mt_res = _resolve_metric_term_mask(base_env, brax_env)
    if dyn_res is None or mt_res is None:
        return None
    wdyn, dyn_cfg = dyn_res
    term_mask, metric_keys = mt_res
    return base_env, wdyn, dyn_cfg, term_mask, metric_keys, is_math


def _check_base_env_for_cuda(env: Any) -> tuple[Any, Any, int, tuple[str, ...]] | None:
    checked = _check_base_env_common(
        env, require_vmap=True, allow_math_exact=False, allow_state_dynamics=False,
    )
    if checked is None:
        return None
    base_env, wdyn, _, term_mask, metric_keys, _ = checked
    return base_env, wdyn, term_mask, metric_keys


def _check_state_arrays_common(
    sc: wm_datatypes.SimulatorState,
    init_steps: int,
    max_num_objects: int,
    *,
    require_80_steps: bool,
    squeeze_axis1: bool = False,
    expand_axis0: bool = False,
    check_batch_trace: bool = False,
    array_check_fn: Any = None,
) -> int | None:
    if check_batch_trace and _ck._has_active_batch_trace():
        return None
    if sc.sdc_paths is None or sc.log_traffic_light is None or sc.roadgraph_points is None:
        return None
    lt, rg, sp, tl = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    if squeeze_axis1:
        def _sh(a: Any) -> tuple[int, ...]:
            return (a.shape[0], *a.shape[2:])
    elif expand_axis0:
        def _sh(a: Any) -> tuple[int, ...]:
            return (1, *a.shape)
    else:
        def _sh(a: Any) -> tuple[int, ...]:
            return tuple(a.shape)

    lt_shape, rg_shape, sp_shape, tl_shape = _sh(lt.x), _sh(rg.x), _sh(sp.x), _sh(tl.state)
    if (
        len(lt_shape) != 3
        or lt_shape[1] < 1
        or lt_shape[1] != max_num_objects
        or not (12 <= lt_shape[2] <= 128)
        or (require_80_steps and (lt_shape[2] - init_steps) != 80)
        or len(rg_shape) != 2
        or rg_shape[0] != lt_shape[0]
        or rg_shape[1] < 1
        or len(sp_shape) != 3
        or sp_shape[0] != lt_shape[0]
        or not (1 <= sp_shape[1] <= 128)
        or sp_shape[2] < 1
        or len(tl_shape) != 3
        or tl_shape[0] != lt_shape[0]
        or tl_shape[1] < 1
        or tl_shape[2] != lt_shape[2]
    ):
        return None
    bn_shape = (lt_shape[0], lt_shape[1])
    sp_onr_raw = sp.on_route
    sp_onr_sh = _sh(sp_onr_raw)
    if len(sp_onr_sh) == 3 and sp_onr_sh[2] == 1:
        sp_onr_sh = (sp_onr_sh[0], sp_onr_sh[1])
    if (
        any(_sh(a) != lt_shape for a in (lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid))
        or _sh(sc.object_metadata.is_sdc) != bn_shape
        or _sh(sc.object_metadata.object_types) != bn_shape
        or any(_sh(a) != rg_shape for a in (rg.y, rg.z, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid))
        or any(_sh(a) != sp_shape for a in (sp.y, sp.arc_length, sp.ids, sp.valid))
        or sp_onr_sh != (sp_shape[0], sp_shape[1])
        or any(_sh(a) != tl_shape for a in (tl.x, tl.y, tl.lane_ids, tl.valid))
    ):
        return None
    f32_arrs = (
        lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width,
        rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y,
        sp.x, sp.y, sp.arc_length,
        tl.x, tl.y,
    )
    i32_arrs = (sc.object_metadata.object_types, rg.ids, rg.types, sp.ids, tl.state, tl.lane_ids)
    b8_arrs = (lt.valid, sc.object_metadata.is_sdc, rg.valid, sp.valid, sp_onr_raw, tl.valid)
    all_arrs = (*f32_arrs, *i32_arrs, *b8_arrs)
    if (
        any(a.dtype != jnp.float32 for a in f32_arrs)
        or any(a.dtype != jnp.int32 for a in i32_arrs)
        or any(a.dtype != jnp.bool_ for a in b8_arrs)
        or (array_check_fn is not None and not array_check_fn(*all_arrs))
    ):
        return None
    return int(lt_shape[2] - init_steps)


def _check_state_arrays_for_cuda(
    sc: wm_datatypes.SimulatorState,
    init_steps: int,
    max_num_objects: int,
) -> int | None:
    return _check_state_arrays_common(
        sc,
        init_steps,
        max_num_objects,
        require_80_steps=True,
        check_batch_trace=True,
        array_check_fn=_ck.can_use_cuda_ffi,
    )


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
    if obs_wrapper is None:
        return None
    return pack_vec_obs_cuda_attrs(
        obs_wrapper,
        n_obj=int(sc.log_trajectory.x.shape[1]),
        max_past_steps=init_steps,
        p_rg=int(sc.roadgraph_points.x.shape[1]),
        l_pts=int(sc.sdc_paths.x.shape[2]),
        n_tl=int(sc.log_traffic_light.state.shape[1]),
    )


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
