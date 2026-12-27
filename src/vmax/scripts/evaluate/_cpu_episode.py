# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Fused multi-threaded CPU episode runner for expert and constant actors."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from waymax import config as wm_config
from waymax import datatypes as wm_datatypes
from waymax import dynamics as wm_dynamics
from waymax.env.planning_agent_types import PlanningAgentDynamics
from waymax.metrics import metric_factory as _wm_metric_factory

from vmax import _cpu_kernels as _cpuk
from vmax import mode as _mode
from vmax.agents.pipeline import inference as _inference
from vmax.scripts.evaluate import _cuda_episode as _ce
from vmax.simulator import metrics as _vmax_metrics
from vmax.simulator import wrappers
from vmax.simulator.wrappers.base import Wrapper as _BaseWrapper


@dataclass(frozen=True)
class _CpuEpisodeSpec:
    metric_keys: tuple[str, ...]
    term_mask: int
    init_steps: int
    num_steps: int
    dt: float
    max_accel: float
    max_steering: float
    normalize_actions: bool
    allow_injection: bool
    math_exact: bool


def _check_base_env_for_cpu(env: Any) -> tuple[Any, Any, int, tuple[str, ...], bool] | None:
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
    base_env = _ce._unwrap_cuda_planning_env(env.env.env)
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
        idx = _ce._ALL14_KEY_TO_IDX.get(tk)
        if idx is None or tk not in metric_set:
            return None
        term_mask |= 1 << idx
    env_pm = _mode.resolve_env_precision_mode(env)
    is_math = _mode.is_math_exact(env_pm)
    return base_env, wdyn, term_mask, metric_keys, is_math


def _check_state_arrays_for_cpu(
    sc: wm_datatypes.SimulatorState,
    init_steps: int,
    max_num_objects: int,
) -> int | None:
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
    sp_onr = _ce._sp_on_route_2d(sp)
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
    i32_arrs = (sc.object_metadata.object_types, rg.ids, rg.types, sp.ids, tl.state, tl.lane_ids)
    b8_arrs = (lt.valid, sc.object_metadata.is_sdc, rg.valid, sp.valid, sp_onr, tl.valid)
    if (
        any(a.dtype != jnp.float32 for a in f32_arrs)
        or any(a.dtype != jnp.int32 for a in i32_arrs)
        or any(a.dtype != jnp.bool_ for a in b8_arrs)
        or not _cpuk.can_use_cpu_ffi(*f32_arrs)
    ):
        return None
    return int(lt.x.shape[2] - init_steps)


def _resolve_cpu_episode_spec(env: Any, sc: wm_datatypes.SimulatorState) -> _CpuEpisodeSpec | None:
    if not _cpuk.is_available():
        return None
    checked = _check_base_env_for_cpu(env)
    if checked is None:
        return None
    base_env, wdyn, term_mask, metric_keys, is_math = checked
    init_steps = int(base_env.config.init_steps)
    num_steps = _check_state_arrays_for_cpu(sc, init_steps, int(base_env.config.max_num_objects))
    if num_steps is None:
        return None
    return _CpuEpisodeSpec(
        metric_keys=metric_keys,
        term_mask=term_mask,
        init_steps=init_steps,
        num_steps=num_steps,
        dt=float(wdyn._dt),
        max_accel=float(wdyn._max_accel),
        max_steering=float(wdyn._max_steering),
        normalize_actions=bool(wdyn._normalize_actions),
        allow_injection=bool(base_env.config.allow_new_objects_after_warmup),
        math_exact=is_math,
    )


def try_run_expert_or_constant_cpu(
    sc: wm_datatypes.SimulatorState,
    env: Any,
    step_fn: partial,
) -> tuple[dict[str, jax.Array], jax.Array] | None:
    """Single-call fused CPU XLA FFI episode runner for expert and constant actors."""
    if step_fn.func is _inference.expert_step:
        action_mode = 0
    elif step_fn.func is _inference.constant_step:
        action_mode = 1
    else:
        return None
    spec = _resolve_cpu_episode_spec(env, sc)
    if spec is None:
        return None
    lt, rg, sp, tl = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    sp_onr = _ce._sp_on_route_2d(sp)
    ep_stack, steps_done = _cpuk.expert_episode_cpu(
        lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc.object_metadata.is_sdc, sc.object_metadata.object_types,
        rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
        sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_onr,
        tl.state, tl.lane_ids, tl.valid,
        action_mode=action_mode,
        init_steps=spec.init_steps,
        num_steps=spec.num_steps,
        dt=spec.dt,
        max_accel=spec.max_accel,
        max_steering=spec.max_steering,
        normalize_actions=spec.normalize_actions,
        allow_injection=spec.allow_injection,
        term_mask=spec.term_mask,
        math_exact=spec.math_exact,
    )
    return _ce._unpack_ep_metrics(ep_stack, spec.metric_keys), steps_done[:, jnp.newaxis]


__all__ = ["try_run_expert_or_constant_cpu"]
