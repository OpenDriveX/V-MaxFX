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
from waymax import datatypes as wm_datatypes

from vmax import _cpu_kernels as _cpuk
from vmax.agents.pipeline import inference as _inference
from vmax.scripts.evaluate import _cuda_episode as _ce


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


def _resolve_cpu_episode_spec(env: Any, sc: wm_datatypes.SimulatorState) -> _CpuEpisodeSpec | None:
    if not _cpuk.is_available():
        return None
    checked = _ce._check_base_env_common(
        env, require_vmap=True, allow_math_exact=True, allow_state_dynamics=False,
    )
    if checked is None:
        return None
    base_env, wdyn, _, term_mask, metric_keys, is_math = checked
    init_steps = int(base_env.config.init_steps)
    num_steps = _ce._check_state_arrays_common(
        sc,
        init_steps,
        int(base_env.config.max_num_objects),
        require_80_steps=True,
        array_check_fn=_cpuk.can_use_cpu_ffi,
    )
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
