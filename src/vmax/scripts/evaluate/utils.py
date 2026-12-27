# Copyright 2025 Valeo.


"""Utility functions for evaluation script."""

import dataclasses
import inspect
import json
import math
import os
import re
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import yaml
from flax.traverse_util import unflatten_dict
from safetensors import safe_open
from waymax import datatypes as wm_datatypes
from waymax import dynamics

from vmax import _cuda_kernels as _ck
from vmax import mode as _mode
from vmax.agents import pipeline
from vmax.agents.pipeline import inference as _inference
from vmax.agents.rule_based import idm as _idm
from vmax.agents.rule_based import pdm as _pdm
from vmax.scripts.evaluate import _cpu_episode, _cuda_episode
from vmax.scripts.evaluate.reporting import (
    _check_episode_success,
    _process_metric,
    append_episode_metrics,
    plot_scene,
    write_generator_result,
    write_video,
)
from vmax.simulator import make_env_for_evaluation, wrappers
from vmax.simulator import metrics as _vmax_metrics
from vmax.simulator.features.extractor.vec_extractor import VecFeaturesExtractor
from vmax.simulator.wrappers.base import Wrapper as _BaseWrapper
from vmax.simulator.wrappers.observation import ObservationWrapper as _ObsWrapper


_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

__all__ = [
    "_check_episode_success",
    "_process_metric",
    "append_episode_metrics",
    "get_algorithm_modules",
    "get_model_path",
    "load_model",
    "load_params",
    "load_policy_params",
    "load_yaml_config",
    "make_step_fn",
    "plot_scene",
    "run_scenario_jit",
    "run_scenario_render",
    "run_scenarios_batched",
    "setup_evaluation",
    "write_generator_result",
    "write_video",
]


def _resolve_eval_buf_len(owner: Any, total_t: int) -> int:
    """Compute episode metric buffer length consistently across single & batched runners."""
    cur = getattr(getattr(owner, "func", owner), "__self__", owner)
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        cfg = getattr(cur, "config", None)
        if cfg is not None and hasattr(cfg, "init_steps"):
            # Do not subtract NoisyInitWrapper's 10 steps: when all noisy attempts
            # fail, reset falls back to the unperturbed init_steps horizon.
            return max(80, total_t - int(cfg.init_steps))
        cur = getattr(cur, "env", None)
    return max(80, total_t - 11) if total_t > 11 else max(80, total_t)


def run_scenario_jit(scenario, rng_key: jax.Array, step_fn, reset_fn):
    # Reset environment for the new scenario.
    rng_key, reset_keys = jax.random.split(rng_key)
    if scenario.shape != ():
        reset_keys = jax.random.split(reset_keys, scenario.shape[0])
    env_transition = reset_fn(scenario, reset_keys)

    episode_metrics = {}
    total_t = int(scenario.sim_trajectory.x.shape[-1])
    buf_len = _resolve_eval_buf_len(reset_fn, total_t)

    for key, value in env_transition.metrics.items():
        # Initialize episode metrics.
        episode_metrics[key] = jnp.full((buf_len,), -2.0, dtype=jnp.float32)
        # episode_metrics[key] = episode_metrics[key].at[env_transition.info["steps"][0]].set(value[0])

    def cond_fn(carry):
        env_transition, _, _ = carry
        return jnp.any(jnp.logical_not(env_transition.done))

    def body_fn(carry):
        env_transition, rng_key, episode_metrics = carry

        rng_key, step_key = jax.random.split(rng_key)
        env_transition, _ = step_fn(env_transition, key=step_key)

        # Collect episode metrics.
        write_idx = jnp.clip(env_transition.info["steps"][0] - 1, 0, buf_len - 1)
        for key, value in env_transition.metrics.items():
            episode_metrics[key] = episode_metrics[key].at[write_idx].set(value[0])

        return env_transition, rng_key, episode_metrics

    # Run the simulation loop
    env_transition, _, episode_metrics = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (env_transition, rng_key, episode_metrics),
    )

    return episode_metrics, env_transition.info["steps"]


_BATCHED_STEP_FNS = (
    _inference.expert_step,
    _inference.policy_step,
    _inference.constant_step,
    _inference.random_step,
    _inference.idm_step,
    _inference.pdm_step,
)


def _is_policy_deterministic(policy_fn: Any) -> bool:
    if getattr(policy_fn, "_deterministic", False):
        return True
    try:
        cv = inspect.getclosurevars(policy_fn)
        return bool(cv.nonlocals.get("deterministic", False))
    except (TypeError, AttributeError):
        return False


def _bind_step_partial(step_fn: partial) -> dict[str, Any] | None:
    """Bind keyword args of ``partial(pipeline.*_step, env=..., ...)`` cleanly.

    Any positional ``step_fn.args`` would bind ahead of ``env_transition`` in
    ``step_fn(env_transition, key=step_key)``, so positional partials are rejected.
    """
    if step_fn.args:
        return None
    try:
        bound = inspect.signature(step_fn.func).bind_partial(None, **(step_fn.keywords or {}))
    except TypeError:
        return None
    bound.apply_defaults()
    return dict(bound.arguments)


def can_run_scenarios_batched(env: Any, step_fn: Any) -> bool:
    """Return True if ``(env, step_fn)`` supports the in-place batched evaluation loop."""
    if not isinstance(env, wrappers.VmapWrapper):
        return False
    if not isinstance(step_fn, partial) or step_fn.func not in _BATCHED_STEP_FNS:
        return False
    args = _bind_step_partial(step_fn)
    if args is None or args.get("env") is not env or args.get("key") is not None:
        return False
    if step_fn.func is _inference.policy_step and args.get("policy_fn") is None:
        return False
    if step_fn.func is _inference.random_step:
        action_shape = args.get("action_shape")
        if not (isinstance(action_shape, tuple) and len(action_shape) == 2 and action_shape[0] == 1):
            return False
    return True


def _batched_action_data(
    step_fn: partial,
    env: Any,
    state_now: wm_datatypes.SimulatorState,
    obs_now: Any,
    step_keys: jax.Array,
    batch_size: int,
) -> jax.Array:
    """Compute per-step batched action data matching ``vmap(run_scenario_jit)`` bit-for-bit."""
    func = step_fn.func
    args = _bind_step_partial(step_fn)
    if args is None:
        raise ValueError(f"Invalid step_fn partial for batched evaluation: {step_fn!r}")
    if func is _inference.expert_step:
        return _inference._infer_sdc_expert_action_data(state_now, env.dynamics_model)
    if func is _inference.policy_step:
        policy_fn = args.get("policy_fn")
        if _is_policy_deterministic(policy_fn):
            act_data, _ = policy_fn(obs_now, None)
            return act_data
        return jax.vmap(lambda o, k: policy_fn(o[jnp.newaxis], k)[0][0])(obs_now, step_keys)
    if func is _inference.constant_step:
        return jnp.zeros((batch_size, 2), dtype=jnp.float32)
    if func is _inference.random_step:
        action_shape = args["action_shape"]
        bounds = args["action_bounds"]
        return jax.vmap(
            lambda k: jax.random.uniform(key=k, shape=action_shape, minval=bounds[0], maxval=bounds[1])[0],
        )(step_keys)
    if func is _inference.idm_step:
        return jax.vmap(_idm.select_action)(obs_now)
    if func is _inference.pdm_step:
        return jax.vmap(_pdm.select_action)(obs_now)
    raise ValueError(f"Unsupported step function for batched evaluation: {func!r}")


_RG_BALL_K = 4096
_RG_BALL_MIN_POINTS = 8192


def _find_obs_wrapper_for_rg_ball(inner_env: Any) -> _ObsWrapper | None:
    cur = inner_env
    while cur is not None:
        if isinstance(cur, _ObsWrapper):
            return cur
        if isinstance(cur, _BaseWrapper) and type(cur).observe is _BaseWrapper.observe:
            cur = cur.env
        else:
            return None
    return None


def _resolve_rg_ball_config(env: Any, need_obs: bool, num_rg_points: int) -> tuple[bool, float]:
    """Return ``(use_ball, refresh_margin)`` when the certified lazy roadgraph ball is 0-ULP exact."""
    env_pm = _mode.resolve_env_precision_mode(env)
    if (
        num_rg_points < _RG_BALL_MIN_POINTS
        or _mode.is_math_exact()
        or _mode.is_math_exact(env_pm)
        or not (
            isinstance(env, wrappers.VmapWrapper)
            and isinstance(env.env, wrappers.BraxWrapper)
            and type(env.env).step is wrappers.BraxWrapper.step
        )
        or _vmax_metrics._unwrap_planning_env(env.env.env) is None
    ):
        return False, 0.0
    if not need_obs:
        return True, 14.0

    obs_wrapper = _find_obs_wrapper_for_rg_ball(env.env.env)
    fe = obs_wrapper.features_extractor if obs_wrapper is not None else None
    if (
        type(fe) is not VecFeaturesExtractor
        or fe._roadgraph_interval != 1
        or fe._roadgraph_element_types is not None
        or min(fe._roadgraph_top_k, fe._roadgraph_top_k_prefilter) >= _RG_BALL_K
    ):
        return False, 0.0
    if fe._meters_box is not None:
        box_rad = math.hypot(
            max(float(fe._meters_box["front"]), float(fe._meters_box["back"])),
            max(float(fe._meters_box["left"]), float(fe._meters_box["right"])),
        )
        return True, box_rad + 2.0
    return True, 26.0


def _resolve_meters_box_rad(env: Any, need_obs: bool) -> float:
    if (
        not need_obs
        or _mode.is_math_exact()
        or _mode.is_math_exact(_mode.resolve_env_precision_mode(env))
        or not (isinstance(env, wrappers.VmapWrapper) and isinstance(env.env, wrappers.BraxWrapper))
    ):
        return 0.0
    obs_wrapper = _find_obs_wrapper_for_rg_ball(env.env.env)
    fe = obs_wrapper.features_extractor if obs_wrapper is not None else None
    if type(fe) is VecFeaturesExtractor and fe._meters_box is not None:
        return math.hypot(
            max(float(fe._meters_box["front"]), float(fe._meters_box["back"])),
            max(float(fe._meters_box["left"]), float(fe._meters_box["right"])),
        )
    return 0.0


def _can_use_rg_ball_cuda(full_rg: wm_datatypes.RoadgraphPoints, cx: jax.Array, cy: jax.Array, k_ep: int) -> bool:
    p_len = full_rg.x.shape[-1]
    if p_len <= k_ep or k_ep <= 0:
        return False
    if (
        full_rg.x.dtype != jnp.float32
        or full_rg.y.dtype != jnp.float32
        or full_rg.z.dtype != jnp.float32
        or full_rg.valid.dtype != jnp.bool_
        or cx.dtype != jnp.float32
        or cy.dtype != jnp.float32
    ):
        return False
    return _ck.can_use_cuda_ffi(full_rg.x, full_rg.y, full_rg.z, cx, cy)


def _build_rg_ball_batched(
    full_rg: wm_datatypes.RoadgraphPoints,
    cx: jax.Array,
    cy: jax.Array,
    k_ep: int = _RG_BALL_K,
):
    """Build sorted ``k_ep``-point roadgraph ball with exact predecessor info and sound radius certificate."""

    def _check_2d_meta(rg, x, y):
        dx = rg.x - x
        dy = rg.y - y
        sq_raw = dx * dx + dy * dy
        # Any valid non-finite XY or FP32 distance-square overflow invalidates the 2D ball certificate
        # (valid NaN z is still pulled into sub_rg explicitly by pull_z_nan).
        bad_2d = (
            jnp.any(rg.valid & (~jnp.isfinite(rg.x) | ~jnp.isfinite(rg.y) | ~jnp.isfinite(sq_raw)))
            | (~jnp.isfinite(x))
            | (~jnp.isfinite(y))
        )
        all_fit = (jnp.sum(rg.valid.astype(jnp.int32)) <= k_ep) & (~bad_2d)
        return bad_2d, all_fit

    bad_2d_b, all_fit_b = jax.vmap(_check_2d_meta)(full_rg, cx, cy)

    if _can_use_rg_ball_cuda(full_rg, cx, cy, k_ep):
        sub_idx_b, kth_sq_b = _ck.rg_topk_sorted_cuda(
            full_rg.x,
            full_rg.y,
            full_rg.z,
            full_rg.valid,
            cx,
            cy,
            k=k_ep,
            pull_z_nan=True,
            return_kplus1=True,
        )
        r_cert_b = jnp.where(
            bad_2d_b,
            jnp.float32(-1.0),
            jnp.where(
                all_fit_b,
                jnp.float32(jnp.inf),
                jnp.where(
                    jnp.isfinite(kth_sq_b) & (kth_sq_b >= 0.0),
                    jnp.sqrt(jnp.maximum(0.0, kth_sq_b)),
                    jnp.float32(-1.0),
                ),
            ),
        )

        def _gather_one(rg, sub_idx):
            sub_rg = jax.tree.map(lambda a: a[sub_idx], rg)
            prior_orig = jnp.maximum(0, sub_idx - 1)
            rg_prior = (
                rg.dir_x[prior_orig],
                rg.dir_y[prior_orig],
                rg.ids[sub_idx] == rg.ids[prior_orig],
            )
            return sub_rg, rg_prior

        sub_rg_b, rg_prior_b = jax.vmap(_gather_one)(full_rg, sub_idx_b)
        return sub_rg_b, rg_prior_b, cx, cy, r_cert_b

    def _build_one(rg, x, y, bad_2d, all_fit):
        dx = rg.x - x
        dy = rg.y - y
        sq_raw = jnp.where(rg.valid, dx * dx + dy * dy, jnp.inf)
        # Map valid NaNs (including NaN z) to -inf so any valid NaN point is always included in the ball.
        sq = jnp.where(jnp.isnan(sq_raw) | (rg.valid & jnp.isnan(rg.z)), -jnp.inf, sq_raw)
        vals, idx = jax.lax.top_k(-sq, k_ep + 1)
        kth_sq = -vals[k_ep]
        r_cert = jnp.where(
            bad_2d,
            jnp.float32(-1.0),
            jnp.where(
                all_fit,
                jnp.float32(jnp.inf),
                jnp.where(
                    jnp.isfinite(kth_sq) & (kth_sq >= 0.0),
                    jnp.sqrt(jnp.maximum(0.0, kth_sq)),
                    jnp.float32(-1.0),
                ),
            ),
        )
        sub_idx = jnp.sort(idx[:k_ep])
        sub_rg = jax.tree.map(lambda a: a[sub_idx], rg)
        prior_orig = jnp.maximum(0, sub_idx - 1)
        rg_prior = (
            rg.dir_x[prior_orig],
            rg.dir_y[prior_orig],
            rg.ids[sub_idx] == rg.ids[prior_orig],
        )
        return sub_rg, rg_prior, x, y, r_cert

    return jax.vmap(_build_one)(full_rg, cx, cy, bad_2d_b, all_fit_b)


def _lean_batched_reset(env: Any, sc: wm_datatypes.SimulatorState, reset_keys: jax.Array, need_obs: bool):
    """Reset batched scenarios while skipping unused initial metrics (and unused obs when ``not need_obs``)."""
    if (
        isinstance(env, wrappers.VmapWrapper)
        and isinstance(env.env, wrappers.BraxWrapper)
        and type(env.env).reset is wrappers.BraxWrapper.reset
        and type(env.env).metrics is wrappers.BraxWrapper.metrics
    ):
        planning_env = _vmax_metrics._unwrap_planning_env(env.env.env)
        if planning_env is not None:
            metric_keys = tuple(planning_env.config.metrics.metrics_to_run)
            return jax.vmap(
                partial(
                    env.env._reset_impl,
                    need_obs=need_obs,
                    need_metrics=False,
                    metric_keys=metric_keys,
                ),
            )(sc, reset_keys)
    return env.reset(sc, reset_keys)


def _run_batched_full_loop(
    tr0,
    init_obs,
    rng_carry,
    episode_metrics,
    static_buffers,
    env,
    step_fn: partial,
    batch_size: int,
    max_t: int,
    need_obs: bool,
    need_rng: bool,
    b_idx: jax.Array,
):
    """In-place batched evaluation loop over the full roadgraph (zero ``lax.cond``)."""
    static_rg, static_log_traj, static_log_tl, static_obj_meta, static_sdc_paths = static_buffers
    can_skip_obs = (
        not need_obs
        and isinstance(env, wrappers.VmapWrapper)
        and isinstance(env.env, wrappers.BraxWrapper)
        and type(env.env).step is wrappers.BraxWrapper.step
    )
    step_call = (
        jax.vmap(partial(env.env._step_impl, return_max_rg_sq=False, need_obs=False))
        if can_skip_obs
        else env.step
    )

    def cond_fn(carry):
        return jnp.any(jnp.logical_not(carry[5]))

    def body_fn(carry):
        c_sim_traj, c_ts, c_obs, c_steps, c_rew, c_done, c_rng, c_ep = carry
        active = jnp.logical_not(c_done)
        if need_rng:
            step_splits = jax.vmap(lambda k: jax.random.split(k, 2))(c_rng)
            next_rng, step_keys = step_splits[:, 0], step_splits[:, 1]
        else:
            next_rng, step_keys = c_rng, c_rng

        state_now = tr0.state.replace(
            sim_trajectory=c_sim_traj,
            timestep=c_ts,
            roadgraph_points=static_rg,
            log_trajectory=static_log_traj,
            log_traffic_light=static_log_tl,
            object_metadata=static_obj_meta,
            sdc_paths=static_sdc_paths,
        )
        act_data = _batched_action_data(step_fn, env, state_now, c_obs, step_keys, batch_size)
        actions = _inference._create_valid_action(act_data)
        tr_in = tr0.replace(
            state=state_now,
            observation=c_obs if need_obs else tr0.observation,
            done=c_done,
            info={
                "steps": c_steps,
                "rewards": c_rew,
                "truncation": tr0.info["truncation"],
                "scenario_id": tr0.info["scenario_id"],
            },
        )
        tr_next = step_call(tr_in, actions)

        # Avoid full (B, N, 91) sim_trajectory jnp.where copy; clamp timestep for done envs.
        n_done = jnp.logical_or(c_done, tr_next.done)
        n_ts = jnp.where(n_done, jnp.minimum(c_ts, max_t - 1), tr_next.state.timestep)
        n_steps = jnp.where(active, tr_next.info["steps"], c_steps)
        n_rew = jnp.where(active, tr_next.info["rewards"], c_rew)
        n_obs = tr_next.observation if need_obs else c_obs

        step_idx = jnp.minimum(c_steps, c_ep[next(iter(c_ep))].shape[1] - 1) if c_ep else c_steps
        n_ep = {}
        for key, value in tr_next.metrics.items():
            old_val = c_ep[key][b_idx, step_idx]
            n_ep[key] = c_ep[key].at[b_idx, step_idx].set(jnp.where(active, value, old_val))

        return (tr_next.state.sim_trajectory, n_ts, n_obs, n_steps, n_rew, n_done, next_rng, n_ep)

    out = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (
            tr0.state.sim_trajectory,
            tr0.state.timestep,
            init_obs,
            tr0.info["steps"],
            tr0.info["rewards"],
            tr0.done,
            rng_carry,
            episode_metrics,
        ),
    )
    return out[7], out[3]


def _run_batched_rg_ball_loop(
    tr0,
    init_obs,
    rng_carry,
    episode_metrics,
    static_buffers,
    env,
    step_fn: partial,
    batch_size: int,
    max_t: int,
    need_obs: bool,
    need_rng: bool,
    b_idx: jax.Array,
    rg_ball_margin: float,
    meters_box_rad: float = 0.0,
):
    """Zero-``lax.cond`` nested-loop certified roadgraph ball with single post-episode fallback."""
    static_rg, static_log_traj, static_log_tl, static_obj_meta, static_sdc_paths = static_buffers
    sdc_idx = jnp.argmax(static_obj_meta.is_sdc, axis=-1)
    vmap_step_ball = jax.vmap(partial(env.env._step_impl, return_max_rg_sq=True, need_obs=need_obs))
    buf_len = episode_metrics[next(iter(episode_metrics))].shape[1] if episode_metrics else 80

    def outer_cond(carry):
        return jnp.any(jnp.logical_not(carry[5]))

    def outer_body(carry):
        c_sim_traj, c_ts, c_obs, c_steps, c_rew, c_done, c_rng, c_ep, c_uncert = carry
        cur_x = c_sim_traj.x[b_idx, sdc_idx, c_ts]
        cur_y = c_sim_traj.y[b_idx, sdc_idx, c_ts]
        sub_rg, rg_prior, cx, cy, r_cert = _build_rg_ball_batched(static_rg, cur_x, cur_y, _RG_BALL_K)
        if meters_box_rad > 0.0 and static_rg.x.shape[-1] > 0:
            def _min_inv_dist(rg, x, y):
                inv_d = jnp.hypot(rg.x - x, rg.y - y)
                inv_d = jnp.where(jnp.isfinite(inv_d), inv_d, jnp.float32(0.0))
                return jnp.min(jnp.where(~rg.valid, inv_d, jnp.float32(jnp.inf)))
            r_inv_min = jax.vmap(_min_inv_dist)(static_rg, cx, cy)
        else:
            r_inv_min = jnp.full_like(cx, jnp.float32(jnp.inf))
        can_refresh = jnp.isfinite(r_cert) & (r_cert > rg_ball_margin)

        def inner_cond(ic):
            i_sim, i_ts, _, _, _, i_done, _, _, _ = ic
            active = jnp.logical_not(i_done)
            ix = i_sim.x[b_idx, sdc_idx, i_ts]
            iy = i_sim.y[b_idx, sdc_idx, i_ts]
            d_move = jnp.hypot(ix - cx, iy - cy)
            need_ref = jnp.any(active & can_refresh & ((d_move + rg_ball_margin) >= r_cert))
            return jnp.any(active) & (~need_ref)

        def inner_body(ic):
            i_sim, i_ts, i_obs, i_steps, i_rew, i_done, i_rng, i_ep, i_uncert = ic
            active = jnp.logical_not(i_done)
            if need_rng:
                step_splits = jax.vmap(lambda k: jax.random.split(k, 2))(i_rng)
                next_rng, step_keys = step_splits[:, 0], step_splits[:, 1]
            else:
                next_rng, step_keys = i_rng, i_rng

            state_ball = tr0.state.replace(
                sim_trajectory=i_sim,
                timestep=i_ts,
                roadgraph_points=sub_rg,
                log_trajectory=static_log_traj,
                log_traffic_light=static_log_tl,
                object_metadata=static_obj_meta,
                sdc_paths=static_sdc_paths,
            )
            act_data = _batched_action_data(step_fn, env, state_ball, i_obs, step_keys, batch_size)
            actions = _inference._create_valid_action(act_data)
            tr_in_ball = tr0.replace(
                state=state_ball,
                observation=i_obs if need_obs else tr0.observation,
                done=i_done,
                info={
                    "steps": i_steps,
                    "rewards": i_rew,
                    "truncation": tr0.info["truncation"],
                    "scenario_id": tr0.info["scenario_id"],
                },
            )
            tr_next_ball, max_rg_sq = vmap_step_ball(tr_in_ball, actions, rg_prior=rg_prior)

            nt = tr_next_ball.state.timestep
            next_x = tr_next_ball.state.sim_trajectory.x[b_idx, sdc_idx, nt]
            next_y = tr_next_ball.state.sim_trajectory.y[b_idx, sdc_idx, nt]
            next_z = tr_next_ball.state.sim_trajectory.z[b_idx, sdc_idx, nt]
            next_l = tr_next_ball.state.sim_trajectory.length[b_idx, sdc_idx, nt]
            next_w = tr_next_ball.state.sim_trajectory.width[b_idx, sdc_idx, nt]
            ego_fin = (
                jnp.isfinite(next_x)
                & jnp.isfinite(next_y)
                & jnp.isfinite(next_z)
                & jnp.isfinite(next_l)
                & jnp.isfinite(next_w)
            )
            ego_half_diag = 0.5 * jnp.hypot(jnp.abs(next_l), jnp.abs(next_w))
            d_move_next = jnp.hypot(next_x - cx, next_y - cy)
            safe_r = r_cert - d_move_next - ego_half_diag - jnp.float32(1e-3)
            inv_safe = (
                jnp.ones_like(ego_fin)
                if meters_box_rad <= 0.0
                else ((d_move_next + jnp.float32(meters_box_rad) + jnp.float32(1e-3)) < r_inv_min)
            )
            cert_ok = (
                ego_fin
                & inv_safe
                & (
                    jnp.isposinf(r_cert)
                    | (
                        (safe_r > 0.0)
                        & jnp.isfinite(max_rg_sq)
                        & (max_rg_sq >= 0.0)
                        & (max_rg_sq < safe_r * safe_r)
                    )
                )
            )
            n_uncert = i_uncert | jnp.any(active & (~cert_ok))

            n_done = jnp.logical_or(i_done, tr_next_ball.done)
            n_ts = jnp.where(n_done, jnp.minimum(i_ts, max_t - 1), tr_next_ball.state.timestep)
            n_steps = jnp.where(active, tr_next_ball.info["steps"], i_steps)
            n_rew = jnp.where(active, tr_next_ball.info["rewards"], i_rew)
            n_obs = tr_next_ball.observation if need_obs else i_obs

            step_idx = jnp.minimum(i_steps, buf_len - 1)
            n_ep = {}
            for key, value in tr_next_ball.metrics.items():
                old_val = i_ep[key][b_idx, step_idx]
                n_ep[key] = i_ep[key].at[b_idx, step_idx].set(jnp.where(active, value, old_val))

            return (
                tr_next_ball.state.sim_trajectory,
                n_ts,
                n_obs,
                n_steps,
                n_rew,
                n_done,
                next_rng,
                n_ep,
                n_uncert,
            )

        return jax.lax.while_loop(
            inner_cond,
            inner_body,
            (c_sim_traj, c_ts, c_obs, c_steps, c_rew, c_done, c_rng, c_ep, c_uncert),
        )

    out_ball = jax.lax.while_loop(
        outer_cond,
        outer_body,
        (
            tr0.state.sim_trajectory,
            tr0.state.timestep,
            init_obs,
            tr0.info["steps"],
            tr0.info["rewards"],
            tr0.done,
            rng_carry,
            episode_metrics,
            jnp.bool_(False),
        ),
    )
    ep_ball, steps_ball, any_uncert = out_ball[7], out_ball[3], out_ball[8]

    def _rerun_full(_):
        return _run_batched_full_loop(
            tr0,
            init_obs,
            rng_carry,
            episode_metrics,
            static_buffers,
            env,
            step_fn,
            batch_size,
            max_t,
            need_obs,
            need_rng,
            b_idx,
        )

    return jax.lax.cond(any_uncert, _rerun_full, lambda _: (ep_ball, steps_ball), None)


def run_scenarios_batched(scenarios, rng_keys: jax.Array, env, step_fn: partial):
    """Run a batch of ``(B, 1)`` scenarios in-place without ``vmap(while_loop)`` trajectory copies.

    Hoists static ``SimulatorState`` buffers out of the ``while_loop`` carry and
    updates ``sim_trajectory`` in-place while freezing ``steps``, ``done``, and
    ``episode_metrics`` for already-terminated scenarios. On large roadgraphs in
    ``algo_exact`` mode, also maintains a triangle-inequality certified lazy
    roadgraph ball with exact predecessor preservation and full-roadgraph
    fallback. Produces 0-ULP bit-identical ``(episode_metrics, steps)`` to
    ``jax.vmap(run_scenario_jit)``.
    """
    batch_size = scenarios.shape[0]
    sc = jax.tree.map(lambda x: x[:, 0], scenarios)
    # Match exact per-scenario key splitting of vmap(run_scenario_jit).
    splits = jax.vmap(lambda k: jax.random.split(k, 2))(rng_keys)
    rng_carry = splits[:, 0]
    reset_keys = jax.vmap(lambda k: jax.random.split(k, 1)[0])(splits[:, 1])

    # Fast single-call / fused-step exact 2D-grid CUDA episode runners (0-ULP exact,
    # zero rg_ball fallback, zero full sim_trajectory copy, L2-resident policy micro-batching).
    cuda_exp_res = _cuda_episode.try_run_expert_or_constant_cuda(sc, env, step_fn)
    if cuda_exp_res is not None:
        return cuda_exp_res
    cpu_exp_res = _cpu_episode.try_run_expert_or_constant_cpu(sc, env, step_fn)
    if cpu_exp_res is not None:
        return cpu_exp_res
    if step_fn.func is _inference.policy_step:
        bound_args = _bind_step_partial(step_fn)
        if bound_args is not None and bound_args.get("policy_fn") is not None:
            pfn = bound_args["policy_fn"]
            cuda_ai_res = _cuda_episode.try_run_policy_cuda(
                sc, rng_carry, env, step_fn, pfn, _is_policy_deterministic(pfn),
            )
            if cuda_ai_res is not None:
                return cuda_ai_res

    need_obs = step_fn.func in (_inference.policy_step, _inference.idm_step, _inference.pdm_step)
    need_rng = step_fn.func in (_inference.policy_step, _inference.random_step)
    tr0 = _lean_batched_reset(env, sc, reset_keys, need_obs)

    # Hoist immutable per-scenario buffers out of the while_loop carry.
    static_buffers = (
        tr0.state.roadgraph_points,
        tr0.state.log_trajectory,
        tr0.state.log_traffic_light,
        tr0.state.object_metadata,
        tr0.state.sdc_paths,
    )
    max_t = tr0.state.sim_trajectory.x.shape[-1] - 1
    init_obs = tr0.observation if need_obs else jnp.zeros((), dtype=jnp.float32)

    buf_len = _resolve_eval_buf_len(env, int(tr0.state.sim_trajectory.x.shape[-1]))
    episode_metrics = {key: jnp.full((batch_size, buf_len), -2.0, dtype=jnp.float32) for key in tr0.metrics}
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)
    use_rg_ball, rg_ball_margin = _resolve_rg_ball_config(
        env, need_obs, tr0.state.roadgraph_points.num_points,
    )
    meters_box_rad = _resolve_meters_box_rad(env, need_obs) if use_rg_ball else 0.0

    if use_rg_ball:
        final_ep, final_steps = _run_batched_rg_ball_loop(
            tr0,
            init_obs,
            rng_carry,
            episode_metrics,
            static_buffers,
            env,
            step_fn,
            batch_size,
            max_t,
            need_obs,
            need_rng,
            b_idx,
            rg_ball_margin,
            meters_box_rad=meters_box_rad,
        )
        return final_ep, final_steps[:, jnp.newaxis]

    final_ep, final_steps = _run_batched_full_loop(
        tr0,
        init_obs,
        rng_carry,
        episode_metrics,
        static_buffers,
        env,
        step_fn,
        batch_size,
        max_t,
        need_obs,
        need_rng,
        b_idx,
    )
    return final_ep, final_steps[:, jnp.newaxis]


def run_scenario_render(scenario, rng_key: jax.Array, env, step_fn, reset_fn, render_pov: bool = False):
    """Render a scenario in the environment and return the rendered images."""
    # Reset environment for the new scenario.
    rng_key, reset_key = jax.random.split(rng_key)
    reset_key = jax.random.split(reset_key, 1)
    env_transition = reset_fn(scenario, reset_key)

    episode_images = []

    image = plot_scene(env, env_transition, render_pov)
    episode_images.append(image)

    done = env_transition.done

    # Run the simulation loop
    while not done:
        rng_key, step_key = jax.random.split(rng_key)
        step_key = jax.random.split(step_key, 1)
        env_transition, _ = step_fn(env_transition, key=step_key)

        done = env_transition.done

        image = plot_scene(env, env_transition, render_pov)
        episode_images.append(image)

    return episode_images, env_transition.info["steps"]


def get_algorithm_modules(algorithm: str):
    """Get algorithm-specific modules with caching for performance."""
    algorithm = algorithm.lower()
    if algorithm == "sac":
        from vmax.agents.learning.reinforcement.sac.sac_factory import make_inference_fn
        from vmax.agents.learning.reinforcement.sac.sac_factory import make_networks as build_network
    elif algorithm == "bc":
        from vmax.agents.learning.imitation.bc.bc_factory import make_inference_fn
        from vmax.agents.learning.imitation.bc.bc_factory import make_networks as build_network
    elif algorithm == "bc_sac":
        from vmax.agents.learning.hybrid.bc_sac.bc_sac_factory import make_inference_fn
        from vmax.agents.learning.hybrid.bc_sac.bc_sac_factory import make_networks as build_network
    elif algorithm == "ppo":
        from vmax.agents.learning.reinforcement.ppo.ppo_factory import make_inference_fn
        from vmax.agents.learning.reinforcement.ppo.ppo_factory import make_networks as build_network
    else:
        raise ValueError(f"Invalid algorithm: {algorithm}")

    return make_inference_fn, build_network


def setup_evaluation(
    policy_type: str,
    path_model: str,
    source_dir: str,
    path_dataset: str,
    eval_name: str,
    max_num_objects: int,
    noisy_init: bool,
    sdc_paths_from_data: bool = True,
):
    """Set up the evaluation environment and parameters.

    Args:
        dummy_scenario: Scenario used for environment initialization.
        policy_type: The type of policy to evaluate.
        path_model: Identifier of the model to evaluate.
        source_dir: Source directory for evaluation results.
        path_dataset: Path to the dataset.
        eval_name: Name of the evaluation.
        max_num_objects: Maximum number of objects in the scene.
        noisy_init: Flag for noisy initializations.
        sdc_paths_from_data: Flag for SDC paths from data.

    Returns:
        The simulation environment, step function, evaluation path, and termination keys.

    """
    if policy_type == "ai":
        run_path = f"{source_dir}/{path_model}/"

        # Optimize model file detection
        model_path, model_name = get_model_path(run_path + "model/")

        # Construct eval path more efficiently
        model_name_clean = Path(model_name).stem
        run_path_clean = run_path.replace(f"{source_dir}/", "")

        eval_path = f"{eval_name}/ai/{path_dataset}/{run_path_clean}{model_name_clean}/"

        # Load configuration efficiently
        eval_config = load_yaml_config(run_path + ".hydra/config.yaml")

        eval_config["encoder"] = eval_config["network"]["encoder"]
        eval_config["policy"] = eval_config["algorithm"]["network"]["policy"]
        eval_config["value"] = eval_config["algorithm"]["network"]["value"]
        eval_config["unflatten_config"] = eval_config["observation_config"]
        eval_config["action_distribution"] = eval_config["algorithm"]["network"]["action_distribution"]

        termination_keys = eval_config["termination_keys"]

        # Create environment.
        env = make_env_for_evaluation(
            max_num_objects=max_num_objects,
            dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=sdc_paths_from_data,
            observation_type=eval_config["observation_type"],
            observation_config=eval_config["observation_config"],
            termination_keys=termination_keys,
            noisy_init=noisy_init,
        )

        # Load model.
        policy = load_model(env, eval_config["algorithm"]["name"], eval_config, model_path)
        step_fn = make_step_fn(env, policy_type, policy)
    else:
        eval_path = f"{eval_name}/rule_based/{policy_type}/{path_dataset}/"

        eval_config = {"max_num_objects": max_num_objects}
        termination_keys = ["overlap", "offroad", "run_red_light"]

        env = make_env_for_evaluation(
            max_num_objects=max_num_objects,
            dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=sdc_paths_from_data,
            observation_type="idm",
            termination_keys=termination_keys,
            noisy_init=noisy_init,
        )
        step_fn = make_step_fn(env, policy_type)

    if noisy_init:
        eval_path += "noisy_init/"

    os.makedirs(eval_path, exist_ok=True)

    return env, step_fn, eval_path, termination_keys


def load_yaml_config(config_path: str) -> dict:
    """Load YAML configuration with C-accelerated loader."""
    try:
        with open(config_path) as f:
            return yaml.load(f, Loader=_YAML_LOADER)
    except Exception as e:
        print(f"Error loading configuration from {config_path}: {e}")
        raise


def load_model(env, algorithm, config, model_path):
    """Load and return the model for the specified learning algorithm."""
    obs_size = env.observation_spec()
    action_size = env.action_spec().data.shape[0]

    # Get algorithm modules with caching
    make_inference_fn, build_network = get_algorithm_modules(algorithm)

    # Build network with optimized approach
    unflatten_fn = env.get_wrapper_attr("features_extractor").unflatten_features

    if algorithm.lower() == "bc_sac":
        network = build_network(
            observation_size=obs_size,
            action_size=action_size,
            unflatten_fn=unflatten_fn,
            rl_learning_rate=config["algorithm"]["rl_learning_rate"],
            imitation_learning_rate=config["algorithm"]["imitation_learning_rate"],
            network_config=config,
        )
    elif algorithm.lower() in ["sac", "bc", "ppo"]:
        network = build_network(
            observation_size=obs_size,
            action_size=action_size,
            unflatten_fn=unflatten_fn,
            learning_rate=config["algorithm"]["learning_rate"],
            network_config=config,
        )

    # Create policy function (lazy policy-only load skips critic/target weights).
    make_policy = make_inference_fn(network)
    params = load_params(model_path, policy_only=True)
    policy_params = params.policy if hasattr(params, "policy") else params["policy"]

    return make_policy(policy_params, deterministic=True)


def make_step_fn(env, type_step: str, policy_fn=None) -> callable:
    """Return a step function based on the provided action type."""
    if type_step == "ai":
        return partial(pipeline.policy_step, env=env, policy_fn=policy_fn)
    elif type_step == "expert":
        return partial(pipeline.expert_step, env=env)
    elif type_step == "random":
        return partial(pipeline.random_step, env=env)
    elif type_step == "constant":
        return partial(pipeline.constant_step, env=env)
    elif type_step == "idm":
        return partial(pipeline.idm_step, env=env)
    elif type_step == "pdm":
        return partial(pipeline.pdm_step, env=env)
    else:
        raise ValueError(f"Invalid type step: {type_step}")


def _reject_legacy_pickle(path: str | Path) -> Path:
    file_path = Path(path)
    if file_path.suffix.lower() == ".pkl":
        raise ValueError(
            f"Refusing to load legacy pickle checkpoint {str(file_path)!r}: "
            "insecure pickle loading has been removed; convert checkpoints to .safetensors.",
        )
    return file_path


def _resolve_params_cls(cls_name: str | None) -> type | None:
    if cls_name == "BCNetworkParams":
        from vmax.agents.learning.imitation.bc.bc_factory import BCNetworkParams

        return BCNetworkParams
    if cls_name == "PPONetworkParams":
        from vmax.agents.learning.reinforcement.ppo.ppo_factory import PPONetworkParams

        return PPONetworkParams
    if cls_name == "SACNetworkParams":
        from vmax.agents.learning.reinforcement.sac.sac_factory import SACNetworkParams

        return SACNetworkParams
    if cls_name == "BCSACNetworkParams":
        from vmax.agents.learning.hybrid.bc_sac.bc_sac_factory import BCSACNetworkParams

        return BCSACNetworkParams
    return None


def _load_policy_tree_from_handle(handle: Any, path: str | Path) -> Any:
    prefix = "policy/"
    keys = list(handle.keys())
    policy_keys = [k for k in keys if k.startswith(prefix)]
    if policy_keys:
        policy_flat = {k[len(prefix) :]: handle.get_tensor(k) for k in policy_keys}
        return unflatten_dict(policy_flat, sep="/")
    if "policy" in keys:
        return handle.get_tensor("policy")
    raise KeyError(f"Safetensors checkpoint {str(path)!r} does not contain 'policy/*' tensors.")


def load_policy_params(path: str | Path, *, backend: str = "mmap") -> Any:
    """Lazily load only ``policy/*`` tensors from a Flax Safetensors checkpoint."""
    file_path = _reject_legacy_pickle(path)
    with safe_open(str(file_path), framework="flax", backend=backend) as handle:
        return _load_policy_tree_from_handle(handle, file_path)


def _reconstruct_dataclass_params(
    params_cls: type,
    flat_tensors: dict[str, jax.Array],
    metadata: dict[str, str],
) -> Any:
    field_names = [f.name for f in dataclasses.fields(params_cls)]
    none_fields = set(json.loads(metadata["none_fields"])) if "none_fields" in metadata else set()
    buckets: dict[str, dict[str, jax.Array]] = {name: {} for name in field_names}
    direct_values: dict[str, jax.Array] = {}
    for full_key, tensor in flat_tensors.items():
        if "/" in full_key:
            head, rest = full_key.split("/", 1)
            if head in buckets:
                buckets[head][rest] = tensor
        elif full_key in buckets:
            direct_values[full_key] = tensor

    kwargs: dict[str, Any] = {}
    for name in field_names:
        if name in none_fields:
            kwargs[name] = None
        elif name in direct_values:
            kwargs[name] = direct_values[name]
        else:
            kwargs[name] = unflatten_dict(buckets[name], sep="/")
    return params_cls(**kwargs)


def load_params(path: str | Path, *, policy_only: bool = False, backend: str = "mmap") -> Any:
    """Load Flax/JAX parameters from a Safetensors checkpoint.

    When ``policy_only=True``, uses ``safe_open(..., framework="flax")`` to read
    only ``policy/*`` tensors from disk, skipping critic and target weights.
    """
    file_path = _reject_legacy_pickle(path)
    with safe_open(str(file_path), framework="flax", backend=backend) as handle:
        metadata = handle.metadata() or {}
        params_cls = _resolve_params_cls(metadata.get("params_cls"))

        if policy_only:
            policy_tree = _load_policy_tree_from_handle(handle, file_path)
            if params_cls is not None:
                kwargs = {f.name: (policy_tree if f.name == "policy" else None) for f in dataclasses.fields(params_cls)}
                return params_cls(**kwargs)
            return {"policy": policy_tree}

        flat_tensors = handle.get_tensors()
        if params_cls is not None:
            return _reconstruct_dataclass_params(params_cls, flat_tensors, metadata)

        merged: dict[str, Any] = dict(flat_tensors)
        if "scalars" in metadata:
            merged.update(json.loads(metadata["scalars"]))
        return unflatten_dict(merged, sep="/")


def get_model_path(model_path: str) -> tuple[str, str]:
    """Identify and return the latest ``.safetensors`` model file path and its name."""
    entries = os.listdir(model_path)
    st_files = [f for f in entries if f.endswith(".safetensors")]

    if "model_final.safetensors" in st_files:
        model_name = "model_final.safetensors"
    else:
        sorted_files = sorted(
            st_files,
            key=lambda f: int(m.group()) if (m := re.search(r"\d+", f)) else 0,
        )
        model_name = sorted_files[-1] if sorted_files else None

    if model_name:
        print(f"-> Selecting latest weights: {model_name}")
        return os.path.join(model_path, model_name), model_name

    legacy_pkl = [f for f in entries if f.endswith(".pkl")]
    if legacy_pkl:
        raise FileNotFoundError(
            f"No valid .safetensors model files found in {model_path} "
            f"(found {len(legacy_pkl)} legacy .pkl file(s); insecure pickle loading is disabled).",
        )
    raise FileNotFoundError(f"No valid .safetensors model files found in {model_path}")

