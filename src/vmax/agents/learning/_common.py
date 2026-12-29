# Copyright 2025 Valeo.

"""Shared factories, losses, SGD step builders, and training loops for V-Max algorithms."""

import os
from collections.abc import Callable
from functools import partial
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import optax
from jax import flatten_util
from tqdm import tqdm

from vmax import mode as _mode
from vmax.agents import datatypes, networks
from vmax.agents.learning.replay_buffer import ReplayBuffer
from vmax.agents.pipeline import pmap
from vmax.scripts.training import train_utils
from vmax.simulator import metrics as _metrics


def compute_imitation_action_loss(pred_action: jax.Array, target_action: jax.Array, loss_type: str) -> jax.Array:
    """Compute MSE or MAE imitation loss between predicted and target actions."""
    diff = pred_action - target_action
    if loss_type == "mse":
        return jnp.mean(diff**2)
    if loss_type == "mae":
        return jnp.mean(jnp.abs(diff))
    raise ValueError(f"Loss type {loss_type} not supported")


def make_action_distribution(network_config: dict, action_size: int) -> Any:
    """Construct parametric action distribution from network config."""
    dist_name = network_config["action_distribution"]
    if "gaussian" in dist_name:
        return networks.NormalTanhDistribution(event_size=action_size)
    if "beta" in dist_name:
        return networks.BetaDistribution(event_size=action_size)
    raise ValueError(f"Unsupported action_distribution: {dist_name}")


def make_stochastic_inference_fn(agent_network: Any) -> datatypes.Policy:
    """Build stochastic/deterministic inference policy factory for actor-critic networks."""

    def make_policy(params: datatypes.Params, deterministic: bool = False) -> datatypes.Policy:
        policy_network = agent_network.policy_network
        dist = agent_network.parametric_action_distribution

        def policy(observations: jax.Array, key_sample: jax.Array = None) -> tuple[jax.Array, dict]:
            logits = policy_network.apply(params, observations)
            action = dist.mode(logits) if deterministic else dist.sample(logits, key_sample)
            return action, {}

        return policy

    return make_policy


def make_sac_losses(
    policy_network: Any,
    value_network: Any,
    parametric_action_distribution: Any,
    alpha: float,
    discount: float,
) -> tuple[Callable, Callable]:
    """Build SAC critic and actor loss functions shared by SAC and BC-SAC."""

    def compute_value_loss(
        value_params: datatypes.Params,
        policy_params: datatypes.Params,
        target_value_params: datatypes.Params,
        transitions: datatypes.RLTransition,
        key: jax.Array,
    ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        value_old_action, critic_obs_encodings = value_network.apply(
            value_params,
            transitions.observation,
            transitions.action,
            return_encodings=True,
        )
        next_dist_params = policy_network.apply(policy_params, transitions.next_observation)

        next_action = parametric_action_distribution.sample_no_postprocessing(next_dist_params, key)
        next_log_prob = parametric_action_distribution.log_prob(next_dist_params, next_action)
        next_action = parametric_action_distribution.postprocess(next_action)

        next_value = value_network.apply(target_value_params, transitions.next_observation, next_action)
        next_v = jnp.min(next_value, axis=-1) - alpha * next_log_prob

        target_value = jax.lax.stop_gradient(transitions.reward + transitions.flag * discount * next_v)
        value_error = value_old_action - jnp.expand_dims(target_value, -1)
        return 0.5 * jnp.mean(jnp.square(value_error)), jax.lax.stop_gradient(critic_obs_encodings)

    def compute_policy_loss(
        policy_params: datatypes.Params,
        value_params: datatypes.Params,
        transitions: datatypes.RLTransition,
        key: jax.Array,
        critic_obs_encodings: tuple[jax.Array, ...] | None = None,
    ) -> jax.Array:
        dist_params = policy_network.apply(policy_params, transitions.observation)

        action = parametric_action_distribution.sample_no_postprocessing(dist_params, key)
        log_prob = parametric_action_distribution.log_prob(dist_params, action)
        action = parametric_action_distribution.postprocess(action)

        # Reuse stop-gradient critic obs encodings only when the critic encoder is deterministic.
        reuse_enc = (
            critic_obs_encodings
            if (critic_obs_encodings and getattr(value_network, "encoder_deterministic", True))
            else None
        )
        value_action = value_network.apply(
            value_params,
            transitions.observation,
            action,
            precomputed_encodings=reuse_enc,
        )
        return jnp.mean(alpha * log_prob - jnp.min(value_action, axis=-1))

    return compute_value_loss, compute_policy_loss


def make_sac_rl_sgd_step(
    value_loss: Callable,
    policy_loss: Callable,
    p_opt: Any,
    v_opt: Any,
    tau: float,
    params_cls: type,
    p_opt_attr: str,
) -> datatypes.LearningFunction:
    """Build SGD step (and fused `_scan_sgd_steps`) shared by SAC and BC-SAC RL updates."""
    policy_update = networks.gradient_update_fn(policy_loss, p_opt, pmap_axis_name="batch")
    value_update = networks.gradient_update_fn(value_loss, v_opt, pmap_axis_name="batch", has_aux=True)

    def _can_flat(ts: Any) -> bool:
        return networks.can_use_flat_adam(
            v_opt, ts.value_optimizer_state, ts.params.value,
        ) and networks.can_use_flat_adam(
            p_opt, getattr(ts, p_opt_attr), ts.params.policy,
        )

    def _make_flat_core(un_v, un_p):
        v_vg = jax.value_and_grad(
            lambda f_v, f_p, f_tv, tr, kv: value_loss(un_v(f_v), un_p(f_p), un_v(f_tv), tr, kv),
            has_aux=True,
        )
        p_vg = jax.value_and_grad(lambda f_p, f_v, tr, kp, enc: policy_loss(un_p(f_p), un_v(f_v), tr, kp, enc))

        def _core(flat_carry, transitions):
            fvp, ftvp, v_opt_st, fpp, p_opt_st, key = flat_carry
            key, key_value, key_policy = jax.random.split(key, 3)

            (v_loss_val, critic_obs_encodings), fvg = v_vg(fvp, fpp, ftvp, transitions, key_value)
            fvg = networks.flat_pmean(fvg, "batch")

            p_loss_val, fpg = p_vg(fpp, fvp, transitions, key_policy, critic_obs_encodings)
            fpg = networks.flat_pmean(fpg, "batch")

            new_fvp, new_ftvp, new_v_opt_st = networks.flat_adam_step(
                fvp, fvg, v_opt_st, v_opt.learning_rate, v_opt.b1, v_opt.b2, v_opt.eps,
                target_flat_params=ftvp, tau=tau,
            )
            new_fpp, new_p_opt_st = networks.flat_adam_step(
                fpp, fpg, p_opt_st, p_opt.learning_rate, p_opt.b1, p_opt.b2, p_opt.eps,
            )
            return (new_fvp, new_ftvp, new_v_opt_st, new_fpp, new_p_opt_st, key), {
                "policy_loss": p_loss_val,
                "value_loss": v_loss_val,
            }

        return _core

    def _finish_flat(ts, new_fpp, new_fvp, new_ftvp, un_p, un_v, p_opt_st, v_opt_st, num_steps):
        return ts.replace(
            params=params_cls(policy=un_p(new_fpp), value=un_v(new_fvp), target_value=un_v(new_ftvp)),
            value_optimizer_state=v_opt_st,
            rl_gradient_steps=ts.rl_gradient_steps + num_steps,
            **{p_opt_attr: p_opt_st},
        )

    def sgd_step(
        carry: tuple[Any, jax.Array],
        transitions: datatypes.RLTransition,
    ) -> tuple[tuple[Any, jax.Array], dict]:
        ts, key = carry
        if _can_flat(ts):
            fvp, un_v = flatten_util.ravel_pytree(ts.params.value)
            ftvp, _ = flatten_util.ravel_pytree(ts.params.target_value)
            fpp, un_p = flatten_util.ravel_pytree(ts.params.policy)
            (new_fvp, new_ftvp, v_opt_st, new_fpp, p_opt_st, key), metrics = _make_flat_core(un_v, un_p)(
                (fvp, ftvp, ts.value_optimizer_state, fpp, getattr(ts, p_opt_attr), key), transitions,
            )
            return (_finish_flat(ts, new_fpp, new_fvp, new_ftvp, un_p, un_v, p_opt_st, v_opt_st, 1), key), metrics

        key, key_value, key_policy = jax.random.split(key, 3)
        (v_loss_val, critic_obs_encodings), v_params, v_opt_st = value_update(
            ts.params.value, ts.params.policy, ts.params.target_value,
            transitions, key_value, optimizer_state=ts.value_optimizer_state,
        )
        p_loss_val, p_params, p_opt_st = policy_update(
            ts.params.policy, ts.params.value, transitions, key_policy,
            critic_obs_encodings, optimizer_state=getattr(ts, p_opt_attr),
        )
        new_tv = optax.incremental_update(v_params, ts.params.target_value, tau)
        ts = ts.replace(
            params=params_cls(policy=p_params, value=v_params, target_value=new_tv),
            value_optimizer_state=v_opt_st,
            rl_gradient_steps=ts.rl_gradient_steps + 1,
            **{p_opt_attr: p_opt_st},
        )
        return (ts, key), {"policy_loss": p_loss_val, "value_loss": v_loss_val}

    def _scan_sgd_steps(
        carry: tuple[Any, jax.Array],
        transitions: datatypes.RLTransition,
    ) -> tuple[tuple[Any, jax.Array], datatypes.Metrics]:
        ts, key = carry
        if not _can_flat(ts):
            return jax.lax.scan(sgd_step, carry, transitions)

        fvp, un_v = flatten_util.ravel_pytree(ts.params.value)
        ftvp, _ = flatten_util.ravel_pytree(ts.params.target_value)
        fpp, un_p = flatten_util.ravel_pytree(ts.params.policy)
        (new_fvp, new_ftvp, v_opt_st, new_fpp, p_opt_st, key), metrics = jax.lax.scan(
            _make_flat_core(un_v, un_p),
            (fvp, ftvp, ts.value_optimizer_state, fpp, getattr(ts, p_opt_attr), key),
            transitions,
        )
        num_steps = jax.tree.leaves(transitions)[0].shape[0]
        return (_finish_flat(ts, new_fpp, new_fvp, new_ftvp, un_p, un_v, p_opt_st, v_opt_st, num_steps), key), metrics

    sgd_step._scan_sgd_steps = _scan_sgd_steps
    return sgd_step


def make_il_sgd_step(
    policy_loss: Callable,
    il_opt: Any,
    p_opt_attr: str,
    *,
    loss_has_key: bool,
) -> datatypes.LearningFunction:
    """Build imitation SGD step (and fused `_scan_sgd_steps`) shared by BC and BC-SAC."""
    policy_update = networks.gradient_update_fn(policy_loss, il_opt, pmap_axis_name="batch")

    def _can_flat(ts: Any) -> bool:
        return networks.can_use_flat_adam(il_opt, getattr(ts, p_opt_attr), ts.params.policy)

    def _make_flat_core(un_p):
        if loss_has_key:
            p_vg = jax.value_and_grad(lambda f_p, tr, kp: policy_loss(un_p(f_p), tr, kp))
        else:
            p_vg = jax.value_and_grad(lambda f_p, tr: policy_loss(un_p(f_p), tr))

        def _core(flat_carry, transitions):
            fpp, opt_st, key = flat_carry
            if loss_has_key:
                key, key_policy = jax.random.split(key, 2)
                loss_val, fpg = p_vg(fpp, transitions, key_policy)
            else:
                loss_val, fpg = p_vg(fpp, transitions)
            fpg = networks.flat_pmean(fpg, "batch")
            new_fpp, new_opt_st = networks.flat_adam_step(
                fpp, fpg, opt_st, il_opt.learning_rate, il_opt.b1, il_opt.b2, il_opt.eps,
            )
            return (new_fpp, new_opt_st, key), {"imitation_loss": loss_val}

        return _core

    def _finish(ts, new_policy, opt_st, num_steps):
        return ts.replace(
            params=ts.params.replace(policy=new_policy),
            il_gradient_steps=ts.il_gradient_steps + num_steps,
            **{p_opt_attr: opt_st},
        )

    def sgd_step(
        carry: tuple[Any, jax.Array],
        transitions: datatypes.RLTransition,
    ) -> tuple[tuple[Any, jax.Array], dict]:
        ts, key = carry
        if _can_flat(ts):
            fpp, un_p = flatten_util.ravel_pytree(ts.params.policy)
            (new_fpp, opt_st, key), metrics = _make_flat_core(un_p)((fpp, getattr(ts, p_opt_attr), key), transitions)
            return (_finish(ts, un_p(new_fpp), opt_st, 1), key), metrics

        if loss_has_key:
            key, key_policy = jax.random.split(key, 2)
            loss_val, policy_params, opt_st = policy_update(
                ts.params.policy, transitions, key_policy, optimizer_state=getattr(ts, p_opt_attr),
            )
        else:
            loss_val, policy_params, opt_st = policy_update(
                ts.params.policy, transitions, optimizer_state=getattr(ts, p_opt_attr),
            )
        return (_finish(ts, policy_params, opt_st, 1), key), {"imitation_loss": loss_val}

    def _scan_sgd_steps(
        carry: tuple[Any, jax.Array],
        transitions: datatypes.RLTransition,
    ) -> tuple[tuple[Any, jax.Array], datatypes.Metrics]:
        ts, key = carry
        if not _can_flat(ts):
            return jax.lax.scan(sgd_step, carry, transitions)

        fpp, un_p = flatten_util.ravel_pytree(ts.params.policy)
        (new_fpp, opt_st, key), metrics = jax.lax.scan(
            _make_flat_core(un_p), (fpp, getattr(ts, p_opt_attr), key), transitions,
        )
        num_steps = jax.tree.leaves(transitions)[0].shape[0]
        return (_finish(ts, un_p(new_fpp), opt_st, num_steps), key), metrics

    sgd_step._scan_sgd_steps = _scan_sgd_steps
    return sgd_step


def make_replay_buffer(
    buffer_size: int,
    batch_size: int,
    grad_updates_per_step: int,
    num_envs: int,
    num_devices: int,
    observation_size: int,
    action_size: int,
) -> ReplayBuffer:
    """Create the standard off-policy ReplayBuffer shared by BC, SAC, and BC-SAC."""
    return ReplayBuffer(
        buffer_size=buffer_size // num_devices,
        batch_size=batch_size * grad_updates_per_step // num_devices,
        samples_size=num_envs,
        dummy_data_sample=datatypes.RLPartialTransition(
            observation=jnp.zeros((observation_size,)),
            action=jnp.zeros((action_size,)),
            reward=0.0,
            flag=0,
            done=0,
        ),
    )


def make_unroll_and_eval(
    pipeline_mod: Any,
    inference_mod: Any,
    env: Any,
    policy_fn: Callable,
    step_fn: Callable,
    unroll_length: int,
    scenario_length: int,
    num_scenario_per_eval: int,
    num_devices: int,
    eval_step_fn: Callable | None = None,
) -> tuple[Callable, Callable]:
    """Build unroll_fn and compiled run_evaluation shared across trainers."""
    unroll_fn = partial(inference_mod.generate_unroll, unroll_length=unroll_length, env=env, step_fn=step_fn)
    run_evaluation = partial(
        pipeline_mod.run_evaluation,
        env=env,
        policy_fn=policy_fn,
        step_fn=eval_step_fn if eval_step_fn is not None else step_fn,
        scan_length=scenario_length * num_scenario_per_eval,
    )
    return unroll_fn, pmap.compile_data_parallel(run_evaluation, axis_name="batch", num_devices=num_devices)


def run_training_loop(
    *,
    total_iters: int,
    total_timesteps: int,
    env_steps_per_iter: int,
    num_devices: int,
    rng: jax.Array,
    data_generator: Any,
    training_state: Any,
    train_step_fn: Callable[[int, Any, Any, jax.Array], tuple[Any, Any]],
    run_evaluation: Callable,
    eval_scenario: Any,
    grad_step_keys: tuple[str, ...],
    checkpoint_logdir: str,
    save_freq: int,
    eval_freq: int,
    log_freq: int,
    do_save: bool,
    do_evaluation: bool,
    disable_tqdm: bool,
    progress_fn: Callable,
    train_metric_filter: Callable[[str], bool] | None = None,
) -> None:
    """Execute the shared training epoch loop across BC, PPO, SAC, and BC-SAC trainers."""
    time_training = perf_counter()
    current_step = 0
    print("-> Ground Control to Major Tom...")
    for iter_idx in tqdm(
        range(total_iters), desc="Training", total=total_iters, dynamic_ncols=True, disable=disable_tqdm,
    ):
        rng, iter_key = jax.random.split(rng)
        iter_keys = jax.random.split(iter_key, num_devices)

        t = perf_counter()
        batch_scenarios = next(data_generator)
        epoch_data_time = perf_counter() - t

        t = perf_counter()
        training_state, training_metrics = train_step_fn(iter_idx, batch_scenarios, training_state, iter_keys)
        jax.block_until_ready(training_metrics)
        epoch_training_time = perf_counter() - t

        t = perf_counter()
        training_metrics = _metrics.collect(jax.device_get(pmap.flatten_tree(training_metrics)), "ep_len_mean")
        current_step = int(pmap.unpmap(training_state.env_steps))
        metrics = {
            "runtime/sps": int(env_steps_per_iter / epoch_training_time),
            **{
                k: v
                for k, v in training_metrics.items()
                if train_metric_filter is None or train_metric_filter(k)
            },
        }
        if do_save and not iter_idx % save_freq:
            train_utils.save_params(
                os.path.join(checkpoint_logdir, f"model_{current_step}.safetensors"),
                pmap.unpmap(training_state.params),
            )
        epoch_log_time = perf_counter() - t

        t = perf_counter()
        if do_evaluation and not iter_idx % eval_freq:
            with _mode.compute_dtype("float32"):
                eval_metrics = run_evaluation(eval_scenario, training_state)
            jax.block_until_ready(eval_metrics)
            eval_metrics = _metrics.collect(pmap.flatten_tree(eval_metrics), "ep_len_mean")
            progress_fn(current_step, eval_metrics)
        epoch_eval_time = perf_counter() - t

        if not iter_idx % log_freq:
            metrics["runtime/data_time"] = epoch_data_time
            metrics["runtime/training_time"] = epoch_training_time
            metrics["runtime/log_time"] = epoch_log_time
            metrics["runtime/eval_time"] = epoch_eval_time
            metrics["runtime/iter_time"] = epoch_data_time + epoch_training_time + epoch_log_time + epoch_eval_time
            metrics["runtime/wall_time"] = perf_counter() - time_training
            for gs_key in grad_step_keys:
                metrics[f"train/{gs_key}"] = int(pmap.unpmap(getattr(training_state, gs_key)))
            metrics["train/env_steps"] = current_step
            progress_fn(current_step, metrics, total_timesteps)
            if disable_tqdm:
                print(f"-> Step {current_step}/{total_timesteps} - {(current_step / total_timesteps) * 100:.2f}%")

    print(f"-> Training took {perf_counter() - time_training:.2f}s")
    assert current_step >= total_timesteps
    if checkpoint_logdir:
        train_utils.save_params(
            os.path.join(checkpoint_logdir, "model_final.safetensors"),
            pmap.unpmap(training_state.params),
        )
    pmap.assert_is_replicated(training_state)
    pmap.synchronize_hosts()
