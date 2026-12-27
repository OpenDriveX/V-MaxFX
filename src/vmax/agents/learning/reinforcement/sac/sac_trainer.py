# Copyright 2025 Valeo.


"""Soft Actor-Critic (SAC) trainer."""

from __future__ import annotations

import typing
from collections.abc import Callable
from functools import partial

import jax

from vmax.agents import datatypes, pipeline
from vmax.agents.learning._common import make_replay_buffer, make_unroll_and_eval, run_training_loop
from vmax.agents.learning.reinforcement import sac
from vmax.agents.pipeline import inference, pmap


if typing.TYPE_CHECKING:
    from waymax import datatypes as waymax_datatypes
    from waymax import env as waymax_env


def train(
    env: waymax_env.PlanningAgentEnvironment,
    data_generator: typing.Iterator[waymax_datatypes.SimulatorState],
    eval_scenario: waymax_datatypes.SimulatorState,
    num_scenario_per_eval: int,
    total_timesteps: int,
    num_envs: int,
    num_episode_per_epoch: int,
    scenario_length: int,
    log_freq: int,
    seed: int,
    learning_start: int,
    alpha: float,
    discount: float,
    tau: float,
    save_freq: int,
    eval_freq: int,
    buffer_size: int,
    batch_size: int,
    learning_rate: float,
    grad_updates_per_step: int,
    unroll_length: int,
    network_config: dict,
    progress_fn: Callable[[int, datatypes.Metrics], None] = lambda *args: None,
    checkpoint_logdir: str = "",
    disable_tqdm: bool = False,
) -> None:
    """Train a SAC agent.

    Args:
        env: An instance of the planning environment.
        data_generator: Iterator yielding simulator state samples.
        eval_scenario: The simulator state used for evaluation.
        num_scenario_per_eval: Number of evaluation scenarios.
        total_timesteps: Total training timesteps.
        num_envs: Number of parallel environments.
        num_episode_per_epoch: Episodes per epoch.
        scenario_length: Number of steps per scenario.
        log_freq: Logging frequency.
        seed: Random seed.
        learning_start: Timesteps before training starts.
        alpha: Entropy regularization coefficient.
        discount: Discount factor.
        tau: Target network update coefficient.
        save_freq: Checkpoint save frequency.
        eval_freq: Evaluation frequency.
        buffer_size: Replay buffer size.
        batch_size: Batch size.
        learning_rate: Learning rate.
        grad_updates_per_step: Gradient update iterations per step.
        unroll_length: Unroll length for generating transitions.
        network_config: Configuration dictionary for networks.
        progress_fn: Callback function for progress updates.
        checkpoint_logdir: Directory path for saving checkpoints.
        disable_tqdm: Flag to disable tqdm progress bar.

    """
    print(" SAC ".center(40, "="))

    rng = jax.random.PRNGKey(seed)
    num_devices = jax.local_device_count()

    if batch_size % num_devices != 0:
        raise ValueError(f"batch_size ({batch_size}) must be divisible by num_devices ({num_devices})")

    do_save = save_freq >= 1 and bool(checkpoint_logdir)
    do_evaluation = eval_freq >= 1

    num_steps = num_episode_per_epoch * scenario_length
    env_steps_per_iter = num_steps * num_envs
    total_iters = (total_timesteps // env_steps_per_iter) + 1

    observation_size = env.observation_spec()
    action_size = env.action_spec().data.shape[0]

    rng, network_key = jax.random.split(rng)

    print("-> Initializing networks...")
    network, training_state, policy_fn = sac.initialize(
        action_size,
        observation_size,
        env,
        learning_rate,
        network_config,
        num_devices,
        network_key,
    )
    learning_fn = sac.make_sgd_step(network, alpha, discount, tau)
    step_fn = partial(inference.policy_step, use_partial_transition=True)

    replay_buffer = make_replay_buffer(
        buffer_size, batch_size, grad_updates_per_step, num_envs, num_devices, observation_size, action_size,
    )
    print("-> Initializing networks... Done.")

    unroll_fn, run_evaluation = make_unroll_and_eval(
        pipeline,
        inference,
        env,
        policy_fn,
        step_fn,
        unroll_length,
        scenario_length,
        num_scenario_per_eval,
        num_devices,
    )
    run_training = partial(
        pipeline.run_training_off_policy,
        replay_buffer=replay_buffer,
        env=env,
        learning_fn=learning_fn,
        policy_fn=policy_fn,
        unroll_fn=unroll_fn,
        grad_updates_per_step=grad_updates_per_step,
        scan_length=num_steps // unroll_length,
    )
    prefill_replay_buffer = partial(
        pipeline.prefill_replay_buffer,
        env=env,
        replay_buffer=replay_buffer,
        action_shape=(num_envs, action_size),
        learning_start=learning_start,
    )

    run_training = pmap.compile_data_parallel(
        run_training,
        axis_name="batch",
        donate_argnums=(1, 2),
        num_devices=num_devices,
    )
    prefill_replay_buffer = pmap.compile_data_parallel(
        prefill_replay_buffer,
        axis_name="batch",
        num_devices=num_devices,
    )

    print("-> Prefilling replay buffer...")
    rng, rb_key, prefill_key = jax.random.split(rng, 3)
    buffer_state = jax.pmap(replay_buffer.init)(jax.random.split(rb_key, num_devices))
    buffer_state = prefill_replay_buffer(next(data_generator), buffer_state, jax.random.split(prefill_key, num_devices))
    jax.block_until_ready(buffer_state)
    print("-> Prefilling replay buffer... Done.")

    def _train_step(_iter_idx, batch_scenarios, ts, iter_keys):
        nonlocal buffer_state
        ts, buffer_state, training_metrics = run_training(batch_scenarios, ts, buffer_state, iter_keys)
        return ts, training_metrics

    run_training_loop(
        total_iters=total_iters,
        total_timesteps=total_timesteps,
        env_steps_per_iter=env_steps_per_iter,
        num_devices=num_devices,
        rng=rng,
        data_generator=data_generator,
        training_state=training_state,
        train_step_fn=_train_step,
        run_evaluation=run_evaluation,
        eval_scenario=eval_scenario,
        grad_step_keys=("rl_gradient_steps",),
        checkpoint_logdir=checkpoint_logdir,
        save_freq=save_freq,
        eval_freq=eval_freq,
        log_freq=log_freq,
        do_save=do_save,
        do_evaluation=do_evaluation,
        disable_tqdm=disable_tqdm,
        progress_fn=progress_fn,
    )
