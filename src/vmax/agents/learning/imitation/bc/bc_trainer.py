# Copyright 2025 Valeo.

"""Trainer for Behavioral Cloning (BC) algorithm."""

from __future__ import annotations

import typing
from collections.abc import Callable
from functools import partial

import jax

from vmax.agents import datatypes, pipeline
from vmax.agents.learning._common import make_replay_buffer, make_unroll_and_eval, run_training_loop
from vmax.agents.learning.imitation import bc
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
    save_freq: int,
    eval_freq: int,
    buffer_size: int,
    batch_size: int,
    learning_rate: float,
    loss_type: str,
    grad_updates_per_step: int,
    unroll_length: int,
    network_config: dict,
    progress_fn: Callable[[int, datatypes.Metrics], None] = lambda *args: None,
    checkpoint_logdir: str = "",
    disable_tqdm: bool = False,
) -> None:
    """Train a Behavioral Cloning (BC) model.

    Args:
        env: Environment object.
        data_generator: Iterator that yields simulator states.
        eval_scenario: Scenario used for evaluation.
        num_scenario_per_eval: Number of evaluation scenarios.
        total_timesteps: Total number of timesteps for training.
        num_envs: Number of parallel environments.
        num_episode_per_epoch: Number of episodes per epoch.
        scenario_length: Length of each scenario.
        log_freq: Frequency for logging metrics.
        seed: Random seed for reproducibility.
        learning_start: Timestep to begin learning.
        save_freq: Frequency of saving model checkpoints.
        eval_freq: Frequency of evaluation.
        buffer_size: Capacity of the replay buffer.
        batch_size: Batch size for training.
        learning_rate: Learning rate for updating the model.
        loss_type: Identifier for the loss function.
        grad_updates_per_step: Number of gradient updates per step.
        unroll_length: Unroll length for each training iteration.
        network_config: Configuration dictionary for the model network.
        progress_fn: Callback function for reporting progress.
        checkpoint_logdir: Directory path for storing checkpoints.
        disable_tqdm: Flag to disable tqdm progress bar.

    """
    print(" BC ".center(40, "="))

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
    network, training_state, policy_fn = bc.initialize(
        action_size,
        observation_size,
        env,
        learning_rate,
        network_config,
        num_devices,
        network_key,
    )
    learning_fn = bc.make_sgd_step(network, loss_type)
    step_fn = partial(inference.expert_step, use_partial_transition=True)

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
        eval_step_fn=partial(inference.policy_step, use_partial_transition=True),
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
    run_training = pmap.compile_data_parallel(
        run_training,
        axis_name="batch",
        donate_argnums=(1, 2),
        num_devices=num_devices,
    )

    rng, rb_key = jax.random.split(rng)
    buffer_state = jax.pmap(replay_buffer.init)(jax.random.split(rb_key, num_devices))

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
        grad_step_keys=("il_gradient_steps",),
        checkpoint_logdir=checkpoint_logdir,
        save_freq=save_freq,
        eval_freq=eval_freq,
        log_freq=log_freq,
        do_save=do_save,
        do_evaluation=do_evaluation,
        disable_tqdm=disable_tqdm,
        progress_fn=progress_fn,
        train_metric_filter=lambda name: "train/" in name or "learning" in name,
    )
