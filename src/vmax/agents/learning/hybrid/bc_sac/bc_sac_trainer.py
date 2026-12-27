# Copyright 2025 Valeo.


"""Trainer for BC-SAC algorithm."""

from __future__ import annotations

import typing
from collections.abc import Callable
from functools import partial

import jax

from vmax.agents import datatypes, pipeline
from vmax.agents.learning._common import make_replay_buffer, make_unroll_and_eval, run_training_loop
from vmax.agents.learning.hybrid import bc_sac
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
    imitation_frequency: int,
    imitation_unroll_length: int,
    loss_type: str,
    save_freq: int,
    eval_freq: int,
    buffer_size: int,
    batch_size: int,
    rl_learning_rate: float,
    imitation_learning_rate: float,
    grad_updates_per_step: int,
    unroll_length: int,
    network_config: dict,
    progress_fn: Callable[[int, datatypes.Metrics], None] = lambda *args: None,
    checkpoint_logdir: str = "",
    disable_tqdm: bool = False,
) -> None:
    """Train a BC-SAC model.

    Args:
        env: Environment object.
        data_generator: Iterator generating simulator states.
        eval_scenario: Scenario used for evaluation.
        num_scenario_per_eval: Number of scenarios used during evaluation.
        total_timesteps: Total timesteps to run training.
        num_envs: Number of parallel environments.
        num_episode_per_epoch: Number of episodes per training epoch.
        scenario_length: Length of each scenario.
        log_freq: Frequency of logging metrics.
        seed: Random seed for reproducibility.
        learning_start: Timestep to start learning.
        alpha: Entropy regularization coefficient.
        discount: Discount factor.
        tau: Soft update coefficient.
        imitation_frequency: Frequency for switching training mode to imitation.
        imitation_unroll_length: Unroll length for imitation steps.
        loss_type: Loss function identifier.
        save_freq: Frequency for saving model checkpoints.
        eval_freq: Frequency for performing evaluation.
        buffer_size: Replay buffer capacity.
        batch_size: Batch size for training.
        rl_learning_rate: Learning rate for reinforcement learning.
        imitation_learning_rate: Learning rate for imitation learning.
        grad_updates_per_step: Number of gradient updates per training step.
        unroll_length: Unroll length for training.
        network_config: Configuration dictionary for the network.
        progress_fn: Callback function for progress tracking.
        checkpoint_logdir: Directory path for saving checkpoints.
        disable_tqdm: Flag to disable tqdm progress bar.

    """
    print(" BC_SAC ".center(40, "="))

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
    network, training_state, policy_fn = bc_sac.initialize(
        action_size,
        observation_size,
        env,
        rl_learning_rate,
        imitation_learning_rate,
        network_config,
        num_devices,
        network_key,
    )
    rl_learning_fn = bc_sac.make_rl_sgd_step(network, alpha, discount, tau)
    imitation_learning_fn = bc_sac.make_imitation_sgd_step(network, loss_type)

    rl_step_fn = partial(inference.policy_step, use_partial_transition=True)
    imitation_step_fn = partial(inference.expert_step, use_partial_transition=True)

    rl_replay_buffer = make_replay_buffer(
        buffer_size, batch_size, grad_updates_per_step, num_envs, num_devices, observation_size, action_size,
    )
    imitation_replay_buffer = make_replay_buffer(
        buffer_size, batch_size, grad_updates_per_step, num_envs, num_devices, observation_size, action_size,
    )
    print("-> Initializing networks... Done.")

    rl_unroll_fn, run_evaluation = make_unroll_and_eval(
        pipeline,
        inference,
        env,
        policy_fn,
        rl_step_fn,
        unroll_length,
        scenario_length,
        num_scenario_per_eval,
        num_devices,
    )
    rl_run_training = partial(
        pipeline.run_training_off_policy,
        replay_buffer=rl_replay_buffer,
        env=env,
        learning_fn=rl_learning_fn,
        policy_fn=policy_fn,
        unroll_fn=rl_unroll_fn,
        grad_updates_per_step=grad_updates_per_step,
        scan_length=num_steps // unroll_length,
    )
    imitation_unroll_fn = partial(
        inference.generate_unroll,
        unroll_length=imitation_unroll_length,
        env=env,
        step_fn=imitation_step_fn,
    )
    imitation_run_training = partial(
        pipeline.run_training_off_policy,
        replay_buffer=imitation_replay_buffer,
        env=env,
        learning_fn=imitation_learning_fn,
        policy_fn=policy_fn,
        unroll_fn=imitation_unroll_fn,
        grad_updates_per_step=grad_updates_per_step,
        scan_length=num_steps // imitation_unroll_length,
    )

    rl_run_training = pmap.compile_data_parallel(
        rl_run_training,
        axis_name="batch",
        donate_argnums=(1, 2),
        num_devices=num_devices,
    )
    imitation_run_training = pmap.compile_data_parallel(
        imitation_run_training,
        axis_name="batch",
        donate_argnums=(1, 2),
        num_devices=num_devices,
    )

    print("-> Prefilling replay buffer...")
    def _prefill(buf, **kw):
        nonlocal rng
        fn = pmap.compile_data_parallel(
            partial(
                pipeline.prefill_replay_buffer,
                env=env,
                replay_buffer=buf,
                action_shape=(num_envs, action_size),
                learning_start=learning_start,
                **kw,
            ),
            axis_name="batch",
            num_devices=num_devices,
        )
        rng, rb_k, pf_k = jax.random.split(rng, 3)
        st = jax.pmap(buf.init)(jax.random.split(rb_k, num_devices))
        st = fn(next(data_generator), st, jax.random.split(pf_k, num_devices))
        jax.block_until_ready(st)
        return st

    rl_buffer_state = _prefill(rl_replay_buffer)
    imitation_buffer_state = _prefill(imitation_replay_buffer, step_fn=imitation_step_fn)
    print("-> Prefilling replay buffer... Done.")

    def _train_step(iter_idx, batch_scenarios, ts, iter_keys):
        nonlocal rl_buffer_state, imitation_buffer_state
        if not iter_idx % imitation_frequency:
            ts, imitation_buffer_state, m = imitation_run_training(
                batch_scenarios, ts, imitation_buffer_state, iter_keys,
            )
            return ts, m
        ts, rl_buffer_state, m = rl_run_training(batch_scenarios, ts, rl_buffer_state, iter_keys)
        return ts, m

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
        grad_step_keys=("rl_gradient_steps", "il_gradient_steps"),
        checkpoint_logdir=checkpoint_logdir,
        save_freq=save_freq,
        eval_freq=eval_freq,
        log_freq=log_freq,
        do_save=do_save,
        do_evaluation=do_evaluation,
        disable_tqdm=disable_tqdm,
        progress_fn=progress_fn,
    )
