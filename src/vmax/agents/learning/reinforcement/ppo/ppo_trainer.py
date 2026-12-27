# Copyright 2025 Valeo.


"""Proximal Policy Optimization (PPO) trainer."""

from __future__ import annotations

import typing
from collections.abc import Callable
from functools import partial

import jax

from vmax.agents import datatypes, pipeline
from vmax.agents.learning._common import make_unroll_and_eval, run_training_loop
from vmax.agents.learning.reinforcement import ppo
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
    value_coef: float,
    entropy_coef: float,
    discount: float,
    gae_lambda: float,
    eps_clip: float,
    normalize_advantages: bool,
    save_freq: int,
    eval_freq: int,
    learning_rate: float,
    grad_updates_per_step: int,
    batch_size: int,
    unroll_length: int,
    num_minibatches: int,
    network_config: dict,
    progress_fn: Callable[[int, datatypes.Metrics], None] = lambda *args: None,
    checkpoint_logdir: str = "",
    disable_tqdm: bool = False,
) -> None:
    """Train a PPO agent.

    Args:
        env: An instance of the planning environment.
        data_generator: Iterator yielding simulator state samples.
        eval_scenario: Simulator state used for evaluation.
        num_scenario_per_eval: Number of evaluation scenarios.
        total_timesteps: Total training timesteps.
        num_envs: Number of parallel environments.
        num_episode_per_epoch: Episodes per epoch.
        scenario_length: Number of steps per scenario.
        log_freq: Frequency of logging.
        seed: Random seed.
        value_coef: Coefficient for value loss.
        entropy_coef: Coefficient for entropy loss.
        discount: Discount factor.
        gae_lambda: Lambda for Generalized Advantage Estimation.
        eps_clip: PPO clipping parameter.
        normalize_advantages: Flag for normalizing advantages.
        save_freq: Frequency to save model checkpoints.
        eval_freq: Evaluation frequency.
        learning_rate: Learning rate for optimizers.
        grad_updates_per_step: Gradient update iterations per step.
        batch_size: Batch size.
        unroll_length: Unroll length for trajectory generation.
        num_minibatches: Number of minibatches.
        network_config: Dictionary for network configurations.
        progress_fn: Callback function for reporting progress.
        checkpoint_logdir: Directory path for saving checkpoints.
        disable_tqdm: Flag to disable tqdm progress bar.

    """
    print(" PPO ".center(40, "="))

    rng = jax.random.PRNGKey(seed)
    num_devices = jax.local_device_count()

    if (batch_size * num_minibatches) % num_envs != 0:
        raise ValueError(
            f"batch_size * num_minibatches ({batch_size * num_minibatches}) must be divisible by num_envs ({num_envs})",
        )

    do_save = save_freq >= 1 and bool(checkpoint_logdir)
    do_evaluation = eval_freq >= 1

    env_step_per_training_step = batch_size * unroll_length * num_minibatches
    total_iters = (total_timesteps // env_step_per_training_step) + 1

    observation_size = env.observation_spec()
    action_size = env.action_spec().data.shape[0]

    rng, network_key = jax.random.split(rng)

    print("-> Initializing networks...")
    network, training_state, policy_fn = ppo.initialize(
        action_size,
        observation_size,
        env,
        learning_rate,
        network_config,
        num_devices,
        network_key,
    )
    learning_fn = ppo.make_sgd_step(
        network,
        num_minibatches,
        gae_lambda,
        discount,
        eps_clip,
        value_coef,
        entropy_coef,
        normalize_advantages,
    )
    step_fn = partial(inference.policy_step, extra_fields=("truncation", "steps", "rewards"))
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
        pipeline.run_training_on_policy,
        env=env,
        learning_fn=learning_fn,
        policy_fn=policy_fn,
        unroll_fn=unroll_fn,
        scan_length=batch_size * num_minibatches // num_envs,
        grad_updates_per_step=grad_updates_per_step,
    )
    run_training = pmap.compile_data_parallel(
        run_training,
        axis_name="batch",
        donate_argnums=(1,),
        num_devices=num_devices,
    )

    run_training_loop(
        total_iters=total_iters,
        total_timesteps=total_timesteps,
        env_steps_per_iter=env_step_per_training_step,
        num_devices=num_devices,
        rng=rng,
        data_generator=data_generator,
        training_state=training_state,
        train_step_fn=lambda _iter_idx, batch_scenarios, ts, iter_keys: run_training(batch_scenarios, ts, iter_keys),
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
