# Copyright 2025 Valeo.


"""Factory functions for creating environments and data generators."""

import dataclasses
from collections.abc import Iterator
from typing import Any

from waymax import config as _config
from waymax import dataloader, datatypes, dynamics, env
from waymax import metrics as waymax_metrics

from vmax.simulator import constants, metrics, wrappers


def make_data_generator(
    path: str,
    max_num_objects: int = 128,
    include_sdc_paths: bool = True,
    seed: int | None = None,
    batch_dims: tuple | str = (),
    distributed: bool = False,
    repeat: int | None = None,
    num_workers: int | str | None = None,
    prefetch_size: int | str | None = None,
    data_format: Any = None,
    drop_remainder: bool = True,
    num_paths: int = constants.NUM_SDC_PATHS,
    num_points_per_path: int = constants.NUM_POINTS_PER_SDC_PATH,
) -> Iterator[datatypes.SimulatorState]:
    """Create a data generator for simulator states.

    Args:
        path: Path to the dataset.
        max_num_objects: Maximum number of objects.
        include_sdc_paths: Whether to include SDC paths.
        seed: Seed for shuffling.
        batch_dims: Batch dimensions (tuple of ints, or ``'auto'``).
        distributed: Whether to distribute the dataset.
        repeat: Number of repetitions (None for infinite).
        num_workers: TFRecord decode worker threads (int >= 1, ``'auto'``, or ``None``).
        prefetch_size: Background batch prefetch queue depth (int >= 1, ``'auto'``, or ``None``).
        data_format: Optional ``waymax.config.DataFormat`` override (defaults to ``AUTO`` when
            supported by ``waymaxFX``, else ``TFRECORD``).
        drop_remainder: Whether to drop trailing partial batches.

    Returns:
        A generator yielding simulator states.

    """
    resolved_fmt = data_format
    if resolved_fmt is None:
        detect_fn = getattr(dataloader, "detect_tfrecord_format", None)
        if detect_fn is not None:
            try:
                resolved_fmt = detect_fn(path)
            except Exception:
                resolved_fmt = _config.DataFormat.TFRECORD
        else:
            resolved_fmt = _config.DataFormat.TFRECORD
    elif isinstance(resolved_fmt, str):
        resolved_fmt = _config.DataFormat[resolved_fmt.upper()]
        if resolved_fmt == getattr(_config.DataFormat, "AUTO", None):
            detect_fn = getattr(dataloader, "detect_tfrecord_format", None)
            if detect_fn is not None:
                try:
                    resolved_fmt = detect_fn(path)
                except Exception:
                    resolved_fmt = _config.DataFormat.TFRECORD
            else:
                resolved_fmt = _config.DataFormat.TFRECORD
    return dataloader.simulator_state_generator(
        _config.DatasetConfig(
            path=path,
            data_format=resolved_fmt,
            max_num_objects=max_num_objects,
            batch_dims=batch_dims,
            distributed=distributed,
            shuffle_seed=seed,
            repeat=repeat,
            include_sdc_paths=include_sdc_paths,
            num_paths=num_paths,
            num_points_per_path=num_points_per_path,
            drop_remainder=drop_remainder,
            num_workers=num_workers,
            prefetch_size=prefetch_size,
        ),
    )


def make_eval_batch_generator(
    path: str,
    max_num_objects: int = 128,
    include_sdc_paths: bool = True,
    batch_dims: tuple | str = (),
    distributed: bool = False,
    repeat: int | None = 1,
    num_workers: int | str | None = "auto",
    prefetch_size: int | str | None = "auto",
    data_format: Any = None,
    pad_last_batch: bool = True,
    drop_remainder: bool = False,
    return_scenario_ids: bool = False,
    max_scenarios: int | None = None,
    num_paths: int = constants.NUM_SDC_PATHS,
    num_points_per_path: int = constants.NUM_POINTS_PER_SDC_PATH,
) -> Iterator[Any]:
    """Create a padded evaluation batch generator via ``waymax.dataloader.iter_scenario_batches``.

    Yields ``(SimulatorState, valid_count, scenario_ids)`` triples when ``waymaxFX`` exposes
    ``iter_scenario_batches`` (avoiding tail-batch drops and XLA recompilation on partial
    final batches), and gracefully falls back to ``make_data_generator`` otherwise.
    """
    iter_fn = getattr(dataloader, "iter_scenario_batches", None)
    if iter_fn is not None:
        resolved_fmt = data_format
        if resolved_fmt is None:
            resolved_fmt = getattr(_config.DataFormat, "AUTO", _config.DataFormat.TFRECORD)
        elif isinstance(resolved_fmt, str):
            resolved_fmt = _config.DataFormat[resolved_fmt.upper()]
        return iter_fn(
            path,
            batch_dims=batch_dims,
            data_format=resolved_fmt,
            max_num_objects=max_num_objects,
            include_sdc_paths=include_sdc_paths,
            num_paths=num_paths,
            num_points_per_path=num_points_per_path,
            pad_last_batch=pad_last_batch,
            drop_remainder=drop_remainder,
            return_scenario_ids=return_scenario_ids,
            max_scenarios=max_scenarios,
            num_workers=num_workers,
            prefetch_size=prefetch_size,
            repeat=repeat,
            distributed=distributed,
        )
    return make_data_generator(
        path=path,
        max_num_objects=max_num_objects,
        include_sdc_paths=include_sdc_paths,
        batch_dims=batch_dims,
        distributed=distributed,
        repeat=repeat,
        num_workers=num_workers,
        prefetch_size=prefetch_size,
        data_format=data_format,
        drop_remainder=drop_remainder,
        num_paths=num_paths,
        num_points_per_path=num_points_per_path,
    )


def make_env(
    max_num_objects: int = 128,
    dynamics_model: dynamics.DynamicsModel | None = None,
    observation_type: str = "gt",
    observation_config: dict | None = None,
    reward_type: str = "linear",
    reward_config: dict = {"offroad": -1, "overlap": -1},
    noisy_init: bool = False,
    precision_mode: str | None = None,
) -> env.PlanningAgentEnvironment:
    """Create a planning agent environment.

    Args:
        max_num_objects: Maximum number of objects.
        dynamics_model: Dynamics model to use.
        observation_type: Type of observation.
        observation_config: Configuration for observations.
        reward_type: Type of reward.
        reward_config: Configuration for rewards.
        noisy_init: Whether to add initialization noise.

    Returns:
        A PlanningAgentEnvironment instance.

    """
    # Standard Waymax metrics
    metrics_to_run = ["log_divergence", "overlap", "offroad"]
    # Add SDC Waymax metrics
    metrics_to_run += ["sdc_wrongway", "sdc_progression", "sdc_off_route"]
    # Add SDC V-Max metrics
    metrics_to_run += metrics._VMAX_METRICS_REGISTRY.keys()

    init_steps = 1 if noisy_init else 11

    # Register metrics
    registered = set(waymax_metrics.get_metric_names())
    for key in metrics._VMAX_METRICS_REGISTRY:
        if key not in registered:
            waymax_metrics.register_metric(key, metrics.get_metrics(key))

    env_config = _config.EnvironmentConfig(
        max_num_objects=max_num_objects,
        metrics=_config.MetricsConfig(metrics_to_run=metrics_to_run),
        init_steps=init_steps,
        precision_mode=precision_mode,
    )
    waymax_env = env.PlanningAgentEnvironment(dynamics_model, env_config)
    waymax_env = _add_observation_wrapper(waymax_env, observation_type, observation_config)
    waymax_env = _add_reward_wrapper(waymax_env, reward_type, reward_config)

    return waymax_env


def make_env_for_training(
    max_num_objects: int = 128,
    dynamics_model: dynamics.DynamicsModel | None = None,
    sdc_paths_from_data: bool = True,
    observation_type: str = "gt",
    observation_config: dict | None = None,
    reward_type: str = "linear",
    reward_config: dict = {"offroad": -1, "overlap": -1},
    termination_keys: list[str] = ("offroad", "overlap"),
    precision_mode: str | None = None,
) -> env.PlanningAgentEnvironment:
    """Create an environment configured for training.

    Args:
        max_num_objects: Maximum number of objects.
        dynamics_model: Dynamics model to use.
        sdc_paths_from_data: Whether to include SDC paths.
        observation_type: Type of observation.
        observation_config: Configuration for observations.
        reward_type: Type of reward.
        reward_config: Configuration for rewards.
        termination_keys: Termination keys.

    Returns:
        A PlanningAgentEnvironment instance configured for training.

    """
    waymax_env = make_env(
        max_num_objects=max_num_objects,
        dynamics_model=dynamics_model,
        observation_type=observation_type,
        observation_config=observation_config,
        reward_type=reward_type,
        reward_config=reward_config,
        precision_mode=precision_mode,
    )
    waymax_env = wrappers.BraxWrapper(waymax_env, termination_keys)
    if not sdc_paths_from_data:
        waymax_env = wrappers.SDCPathWrapper(waymax_env)
    waymax_env = wrappers.VmapWrapper(waymax_env)
    waymax_env = wrappers.AutoResetWrapper(waymax_env)

    return waymax_env


def make_env_for_evaluation(
    max_num_objects: int = 128,
    dynamics_model: dynamics.DynamicsModel | None = None,
    sdc_paths_from_data: bool = True,
    observation_type: str = "gt",
    observation_config: dict | None = None,
    reward_type: str = "",
    reward_config: dict = {"offroad": -1, "overlap": -1},
    termination_keys: list[str] = ("offroad", "overlap"),
    noisy_init: bool = False,
    precision_mode: str | None = None,
) -> env.PlanningAgentEnvironment:
    """Create an environment configured for evaluation.

    Args:
        max_num_objects: Maximum number of objects.
        dynamics_model: Dynamics model to use.
        sdc_paths_from_data: Whether to include SDC paths.
        observation_type: Type of observation.
        observation_config: Configuration for observations.
        reward_type: Type of reward.
        reward_config: Configuration for rewards.
        termination_keys: Termination keys.
        noisy_init: Whether to add initialization noise.

    Returns:
        A PlanningAgentEnvironment instance configured for evaluation.

    """
    waymax_env = make_env(
        max_num_objects=max_num_objects,
        dynamics_model=dynamics_model,
        observation_type=observation_type,
        observation_config=observation_config,
        reward_type=reward_type,
        reward_config=reward_config,
        noisy_init=noisy_init,
        precision_mode=precision_mode,
    )
    waymax_env = wrappers.BraxWrapper(waymax_env, termination_keys)
    if not sdc_paths_from_data:
        waymax_env = wrappers.SDCPathWrapper(waymax_env)
    if noisy_init:
        waymax_env = wrappers.NoisyInitWrapper(waymax_env)
    waymax_env = wrappers.VmapWrapper(waymax_env)

    return waymax_env


def make_multi_agent_env_for_evaluation(
    max_num_objects: int = 128,
    dynamics_model: dynamics.DynamicsModel | None = None,
    sdc_paths_from_data: bool = True,
    observation_type: str = "gt",
    observation_config: dict | None = None,
    reward_type: str = "linear",
    reward_config: dict = {"offroad": -1, "overlap": -1},
    termination_keys: list[str] = ("offroad", "overlap"),
    noisy_init: bool = False,
    precision_mode: str | None = None,
) -> env.PlanningAgentEnvironment:
    """Create a multi-agent evaluation environment with controllable objects.

    Args:
        max_num_objects: Maximum number of objects.
        dynamics_model: Dynamics model to use.
        sdc_paths_from_data: Whether to include SDC paths.
        observation_type: Type of observation.
        observation_config: Configuration for observations.
        reward_type: Type of reward.
        reward_config: Configuration for rewards.
        termination_keys: Termination keys.
        noisy_init: Whether to add initialization noise.

    Returns:
        A MultiAgentEnvironment instance configured for evaluation.

    """
    # Standard Waymax metrics
    metrics_to_run = ["log_divergence", "overlap", "offroad"]
    # Add SDC Waymax metrics
    metrics_to_run += ["sdc_wrongway", "sdc_progression", "sdc_off_route"]
    # Add SDC V-Max metrics
    metrics_to_run += metrics._VMAX_METRICS_REGISTRY.keys()

    # Register metrics
    registered = set(waymax_metrics.get_metric_names())
    for key in metrics._VMAX_METRICS_REGISTRY:
        if key not in registered:
            waymax_metrics.register_metric(key, metrics.get_metrics(key))

    init_steps = 1 if noisy_init else 11

    multi_agent_cls = getattr(env, "MultiAgentEnvironment", env.BaseEnvironment)
    waymax_env = multi_agent_cls(
        dynamics_model=dynamics_model,
        config=dataclasses.replace(
            _config.EnvironmentConfig(),
            max_num_objects=max_num_objects,
            metrics=_config.MetricsConfig(metrics_to_run=metrics_to_run),
            controlled_object=_config.ObjectType.VALID,
            init_steps=init_steps,
            precision_mode=precision_mode,
        ),
    )
    waymax_env = _add_observation_wrapper(waymax_env, observation_type, observation_config)
    waymax_env = _add_reward_wrapper(waymax_env, reward_type, reward_config)
    waymax_env = wrappers.MultiAgentBraxWrapper(waymax_env, termination_keys=termination_keys)

    if not sdc_paths_from_data:
        waymax_env = wrappers.SDCPathWrapper(waymax_env)
    if noisy_init:
        waymax_env = wrappers.NoisyInitWrapper(waymax_env)

    return waymax_env


def make_gym_env(
    max_num_objects: int = 128,
    dynamics_model: dynamics.DynamicsModel | None = None,
    observation_type: str = "gt",
    observation_config: dict | None = None,
    reward_type: str = "linear",
    reward_config: dict = {"offroad": -1, "overlap": -1},
    termination_keys: list[str] = ("offroad", "overlap"),
    data_generator: Any = None,
    precision_mode: str | None = None,
) -> env.PlanningAgentEnvironment:
    """Create an environment following the Gym interface.

    Args:
        max_num_objects: Maximum number of objects.
        dynamics_model: Dynamics model to use.
        observation_type: Type of observation.
        observation_config: Configuration for observations.
        reward_type: Type of reward.
        reward_config: Configuration for rewards.
        termination_keys: Termination keys.
        data_generator: Data generator to use.

    Returns:
        A PlanningAgentEnvironment instance configured for Gym.

    """
    if observation_config is None:
        observation_config = {}
    if reward_config is None:
        reward_config = {}

    # Standard Waymax metrics
    metrics_to_run = ["log_divergence", "overlap", "offroad"]
    # Add SDC Waymax metrics
    metrics_to_run += ["sdc_wrongway", "sdc_progression", "sdc_off_route"]
    # Add SDC V-Max metrics
    metrics_to_run += metrics._VMAX_METRICS_REGISTRY.keys()

    # Register V-Max metrics with Waymax so standalone make_gym_env works without a prior make_env call
    registered = set(waymax_metrics.get_metric_names())
    for key in metrics._VMAX_METRICS_REGISTRY:
        if key not in registered:
            waymax_metrics.register_metric(key, metrics.get_metrics(key))

    env_config = _config.EnvironmentConfig(
        max_num_objects=max_num_objects,
        metrics=_config.MetricsConfig(metrics_to_run=metrics_to_run),
        precision_mode=precision_mode,
    )

    waymax_env = env.PlanningAgentEnvironment(dynamics_model, env_config)
    waymax_env = _add_observation_wrapper(waymax_env, observation_type, observation_config)
    waymax_env = _add_reward_wrapper(waymax_env, reward_type, reward_config)
    waymax_env = wrappers.GymWrapper(waymax_env, data_generator, termination_keys)

    return waymax_env


def _add_observation_wrapper(
    env: env.PlanningAgentEnvironment,
    type: str | None,
    config: dict | None,
) -> env.PlanningAgentEnvironment:
    """Wrap the environment with the specified observation wrapper.

    Args:
        env: Environment to wrap.
        type: Observation type (``None`` or ``"none"`` leaves ``env`` unwrapped).
        config: Observation configuration.

    Returns:
        The wrapped environment.

    """
    if type is None or (isinstance(type, str) and type.strip().lower() == "none"):
        return env
    if config is None:
        return wrappers.ObservationWrapper(env, type)

    return wrappers.ObservationWrapper(env, type, **config)


def _add_reward_wrapper(
    env: env.PlanningAgentEnvironment,
    type: str,
    reward_config: dict,
) -> env.PlanningAgentEnvironment:
    """Wrap the environment with the specified reward wrapper.

    Args:
        env: Environment to wrap.
        type: Reward type.
        reward_config: Reward configuration.

    Returns:
        The wrapped environment.

    """
    if type == "linear":
        env = wrappers.RewardLinearWrapper(env, reward_config)
    elif type == "custom":
        env = wrappers.RewardCustomWrapper(env)

    return env
