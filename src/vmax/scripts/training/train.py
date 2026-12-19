# Copyright 2025 Valeo.


"""Script to run the training process."""

import os


os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


import logging
import sys
from functools import partial

import hydra
from omegaconf import DictConfig, OmegaConf
from waymax import dynamics

from vmax import PATH_TO_APP, simulator
from vmax.agents import learning
from vmax.scripts.training import train_utils


logger = logging.getLogger(__name__)
OmegaConf.register_new_resolver("output_dir", train_utils.resolve_output_dir)


@hydra.main(version_base=None, config_name="base_config", config_path=PATH_TO_APP + "/config")
def run(cfg: DictConfig) -> None:
    """Run the training process with the provided configuration.

    Args:
        cfg: Configuration for the training process.

    """
    config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)

    train_utils.apply_xla_flags(config)
    # Probe hardware & resolve 'auto' ceilings BEFORE JAX initializes devices
    # and triggers XLA's GPU VRAM preallocation.
    env_config, run_config = train_utils.build_config_dicts(config)
    local_devices = train_utils.get_and_print_device_info()

    # Respect hardware-adaptive / manual 'distributed' while always delivering
    # the leading (num_devices, ...) axis expected by pmap.compile_data_parallel.
    requested_distributed = bool(env_config.get("distributed", False))
    use_distributed = requested_distributed or (local_devices > 1)
    if local_devices > 1 and not requested_distributed:
        logger.warning(
            "Overriding distributed=False to True because %d local JAX devices are visible "
            "(required by pmap.compile_data_parallel axis-0 sharding); "
            "set CUDA_VISIBLE_DEVICES to a single GPU for single-device training.",
            local_devices,
        )
    env_config["distributed"] = use_distributed
    resolved_config = {
        **config,
        "num_envs": env_config["num_envs"],
        "num_scenario_per_eval": env_config["num_scenario_per_eval"],
        "num_workers": env_config["num_workers"],
        "prefetch_size": env_config["prefetch_size"],
        "distributed": use_distributed,
    }
    train_utils.print_hyperparameters(resolved_config)
    train_batch_dims = (
        (env_config["num_envs"], env_config["num_episode_per_epoch"])
        if use_distributed
        else (1, env_config["num_envs"], env_config["num_episode_per_epoch"])
    )

    # (num_devices, num_envs, num_episode_per_epoch)
    data_generator = simulator.make_data_generator(
        path=env_config["path_dataset"],
        max_num_objects=env_config["max_num_objects"],
        include_sdc_paths=env_config["sdc_paths_from_data"],
        batch_dims=train_batch_dims,
        seed=env_config["seed"],
        distributed=use_distributed,
        num_workers=env_config.get("num_workers"),
        prefetch_size=env_config.get("prefetch_size"),
    )

    if config["eval_freq"] > 0:
        n_eval = env_config["num_scenario_per_eval"]
        eval_inner_dims = (8, n_eval // 8) if n_eval >= 8 and n_eval % 8 == 0 else (1, n_eval)
        eval_batch_dims = eval_inner_dims if use_distributed else (1, *eval_inner_dims)
        eval_data_generator = simulator.make_data_generator(
            path=env_config["path_dataset_eval"],
            max_num_objects=env_config["max_num_objects"],
            include_sdc_paths=env_config["sdc_paths_from_data"],
            batch_dims=eval_batch_dims,
            seed=69,
            distributed=use_distributed,
            num_workers=env_config.get("num_workers"),
            prefetch_size=env_config.get("prefetch_size"),
        )
        eval_scenario = next(eval_data_generator)
        del eval_data_generator
    else:
        eval_scenario = None

    env = simulator.make_env_for_training(
        max_num_objects=env_config["max_num_objects"],
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=env_config["sdc_paths_from_data"],
        observation_type=env_config["observation_type"],
        observation_config=env_config["observation_config"],
        reward_type=env_config["reward_type"],
        reward_config=env_config["reward_config"],
        termination_keys=env_config["termination_keys"],
    )

    absolute_run_path = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    relative_run_path = "/".join(absolute_run_path.split("/")[-2:])

    model_path = os.path.join(relative_run_path, "model")
    os.makedirs(model_path, exist_ok=True)

    writer = train_utils.setup_tracker(relative_run_path, config=resolved_config)
    progress = partial(train_utils.log_metrics, writer=writer)

    ## TRAINING
    train_fn = learning.get_train_fn(config["algorithm"]["name"])

    try:
        train_fn(
            env=env,
            data_generator=data_generator,
            eval_scenario=eval_scenario,
            **run_config,
            progress_fn=progress,
            checkpoint_logdir=model_path,
            disable_tqdm=not sys.stdout.isatty(),
        )
    finally:
        writer.finish()


if __name__ == "__main__":
    run()
