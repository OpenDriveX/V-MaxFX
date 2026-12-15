# Copyright 2025 Valeo.


"""Utility functions for evaluation script."""

import io
import os
import pickle
import re
import sys
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import yaml
from waymax import dynamics

from vmax import mode as _mode
from vmax.agents import pipeline
from vmax.scripts.evaluate.reporting import (
    _check_episode_success,
    _process_metric,
    append_episode_metrics,
    plot_scene,
    write_generator_result,
    write_video,
)
from vmax.simulator import make_env_for_evaluation


_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

__all__ = [
    "_check_episode_success",
    "_process_metric",
    "append_episode_metrics",
    "get_algorithm_modules",
    "get_model_path",
    "load_model",
    "load_params",
    "load_yaml_config",
    "make_step_fn",
    "plot_scene",
    "run_scenario_jit",
    "run_scenario_render",
    "setup_evaluation",
    "write_generator_result",
    "write_video",
]


def run_scenario_jit(scenario, rng_key: jax.Array, step_fn, reset_fn):
    # Reset environment for the new scenario.
    rng_key, reset_keys = jax.random.split(rng_key)
    if scenario.shape != ():
        reset_keys = jax.random.split(reset_keys, scenario.shape[0])
    env_transition = reset_fn(scenario, reset_keys)

    episode_metrics = {}

    for key, value in env_transition.metrics.items():
        # Initialize episode metrics.
        episode_metrics[key] = jnp.full((80,), -2.0, dtype=jnp.float32)
        # episode_metrics[key] = episode_metrics[key].at[env_transition.info["steps"][0]].set(value[0])

    @_mode.mode_aware_jit
    def cond_fn(carry):
        env_transition, _, _ = carry
        return jnp.any(jnp.logical_not(env_transition.done))

    def body_fn(carry):
        env_transition, rng_key, episode_metrics = carry

        rng_key, step_key = jax.random.split(rng_key)
        env_transition, _ = step_fn(env_transition, key=step_key)

        # Collect episode metrics.
        for key, value in env_transition.metrics.items():
            episode_metrics[key] = episode_metrics[key].at[env_transition.info["steps"][0] - 1].set(value[0])

        return env_transition, rng_key, episode_metrics

    # Run the simulation loop
    env_transition, _, episode_metrics = jax.lax.while_loop(
        cond_fn,
        body_fn,
        (env_transition, rng_key, episode_metrics),
    )

    return episode_metrics, env_transition.info["steps"]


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
        model_name_clean = model_name.replace(".pkl", "")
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

    # Create policy function.
    make_policy = make_inference_fn(network)
    params = load_params(model_path)

    return make_policy(params.policy, deterministic=True)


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


def load_params(path: str) -> Any:
    """Load serialized parameters with optimized error handling."""
    try:
        with Path(path).open("rb") as fin:
            buf = fin.read()

        class ModuleCompatUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                # Map old module paths to new ones
                if module.startswith("vmax.learning.algorithms"):
                    new_module = module.replace("vmax.learning.algorithms.rl", "vmax.agents.learning.reinforcement")
                    print(f"Remapping: {module} -> {new_module}")
                    try:
                        # Try to import the new module path
                        __import__(new_module)
                        # Get the mapped class from the new module
                        return getattr(sys.modules[new_module], name)
                    except (ImportError, AttributeError) as e:
                        print(f"Error during remapping: {e}")

                # Default behavior for other modules
                return super().find_class(module, name)

        # Use our custom unpickler to load the parameters
        return ModuleCompatUnpickler(io.BytesIO(buf)).load()

    except Exception as e:
        print(f"Error loading parameters from {path}: {e}")
        raise


def get_model_path(model_path: str) -> tuple[str, str]:
    """Identify and return the latest model file path and its name with caching."""
    try:
        # Filter to get only files with .pkl extension
        pkl_files = [f for f in os.listdir(model_path) if f.endswith(".pkl")]

        if "model_final.pkl" in pkl_files:
            model_name = "model_final.pkl"
        else:
            # Sort files once with a more robust regex pattern
            sorted_files = sorted(
                pkl_files,
                key=lambda f: int(re.search(r"\d+", f).group()) if re.search(r"\d+", f) else 0,
            )
            model_name = sorted_files[-1] if sorted_files else None

        if model_name:
            print(f"-> Selecting latest weights: {model_name}")
            return model_path + model_name, model_name
        else:
            raise FileNotFoundError(f"No valid model files found in {model_path}")
    except Exception as e:
        print(f"Error finding model in {model_path}: {e}")
        raise

