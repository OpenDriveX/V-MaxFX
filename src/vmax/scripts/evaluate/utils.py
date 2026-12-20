# Copyright 2025 Valeo.


"""Utility functions for evaluation script."""

import inspect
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
from waymax import datatypes as wm_datatypes
from waymax import dynamics

from vmax.agents import pipeline
from vmax.agents.pipeline import inference as _inference
from vmax.agents.rule_based import idm as _idm
from vmax.agents.rule_based import pdm as _pdm
from vmax.scripts.evaluate.reporting import (
    _check_episode_success,
    _process_metric,
    append_episode_metrics,
    plot_scene,
    write_generator_result,
    write_video,
)
from vmax.simulator import make_env_for_evaluation, wrappers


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
    "run_scenarios_batched",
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


def run_scenarios_batched(scenarios, rng_keys: jax.Array, env, step_fn: partial):
    """Run a batch of ``(B, 1)`` scenarios in-place without ``vmap(while_loop)`` trajectory copies.

    Hoists static ``SimulatorState`` buffers out of the ``while_loop`` carry and
    updates ``sim_trajectory`` in-place while freezing ``steps``, ``done``, and
    ``episode_metrics`` for already-terminated scenarios. Produces 0-ULP
    bit-identical ``(episode_metrics, steps)`` to ``jax.vmap(run_scenario_jit)``.
    """
    batch_size = scenarios.shape[0]
    sc = jax.tree.map(lambda x: x[:, 0], scenarios)
    # Match exact per-scenario key splitting of vmap(run_scenario_jit).
    splits = jax.vmap(lambda k: jax.random.split(k, 2))(rng_keys)
    rng_carry = splits[:, 0]
    reset_keys = jax.vmap(lambda k: jax.random.split(k, 1)[0])(splits[:, 1])
    tr0 = env.reset(sc, reset_keys)

    # Hoist immutable per-scenario buffers out of the while_loop carry.
    static_rg = tr0.state.roadgraph_points
    static_log_traj = tr0.state.log_trajectory
    static_log_tl = tr0.state.log_traffic_light
    static_obj_meta = tr0.state.object_metadata
    static_sdc_paths = tr0.state.sdc_paths
    max_t = tr0.state.sim_trajectory.x.shape[-1] - 1

    need_obs = step_fn.func in (_inference.policy_step, _inference.idm_step, _inference.pdm_step)
    need_rng = step_fn.func in (_inference.policy_step, _inference.random_step)
    init_obs = tr0.observation if need_obs else jnp.zeros((), dtype=jnp.float32)

    episode_metrics = {key: jnp.full((batch_size, 80), -2.0, dtype=jnp.float32) for key in tr0.metrics}
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)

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
        tr_next = env.step(tr_in, actions)

        # Avoid full (B, N, 91) sim_trajectory jnp.where copy; clamp timestep for done envs.
        n_done = jnp.logical_or(c_done, tr_next.done)
        n_ts = jnp.where(n_done, jnp.minimum(c_ts, max_t - 1), tr_next.state.timestep)
        n_steps = jnp.where(active, tr_next.info["steps"], c_steps)
        n_rew = jnp.where(active, tr_next.info["rewards"], c_rew)
        n_obs = tr_next.observation if need_obs else c_obs

        step_idx = jnp.minimum(c_steps, 79)
        n_ep = {}
        for key, value in tr_next.metrics.items():
            old_val = c_ep[key][b_idx, step_idx]
            n_ep[key] = c_ep[key].at[b_idx, step_idx].set(jnp.where(active, value, old_val))

        return (tr_next.state.sim_trajectory, n_ts, n_obs, n_steps, n_rew, n_done, next_rng, n_ep)

    _, _, _, final_steps, _, _, _, final_ep = jax.lax.while_loop(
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

