# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Reproducible V-MaxFX evaluation rollout & multi-GPU SAC+Wayformer benchmark."""

from __future__ import annotations

import argparse
import json
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from waymax import config as wm_config
from waymax import dataloader as wm_dl
from waymax import datatypes as wm_dt
from waymax import dynamics as wm_dyn
from waymax.utils import test_utils

import vmax
from vmax.agents import datatypes as vmax_dt
from vmax.agents import pipeline as vmax_pipe
from vmax.agents.learning.reinforcement import sac
from vmax.agents.learning.replay_buffer import ReplayBuffer
from vmax.agents.pipeline import inference as vmax_inf
from vmax.simulator import make_env_for_evaluation, make_env_for_training


OBS_CFG = {
    "obs_past_num_steps": 5,
    "objects": {"features": ["waypoints", "velocity", "yaw", "size", "valid"], "num_closest_objects": 8},
    "roadgraphs": {
        "features": ["waypoints", "direction", "types", "valid"],
        "roadgraph_top_k": 200,
        "interval": 1,
        "max_meters": 50,
    },
    "traffic_lights": {"features": ["waypoints", "state", "valid"], "num_closest_traffic_lights": 5},
    "path_target": {"features": ["waypoints"], "num_points": 10, "points_gap": 5},
}
REW_CFG = {
    "offroad": -1.0,
    "overlap": -1.0,
    "comfort": 0.5,
    "below_ttc": -0.5,
    "red_light": -1.0,
    "overspeed": -0.5,
    "lane_deviation": -0.5,
    "progression": 0.2,
}


def _pad_paths_if_needed(state, min_points: int = 400):
    cur_pts = state.sdc_paths.x.shape[-1]
    if cur_pts >= min_points:
        return state
    pad_n = min_points - cur_pts

    def _pad(arr):
        if arr.ndim >= 2 and arr.shape[-1] == cur_pts and arr.shape[-2] == state.sdc_paths.x.shape[-2]:
            pw = [(0, 0)] * (arr.ndim - 1) + [(0, pad_n)]
            val = False if arr.dtype == jnp.bool_ else (-1 if jnp.issubdtype(arr.dtype, jnp.integer) else -1.0)
            return jnp.pad(arr, pw, constant_values=val)
        return arr

    return state.replace(sdc_paths=jax.tree.map(_pad, state.sdc_paths))


def bench_eval(
    data_path: str,
    batch_size: int,
    mode: str,
    num_paths: int = test_utils.ROUTE_NUM_PATHS,
    num_points_per_path: int = test_utils.ROUTE_NUM_POINTS_PER_PATH,
) -> dict:
    with vmax.precision_mode(mode):
        ds_cfg = wm_config.DatasetConfig(
            path=data_path,
            max_num_objects=128,
            max_num_rg_points=30000,
            include_sdc_paths=True,
            num_paths=num_paths,
            num_points_per_path=num_points_per_path,
            batch_dims=(batch_size,),
            repeat=None,
        )
        state0 = _pad_paths_if_needed(next(wm_dl.simulator_state_generator(ds_cfg)))
        eval_env = make_env_for_evaluation(
            max_num_objects=128,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec",
            observation_config=OBS_CFG,
            reward_type="linear",
            reward_config=REW_CFG,
            precision_mode=mode,
        )
        tr0 = jax.jit(eval_env.reset)(state0, jax.random.split(jax.random.PRNGKey(0), batch_size))
        act = wm_dt.Action(
            data=jnp.broadcast_to(jnp.array([0.2, 0.05], jnp.float32), (batch_size, 2)),
            valid=jnp.ones((batch_size, 1), jnp.bool_),
        )

        def rollout_80(tr_init):
            def body(tr, _):
                tr_next = eval_env.step(tr, act)
                return tr_next, tr_next.reward
            return jax.lax.scan(body, tr_init, None, length=80)

        fn = jax.jit(rollout_80)
        jax.block_until_ready(fn(tr0))
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            jax.block_until_ready(fn(tr0))
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = float(np.median(ts))
        return {
            "mode": mode,
            "eval_rollout_80_ms": med,
            "env_steps_per_s": (batch_size * 80) / (med / 1000.0),
        }


def bench_train_sac(
    data_path: str,
    dtype: str = "float32",
    n_envs_per_dev: int = 8,
    num_paths: int = test_utils.ROUTE_NUM_PATHS,
    num_points_per_path: int = test_utils.ROUTE_NUM_POINTS_PER_PATH,
) -> dict:
    num_devices = jax.local_device_count()
    with vmax.precision_mode("algo_exact"), vmax.compute_dtype(dtype):
        ds_cfg = wm_config.DatasetConfig(
            path=data_path,
            max_num_objects=128,
            max_num_rg_points=30000,
            include_sdc_paths=True,
            num_paths=num_paths,
            num_points_per_path=num_points_per_path,
            batch_dims=(n_envs_per_dev, 2),
            distributed=True,
            repeat=None,
        )
        s_train = _pad_paths_if_needed(next(wm_dl.simulator_state_generator(ds_cfg)))
        train_env = make_env_for_training(
            max_num_objects=128,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec",
            observation_config=OBS_CFG,
            reward_type="linear",
            reward_config=REW_CFG,
        )
        net_cfg = {
            "encoder": {
                "type": "wayformer",
                "embedding_layer_sizes": [128, 128],
                "embedding_activation": "relu",
                "attention_depth": 2,
                "dk": 64,
                "num_latents": 32,
                "latent_num_heads": 4,
                "latent_head_features": 32,
                "ff_mult": 2,
                "attn_dropout": 0.0,
                "ff_dropout": 0.0,
                "fusion_type": "late",
            },
            "unflatten_config": OBS_CFG,
            "action_distribution": "gaussian",
            "policy": {
                "type": "mlp",
                "layer_sizes": [128, 128],
                "activation": "relu",
                "final_activation": None,
                "num_networks": 1,
                "shared_encoder": False,
            },
            "value": {
                "type": "mlp",
                "layer_sizes": [128, 128],
                "activation": "relu",
                "final_activation": None,
                "num_networks": 2,
                "shared_encoder": False,
            },
        }
        rng = jax.random.PRNGKey(0)
        obs_size = train_env.observation_spec()
        act_size = train_env.action_spec().data.shape[0]
        net, ts, pol_fn = sac.initialize(act_size, obs_size, train_env, 3e-4, net_cfg, num_devices, rng)
        learn_fn = sac.make_sgd_step(net, 0.2, 0.99, 0.005)
        step_fn = partial(vmax_inf.policy_step, use_partial_transition=True)
        rb = ReplayBuffer(
            buffer_size=4096,
            batch_size=64 * 4,
            samples_size=n_envs_per_dev,
            dummy_data_sample=vmax_dt.RLPartialTransition(
                observation=jnp.zeros((obs_size,)),
                action=jnp.zeros((act_size,)),
                reward=0.0,
                flag=0,
                done=0,
            ),
        )
        bs = jax.pmap(rb.init)(jax.random.split(rng, num_devices))
        prefill = jax.pmap(
            partial(
                vmax_pipe.prefill_replay_buffer,
                env=train_env,
                replay_buffer=rb,
                action_shape=(n_envs_per_dev, act_size),
                learning_start=16,
            ),
            axis_name="batch",
        )
        bs = prefill(s_train, bs, jax.random.split(rng, num_devices))
        unroll_fn = partial(vmax_inf.generate_unroll, unroll_length=4, env=train_env, step_fn=step_fn)
        run_train = jax.pmap(
            partial(
                vmax_pipe.run_training_off_policy,
                replay_buffer=rb,
                env=train_env,
                learning_fn=learn_fn,
                policy_fn=pol_fn,
                unroll_fn=unroll_fn,
                grad_updates_per_step=4,
                scan_length=4,
            ),
            axis_name="batch",
            donate_argnums=(1, 2),
        )
        keys = jax.random.split(rng, num_devices)
        ts, bs, m = run_train(s_train, ts, bs, keys)
        jax.block_until_ready(m)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            ts, bs, m = run_train(s_train, ts, bs, keys)
            jax.block_until_ready(m)
            times.append((time.perf_counter() - t0) * 1000.0)
        med = float(np.median(times))
        env_steps = num_devices * n_envs_per_dev * 4 * 4
        return {
            "num_devices": num_devices,
            "compute_dtype": dtype,
            "median_ms": med,
            "env_steps_per_s": env_steps / (med / 1000.0),
            "sgd_updates_per_s": (num_devices * 4 * 4) / (med / 1000.0),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=test_utils.ROUTE_DATA_PATH)
    parser.add_argument("--mode", choices=["eval", "train"], default="eval")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--num-paths", type=int, default=test_utils.ROUTE_NUM_PATHS)
    parser.add_argument("--num-points-per-path", type=int, default=test_utils.ROUTE_NUM_POINTS_PER_PATH)
    args = parser.parse_args()
    if args.mode == "eval":
        res = {
            "algo_exact": bench_eval(args.data, 16, "algo_exact", args.num_paths, args.num_points_per_path),
            "math_exact": bench_eval(args.data, 16, "math_exact", args.num_paths, args.num_points_per_path),
        }
    else:
        res = bench_train_sac(
            args.data,
            dtype=args.dtype,
            num_paths=args.num_paths,
            num_points_per_path=args.num_points_per_path,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
