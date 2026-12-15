# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Encoder, distribution, opt-in BF16, and jax.sharding utility tests."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from waymax import dynamics as wm_dyn

import vmax
from vmax.agents.learning.reinforcement import sac
from vmax.agents.networks import distributions
from vmax.agents.pipeline import sharding
from vmax.simulator import make_env_for_training


OBS_CFG = {
    "obs_past_num_steps": 5,
    "objects": {"features": ["waypoints", "velocity", "yaw", "size", "valid"], "num_closest_objects": 8},
    "roadgraphs": {
        "features": ["waypoints", "direction", "types", "valid"],
        "roadgraph_top_k": 64,
        "interval": 1,
        "max_meters": 50,
    },
    "traffic_lights": {"features": ["waypoints", "state", "valid"], "num_closest_traffic_lights": 5},
    "path_target": {"features": ["waypoints"], "num_points": 10, "points_gap": 5},
}


def test_pure_jax_distributions():
    rng = jax.random.PRNGKey(0)
    g = distributions.NormalTanhDistribution(event_size=2)
    params = jnp.zeros((4, 4), jnp.float32)
    sample = g.sample(params, rng)
    lp = g.log_prob(params, sample)
    assert sample.shape == (4, 2)
    assert jnp.all(jnp.isfinite(lp))

    b = distributions.BetaDistribution(event_size=2)
    b_params = jnp.ones((4, 4), jnp.float32) * 2.0
    b_raw = b.sample_no_postprocessing(b_params, rng)
    b_sample = b.postprocess(b_raw)
    b_lp = b.log_prob(b_params, b_raw)
    assert b_sample.shape == (4, 2)
    assert jnp.all((b_sample >= -1.0) & (b_sample <= 1.0))
    assert jnp.all(jnp.isfinite(b_lp))


def test_wayformer_sac_init_fp32_and_optin_bf16():
    env = make_env_for_training(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        observation_type="vec",
        observation_config=OBS_CFG,
    )
    obs_size = env.observation_spec()
    act_size = env.action_spec().data.shape[0]
    net_cfg = {
        "encoder": {
            "type": "wayformer",
            "embedding_layer_sizes": [64],
            "embedding_activation": "relu",
            "attention_depth": 1,
            "dk": 32,
            "num_latents": 16,
            "latent_num_heads": 2,
            "latent_head_features": 16,
            "ff_mult": 2,
            "attn_dropout": 0.0,
            "ff_dropout": 0.0,
            "fusion_type": "late",
        },
        "unflatten_config": OBS_CFG,
        "action_distribution": "gaussian",
        "policy": {
            "type": "mlp",
            "layer_sizes": [64],
            "activation": "relu",
            "final_activation": None,
            "num_networks": 1,
            "shared_encoder": False,
        },
        "value": {
            "type": "mlp",
            "layer_sizes": [64],
            "activation": "relu",
            "final_activation": None,
            "num_networks": 2,
            "shared_encoder": False,
        },
    }
    dummy_obs = jnp.zeros((4, obs_size), jnp.float32)

    for dt in ("float32", "bfloat16"):
        with vmax.compute_dtype(dt):
            _net, ts, pol_fn = sac.initialize(act_size, obs_size, env, 3e-4, net_cfg, 1, jax.random.PRNGKey(0))
            params_0 = jax.tree.map(lambda x: x[0], ts.params.policy)
            # Master parameters MUST remain FP32 even under opt-in BF16 compute!
            for leaf in jax.tree.leaves(params_0):
                assert leaf.dtype == jnp.float32
            policy = pol_fn(params_0, deterministic=True)
            act, _ = policy(dummy_obs, jax.random.PRNGKey(1))
            assert act.shape == (4, act_size)
            assert act.dtype == jnp.float32
            assert jnp.all(jnp.isfinite(act))


def test_sharding_and_async_prefetch():
    mesh = sharding.make_data_parallel_mesh("batch")
    n_dev = len(mesh.devices)
    x = jnp.arange(n_dev * 4, dtype=jnp.float32).reshape(n_dev, 4)
    sharded = sharding.shard_batch(x, mesh, "batch")

    fn = sharding.make_sharded_step(
        lambda a: jax.lax.psum(a, "batch"),
        mesh=mesh,
        in_specs=P("batch"),
        out_specs=P("batch"),
    )
    out = fn(sharded)
    expected = np.sum(np.asarray(x), axis=0, keepdims=True)
    np.testing.assert_allclose(np.asarray(out[0:1]), expected, atol=1e-5)

    it = sharding.AsyncPrefetchIterator(iter([x, x + 1.0]), prefetch_size=2, mesh=mesh)
    items = list(it)
    assert len(items) == 2
    it.close()
