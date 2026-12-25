# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Tests for Flax Safetensors checkpointing and Trackio 0.47.1 local-only hardening."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax.traverse_util import flatten_dict
from safetensors import safe_open
from waymax import dynamics as wm_dyn

from vmax.agents.learning.hybrid.bc_sac.bc_sac_factory import BCSACNetworkParams
from vmax.agents.learning.imitation.bc.bc_factory import BCNetworkParams
from vmax.agents.learning.reinforcement import sac
from vmax.agents.learning.reinforcement.ppo.ppo_factory import PPONetworkParams
from vmax.agents.learning.reinforcement.sac.sac_factory import SACNetworkParams
from vmax.scripts.evaluate import utils as eval_utils
from vmax.scripts.training import train_utils
from vmax.simulator import make_env_for_evaluation


_REPO_ROOT = Path(__file__).resolve().parents[1]

_OBS_CFG = {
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


def _make_branch(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "params": {
            "Dense_0": {
                "kernel": jnp.asarray(rng.standard_normal((16, 32), dtype=np.float32)),
                "bias": jnp.asarray(rng.standard_normal((32,), dtype=np.float32)),
            },
            "Dense_1": {
                "kernel": jnp.asarray(rng.standard_normal((32, 4), dtype=np.float32)),
                "bf16_scale": jnp.asarray(rng.standard_normal((4,)), dtype=jnp.bfloat16),
                "step_tag": jnp.asarray(np.array([1, 2, 3, 4], dtype=np.int32)),
                "mask": jnp.asarray(np.array([True, False, True, False], dtype=np.bool_)),
            },
        },
    }


def _assert_tree_bit_exact(expected: dict, actual: dict) -> None:
    exp_flat = flatten_dict(expected, sep="/")
    act_flat = flatten_dict(actual, sep="/")
    assert set(exp_flat.keys()) == set(act_flat.keys())
    for key, exp_val in exp_flat.items():
        act_val = act_flat[key]
        assert isinstance(act_val, jax.Array)
        assert act_val.dtype == exp_val.dtype
        assert act_val.shape == exp_val.shape
        assert bool(jnp.array_equal(exp_val, act_val))
        assert bool(np.array_equal(np.asarray(exp_val), np.asarray(act_val)))


@pytest.mark.parametrize("backend", ["mmap", "pread"])
def test_safetensors_all_param_dataclasses_bit_exact_roundtrip(tmp_path, backend):
    """All 4 V-MaxFX Flax param dataclasses round-trip bit-exact via safetensors.flax."""
    cases = [
        ("bc", BCNetworkParams(policy=_make_branch(1)), ("policy",)),
        ("ppo", PPONetworkParams(policy=_make_branch(2), value=_make_branch(3)), ("policy", "value")),
        (
            "sac",
            SACNetworkParams(policy=_make_branch(4), value=_make_branch(5), target_value=_make_branch(6)),
            ("policy", "value", "target_value"),
        ),
        (
            "bc_sac",
            BCSACNetworkParams(policy=_make_branch(7), value=_make_branch(8), target_value=_make_branch(9)),
            ("policy", "value", "target_value"),
        ),
    ]

    for tag, orig, fields in cases:
        ckpt = tmp_path / f"model_{tag}.safetensors"
        train_utils.save_params(ckpt, orig, metadata={"step": "1000"})

        with safe_open(str(ckpt), framework="flax", backend=backend) as handle:
            meta = handle.metadata()
            assert meta is not None
            assert meta["params_cls"] == type(orig).__name__
            assert meta["format"] == "vmax_flax_safetensors_v1"
            assert meta["step"] == "1000"

        loaded = eval_utils.load_params(ckpt, backend=backend)
        assert type(loaded) is type(orig)
        for field_name in fields:
            _assert_tree_bit_exact(getattr(orig, field_name), getattr(loaded, field_name))


def test_safetensors_policy_only_lazy_load_skips_critic_and_matches_load_model(tmp_path):
    """Eval policy-only load reads only policy/* tensors and reproduces bit-exact policy outputs."""
    env = make_env_for_evaluation(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        observation_type="vec",
        observation_config=_OBS_CFG,
    )
    obs_size = env.observation_spec()
    act_size = env.action_spec().data.shape[0]
    net_cfg = {
        "encoder": {
            "type": "wayformer",
            "embedding_layer_sizes": [32],
            "embedding_activation": "relu",
            "attention_depth": 1,
            "dk": 16,
            "num_latents": 8,
            "latent_num_heads": 2,
            "latent_head_features": 8,
            "ff_mult": 2,
            "attn_dropout": 0.0,
            "ff_dropout": 0.0,
            "fusion_type": "late",
        },
        "unflatten_config": _OBS_CFG,
        "action_distribution": "gaussian",
        "algorithm": {"name": "sac", "learning_rate": 3e-4},
        "policy": {
            "type": "mlp",
            "layer_sizes": [32],
            "activation": "relu",
            "final_activation": None,
            "num_networks": 1,
            "shared_encoder": False,
        },
        "value": {
            "type": "mlp",
            "layer_sizes": [32],
            "activation": "relu",
            "final_activation": None,
            "num_networks": 2,
            "shared_encoder": False,
        },
    }

    _net, ts, pol_fn = sac.initialize(act_size, obs_size, env, 3e-4, net_cfg, 1, jax.random.PRNGKey(0))
    unpmapped_params = jax.tree.map(lambda x: x[0], ts.params)
    ckpt = tmp_path / "model_final.safetensors"
    train_utils.save_params(ckpt, unpmapped_params)

    # Spy on safe_open to confirm value/* and target_value/* tensors are never read.
    fetched_keys: list[str] = []
    real_safe_open = eval_utils.safe_open

    class _SpyHandle:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def keys(self):
            return self._inner.keys()

        def metadata(self):
            return self._inner.metadata()

        def get_tensor(self, key: str):
            fetched_keys.append(key)
            return self._inner.get_tensor(key)

    with mock.patch.object(eval_utils, "safe_open", side_effect=lambda *a, **kw: _SpyHandle(real_safe_open(*a, **kw))):
        partial_params = eval_utils.load_params(ckpt, policy_only=True)

    assert isinstance(partial_params, SACNetworkParams)
    assert partial_params.value is None
    assert partial_params.target_value is None
    assert fetched_keys
    assert all(k.startswith("policy/") for k in fetched_keys)
    assert not any(k.startswith(("value/", "target_value/")) for k in fetched_keys)
    _assert_tree_bit_exact(unpmapped_params.policy, partial_params.policy)

    # load_policy_params returns the policy pytree directly and matches bit-exact.
    direct_policy = eval_utils.load_policy_params(ckpt)
    _assert_tree_bit_exact(unpmapped_params.policy, direct_policy)

    # load_model uses policy-only lazy load and yields bit-exact deterministic inference output.
    fetched_keys.clear()
    with mock.patch.object(eval_utils, "safe_open", side_effect=lambda *a, **kw: _SpyHandle(real_safe_open(*a, **kw))):
        loaded_policy = eval_utils.load_model(env, "sac", net_cfg, str(ckpt))

    assert fetched_keys
    assert all(k.startswith("policy/") for k in fetched_keys)
    orig_policy = pol_fn(unpmapped_params.policy, deterministic=True)
    rng = np.random.default_rng(123)
    obs = jnp.asarray(rng.standard_normal((4, obs_size), dtype=np.float32))
    ref_act, _ = orig_policy(obs, None)
    got_act, _ = loaded_policy(obs, None)
    assert bool(jnp.array_equal(ref_act, got_act))
    assert float(jnp.max(jnp.abs(ref_act - got_act))) == 0.0


def test_pickle_removed_object_dtype_rejected_and_get_model_path(tmp_path):
    """Legacy .pkl and dtype=object arrays are rejected, and no pickle/ModuleCompatUnpickler remains in src/vmax."""
    # 1. Legacy .pkl paths are rejected on save and load.
    pkl_path = tmp_path / "model_100.pkl"
    pkl_path.write_bytes(b"not a safe checkpoint")
    with pytest.raises(ValueError, match="legacy pickle"):
        train_utils.save_params(pkl_path, {"w": np.ones((2,), dtype=np.float32)})
    with pytest.raises(ValueError, match="legacy pickle"):
        eval_utils.load_params(pkl_path)
    with pytest.raises(ValueError, match="legacy pickle"):
        eval_utils.load_policy_params(pkl_path)

    # 2. dtype=object arrays and non-contiguous numpy arrays handling.
    with pytest.raises(ValueError, match="dtype=object"):
        train_utils.save_params(
            tmp_path / "obj.safetensors",
            {"ids": np.array(["a", "b"], dtype=object)},
        )

    transposed = np.arange(6, dtype=np.float32).reshape(2, 3).T
    assert not transposed.flags["C_CONTIGUOUS"]
    t_path = tmp_path / "transposed.safetensors"
    train_utils.save_params(t_path, {"mat": transposed})
    loaded_t = eval_utils.load_params(t_path)
    assert bool(np.array_equal(np.asarray(loaded_t["mat"]), transposed))

    # 3. get_model_path selects .safetensors only and ignores .pkl.
    only_pkl_dir = tmp_path / "only_pkl"
    only_pkl_dir.mkdir()
    (only_pkl_dir / "model_final.pkl").write_bytes(b"legacy")
    with pytest.raises(FileNotFoundError, match=r"\.safetensors"):
        eval_utils.get_model_path(str(only_pkl_dir))

    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    (mixed_dir / "model_999999.pkl").write_bytes(b"legacy")
    train_utils.save_params(mixed_dir / "model_100.safetensors", {"w": np.ones((1,), dtype=np.float32)})
    train_utils.save_params(mixed_dir / "model_2500.safetensors", {"w": np.ones((1,), dtype=np.float32)})
    sel_path, sel_name = eval_utils.get_model_path(str(mixed_dir))
    assert sel_name == "model_2500.safetensors"
    assert sel_path == os.path.join(str(mixed_dir), "model_2500.safetensors")

    train_utils.save_params(mixed_dir / "model_final.safetensors", {"w": np.ones((1,), dtype=np.float32)})
    final_path, final_name = eval_utils.get_model_path(str(mixed_dir) + "/")
    assert final_name == "model_final.safetensors"
    assert final_path == os.path.join(str(mixed_dir) + "/", "model_final.safetensors")

    # 4. Zero pickle imports or ModuleCompatUnpickler references anywhere in src/vmax/.
    src_root = _REPO_ROOT / "src" / "vmax"
    for py_file in sorted(src_root.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        assert "ModuleCompatUnpickler" not in text, f"Found ModuleCompatUnpickler in {py_file}"
        tree = ast.parse(text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "pickle" and not alias.name.startswith("pickle."), py_file
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module != "pickle" and not node.module.startswith("pickle."), py_file


def test_sync_trackio_dir_updates_all_five_cached_modules_post_import():
    """sync_trackio_dir fixes post-import TRACKIO_DIR staleness across all 5 trackio 0.47.1 modules."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        dir_a = (tmp / "stale_a").resolve()
        dir_b = (tmp / "synced_b").resolve()
        log_dir = (tmp / "run").resolve()
        script = f"""
import importlib, os
from pathlib import Path

os.environ["TRACKIO_DIR"] = {str(dir_a)!r}
os.environ["TRACKIO_LOGBOOK_AUTONOTE"] = "0"

cached_dir_mods = [
    "trackio",
    "trackio.utils",
    "trackio.sqlite_storage",
    "trackio.bucket_storage",
    "trackio.registry_bucket",
]
mods = {{name: importlib.import_module(name) for name in cached_dir_mods}}
for name, mod in mods.items():
    assert mod.TRACKIO_DIR == Path({str(dir_a)!r}), (name, mod.TRACKIO_DIR)

from vmax.scripts.training import train_utils
resolved = train_utils.sync_trackio_dir({str(dir_b)!r})
assert resolved == Path({str(dir_b)!r})
for name, mod in mods.items():
    assert mod.TRACKIO_DIR == Path({str(dir_b)!r}), (name, mod.TRACKIO_DIR)

with train_utils.TrackioWriter(
    log_dir={str(log_dir)!r}, project="sync_proj", run_name="sync_run", trackio_dir={str(dir_b)!r},
) as writer:
    writer.log({{"loss": 0.5, "reward": 2.0}}, step=1)

assert not Path({str(dir_a)!r}).exists()
assert list(Path({str(dir_b)!r}).glob("*.db"))
print("SYNC_ALL_5_MODULES_OK")
"""
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"}
        proc = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        assert "SYNC_ALL_5_MODULES_OK" in proc.stdout


def test_trackio_hardening_forces_local_only_and_disables_auto_logging(tmp_path, monkeypatch):
    """TrackioWriter blocks space_id/bucket_id, strips remote env vars, and forces auto_log_*=False, embed=False."""
    log_dir = tmp_path / "run"
    store_dir = tmp_path / "store"

    # 1. Explicit remote upload args raise ValueError.
    for bad_kwargs in (
        {"space_id": "user/space"},
        {"bucket_id": "user/bucket"},
        {"server_url": "https://example.invalid"},
        {"dataset_id": "user/dataset"},
        {"webhook_url": "https://hooks.example.invalid/abc"},
    ):
        with pytest.raises(ValueError, match="Remote Trackio uploads"):
            train_utils.TrackioWriter(log_dir=log_dir, trackio_dir=store_dir, **bad_kwargs)
        with pytest.raises(ValueError, match="Remote Trackio uploads"):
            train_utils.setup_tracker(str(log_dir), trackio_dir=store_dir, **bad_kwargs)

    # 2. Ambient remote env vars are stripped before trackio.init and restored on finish;
    #    auto_log_gpu=False, auto_log_cpu=False, embed=False are forced even if caller passes True.
    import trackio

    captured_init: dict = {}
    seen_env: dict[str, str | None] = {}

    def _fake_init(**kwargs):
        captured_init.update(kwargs)
        for key in train_utils._TRACKIO_REMOTE_ENV_VARS:
            seen_env[key] = os.environ.get(key)
        return mock.MagicMock()

    monkeypatch.setenv("TRACKIO_SPACE_ID", "leaked/space")
    monkeypatch.setenv("TRACKIO_BUCKET_ID", "leaked/bucket")
    monkeypatch.setenv("TRACKIO_SERVER_URL", "https://leaked.invalid")
    monkeypatch.setenv("TRACKIO_WEBHOOK_URL", "https://hooks.leaked.invalid")

    with (
        mock.patch.object(trackio, "init", side_effect=_fake_init),
        mock.patch.object(trackio, "finish"),
        train_utils.TrackioWriter(
            log_dir=log_dir,
            project="local_only",
            run_name="r0",
            trackio_dir=store_dir,
            auto_log_gpu=True,
            auto_log_cpu=True,
            embed=True,
        ),
    ):
        pass

    assert captured_init["auto_log_gpu"] is False
    assert captured_init["auto_log_cpu"] is False
    assert captured_init["embed"] is False
    assert captured_init["space_id"] is None
    assert captured_init["bucket_id"] is None
    assert captured_init["server_url"] is None
    assert captured_init["dataset_id"] is None
    assert captured_init["webhook_url"] is None
    assert all(val is None for val in seen_env.values())
    assert os.environ.get("TRACKIO_SPACE_ID") == "leaked/space"
    assert os.environ.get("TRACKIO_BUCKET_ID") == "leaked/bucket"

    # 3. log_metrics batches all per-step scalars into a single writer.log dict call.
    mock_writer = mock.MagicMock()
    train_utils.log_metrics(
        num_steps=10,
        metrics={
            "ep_rew_mean": 3.5,
            "ep_len_mean": 80.0,
            "loss": 0.125,
            "runtime/data_time": 0.1,
            "runtime/training_time": 0.2,
            "runtime/log_time": 0.01,
            "runtime/eval_time": 0.05,
        },
        total_timesteps=100,
        writer=mock_writer,
    )
    mock_writer.log.assert_called_once()
    logged_payload, logged_kw = mock_writer.log.call_args
    assert logged_kw["step"] == 10
    assert set(logged_payload[0].keys()) == {
        "rollout/ep_rew_mean",
        "rollout/ep_len_mean",
        "metrics/loss",
        "runtime/data_time",
        "runtime/training_time",
        "runtime/log_time",
        "runtime/eval_time",
    }


def test_zero_wandb_references_in_vmax_codebase():
    """Confirm zero residual wandb imports or references in V-MaxFX src/ and benchmarks/."""
    for folder in (_REPO_ROOT / "src" / "vmax", _REPO_ROOT / "benchmarks"):
        for py_file in sorted(folder.rglob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            assert "wandb" not in text.lower(), f"Found residual wandb reference in {py_file}"
