# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""End-to-end V-MaxFX environment, wrapper, metric, and reporting tests."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from waymax import config as wm_config
from waymax import dataloader as wm_dl
from waymax import datatypes as wm_dt
from waymax import dynamics as wm_dyn
from waymax.utils import test_utils

import vmax
from vmax.scripts.evaluate import utils as eval_utils
from vmax.scripts.training import train_utils
from vmax.simulator import make_env_for_evaluation, make_env_for_training


OBS_CFG = {
    "obs_past_num_steps": 5,
    "objects": {"features": ["waypoints", "velocity", "yaw", "size", "valid"], "num_closest_objects": 8},
    "roadgraphs": {
        "features": ["waypoints", "direction", "types", "valid"],
        "roadgraph_top_k": 100,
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


def _load_sample_state(batch_dims=(2,)):
    cfg = wm_config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        max_num_objects=32,
        max_num_rg_points=30000,
        include_sdc_paths=True,
        num_paths=test_utils.ROUTE_NUM_PATHS,
        num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
        batch_dims=batch_dims,
        repeat=None,
    )
    state = next(wm_dl.simulator_state_generator(cfg))
    # V-Max sdc_observation_from_state slices 299 ahead points per path; pad 200 -> 400.
    pad_n = 200

    def _pad_path(arr):
        if arr.ndim == len(batch_dims) + 2 and arr.shape[-1] == test_utils.ROUTE_NUM_POINTS_PER_PATH:
            pw = [(0, 0)] * (arr.ndim - 1) + [(0, pad_n)]
            val = False if arr.dtype == jnp.bool_ else (-1 if jnp.issubdtype(arr.dtype, jnp.integer) else -1.0)
            return jnp.pad(arr, pw, constant_values=val)
        return arr

    padded_paths = jax.tree.map(_pad_path, state.sdc_paths)
    return state.replace(sdc_paths=padded_paths)


def test_eval_and_train_env_step_dual_mode_and_shared_reward():
    state = _load_sample_state(batch_dims=(2,))
    for mode in ("algo_exact", "math_exact"):
        with vmax.precision_mode(mode):
            eval_env = make_env_for_evaluation(
                max_num_objects=32,
                dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
                sdc_paths_from_data=True,
                observation_type="vec",
                observation_config=OBS_CFG,
                reward_type="linear",
                reward_config=REW_CFG,
                precision_mode=mode,
            )
            keys = jax.random.split(jax.random.PRNGKey(0), 2)
            tr0 = jax.jit(eval_env.reset)(state, keys)
            act = wm_dt.Action(data=jnp.zeros((2, 2), jnp.float32), valid=jnp.ones((2, 1), jnp.bool_))
            tr1 = jax.jit(eval_env.step)(tr0, act)
            assert tr1.observation.shape == (2, eval_env.observation_spec())
            assert jnp.all(jnp.isfinite(tr1.reward))

            # Verify shared raw_metrics reward path matches standalone RewardLinearWrapper.reward exactly.
            standalone_rew = jax.vmap(eval_env.env.reward)(tr1.state, act)
            np.testing.assert_allclose(np.asarray(tr1.reward), np.asarray(standalone_rew), atol=1e-5)

    # Also verify training env with AutoResetWrapper works cleanly.
    train_state = _load_sample_state(batch_dims=(2, 2))
    train_env = make_env_for_training(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=OBS_CFG,
        reward_type="linear",
        reward_config=REW_CFG,
    )
    def _init_and_step(sc_buf, a):
        tr = train_env.init_and_reset(sc_buf, None)
        return train_env.step(tr, a)

    act = wm_dt.Action(data=jnp.zeros((2, 2), jnp.float32), valid=jnp.ones((2, 1), jnp.bool_))
    tr_next = jax.jit(_init_and_step)(train_state, act)
    assert jnp.all(jnp.isfinite(tr_next.reward))


def test_pyav_video_writer_and_yaml_csafeloader():
    import warnings

    with tempfile.TemporaryDirectory() as tmpdir:
        frames = [np.full((32, 48, 3), i * 40, dtype=np.uint8) for i in range(4)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            eval_utils.write_video(tmpdir, frames, idx=0)
        pyav_deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert not pyav_deprecations, f"Unexpected PyAV DeprecationWarnings: {pyav_deprecations}"
        mp4 = f"{tmpdir}/mp4/eval_0.mp4"
        with open(mp4, "rb") as f:
            assert len(f.read()) > 100

        yml_path = f"{tmpdir}/cfg.yaml"
        with open(yml_path, "w") as f:
            f.write("algo: sac\nlr: 0.0003\n")
        cfg = eval_utils.load_yaml_config(yml_path)
        assert cfg["algo"] == "sac"
        assert abs(cfg["lr"] - 3e-4) < 1e-12


def test_pathlib_params_roundtrip_and_trackio_logging_loop():
    """Verify stdlib pathlib save/load params and local Trackio train/eval logging + SQLite/CLI readback."""
    prev_dir = os.environ.get("TRACKIO_DIR")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir) / "exp_demo" / "run_01"
            ckpt_path = run_dir / "model" / "model_100.safetensors"
            payload = {"w": np.array([1.0, 2.0, 3.0], dtype=np.float32), "step": 100}
            train_utils.save_params(str(ckpt_path), payload)
            loaded = eval_utils.load_params(str(ckpt_path))
            np.testing.assert_array_equal(np.asarray(loaded["w"]), payload["w"])
            assert loaded["step"] == 100

            storage_dir = Path(tmpdir) / "trackio_store"
            with train_utils.setup_tracker(
                str(run_dir),
                project="vmax_unit_test",
                run_name="sac_run_01",
                config={"algo": "sac", "lr": 3e-4},
                trackio_dir=storage_dir,
            ) as writer:
                train_utils.log_metrics(
                    num_steps=100,
                    metrics={
                        "ep_rew_mean": jnp.float32(12.5),
                        "ep_len_mean": jnp.float32(80.0),
                        "overlap": jnp.float32(0.0),
                        "runtime/data_time": 0.1,
                        "runtime/training_time": 0.4,
                        "runtime/log_time": 0.02,
                        "runtime/eval_time": 0.15,
                    },
                    total_timesteps=1000,
                    writer=writer,
                )
                train_utils.log_metrics(
                    num_steps=100,
                    metrics={"nuplan_aggregate_score": jnp.float32(0.875)},
                    total_timesteps=None,
                    writer=writer,
                )
                writer.add_scalar("custom/loss", jnp.float32(0.25), global_step=200)

            # Verify TrackioWriter.finish() restored TRACKIO_DIR to its prior state.
            assert os.environ.get("TRACKIO_DIR") == prev_dir

            # Verify local SQLite database exists strictly inside storage_dir and reads back accurately.
            db_files = list(storage_dir.glob("*.db"))
            assert len(db_files) == 1

            train_utils._sync_trackio_dir(storage_dir)
            from trackio.sqlite_storage import SQLiteStorage

            logs = SQLiteStorage.get_logs("vmax_unit_test", "sac_run_01")
            assert len(logs) >= 2
            merged = {}
            for row in logs:
                merged.update(row)
            np.testing.assert_allclose(merged["rollout/ep_rew_mean"], 12.5, atol=1e-6)
            np.testing.assert_allclose(merged["metrics/overlap"], 0.0, atol=1e-6)
            np.testing.assert_allclose(merged["evaluation/nuplan_aggregate_score"], 0.875, atol=1e-6)
            np.testing.assert_allclose(merged["custom/loss"], 0.25, atol=1e-6)

            # Verify Trackio CLI retrieval closes the write -> read loop cleanly.
            trackio_cli = Path(sys.executable).parent / "trackio"
            env = {**os.environ, "TRACKIO_DIR": str(storage_dir), "TRACKIO_LOGBOOK_AUTONOTE": "0"}
            proc = subprocess.run(
                [str(trackio_cli), "list", "runs", "--project", "vmax_unit_test", "--json"],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            runs_info = json.loads(proc.stdout)
            assert "sac_run_01" in json.dumps(runs_info)
    finally:
        if prev_dir is None:
            os.environ.pop("TRACKIO_DIR", None)
        else:
            os.environ["TRACKIO_DIR"] = prev_dir


def test_compile_data_parallel_explicit_single_device_on_multi_device_host():
    """Explicit num_devices=1 under compile_data_parallel must bypass pmean on multi-device hosts."""
    script = """
import jax, jax.numpy as jnp, optax
from vmax.agents.networks import gradient
from vmax.agents.pipeline import pmap

assert jax.device_count() == 2

def loss_fn(p, x):
    return jnp.mean((p["w"] * x - p["b"]) ** 2)

opt = optax.adam(1e-2)
upd_pmap = gradient.gradient_update_fn(loss_fn, opt, pmap_axis_name="batch")
upd_ref = gradient.gradient_update_fn(loss_fn, opt, pmap_axis_name=None)
p0 = {"w": jnp.array([1.0, -2.0]), "b": jnp.array([0.5, 0.25])}
os0 = opt.init(p0)
x0 = jnp.array([1.5, -0.5])

# Case 1: compile_data_parallel(..., num_devices=1) on a 2-device host
fn1 = pmap.compile_data_parallel(
    lambda p, o, x: upd_pmap(p, x, optimizer_state=o),
    axis_name="batch",
    num_devices=1,
)
val1, p1, _ = fn1(
    jax.tree.map(lambda a: a[None], p0),
    jax.tree.map(lambda a: a[None], os0),
    x0[None],
)
val_ref, p_ref, _ = upd_ref(p0, x0, optimizer_state=os0)
assert float(jnp.max(jnp.abs(val1[0] - val_ref))) < 1e-6
for k in p0:
    assert float(jnp.max(jnp.abs(p1[k][0] - p_ref[k]))) < 1e-6

# Case 2: compile_data_parallel(..., num_devices=2) coalesced pmean still matches exact mean grad
fn2 = pmap.compile_data_parallel(
    lambda p, o, x: upd_pmap(p, x, optimizer_state=o),
    axis_name="batch",
    num_devices=2,
)
xs = jnp.array([[1.0, 2.0], [3.0, 4.0]])
_, p2, _ = fn2(pmap.bcast_local_devices(p0, 2), pmap.bcast_local_devices(os0, 2), xs)
_, p2_ref, _ = upd_ref(p0, xs, optimizer_state=os0)
for k in p0:
    assert float(jnp.max(jnp.abs(p2[k][0] - p2[k][1]))) == 0.0
    assert float(jnp.max(jnp.abs(p2[k][0] - p2_ref[k]))) < 1e-6
print("MULTI_DEVICE_OK")
"""
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
    }
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "MULTI_DEVICE_OK" in proc.stdout


def test_trackio_writer_finish_restores_module_constants_on_cold_import():
    """TrackioWriter.finish() restores env and module constants on cold and hot imports with zero HF_HOME leak."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        dir_a = (tmp / "custom_a").resolve()
        dir_b = (tmp / "custom_b").resolve()
        hf_dir = (tmp / "hf_home").resolve()
        log_dir = tmp / "run_log"
        script = f"""
import os, sys
from pathlib import Path
assert "trackio" not in sys.modules
os.environ["TRACKIO_DIR"] = {str(dir_a)!r}
from vmax.scripts.training import train_utils
with train_utils.TrackioWriter(
    log_dir={str(log_dir)!r}, project="cold_test", run_name="r1", trackio_dir={str(dir_b)!r},
) as w:
    w.log({{"loss": 1.0}}, step=1)
import trackio, trackio.utils as tu, trackio.sqlite_storage as ss, trackio.media.media as tm, trackio.run as tr
assert os.environ.get("TRACKIO_DIR") == {str(dir_a)!r}, os.environ.get("TRACKIO_DIR")
assert trackio.TRACKIO_DIR == Path({str(dir_a)!r}), trackio.TRACKIO_DIR
assert tu.TRACKIO_DIR == Path({str(dir_a)!r}), tu.TRACKIO_DIR
assert tu.MEDIA_DIR == Path({str(dir_a)!r}) / "media", tu.MEDIA_DIR
assert tu.ARTIFACTS_DIR == Path({str(dir_a)!r}) / "artifacts", tu.ARTIFACTS_DIR
assert ss.TRACKIO_DIR == Path({str(dir_a)!r}), ss.TRACKIO_DIR
assert tm.MEDIA_DIR == Path({str(dir_a)!r}) / "media", tm.MEDIA_DIR
assert tr.MEDIA_DIR == Path({str(dir_a)!r}) / "media", tr.MEDIA_DIR
assert not Path({str(dir_a)!r}).exists()
assert not (Path({str(hf_dir)!r}) / "trackio").exists()
assert list(Path({str(dir_b)!r}).glob("*.db"))
print("COLD_RESTORE_CUSTOM_OK")
"""
        env = {**os.environ, "JAX_PLATFORMS": "cpu", "TRACKIO_LOGBOOK_AUTONOTE": "0", "HF_HOME": str(hf_dir)}
        proc = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        assert "COLD_RESTORE_CUSTOM_OK" in proc.stdout

        # Also test unset TRACKIO_DIR cold import restores default dir (not dir_b) without creating HF_HOME/trackio.
        script_unset = f"""
import os, sys
from pathlib import Path
assert "trackio" not in sys.modules
os.environ.pop("TRACKIO_DIR", None)
from vmax.scripts.training import train_utils
with train_utils.TrackioWriter(
    log_dir={str(log_dir / 'u')!r}, project="cold_unset", run_name="r2", trackio_dir={str(dir_b)!r},
) as w:
    w.log({{"loss": 2.0}}, step=1)
import trackio, trackio.utils as tu, trackio.sqlite_storage as ss, trackio.media.media as tm
exp_default = Path(tu._get_trackio_dir())
assert "TRACKIO_DIR" not in os.environ
assert tu.TRACKIO_DIR != Path({str(dir_b)!r}), tu.TRACKIO_DIR
assert trackio.TRACKIO_DIR == exp_default
assert tu.TRACKIO_DIR == exp_default, tu.TRACKIO_DIR
assert ss.TRACKIO_DIR == exp_default, ss.TRACKIO_DIR
assert tm.MEDIA_DIR == exp_default / "media", tm.MEDIA_DIR
assert not exp_default.exists()
print("COLD_RESTORE_UNSET_OK")
"""
        proc2 = subprocess.run(
            [sys.executable, "-c", script_unset],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        assert "COLD_RESTORE_UNSET_OK" in proc2.stdout

        # Also test hot import (trackio pre-imported before TrackioWriter).
        dir_c = (tmp / "custom_c").resolve()
        script_hot = f"""
import os
from pathlib import Path
os.environ["TRACKIO_DIR"] = {str(dir_a)!r}
import trackio, trackio.utils as tu, trackio.sqlite_storage as ss, trackio.media.media as tm
assert tu.TRACKIO_DIR == Path({str(dir_a)!r})
from vmax.scripts.training import train_utils
with train_utils.TrackioWriter(
    log_dir={str(log_dir / 'h')!r}, project="hot_test", run_name="r3", trackio_dir={str(dir_c)!r},
) as w:
    assert tu.TRACKIO_DIR == Path({str(dir_c)!r})
    assert ss.TRACKIO_DIR == Path({str(dir_c)!r})
    w.log({{"loss": 3.0}}, step=1)
assert os.environ.get("TRACKIO_DIR") == {str(dir_a)!r}
assert trackio.TRACKIO_DIR == Path({str(dir_a)!r})
assert tu.TRACKIO_DIR == Path({str(dir_a)!r})
assert ss.TRACKIO_DIR == Path({str(dir_a)!r})
assert tm.MEDIA_DIR == Path({str(dir_a)!r}) / "media"
assert not Path({str(dir_a)!r}).exists()
assert not (Path({str(hf_dir)!r}) / "trackio").exists()
assert list(Path({str(dir_c)!r}).glob("*.db"))
print("HOT_RESTORE_OK")
"""
        proc3 = subprocess.run(
            [sys.executable, "-c", script_hot],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        assert "HOT_RESTORE_OK" in proc3.stdout


def test_trackio_writer_init_exception_rolls_back_env_and_module_constants():
    """If trackio.init() raises in TrackioWriter.__init__, env and all 8 trackio.* module constants roll back."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        dir_a = (tmp / "orig_a").resolve()
        dir_b = (tmp / "fail_b").resolve()
        hf_dir = (tmp / "hf_home").resolve()
        log_dir = tmp / "run_log"
        script = f"""
import importlib, os
from pathlib import Path

os.environ["TRACKIO_DIR"] = {str(dir_a)!r}
os.environ.pop("TRACKIO_STORAGE_MODE", None)
os.environ["TRACKIO_LOGBOOK_AUTONOTE"] = "0"

# Pre-load all 8 trackio modules that cache TRACKIO_DIR / MEDIA_DIR / ARTIFACTS_DIR.
mod_specs = [
    ("trackio", ("TRACKIO_DIR",)),
    ("trackio.utils", ("TRACKIO_DIR", "MEDIA_DIR", "ARTIFACTS_DIR")),
    ("trackio.sqlite_storage", ("TRACKIO_DIR",)),
    ("trackio.bucket_storage", ("TRACKIO_DIR",)),
    ("trackio.registry_bucket", ("TRACKIO_DIR",)),
    ("trackio.media.media", ("MEDIA_DIR",)),
    ("trackio.run", ("MEDIA_DIR",)),
    ("trackio.table", ("MEDIA_DIR",)),
]
mods = [(name, importlib.import_module(name), attrs) for name, attrs in mod_specs]
import trackio

def _boom(**_kwargs):
    # Confirm override took effect before failure.
    assert os.environ.get("TRACKIO_DIR") == {str(dir_b)!r}
    assert trackio.TRACKIO_DIR == Path({str(dir_b)!r})
    raise RuntimeError("simulated trackio.init failure")

orig_init = trackio.init
trackio.init = _boom
from vmax.scripts.training import train_utils

try:
    try:
        train_utils.TrackioWriter(
            log_dir={str(log_dir)!r},
            project="fail_proj",
            run_name="fail_run",
            trackio_dir={str(dir_b)!r},
        )
        raise AssertionError("Expected RuntimeError from trackio.init")
    except RuntimeError as exc:
        assert "simulated trackio.init failure" in str(exc)
finally:
    trackio.init = orig_init

assert os.environ.get("TRACKIO_DIR") == {str(dir_a)!r}, os.environ.get("TRACKIO_DIR")
assert "TRACKIO_STORAGE_MODE" not in os.environ
assert os.environ.get("TRACKIO_LOGBOOK_AUTONOTE") == "0"
exp_root = Path({str(dir_a)!r})
for name, mod, attrs in mods:
    for attr in attrs:
        expected = exp_root if attr == "TRACKIO_DIR" else (exp_root / ("media" if attr == "MEDIA_DIR" else "artifacts"))
        actual = getattr(mod, attr)
        assert actual == expected, (name, attr, actual, expected)
assert not exp_root.exists()
assert not (Path({str(hf_dir)!r}) / "trackio").exists()
print("ROLLBACK_ALL_8_MODULES_OK")
"""
        env = {**os.environ, "JAX_PLATFORMS": "cpu", "HF_HOME": str(hf_dir), "TRACKIO_LOGBOOK_AUTONOTE": "0"}
        proc = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        assert "ROLLBACK_ALL_8_MODULES_OK" in proc.stdout

        # Also test true cold-import rollback when TRACKIO_DIR was initially unset.
        script_cold = f"""
import builtins, os, sys
from pathlib import Path

assert "trackio" not in sys.modules
os.environ.pop("TRACKIO_DIR", None)
os.environ.pop("TRACKIO_STORAGE_MODE", None)
from vmax.scripts.training import train_utils

_orig_import = builtins.__import__
def _wrapping_import(name, globals=None, locals=None, fromlist=(), level=0):
    mod = _orig_import(name, globals, locals, fromlist, level)
    if name == "trackio" and not fromlist and hasattr(mod, "init"):
        def _boom(**_kwargs):
            raise RuntimeError("cold boom")
        mod.init = _boom
    return mod

builtins.__import__ = _wrapping_import
try:
    try:
        train_utils.TrackioWriter(
            log_dir={str(log_dir / 'c')!r},
            project="fail_cold",
            run_name="r1",
            trackio_dir={str(dir_b)!r},
        )
        raise AssertionError("Expected RuntimeError")
    except RuntimeError as exc:
        assert "cold boom" in str(exc)
finally:
    builtins.__import__ = _orig_import

import trackio, trackio.utils as tu, trackio.sqlite_storage as ss, trackio.media.media as tm, trackio.run as tr
exp_default = Path(tu._get_trackio_dir())
assert "TRACKIO_DIR" not in os.environ
assert "TRACKIO_STORAGE_MODE" not in os.environ
assert trackio.TRACKIO_DIR == exp_default
assert tu.TRACKIO_DIR == exp_default
assert tu.MEDIA_DIR == exp_default / "media"
assert tu.ARTIFACTS_DIR == exp_default / "artifacts"
assert ss.TRACKIO_DIR == exp_default
assert tm.MEDIA_DIR == exp_default / "media"
assert tr.MEDIA_DIR == exp_default / "media"
assert not exp_default.exists()
print("ROLLBACK_COLD_UNSET_OK")
"""
        proc2 = subprocess.run(
            [sys.executable, "-c", script_cold],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        assert "ROLLBACK_COLD_UNSET_OK" in proc2.stdout


def test_vec_extractor_direct_topk_bit_exact_and_preserves_viz_prefilter():
    """Direct roadgraph_top_k prefilter is bit-exact and preserves viz prefilter."""
    from vmax.simulator.features.extractor.vec_extractor import VecFeaturesExtractor

    state = _load_sample_state(batch_dims=())
    base_obs_cfg = {
        "obs_past_num_steps": 5,
        "objects": {
            "features": ["waypoints", "velocity", "yaw", "size", "valid"],
            "num_closest_objects": 8,
        },
        "roadgraphs": {
            "features": ["waypoints", "direction", "types", "valid"],
            "roadgraph_top_k": 200,
            "interval": 1,
            "max_meters": 50,
        },
        "traffic_lights": {
            "features": ["waypoints", "state", "valid"],
            "num_closest_traffic_lights": 5,
        },
        "path_target": {"features": ["waypoints"], "num_points": 10, "points_gap": 5},
    }
    box_obs_cfg = {
        **base_obs_cfg,
        "roadgraphs": {
            **base_obs_cfg["roadgraphs"],
            "meters_box": {"front": 50, "back": 5, "left": 20, "right": 20},
        },
    }

    for cfg in (base_obs_cfg, box_obs_cfg):
        ext = VecFeaturesExtractor(
            obs_past_num_steps=cfg["obs_past_num_steps"],
            objects_config=cfg["objects"],
            roadgraphs_config=cfg["roadgraphs"],
            traffic_lights_config=cfg["traffic_lights"],
            path_target_config=cfg["path_target"],
        )
        # Visualization helper _get_sdc_observation still returns full prefilter size.
        viz_obs = ext._get_sdc_observation(state)
        assert viz_obs.roadgraph_static_points.num_points == ext._roadgraph_top_k_prefilter

        # Direct fast path inside extract_features matches full prefilter path bit-for-bit.
        fast_feats = ext.extract_features(state)
        full_obs = ext._get_sdc_observation(state, roadgraph_top_k=ext._roadgraph_top_k_prefilter)
        ref_rg = ext._build_roadgraph_features(full_obs).stack_fields()
        np.testing.assert_array_equal(np.asarray(fast_feats[2]), np.asarray(ref_rg))


def test_filter_box_roadgraph_matches_points_in_rectangle_both_modes():
    """Scalar-fused filter_box_roadgraph_points matches points_in_rectangle bit-exact in both modes."""
    import vmax
    from vmax.simulator.overrides.datatypes import roadgraph as rg_mod

    state = _load_sample_state(batch_dims=())
    sdc_idx = int(np.argmax(np.asarray(state.object_metadata.is_sdc)))
    ref_xy = state.current_sim_trajectory.xy[sdc_idx : sdc_idx + 1, 0, :]
    ref_yaw = state.current_sim_trajectory.yaw[sdc_idx : sdc_idx + 1, 0]
    rg = jax.tree.map(lambda x: x[None, ...], state.roadgraph_points)
    meters_box = {"front": 50, "back": 5, "left": 20, "right": 20}

    ref_box = jnp.array([
        [-meters_box["back"], -meters_box["right"]],
        [meters_box["front"], -meters_box["right"]],
        [meters_box["front"], meters_box["left"]],
        [-meters_box["back"], meters_box["left"]],
    ])
    translated_box = rg_mod.rotate_rectangle(ref_box, ref_yaw).squeeze() + ref_xy
    in_box_ref = rg_mod.points_in_rectangle(rg.xy, translated_box)
    dx = ref_xy[..., jnp.newaxis, 0] - rg.x
    dy = ref_xy[..., jnp.newaxis, 1] - rg.y
    sq_d = dx * dx + dy * dy

    for mode_name in ("algo_exact", "math_exact"):
        with vmax.precision_mode(mode_name):
            got = rg_mod.filter_box_roadgraph_points(rg, ref_xy, ref_yaw, meters_box, topk=200)
            new_valid = (in_box_ref & rg.valid) if mode_name == "math_exact" else in_box_ref
            rg_ref = rg.replace(valid=new_valid)
            vd = jnp.where(rg_ref.valid, sq_d, jnp.inf)
            _, idx = jax.lax.top_k(-vd, 200)
            idx = jnp.sort(idx, axis=-1)
            expected = jax.tree.map(lambda f: jnp.take_along_axis(f, idx, axis=-1), rg_ref)
            ok = jax.tree_util.tree_all(
                jax.tree_util.tree_map(lambda a, b: bool(np.array_equal(np.asarray(a), np.asarray(b))), got, expected),
            )
            assert ok, f"filter_box_roadgraph_points mismatch in {mode_name}"


def test_speed_limit_nan_and_ttc_zero_dim_and_heatmap_contrast():
    """Verify NaN speed_limit searchsorted parity, zero-dim TTC algo_exact guard, and adaptive heatmap text color."""
    import matplotlib.pyplot as plt

    import vmax
    from vmax.simulator.metrics import speed_limit as sl_mod
    from vmax.simulator.metrics.ttc import TimeToCollisionMetric
    from vmax.simulator.visualization import viz as viz_mod

    state = _load_sample_state(batch_dims=())
    sdc_idx = int(np.argmax(np.asarray(state.object_metadata.is_sdc)))

    # 1. infer_speed_limit_from_log_trajectory matches jnp.searchsorted even for synthetic NaN speed.
    nan_vx = state.log_trajectory.vel_x.at[sdc_idx, 0].set(jnp.nan)
    nan_state = state.replace(log_trajectory=state.log_trajectory.replace(vel_x=nan_vx))
    expected_70 = float(jnp.float32(70.0) / jnp.float32(2.237))
    for mode_name in ("algo_exact", "math_exact"):
        with vmax.precision_mode(mode_name):
            got = float(sl_mod.infer_speed_limit_from_log_trajectory(nan_state))
            assert got == expected_70

    # 2. TimeToCollisionMetric algo_exact treats zero-length/zero-width valid boxes as non-colliding,
    #    while still detecting overlapping positive-dimension boxes.
    traj = state.current_sim_trajectory
    n_obj = traj.x.shape[0]
    other_idx = 0 if sdc_idx != 0 else 1
    base_x = traj.x.at[other_idx, 0].set(traj.x[sdc_idx, 0])
    base_y = traj.y.at[other_idx, 0].set(traj.y[sdc_idx, 0])
    base_vx = traj.vel_x.at[other_idx, 0].set(traj.vel_x[sdc_idx, 0])
    base_vy = traj.vel_y.at[other_idx, 0].set(traj.vel_y[sdc_idx, 0])
    base_valid = jnp.zeros((n_obj, 1), dtype=jnp.bool_).at[sdc_idx, 0].set(True).at[other_idx, 0].set(True)
    pos_len = traj.length.at[sdc_idx, 0].set(jnp.float32(4.5)).at[other_idx, 0].set(jnp.float32(4.5))
    pos_wid = traj.width.at[sdc_idx, 0].set(jnp.float32(2.0)).at[other_idx, 0].set(jnp.float32(2.0))
    overlap_traj = traj.replace(
        x=base_x,
        y=base_y,
        vel_x=base_vx,
        vel_y=base_vy,
        valid=base_valid,
        length=pos_len,
        width=pos_wid,
    )
    metric = TimeToCollisionMetric()
    with vmax.precision_mode("algo_exact"):
        ttc_pos, _ = metric._compute_ttc(overlap_traj, sdc_idx, dt=0.1, time_horizon=5.0)
        assert float(ttc_pos[other_idx]) == 0.0
        for deg_traj in (
            overlap_traj.replace(length=pos_len.at[other_idx, 0].set(jnp.float32(0.0))),
            overlap_traj.replace(width=pos_wid.at[other_idx, 0].set(jnp.float32(0.0))),
            overlap_traj.replace(length=pos_len.at[sdc_idx, 0].set(jnp.float32(0.0))),
            overlap_traj.replace(width=pos_wid.at[sdc_idx, 0].set(jnp.float32(0.0))),
        ):
            ttc_vals, _ = metric._compute_ttc(deg_traj, sdc_idx, dt=0.1, time_horizon=5.0)
            assert float(ttc_vals[other_idx]) == 5.0

    # 3. plot_heatmap_q_values uses dark text on bright cells and white text on dark cells.
    orig_img_from_fig2 = viz_mod.img_from_fig2
    captured_colors: list[str] = []

    def _capture_and_render(fig):
        ax = fig.axes[0]
        captured_colors.extend(t.get_color() for t in ax.texts)
        plt.close(fig)
        return np.zeros((10, 10, 3), dtype=np.uint8)

    viz_mod.img_from_fig2 = _capture_and_render
    try:
        vals = jnp.linspace(0.0, 10.0, 16)
        grid_axis = jnp.linspace(-1.0, 1.0, 4)
        viz_mod.plot_heatmap_q_values(vals, grid_axis, grid_axis, [(0.0, 0.0)], grid_size=(4, 4))
    finally:
        viz_mod.img_from_fig2 = orig_img_from_fig2

    assert captured_colors[0] == "white"
    assert captured_colors[-1] == ".15"
