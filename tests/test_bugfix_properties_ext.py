# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Property-based regression tests for V-MaxFX (Part 2: training, hardware, eval, external, CPU C++).

Covers 61 CPU-testable bugs:
  BUG-30..34, BUG-41..42, BUG-44..48, BUG-51..54, BUG-56, BUG-63..68, BUG-72,
  BUG-80..81, BUG-86..88, BUG-90..94, BUG-99..102, BUG-108..112, BUG-114..121,
  BUG-123..125, BUG-130..136.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import copy
import dataclasses
import importlib
import importlib.util
import inspect
import logging
import math
import os
import subprocess
import sys
import types
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import yaml
from flax.traverse_util import flatten_dict
from omegaconf import OmegaConf
from safetensors import safe_open
from waymax import datatypes as wm_dt
from waymax import dynamics as wm_dyn
from waymax import env as wm_env
from waymax.metrics import roadgraph as wm_rg
from waymax.utils import test_utils

import _prop_testing as pt
import vmax
from vmax import _build_cuda
from vmax import _cpu_kernels as _cpuk
from vmax import _cuda_kernels as _ck
from vmax import hardware as vmax_hw
from vmax.agents.learning.hybrid.bc_sac.bc_sac_factory import BCSACNetworkParams
from vmax.agents.learning.imitation.bc.bc_factory import BCNetworkParams
from vmax.agents.learning.reinforcement import sac
from vmax.agents.learning.reinforcement.ppo.ppo_factory import PPONetworkParams
from vmax.agents.learning.reinforcement.sac.sac_factory import SACNetworkParams
from vmax.agents.networks import gradient as vmax_grad
from vmax.agents.pipeline import inference as vmax_inf
from vmax.scripts.evaluate import _cpu_episode as cpu_ep
from vmax.scripts.evaluate import _cuda_episode as cuda_ep
from vmax.scripts.evaluate import evaluate as eval_mod
from vmax.scripts.evaluate import external as ext_mod
from vmax.scripts.evaluate import reporting
from vmax.scripts.evaluate import utils as eval_utils
from vmax.scripts.training import train as train_mod
from vmax.scripts.training import train_utils
from vmax.simulator import make_env, make_env_for_evaluation, wrappers
from vmax.simulator import metrics as vmax_metrics
from vmax.simulator.metrics import aggregators
from vmax.simulator.wrappers.base import Wrapper
from vmax.simulator.wrappers.observation import ObservationWrapper, pack_vec_obs_cuda_attrs


_REPO_ROOT = Path(__file__).resolve().parents[1]

_OBS_CFG = {
    "obs_past_num_steps": 5,
    "objects": {"features": ["waypoints", "velocity", "yaw", "size", "valid"], "num_closest_objects": 2},
    "roadgraphs": {
        "features": ["waypoints", "direction", "types", "valid"],
        "roadgraph_top_k": 32,
        "interval": 1,
        "max_meters": 50,
    },
    "traffic_lights": {"features": ["waypoints", "state", "valid"], "num_closest_traffic_lights": 3},
    "path_target": {"features": ["waypoints"], "num_points": 5, "points_gap": 4},
}

_ALL_REPORTING_STD_KEYS = (
    "at_fault_collision",
    "offroad",
    "overlap",
    "comfort",
    "ttc",
    "speed_limit",
    "on_multiple_lanes",
    "driving_direction_compliance",
    "progress_ratio_nuplan",
    "run_red_light",
    "sdc_off_route",
    "sdc_wrongway",
    "sdc_progression",
    "log_divergence",
)


def _make_full_ep_metrics(
    rng: np.random.Generator,
    batch_size: int,
    t_len: int,
    *,
    overrides: dict[str, object] | None = None,
    dtype: object = np.float32,
) -> dict[str, np.ndarray]:
    out = {k: rng.uniform(0.0, 1.0, size=(batch_size, t_len)).astype(dtype) for k in _ALL_REPORTING_STD_KEYS}
    if overrides:
        out.update(overrides)  # type: ignore[arg-type]
    return out


def _cpu_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_PLATFORMS": "cpu",
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if extra:
        env.update(extra)
    return env


def _run_py(code: str, *, extra_env: dict[str, str] | None = None, unset_env: tuple[str, ...] = ()) -> str:
    env = _cpu_env(extra_env)
    for k in unset_env:
        env.pop(k, None)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc.stdout


@contextlib.contextmanager
def _disable_cpu_kernels():
    old = os.environ.get("VMAX_DISABLE_CPU_KERNELS")
    os.environ["VMAX_DISABLE_CPU_KERNELS"] = "1"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("VMAX_DISABLE_CPU_KERNELS", None)
        else:
            os.environ["VMAX_DISABLE_CPU_KERNELS"] = old


def _make_hw(
    *,
    logical_cpus: int = 32,
    physical_cores: int = 16,
    cgroup_cpu_limit: float | None = None,
    total_ram_gib: float = 128.0,
    available_ram_gib: float = 96.0,
    cgroup_memory_limit_gib: float | None = None,
    gpus: tuple[vmax_hw.GpuDeviceInfo, ...] = (),
    jax_gpu_available: bool = True,
    cpu_eval_accel: bool | None = None,
) -> vmax_hw.HardwareProfile:
    eff = float(physical_cores) if cgroup_cpu_limit is None else min(float(physical_cores), cgroup_cpu_limit)
    kw: dict[str, object] = {
        "logical_cpus": logical_cpus,
        "physical_cores": physical_cores,
        "cgroup_cpu_limit": cgroup_cpu_limit,
        "effective_cores": eff,
        "total_ram_bytes": int(total_ram_gib * vmax_hw.GIB),
        "available_ram_bytes": int(available_ram_gib * vmax_hw.GIB),
        "cgroup_memory_limit_bytes": (
            None if cgroup_memory_limit_gib is None else int(cgroup_memory_limit_gib * vmax_hw.GIB)
        ),
        "gpus": gpus,
        "jax_gpu_available": jax_gpu_available and bool(gpus),
        "c_accelerator_available": True,
        "xla_mem_fraction": None,
        "xla_preallocate": False,
    }
    field_names = {f.name for f in dataclasses.fields(vmax_hw.HardwareProfile)}
    if "cpu_eval_accelerator_available" in field_names and cpu_eval_accel is not None:
        kw["cpu_eval_accelerator_available"] = cpu_eval_accel
    return vmax_hw.HardwareProfile(**kw)  # type: ignore[arg-type]


def _gpu(index: int, total_gib: float, free_gib: float, name: str = "Mock GPU") -> vmax_hw.GpuDeviceInfo:
    return vmax_hw.GpuDeviceInfo(
        index=index,
        name=name,
        total_vram_bytes=int(total_gib * vmax_hw.GIB),
        free_vram_bytes=int(free_gib * vmax_hw.GIB),
        uuid=f"GPU-prop-{index:04d}",
    )


def _base_train_config() -> dict:
    cfg_dir = Path(vmax.PATH_TO_APP) / "config"
    with (cfg_dir / "base_config.yaml").open(encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with (cfg_dir / "algorithm" / "sac.yaml").open(encoding="utf-8") as f:
        alg_cfg = yaml.safe_load(f)
    with (cfg_dir / "network" / "base.yaml").open(encoding="utf-8") as f:
        net_cfg = yaml.safe_load(f)
    with (cfg_dir / "network" / "encoder" / "mlp.yaml").open(encoding="utf-8") as f:
        enc_cfg = yaml.safe_load(f)
    base_cfg.pop("defaults", None)
    alg_cfg.pop("defaults", None)
    net_cfg.pop("defaults", None)
    enc_cfg.pop("defaults", None)
    base_cfg["path_dataset"] = test_utils.ROUTE_DATA_PATH
    base_cfg["path_dataset_eval"] = test_utils.ROUTE_DATA_PATH
    base_cfg["algorithm"] = alg_cfg
    base_cfg["network"] = {
        "encoder": enc_cfg,
        "policy": net_cfg.get("policy", alg_cfg["network"]["policy"]),
        "value": alg_cfg["network"]["value"],
    }
    return base_cfg


def _make_rg(num_rg: int = 128, *, seed: int = 0) -> wm_dt.RoadgraphPoints:
    rng = np.random.default_rng(seed)
    q = max(1, num_rg // 4)
    rg_x = np.zeros((num_rg,), dtype=np.float32)
    rg_y = np.zeros((num_rg,), dtype=np.float32)
    rg_z = np.zeros((num_rg,), dtype=np.float32)
    rg_dx = np.ones((num_rg,), dtype=np.float32)
    rg_dy = np.zeros((num_rg,), dtype=np.float32)
    rg_ids = np.ones((num_rg,), dtype=np.int32)
    rg_types = np.full((num_rg,), 2, dtype=np.int32)
    rg_valid = np.ones((num_rg,), dtype=np.bool_)

    xs = np.linspace(-20.0, 200.0, q, dtype=np.float32)
    rg_x[:q], rg_y[:q], rg_dx[:q], rg_ids[:q], rg_types[:q] = xs, 0.0, 1.0, 10, 2
    end2 = min(num_rg, 2 * q)
    if end2 > q:
        rg_x[q:end2] = np.linspace(200.0, -20.0, end2 - q, dtype=np.float32)
        rg_y[q:end2], rg_dx[q:end2], rg_ids[q:end2], rg_types[q:end2] = 4.0, -1.0, 11, 2
    end3 = min(num_rg, 3 * q)
    if end3 > end2:
        h = (end3 - end2) // 2
        rg_x[end2 : end2 + h] = np.linspace(-20.0, 200.0, h, dtype=np.float32)
        rg_y[end2 : end2 + h], rg_dx[end2 : end2 + h] = -5.0, 1.0
        rg_ids[end2 : end2 + h], rg_types[end2 : end2 + h] = 20, 15
        rg_x[end2 + h : end3] = np.linspace(200.0, -20.0, end3 - end2 - h, dtype=np.float32)
        rg_y[end2 + h : end3], rg_dx[end2 + h : end3] = 9.0, -1.0
        rg_ids[end2 + h : end3], rg_types[end2 + h : end3] = 21, 15
    rem = num_rg - end3
    if rem > 0:
        rg_x[end3:] = np.linspace(-20.0, 200.0, rem, dtype=np.float32) + rng.uniform(-0.1, 0.1, rem).astype(np.float32)
        rg_y[end3:], rg_ids[end3:], rg_types[end3:] = 2.0, 30, 6
    return wm_dt.RoadgraphPoints(
        x=jnp.asarray(rg_x), y=jnp.asarray(rg_y), z=jnp.asarray(rg_z),
        dir_x=jnp.asarray(rg_dx), dir_y=jnp.asarray(rg_dy), dir_z=jnp.zeros((num_rg,), jnp.float32),
        ids=jnp.asarray(rg_ids), types=jnp.asarray(rg_types), valid=jnp.asarray(rg_valid),
    )


def _make_scenario(
    *,
    num_objects: int = 6,
    num_timesteps: int = 25,
    num_rg_points: int = 160,
    num_paths: int = 2,
    num_path_points: int = 300,
    num_tl: int = 4,
    seed: int = 0,
) -> wm_dt.SimulatorState:
    rng = np.random.default_rng(seed)
    t = np.arange(num_timesteps, dtype=np.float32) * 0.1
    x = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    y = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    vx = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    vy = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    yaw = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    x[0] = 8.0 * t + rng.uniform(-0.5, 0.5)
    y[0] = 0.2 * np.sin(0.5 * t)
    vx[0], vy[0] = 8.0, 0.1 * np.cos(0.5 * t)
    yaw[0] = np.arctan2(vy[0], vx[0])
    for i in range(1, num_objects):
        x[i], y[i], vx[i] = 15.0 + 12.0 * i + 6.0 * t, ((-1) ** i) * (4.0 + 2.0 * i), 6.0

    ts_row = (np.arange(num_timesteps, dtype=np.int32) * 100_000)[None, :]
    traj = wm_dt.Trajectory(
        x=jnp.asarray(x), y=jnp.asarray(y), z=jnp.zeros_like(jnp.asarray(x)),
        vel_x=jnp.asarray(vx), vel_y=jnp.asarray(vy), yaw=jnp.asarray(yaw),
        length=jnp.full((num_objects, num_timesteps), 4.5, jnp.float32),
        width=jnp.full((num_objects, num_timesteps), 2.0, jnp.float32),
        height=jnp.full((num_objects, num_timesteps), 1.6, jnp.float32),
        valid=jnp.ones((num_objects, num_timesteps), jnp.bool_),
        timestamp_micros=jnp.asarray(np.broadcast_to(ts_row, (num_objects, num_timesteps)).copy()),
    )
    is_sdc = jnp.arange(num_objects) == 0
    meta = wm_dt.ObjectMetadata(
        ids=jnp.arange(num_objects, dtype=jnp.int32),
        object_types=jnp.ones((num_objects,), jnp.int32),
        is_sdc=is_sdc, is_modeled=jnp.ones((num_objects,), jnp.bool_),
        is_valid=jnp.ones((num_objects,), jnp.bool_),
        objects_of_interest=jnp.zeros((num_objects,), jnp.bool_), is_controlled=is_sdc,
    )
    rg = _make_rg(num_rg_points, seed=seed)
    px = np.linspace(-5.0, 145.0, num_path_points, dtype=np.float32)
    sp_x = np.broadcast_to(px[None, :], (num_paths, num_path_points)).copy()
    sp_y = np.stack([np.full((num_path_points,), 0.0 if p == 0 else 3.5 * p, np.float32) for p in range(num_paths)])
    sp_arc = sp_x - sp_x[:, :1]
    sp_ids = np.stack([np.full((num_path_points,), 10 + p, np.int32) for p in range(num_paths)])
    sp_onr = np.array([[p == 0] for p in range(num_paths)], dtype=np.bool_)
    sdc_paths = wm_dt.Paths(
        x=jnp.asarray(sp_x), y=jnp.asarray(sp_y), z=jnp.zeros((num_paths, num_path_points), jnp.float32),
        ids=jnp.asarray(sp_ids), valid=jnp.ones((num_paths, num_path_points), jnp.bool_),
        arc_length=jnp.asarray(sp_arc), on_route=jnp.asarray(sp_onr),
    )
    tl = wm_dt.TrafficLights(
        x=jnp.full((num_tl, num_timesteps), 50.0, jnp.float32),
        y=jnp.broadcast_to(jnp.linspace(-3.0, 3.0, num_tl, jnp.float32)[:, None], (num_tl, num_timesteps)),
        z=jnp.zeros((num_tl, num_timesteps), jnp.float32),
        state=jnp.full((num_tl, num_timesteps), 6, jnp.int32),
        lane_ids=jnp.broadcast_to(jnp.arange(10, 10 + num_tl, dtype=jnp.int32)[:, None], (num_tl, num_timesteps)),
        valid=jnp.ones((num_tl, num_timesteps), jnp.bool_),
    )
    return wm_dt.SimulatorState(
        sim_trajectory=traj, log_trajectory=traj, log_traffic_light=tl,
        object_metadata=meta, timestep=jnp.int32(0), roadgraph_points=rg, sdc_paths=sdc_paths,
    )


def _stack_sc(scenarios: list[wm_dt.SimulatorState], with_extra_dim: bool = True) -> wm_dt.SimulatorState:
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *scenarios)
    return jax.tree.map(lambda x: x[:, jnp.newaxis], stacked) if with_extra_dim else stacked


# ===========================================================================
# Group E: Training, TrainUtils, Trackio, Safetensors (14 CPU-testable bugs)
# ===========================================================================


@pt.forall(
    trials=10,
    seed=pt.integers(0, 10_000),
)
def test_bug_30_str2bool_valid_and_argument_type_error(seed: int):
    """[V_MAXFX-BUG-30] str2bool returns exact bool for valid inputs and raises ArgumentTypeError on invalid strings."""
    rng = np.random.default_rng(seed)
    valid_pool: list[bool | str] = [
        True, False, "yes", "YES", "true", "True", "t", "y", "1", "no", "NO", "false", "f", "n", "0",
    ]
    bad_pool = ["maybe", "", "2", "tru", "fals", "on", "off", "xyz"]
    for idx in rng.permutation(len(valid_pool)):
        val = valid_pool[int(idx)]
        got = train_utils.str2bool(val)
        assert isinstance(got, bool)
        expected = val if isinstance(val, bool) else val.lower() in ("yes", "true", "t", "y", "1")
        assert got is expected
    for bad in bad_pool:
        with pytest.raises(argparse.ArgumentTypeError):
            train_utils.str2bool(bad)


@pt.forall(
    trials=10,
    depth=pt.integers(1, 4),
    debug_flag=pt.booleans(),
    perf_flag=pt.booleans(),
    seed=pt.integers(0, 1000),
)
def test_bug_31_log_metrics_none_save_params_mkdir_and_xla_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int, debug_flag: bool, perf_flag: bool, seed: int,
):
    """[V_MAXFX-BUG-31] log_metrics(None) no-ops, save_params creates parents, apply_xla_flags honors cache env."""
    train_utils.log_metrics(num_steps=10, metrics=None, total_timesteps=None, writer=None)
    nested = tmp_path.joinpath(*[f"d{seed}_{i}" for i in range(depth)], "model.safetensors")
    train_utils.save_params(nested, {"w": np.array([1.0, 2.0], dtype=np.float32)})
    assert nested.is_file()

    cache_dir = str(tmp_path / f"jax_cache_{seed}")
    old_xla = os.environ.get("XLA_FLAGS")
    old_cache = jax.config.jax_compilation_cache_dir
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", cache_dir)
    try:
        train_utils.apply_xla_flags({"debug_flag": debug_flag, "perf_flag": perf_flag, "cache_flag": True})
        assert jax.config.jax_compilation_cache_dir == cache_dir
    finally:
        jax.config.update("jax_compilation_cache_dir", old_cache)
        if old_xla is None:
            os.environ.pop("XLA_FLAGS", None)
        else:
            os.environ["XLA_FLAGS"] = old_xla


def test_bug_32_trackio_writer_finish_restores_env_and_module_dirs(tmp_path: Path):
    """[V_MAXFX-BUG-32] TrackioWriter.finish restores TRACKIO_DIR & all trackio.* constants without leaking HF_HOME."""
    def _run_case(case: str) -> str:
        hf_home = tmp_path / f"hf_{case}"
        prior_dir = tmp_path / f"prior_{case}"
        run_dir = tmp_path / f"run_{case}"
        store_dir = tmp_path / f"store_{case}"
        code = f"""
import os, sys
from pathlib import Path
from vmax.scripts.training import train_utils

case = {case!r}
prior = Path({str(prior_dir)!r}).resolve()
hf = Path({str(hf_home)!r}).resolve()
store = Path({str(store_dir)!r}).resolve()
run_d = Path({str(run_dir)!r}).resolve()

if case == "hot_custom":
    import trackio, trackio.utils, trackio.sqlite_storage, trackio.bucket_storage, trackio.registry_bucket
    assert trackio.utils.TRACKIO_DIR == prior

prev_env = os.environ.get("TRACKIO_DIR")
with train_utils.TrackioWriter(run_d, project="p32", run_name="r32", trackio_dir=store) as w:
    w.log({{"loss": 0.5}}, step=1)

assert os.environ.get("TRACKIO_DIR") == prev_env
assert not (hf / "trackio").exists(), "HF_HOME/trackio leaked!"
if case != "cold_unset":
    assert not prior.exists()
    for m_name in ("trackio", "trackio.utils", "trackio.sqlite_storage", "trackio.bucket_storage"):
        mod = sys.modules.get(m_name)
        if mod is not None and hasattr(mod, "TRACKIO_DIR"):
            assert Path(mod.TRACKIO_DIR) == prior
print("TRACKIO_RESTORE_OK")
"""
        extra = {"HF_HOME": str(hf_home)}
        unset: tuple[str, ...] = ("TRACKIO_DIR",) if case == "cold_unset" else ()
        if case != "cold_unset":
            extra["TRACKIO_DIR"] = str(prior_dir)
        return _run_py(code, extra_env=extra, unset_env=unset)

    with ThreadPoolExecutor(max_workers=3) as pool:
        outs = list(pool.map(_run_case, ["cold_custom", "cold_unset", "hot_custom"]))
    assert all("TRACKIO_RESTORE_OK" in o for o in outs)


def test_bug_33_trackio_init_failure_rollback_and_train_finally(tmp_path: Path):
    """[V_MAXFX-BUG-33] TrackioWriter.__init__ rolls back on BaseException; train.run closes writer on error."""
    def _run_case(spec: tuple[str, bool]) -> str:
        exc_name, hot_import = spec
        hf_home = tmp_path / f"hf33_{exc_name}_{hot_import}"
        prior_dir = tmp_path / f"prior33_{exc_name}_{hot_import}"
        store_dir = tmp_path / f"store33_{exc_name}_{hot_import}"
        code = f"""
import os, sys
from pathlib import Path
from unittest import mock
from vmax.scripts.training import train_utils

prior = Path({str(prior_dir)!r}).resolve()
hf = Path({str(hf_home)!r}).resolve()
store = Path({str(store_dir)!r}).resolve()
if {hot_import!r}:
    import trackio, trackio.utils, trackio.sqlite_storage
    assert trackio.utils.TRACKIO_DIR == prior

import trackio as _tr
exc_cls = {exc_name}
with mock.patch.object(_tr, "init", side_effect=exc_cls("boom")):
    try:
        train_utils.TrackioWriter(store.parent / "run", project="p33", run_name="r33", trackio_dir=store)
    except exc_cls:
        pass
    else:
        raise AssertionError("Expected exception")

assert os.environ.get("TRACKIO_DIR") == str(prior)
assert Path(_tr.utils.TRACKIO_DIR) == prior
assert not (hf / "trackio").exists()
print("ROLLBACK_OK")
"""
        return _run_py(code, extra_env={"HF_HOME": str(hf_home), "TRACKIO_DIR": str(prior_dir)})

    with ThreadPoolExecutor(max_workers=2) as pool:
        outs = list(pool.map(_run_case, [("RuntimeError", True), ("KeyboardInterrupt", False)]))
    assert all("ROLLBACK_OK" in o for o in outs)

    # Also verify train.run calls writer.finish() via try...finally when train_fn raises.
    cfg = _base_train_config()
    cfg["eval_freq"] = 0
    finished = {"called": False}

    class _FakeWriter:
        def finish(self):
            finished["called"] = True

    with (
        mock.patch.object(train_utils, "apply_xla_flags"),
        mock.patch.object(train_utils, "get_and_print_device_info", return_value=1),
        mock.patch.object(train_utils, "print_hyperparameters"),
        mock.patch.object(train_utils, "setup_tracker", return_value=_FakeWriter()),
        mock.patch.object(train_mod.simulator, "make_data_generator", return_value=iter(())),
        mock.patch.object(train_mod.simulator, "make_env_for_training", return_value=object()),
        mock.patch.object(train_mod.learning, "get_train_fn", return_value=mock.Mock(side_effect=RuntimeError("fail"))),
        mock.patch("hydra.core.hydra_config.HydraConfig.get") as h_get,
    ):
        h_get.return_value.runtime.output_dir = str(tmp_path / "exp" / "run")
        with pytest.raises(RuntimeError, match="fail"):
            train_mod.run.__wrapped__(OmegaConf.create(cfg))
    assert finished["called"] is True


@pt.forall(
    trials=15,
    enc_type=pt.sampled_from(["none", "mlp", "wayformer"]),
    val_kind=pt.sampled_from(["layers", "none_layers", "omit_value"]),
    has_alg_net=pt.booleans(),
    reps=pt.integers(1, 3),
)
def test_bug_44_build_config_dicts_immutability_and_missing_value(
    enc_type: str, val_kind: str, has_alg_net: bool, reps: int,
):
    """[V_MAXFX-BUG-44] build_config_dicts never mutates caller config, is idempotent, and handles missing 'value'."""
    cfg = _base_train_config()
    cfg["network"]["encoder"]["type"] = enc_type
    if val_kind == "layers":
        cfg["network"]["value"] = {"layer_sizes": [64]}
    elif val_kind == "none_layers":
        cfg["network"]["value"] = {"layer_sizes": None}
    else:
        cfg["network"].pop("value", None)
    if not has_alg_net:
        cfg["algorithm"].pop("network", None)

    snap = copy.deepcopy(cfg)
    hw = _make_hw(physical_cores=8, available_ram_gib=32.0, gpus=(), jax_gpu_available=False)
    results = [train_utils.build_config_dicts(cfg, hardware=hw) for _ in range(reps)]
    assert cfg == snap
    for env_c, run_c in results:
        assert env_c == results[0][0]
        assert run_c == results[0][1]
        if val_kind in ("none_layers", "omit_value"):
            assert "value" not in run_c["network_config"]
        else:
            assert run_c["network_config"]["value"] == {"layer_sizes": [64]}


@pt.forall(trials=8, auto_fields=pt.booleans())
def test_bug_45_train_probes_hardware_before_jax_device_init(tmp_path: Path, auto_fields: bool):
    """[V_MAXFX-BUG-45] train.run calls build_config_dicts strictly before get_and_print_device_info."""
    cfg = _base_train_config()
    cfg["eval_freq"] = 0
    if auto_fields:
        cfg["num_envs"] = "auto"
        cfg["num_workers"] = "auto"
        cfg["prefetch_size"] = "auto"
        cfg["num_scenario_per_eval"] = "auto"

    events: list[str] = []
    real_build = train_utils.build_config_dicts
    hw = _make_hw(physical_cores=8, available_ram_gib=32.0, gpus=(), jax_gpu_available=False)

    def _spy_build(c):
        events.append("build_config_dicts")
        return real_build(c, hardware=hw)

    def _spy_dev():
        events.append("get_and_print_device_info")
        return 1

    with (
        mock.patch.object(train_utils, "apply_xla_flags"),
        mock.patch.object(train_utils, "build_config_dicts", side_effect=_spy_build),
        mock.patch.object(train_utils, "get_and_print_device_info", side_effect=_spy_dev),
        mock.patch.object(train_utils, "print_hyperparameters"),
        mock.patch.object(train_utils, "setup_tracker", return_value=mock.Mock()),
        mock.patch.object(train_mod.simulator, "make_data_generator", return_value=iter(())),
        mock.patch.object(train_mod.simulator, "make_env_for_training", return_value=object()),
        mock.patch.object(train_mod.learning, "get_train_fn", return_value=mock.Mock()),
        mock.patch("hydra.core.hydra_config.HydraConfig.get") as h_get,
    ):
        h_get.return_value.runtime.output_dir = str(tmp_path / "exp" / "run45")
        train_mod.run.__wrapped__(OmegaConf.create(cfg))
    assert events[:2] == ["build_config_dicts", "get_and_print_device_info"]


@pt.forall(
    trials=10,
    auto_mask=pt.tuples(pt.booleans(), pt.booleans(), pt.booleans(), pt.booleans(), pt.booleans()),
    has_gpu=pt.booleans(),
)
def test_bug_46_train_logs_resolved_values_never_auto(
    tmp_path: Path, auto_mask: tuple[bool, bool, bool, bool, bool], has_gpu: bool,
):
    """[V_MAXFX-BUG-46] train.run passes concrete resolved ints/bools (never 'auto') to print/tracker."""
    cfg = _base_train_config()
    cfg["eval_freq"] = 0
    fields = ("num_envs", "num_scenario_per_eval", "num_workers", "prefetch_size", "distributed")
    defaults = (2, 8, 2, 2, False)
    for name, is_a, val in zip(fields, auto_mask, defaults, strict=True):
        cfg[name] = "auto" if is_a else val

    hw = (
        _make_hw(physical_cores=16, available_ram_gib=64.0, gpus=(_gpu(0, 24.0, 22.0),))
        if has_gpu
        else _make_hw(physical_cores=8, available_ram_gib=32.0, gpus=(), jax_gpu_available=False)
    )
    seen_hp: list[dict] = []
    seen_tr: list[dict] = []
    real_build = train_utils.build_config_dicts

    with (
        mock.patch.object(train_utils, "apply_xla_flags"),
        mock.patch.object(train_utils, "build_config_dicts", side_effect=lambda c: real_build(c, hardware=hw)),
        mock.patch.object(train_utils, "get_and_print_device_info", return_value=1),
        mock.patch.object(train_utils, "print_hyperparameters", side_effect=lambda d: seen_hp.append(dict(d))),
        mock.patch.object(
            train_utils,
            "setup_tracker",
            side_effect=lambda _p, config=None, **_kw: (seen_tr.append(dict(config)), mock.Mock())[1],
        ),
        mock.patch.object(train_mod.simulator, "make_data_generator", return_value=iter(())),
        mock.patch.object(train_mod.simulator, "make_env_for_training", return_value=object()),
        mock.patch.object(train_mod.learning, "get_train_fn", return_value=mock.Mock()),
        mock.patch("hydra.core.hydra_config.HydraConfig.get") as h_get,
    ):
        h_get.return_value.runtime.output_dir = str(tmp_path / "exp" / "run46")
        train_mod.run.__wrapped__(OmegaConf.create(cfg))

    for logged in (seen_hp[0], seen_tr[0]):
        for name in ("num_envs", "num_scenario_per_eval", "num_workers", "prefetch_size"):
            assert isinstance(logged[name], int) and not isinstance(logged[name], bool)
            assert logged[name] >= 1
        assert isinstance(logged["distributed"], bool)


@pt.forall(
    trials=4,
    seed=pt.integers(0, 1000),
)
def test_bug_52_train_eval_batch_dims_no_zero_or_dropped_scenarios(tmp_path: Path, seed: int):
    """[V_MAXFX-BUG-52] train.run eval_batch_dims satisfies d0*d1 == n_eval for all n_eval >= 1."""
    rng = np.random.default_rng(seed)
    n_evals = [1, 2, 4, 7, 8, 9, 10, 15, 16, 20, 64, 100]
    hw = _make_hw(physical_cores=8, available_ram_gib=32.0, gpus=(), jax_gpu_available=False)
    real_build = train_utils.build_config_dicts
    for n_eval in n_evals:
        use_dist = bool(rng.integers(0, 2))
        cfg = _base_train_config()
        cfg["eval_freq"] = 1
        cfg["num_scenario_per_eval"] = n_eval
        cfg["distributed"] = use_dist
        cfg["num_envs"] = 2
        cfg["num_workers"] = 1
        cfg["prefetch_size"] = 1

        calls: list[dict] = []

        def _spy_dg(_calls=calls, **kwargs):
            _calls.append(kwargs)
            return iter(["dummy_eval_scenario"])

        with (
            mock.patch.object(train_utils, "apply_xla_flags"),
            mock.patch.object(train_utils, "build_config_dicts", side_effect=lambda c: real_build(c, hardware=hw)),
            mock.patch.object(train_utils, "get_and_print_device_info", return_value=2 if use_dist else 1),
            mock.patch.object(train_utils, "print_hyperparameters"),
            mock.patch.object(train_utils, "setup_tracker", return_value=mock.Mock()),
            mock.patch.object(train_mod.simulator, "make_data_generator", side_effect=_spy_dg),
            mock.patch.object(train_mod.simulator, "make_env_for_training", return_value=object()),
            mock.patch.object(train_mod.learning, "get_train_fn", return_value=mock.Mock()),
            mock.patch("hydra.core.hydra_config.HydraConfig.get") as h_get,
        ):
            h_get.return_value.runtime.output_dir = str(tmp_path / "exp" / f"run52_{seed}_{n_eval}")
            train_mod.run.__wrapped__(OmegaConf.create(cfg))

        eval_dims = calls[1]["batch_dims"]
        expected_inner = (8, n_eval // 8) if (n_eval >= 8 and n_eval % 8 == 0) else (1, n_eval)
        expected = expected_inner if use_dist else (1, *expected_inner)
        assert eval_dims == expected
        assert all(d >= 1 for d in eval_dims)
        assert math.prod(eval_dims[-2:]) == n_eval


@pt.forall(trials=12, n_dev=pt.sampled_from([1, 2, 4, 8]))
def test_bug_53_get_and_print_device_info_returns_int(n_dev: int):
    """[V_MAXFX-BUG-53] get_and_print_device_info returns an int strictly equal to jax.local_device_count()."""
    with (
        mock.patch.object(jax, "local_device_count", return_value=n_dev),
        mock.patch.object(jax, "local_devices", return_value=[f"cpu:{i}" for i in range(n_dev)]),
    ):
        got = train_utils.get_and_print_device_info()
    assert type(got) is int and got == n_dev


@pt.forall(
    trials=9,
    local_devs=pt.sampled_from([1, 2, 4]),
    req_dist=pt.sampled_from(["auto", True, False]),
)
def test_bug_56_multi_gpu_train_distributed_override_and_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, local_devs: int, req_dist: str | bool,
):
    """[V_MAXFX-BUG-56] Multi-GPU train logs effective distributed consistently and warns iff local_devs>1 & False."""
    cfg = _base_train_config()
    cfg["eval_freq"] = 0
    cfg["distributed"] = req_dist
    cfg["num_envs"] = 2
    cfg["num_workers"] = 1
    cfg["prefetch_size"] = 1

    hw = _make_hw(physical_cores=8, available_ram_gib=32.0, gpus=(), jax_gpu_available=False)
    real_build = train_utils.build_config_dicts
    seen_hp: list[dict] = []
    seen_tr: list[dict] = []
    seen_dg: list[dict] = []

    caplog.clear()
    with (
        caplog.at_level(logging.WARNING, logger=train_mod.__name__),
        mock.patch.object(train_utils, "apply_xla_flags"),
        mock.patch.object(train_utils, "build_config_dicts", side_effect=lambda c: real_build(c, hardware=hw)),
        mock.patch.object(train_utils, "get_and_print_device_info", return_value=local_devs),
        mock.patch.object(train_utils, "print_hyperparameters", side_effect=lambda d: seen_hp.append(dict(d))),
        mock.patch.object(
            train_utils,
            "setup_tracker",
            side_effect=lambda _p, config=None, **_kw: (seen_tr.append(dict(config)), mock.Mock())[1],
        ),
        mock.patch.object(
            train_mod.simulator,
            "make_data_generator",
            side_effect=lambda **kw: (seen_dg.append(kw), iter(()))[1],
        ),
        mock.patch.object(train_mod.simulator, "make_env_for_training", return_value=object()),
        mock.patch.object(train_mod.learning, "get_train_fn", return_value=mock.Mock()),
        mock.patch("hydra.core.hydra_config.HydraConfig.get") as h_get,
    ):
        h_get.return_value.runtime.output_dir = str(tmp_path / "exp" / "run56")
        train_mod.run.__wrapped__(OmegaConf.create(cfg))

    requested_bool = False if req_dist == "auto" else bool(req_dist)
    effective = requested_bool or (local_devs > 1)
    assert seen_hp[0]["distributed"] is effective
    assert seen_tr[0]["distributed"] is effective
    assert seen_dg[0]["distributed"] is effective
    warned = any("Overriding distributed=False" in r.message for r in caplog.records)
    assert warned is (local_devs > 1 and not requested_bool)


def _rand_branch(rng: np.random.Generator) -> dict:
    return {
        "params": {
            "Dense_0": {
                "k": jnp.asarray(rng.standard_normal((4, 6)), jnp.float32),
                "bf": jnp.asarray(rng.standard_normal((6,)), jnp.bfloat16),
                "i": jnp.asarray(rng.integers(-50, 50, size=(3,)), jnp.int32),
                "m": jnp.asarray(rng.choice([True, False], size=(3,)), jnp.bool_),
            },
        },
    }


@pt.forall(
    trials=12,
    cls_tag=pt.sampled_from(["bc", "ppo", "sac", "bc_sac"]),
    backend=pt.sampled_from(["mmap", "pread"]),
    pkl_ext=pt.sampled_from([".pkl", ".PKL"]),
    seed=pt.integers(0, 10_000),
)
def test_bug_115_pickle_removed_and_flax_safetensors_roundtrip(
    tmp_path: Path, cls_tag: str, backend: str, pkl_ext: str, seed: int,
):
    """[V_MAXFX-BUG-115] .pkl rejected everywhere, no ModuleCompatUnpickler, all 4 Flax dataclasses round-trip."""
    assert not hasattr(train_utils, "ModuleCompatUnpickler")
    assert not hasattr(eval_utils, "ModuleCompatUnpickler")

    pkl_path = tmp_path / f"legacy_{seed}{pkl_ext}"
    pkl_path.write_bytes(b"legacy")
    with pytest.raises(ValueError, match="legacy pickle"):
        train_utils.save_params(pkl_path, {"w": np.ones((2,), np.float32)})
    with pytest.raises(ValueError, match="legacy pickle"):
        eval_utils.load_params(pkl_path)
    with pytest.raises(ValueError, match="legacy pickle"):
        eval_utils.load_policy_params(pkl_path)

    rng = np.random.default_rng(seed)
    builders = {
        "bc": lambda: BCNetworkParams(policy=_rand_branch(rng)),
        "ppo": lambda: PPONetworkParams(policy=_rand_branch(rng), value=_rand_branch(rng)),
        "sac": lambda: SACNetworkParams(policy=_rand_branch(rng), value=_rand_branch(rng), target_value=None),
        "bc_sac": lambda: BCSACNetworkParams(
            policy=_rand_branch(rng), value=_rand_branch(rng), target_value=_rand_branch(rng),
        ),
    }
    orig = builders[cls_tag]()
    ckpt = tmp_path / f"ckpt_{cls_tag}_{seed}.safetensors"
    train_utils.save_params(ckpt, orig)
    loaded = eval_utils.load_params(ckpt, backend=backend)
    assert type(loaded) is type(orig)
    for f in dataclasses.fields(orig):
        ov, lv = getattr(orig, f.name), getattr(loaded, f.name)
        if ov is None:
            assert lv is None
        else:
            of, lf = flatten_dict(ov, sep="/"), flatten_dict(lv, sep="/")
            assert set(of) == set(lf)
            for k in of:
                assert lf[k].dtype == of[k].dtype
                np.testing.assert_array_equal(np.asarray(lf[k]), np.asarray(of[k]))


@pt.forall(
    trials=15,
    arr=pt.ndarrays(np.float32, (4, 6), allow_views=True, min_value=-10.0, max_value=10.0),
    reserved_key=pt.sampled_from(["params_cls", "format", "fields", "none_fields", "scalars"]),
    seed=pt.integers(0, 10_000),
)
def test_bug_116_save_params_atomicity_noncontig_object_and_reserved_meta(
    tmp_path: Path, arr: np.ndarray, reserved_key: str, seed: int,
):
    """[V_MAXFX-BUG-116] save_params handles non-contiguous arrays, rejects object/bad leaves, guards reserved meta."""
    sub = tmp_path / f"s116_{seed}"
    ckpt = sub / "model.safetensors"
    train_utils.save_params(ckpt, {"mat": arr}, metadata={reserved_key: "HIJACKED", "user_tag": "ok"})
    loaded = eval_utils.load_params(ckpt)
    np.testing.assert_array_equal(np.asarray(loaded["mat"]), arr)
    with safe_open(str(ckpt), framework="flax") as handle:
        meta = handle.metadata()
        assert meta["user_tag"] == "ok"
        assert meta.get(reserved_key) != "HIJACKED"

    # Reject dtype=object and unsupported leaves with zero stray .tmp files.
    with pytest.raises(ValueError, match="dtype=object"):
        train_utils.save_params(sub / "bad_obj.safetensors", {"o": np.array(["a", "b"], dtype=object)})
    with pytest.raises(TypeError):
        train_utils.save_params(sub / "bad_leaf.safetensors", {"x": object()})
    assert not list(sub.glob("*.tmp"))

    # Simulated failure inside _flax_save_file preserves existing checkpoint atomically.
    before_bytes = ckpt.read_bytes()
    with (
        mock.patch.object(train_utils, "_flax_save_file", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        train_utils.save_params(ckpt, {"mat": np.zeros((2, 2), np.float32)})
    assert ckpt.read_bytes() == before_bytes
    assert not list(sub.glob("*.tmp"))


def test_bug_119_sync_trackio_dir_all_5_modules_and_autonote(tmp_path: Path):
    """[V_MAXFX-BUG-119] sync_trackio_dir updates all 5 Trackio 0.47.1 modules, forces AUTONOTE=0, chmod 0o700."""
    def _run_case(use_rel: bool) -> str:
        dir_a = (tmp_path / f"a_{use_rel}").resolve()
        dir_b = (tmp_path / f"b_{use_rel}").resolve()
        dir_a.mkdir(parents=True, exist_ok=True)
        target_expr = repr(os.path.relpath(dir_b, tmp_path)) if use_rel else repr(str(dir_b))
        code = f"""
import importlib, os, stat
from pathlib import Path
os.chdir({str(tmp_path)!r})
mods = [
    importlib.import_module(m)
    for m in ("trackio", "trackio.utils", "trackio.sqlite_storage", "trackio.bucket_storage", "trackio.registry_bucket")
]
from vmax.scripts.training import train_utils
expected_b = Path({str(dir_b)!r}).resolve()
got = train_utils.sync_trackio_dir({target_expr})
assert got == expected_b
assert os.environ["TRACKIO_LOGBOOK_AUTONOTE"] == "0"
assert (stat.S_IMODE(expected_b.stat().st_mode) & 0o777) == 0o700
for m in mods:
    assert Path(m.TRACKIO_DIR) == expected_b
import trackio
trackio.init(project="p119", name="r119", embed=False, auto_log_gpu=False, auto_log_cpu=False)
trackio.log({{"x": 1.0}}, step=0)
trackio.finish()
assert len(list(expected_b.glob("*.db"))) == 1
assert list(Path({str(dir_a)!r}).glob("*.db")) == []
print("SYNC_5MODS_OK")
"""
        return _run_py(code, extra_env={"TRACKIO_DIR": str(dir_a), "TRACKIO_LOGBOOK_AUTONOTE": "1"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        outs = list(pool.map(_run_case, [False, True]))
    assert all("SYNC_5MODS_OK" in o for o in outs)


@pt.forall(
    trials=6,
    env_subset_mask=pt.integers(1, 63),
)
def test_bug_120_trackio_remote_upload_and_env_leak_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_subset_mask: int,
):
    """[V_MAXFX-BUG-120] Remote Trackio kwargs raise ValueError; remote env vars are stripped during init & restored."""
    import trackio

    for bad_kw_name in ("space_id", "bucket_id", "server_url", "dataset_id", "webhook_url"):
        with pytest.raises(ValueError, match="Remote Trackio uploads"):
            train_utils.TrackioWriter(tmp_path / "run", trackio_dir=tmp_path / "tr", **{bad_kw_name: "remote/x"})

    set_vars: dict[str, str] = {}
    for i, env_k in enumerate(train_utils._TRACKIO_REMOTE_ENV_VARS):
        if (env_subset_mask >> i) & 1:
            val = f"val_{i}"
            monkeypatch.setenv(env_k, val)
            set_vars[env_k] = val
        else:
            monkeypatch.delenv(env_k, raising=False)

    seen_init: list[tuple[dict, dict]] = []

    def _fake_init(**kwargs):
        env_snap = {k: os.environ.get(k) for k in train_utils._TRACKIO_REMOTE_ENV_VARS}
        seen_init.append((kwargs, env_snap))
        return mock.Mock()

    with (
        mock.patch.object(trackio, "init", side_effect=_fake_init),
        mock.patch.object(trackio, "finish"),
        train_utils.TrackioWriter(
            tmp_path / "run2",
            trackio_dir=tmp_path / "tr2",
            auto_log_gpu=True,
            auto_log_cpu=True,
            embed=True,
        ),
    ):
        pass

    init_kw, env_during = seen_init[0]
    assert all(v is None for v in env_during.values())
    assert init_kw["auto_log_gpu"] is False
    assert init_kw["auto_log_cpu"] is False
    assert init_kw["embed"] is False
    for k in ("space_id", "bucket_id", "server_url", "dataset_id", "webhook_url"):
        assert init_kw[k] is None
    for k, v in set_vars.items():
        assert os.environ.get(k) == v


# ===========================================================================
# Group F: Hardware, BuildCuda, Setup.py (7 CPU-testable bugs)
# ===========================================================================


@pt.forall(
    trials=45,
    field=pt.sampled_from(["num_envs", "num_devices", "num_workers", "prefetch_size", "num_scenario_per_eval"]),
    valid_val=pt.sampled_from([1, 12, "8", " 16 ", "auto", "AUTO", None]),
    invalid_val=pt.sampled_from([0, -1, True, False, "0", "-2", "invalid", 1.5, ""]),
)
def test_bug_47_resolve_training_config_consistent_parsing(field: str, valid_val: object, invalid_val: object):
    """[V_MAXFX-BUG-47] resolve_training_config consistently parses all 5 fields and rejects invalid values."""
    hw = _make_hw(physical_cores=16, available_ram_gib=64.0, gpus=(), jax_gpu_available=False)
    cfg = _base_train_config()
    cfg[field] = valid_val
    res = vmax_hw.resolve_training_config(cfg, hardware=hw)
    assert isinstance(res[field], int) and not isinstance(res[field], bool) and res[field] >= 1

    bad_cfg = _base_train_config()
    bad_cfg[field] = invalid_val
    with pytest.raises(ValueError):
        vmax_hw.resolve_training_config(bad_cfg, hardware=hw)


@pt.forall(
    trials=20,
    dist_val=pt.sampled_from(["auto", None, True, False, "true", "false", "1", "0", "yes", "no"]),
    n_gpus=pt.sampled_from([0, 1, 2, 4]),
    bad_dist=pt.sampled_from([2, -1, "maybe"]),
)
def test_bug_54_resolve_training_config_distributed_parsing(dist_val: object, n_gpus: int, bad_dist: object):
    """[V_MAXFX-BUG-54] resolve_training_config parses distributed from bool/auto/strings & resolves auto."""
    gpus = tuple(_gpu(i, 24.0, 22.0) for i in range(n_gpus))
    hw = _make_hw(physical_cores=16, available_ram_gib=64.0, gpus=gpus, jax_gpu_available=bool(gpus))
    cfg = _base_train_config()
    cfg["distributed"] = dist_val
    res = vmax_hw.resolve_training_config(cfg, hardware=hw)
    assert isinstance(res["distributed"], bool)
    if dist_val in ("auto", None):
        assert res["distributed"] is (n_gpus > 1)
    elif isinstance(dist_val, bool):
        assert res["distributed"] is dist_val
    else:
        assert res["distributed"] is (str(dist_val).lower() in ("true", "1", "yes"))

    bad_cfg = _base_train_config()
    bad_cfg["distributed"] = bad_dist
    with pytest.raises(ValueError):
        vmax_hw.resolve_training_config(bad_cfg, hardware=hw)


_BUG92_GATE_DONE = False


@pt.forall(
    trials=8,
    skip_val=pt.sampled_from(["1", "true", "yes", "on"]),
    fail_cmd=pt.booleans(),
)
def test_bug_92_build_cuda_zero_jax_gate_and_atomic_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_val: str, fail_cmd: bool,
):
    """[V_MAXFX-BUG-92] _build_cuda never imports jax, skips cleanly, and writes atomically with cleanup on failure."""
    global _BUG92_GATE_DONE
    if not _BUG92_GATE_DONE:
        code = "import sys, vmax._build_cuda; assert 'jax' not in sys.modules; print('BUILD_NO_JAX_OK')"
        assert "BUILD_NO_JAX_OK" in _run_py(code)
        _BUG92_GATE_DONE = True

    monkeypatch.setenv("VMAX_SKIP_CUDA_BUILD", skip_val)
    assert _build_cuda.build_cuda_library(verbose=False) is None
    monkeypatch.delenv("VMAX_SKIP_CUDA_BUILD", raising=False)

    with mock.patch.object(_build_cuda.sys, "platform", "darwin"):
        assert _build_cuda.build_cuda_library(verbose=False) is None
    with mock.patch.object(_build_cuda, "find_nvcc", return_value=None):
        assert _build_cuda.build_cuda_library(verbose=False) is None
    with mock.patch.object(_build_cuda, "find_xla_ffi_include_dir", return_value=None):
        assert _build_cuda.build_cuda_library(verbose=False) is None

    cu_f = tmp_path / "dummy.cu"
    cu_f.write_text("// dummy\n", encoding="utf-8")
    out_so = tmp_path / "out" / "libvmax_cuda.so"
    out_so.unlink(missing_ok=True)
    out_so.with_suffix(".so.tmp").unlink(missing_ok=True)

    def _fake_run(cmd, check=True):
        del check
        tmp_out = Path(cmd[cmd.index("-o") + 1])
        tmp_out.write_bytes(b"ELF_TMP")
        if fail_cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return mock.Mock(returncode=0)

    with (
        mock.patch.object(_build_cuda, "find_nvcc", return_value="/usr/bin/nvcc"),
        mock.patch.object(_build_cuda, "find_xla_ffi_include_dir", return_value=tmp_path),
        mock.patch.object(_build_cuda.subprocess, "run", side_effect=_fake_run),
    ):
        if fail_cmd:
            with pytest.raises(subprocess.CalledProcessError):
                _build_cuda.build_cuda_library(cu_path=cu_f, output_path=out_so, verbose=False)
            assert not out_so.exists()
            assert not out_so.with_suffix(".so.tmp").exists()
        else:
            built = _build_cuda.build_cuda_library(cu_path=cu_f, output_path=out_so, verbose=False)
            assert built == out_so.resolve() and out_so.read_bytes() == b"ELF_TMP"
            assert not out_so.with_suffix(".so.tmp").exists()


class _StubSetuptoolsDist:
    def __init__(self, attrs=None):
        del attrs
        self._cmds: dict[str, object] = {}

    def get_command_obj(self, name: str):
        return self._cmds.get(name)

    def has_ext_modules(self) -> bool:
        return False


class _StubSetuptoolsBuildPy:
    def __init__(self, dist=None):
        self.distribution = dist

    def initialize_options(self) -> None:
        pass

    def run(self) -> None:
        pass

    def get_outputs(self, include_bytecode: int = 1) -> list[str]:
        del include_bytecode
        return []


class _StubSetuptoolsBdistWheel:
    def __init__(self, dist):
        self.distribution = dist
        self.skip_build = False
        self.root_is_pure = True

    def initialize_options(self) -> None:
        self.skip_build = False
        self.root_is_pure = True

    def run_command(self, name: str) -> None:
        del name

    def run(self) -> None:
        pass

    def get_tag(self) -> tuple[str, str, str]:
        return ("cp313", "cp313", "linux_x86_64")


def _load_setup_bdist_cls():
    """Load BdistWheelWithOptionalCuda from setup.py cleanly without requiring setuptools installed."""
    st_mod = types.ModuleType("setuptools")
    st_mod.Extension = lambda *a, **kw: None  # type: ignore[attr-defined]
    st_mod.setup = lambda *a, **kw: None  # type: ignore[attr-defined]
    cmd_mod = types.ModuleType("setuptools.command")
    bp_mod = types.ModuleType("setuptools.command.build_py")
    bp_mod.build_py = _StubSetuptoolsBuildPy  # type: ignore[attr-defined]
    bw_mod = types.ModuleType("setuptools.command.bdist_wheel")
    bw_mod.bdist_wheel = _StubSetuptoolsBdistWheel  # type: ignore[attr-defined]

    spec = importlib.util.spec_from_file_location("_vmax_setup_mod", _REPO_ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    stubs = {
        "setuptools": st_mod,
        "setuptools.command": cmd_mod,
        "setuptools.command.build_py": bp_mod,
        "setuptools.command.bdist_wheel": bw_mod,
    }
    with mock.patch.dict(sys.modules, stubs):
        spec.loader.exec_module(mod)
    return mod.BdistWheelWithOptionalCuda, _StubSetuptoolsDist, _StubSetuptoolsBdistWheel


@pt.forall(
    trials=12,
    so_state=pt.sampled_from(["none", "missing", "exists"]),
    skip_build=pt.booleans(),
    raise_in_super=pt.booleans(),
)
def test_bug_93_bdist_wheel_native_cuda_tag_and_hook_restore(
    tmp_path: Path, so_state: str, skip_build: bool, raise_in_super: bool,
):
    """[V_MAXFX-BUG-93] BdistWheelWithOptionalCuda sets non-pure py3-none-plat tag for CUDA .so & restores hooks."""
    bdist_cls, dist_cls, base_bdist = _load_setup_bdist_cls()
    dist = dist_cls({"name": "V-MaxFX", "version": "0.2.1"})
    cmd = bdist_cls(dist)
    cmd.initialize_options()
    cmd.skip_build = skip_build
    cmd.root_is_pure = True

    so_file = tmp_path / "libvmax_cuda.so"
    if so_state == "exists":
        so_file.write_bytes(b"\x7fELF")
    else:
        so_file.unlink(missing_ok=True)
    built_so = None if so_state == "none" else so_file

    fake_build_py = mock.Mock(_built_cuda_so=built_so)
    fake_build_ext = mock.Mock(get_outputs=mock.Mock(return_value=[]))
    orig_has_ext = dist.has_ext_modules

    def _get_cmd(name: str):
        return fake_build_py if name == "build_py" else fake_build_ext

    super_run = mock.Mock(side_effect=RuntimeError("boom") if raise_in_super else None)
    with (
        mock.patch.object(dist, "get_command_obj", side_effect=_get_cmd),
        mock.patch.object(cmd, "run_command"),
        mock.patch.object(base_bdist, "run", super_run),
        mock.patch.object(base_bdist, "get_tag", return_value=("cp313", "cp313", "linux_x86_64")),
    ):
        if raise_in_super:
            with pytest.raises(RuntimeError, match="boom"):
                cmd.run()
        else:
            cmd.run()
        tag = cmd.get_tag()

    assert cmd.skip_build is skip_build
    assert dist.has_ext_modules == orig_has_ext
    assert dist.has_ext_modules() is False
    if so_state == "exists":
        assert cmd.root_is_pure is False
        assert tag == ("py3", "none", "linux_x86_64")
    else:
        assert cmd.root_is_pure is True


@pt.forall(
    trials=20,
    n_gpus=pt.integers(0, 3),
    seed=pt.integers(0, 10_000),
    inject_error=pt.booleans(),
)
def test_bug_94_self_allocator_vram_adjustment(n_gpus: int, seed: int, inject_error: bool):
    """[V_MAXFX-BUG-94] _adjust_hardware_for_self_allocators credits only idle self pool bytes & skips imports."""
    rng = np.random.default_rng(seed)
    gpus = []
    jax_stats = []
    torch_res = []
    torch_alloc = []
    for i in range(n_gpus):
        tot = int(rng.integers(8, 80)) * vmax_hw.GIB
        raw_free = int(rng.uniform(0.05, 0.5) * tot)
        j_in_use = int(rng.uniform(0.0, 0.2) * tot)
        j_pool = j_in_use + int(rng.uniform(0.0, 0.3) * tot)
        t_alloc = int(rng.uniform(0.0, 0.15) * tot)
        t_res = t_alloc + int(rng.uniform(0.0, 0.2) * tot)
        gpus.append(vmax_hw.GpuDeviceInfo(i, f"G{i}", tot, raw_free, f"u{i}"))
        jax_stats.append({"pool_bytes": j_pool, "bytes_in_use": j_in_use})
        torch_res.append(t_res)
        torch_alloc.append(t_alloc)

    hw = _make_hw(gpus=tuple(gpus), jax_gpu_available=bool(gpus))

    class _FakeDev:
        def __init__(self, st):
            self._st = st

        def memory_stats(self):
            if inject_error:
                raise RuntimeError("stats fail")
            return self._st

    fake_jax = mock.Mock()
    fake_jax._src.xla_bridge.backends_are_initialized.return_value = True
    fake_jax._src.xla_bridge._backends = {"cuda": object()}
    fake_jax.local_devices.return_value = [_FakeDev(s) for s in jax_stats]

    fake_torch = mock.Mock()
    fake_torch.cuda.is_initialized.return_value = True
    fake_torch.cuda.device_count.return_value = n_gpus
    fake_torch.cuda.memory_reserved.side_effect = (
        RuntimeError("torch fail") if inject_error else (lambda i: torch_res[i])
    )
    fake_torch.cuda.memory_allocated.side_effect = lambda i: torch_alloc[i]

    with mock.patch.dict(sys.modules, {"jax": fake_jax, "torch": fake_torch}):
        adj = vmax_hw._adjust_hardware_for_self_allocators(hw)

    for i, g in enumerate(gpus):
        if inject_error:
            expected_free = g.free_vram_bytes
        else:
            j_reclaim = max(0, jax_stats[i]["pool_bytes"] - jax_stats[i]["bytes_in_use"])
            t_reclaim = max(0, torch_res[i] - torch_alloc[i])
            expected_free = min(g.total_vram_bytes, g.free_vram_bytes + j_reclaim + t_reclaim)
        assert adj.gpus[i].free_vram_bytes == expected_free


@pt.forall(
    trials=4,
    seed=pt.integers(0, 10_000),
)
def test_bug_123_bdist_wheel_preserves_cpython_abi_tag(tmp_path: Path, seed: int):
    """[V_MAXFX-BUG-123] BdistWheelWithOptionalCuda preserves CPython ABI tag across all 4 (cuda, cpython) combos."""
    bdist_cls, dist_cls, base_bdist = _load_setup_bdist_cls()
    py_tag = f"cp3{11 + (seed % 3)}"
    plat_tag = "linux_x86_64" if seed % 2 == 0 else "manylinux_2_28_x86_64"

    for has_cuda in (False, True):
        for has_cpython in (False, True):
            sub_dir = tmp_path / f"b123_{seed}_{int(has_cuda)}_{int(has_cpython)}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            dist = dist_cls({"name": "V-MaxFX", "version": "0.2.1"})
            cmd = bdist_cls(dist)
            cmd.initialize_options()
            cmd.skip_build = True
            cmd.root_is_pure = True

            cuda_so = sub_dir / "libvmax_cuda.so"
            ext_so = sub_dir / f"_cpu_eval_c.{py_tag}-x86_64-linux-gnu.so"
            if has_cuda:
                cuda_so.write_bytes(b"\x7fELF")
            if has_cpython:
                ext_so.write_bytes(b"\x7fELF")

            fake_build_py = mock.Mock(_built_cuda_so=cuda_so if has_cuda else None)
            fake_build_ext = mock.Mock(get_outputs=mock.Mock(return_value=[str(ext_so)] if has_cpython else []))

            with (
                mock.patch.object(
                    dist,
                    "get_command_obj",
                    side_effect=lambda n, bp=fake_build_py, be=fake_build_ext: bp if n == "build_py" else be,
                ),
                mock.patch.object(base_bdist, "run"),
                mock.patch.object(base_bdist, "get_tag", return_value=(py_tag, py_tag, plat_tag)),
            ):
                cmd.run()
                tag = cmd.get_tag()

            if has_cpython:
                assert cmd.root_is_pure is False
                assert tag == (py_tag, py_tag, plat_tag)
            elif has_cuda:
                assert cmd.root_is_pure is False
                assert tag == ("py3", "none", plat_tag)
            else:
                assert cmd.root_is_pure is True


@pt.forall(
    trials=16,
    cores=pt.sampled_from([4, 8, 16, 32, 64]),
    policy_type=pt.sampled_from(["external", "expert", "ai"]),
    disable_cpu=pt.booleans(),
)
def test_bug_124_cpu_train_num_envs_isolation_and_tight_cgroup_ram_cap(
    monkeypatch: pytest.MonkeyPatch, cores: int, policy_type: str, disable_cpu: bool,
):
    """[V_MAXFX-BUG-124] cpu_eval_accelerator_available does not alter CPU train num_envs; tight RAM clamps eval bs."""
    if disable_cpu:
        monkeypatch.setenv("VMAX_DISABLE_CPU_KERNELS", "1")
    else:
        monkeypatch.delenv("VMAX_DISABLE_CPU_KERNELS", raising=False)

    hw_off = _make_hw(
        physical_cores=cores, available_ram_gib=64.0, gpus=(), jax_gpu_available=False, cpu_eval_accel=False,
    )
    hw_on = _make_hw(
        physical_cores=cores, available_ram_gib=64.0, gpus=(), jax_gpu_available=False, cpu_eval_accel=True,
    )
    rec_off = vmax_hw.recommend_vmax_runtime_config(hardware=hw_off, workload="train", policy_type=policy_type)
    rec_on = vmax_hw.recommend_vmax_runtime_config(hardware=hw_on, workload="train", policy_type=policy_type)
    assert rec_off.num_envs == rec_on.num_envs

    # Tight 2 GiB cgroup / 1.5 GiB available RAM strictly bounds CPU eval batch_size while manual override wins.
    hw_tight = _make_hw(
        physical_cores=cores, total_ram_gib=2.0, available_ram_gib=1.5, cgroup_memory_limit_gib=2.0,
        gpus=(), jax_gpu_available=False,
    )
    rec_tight = vmax_hw.recommend_vmax_runtime_config(hardware=hw_tight, workload="eval", policy_type=policy_type)
    sc_bytes = vmax_hw.estimate_scenario_host_bytes(max_num_objects=64, include_sdc_paths=True)
    host_budget = max(64 * vmax_hw.MIB, int(hw_tight.available_ram_bytes * 0.25))
    max_by_ram = max(1, host_budget // max(1, sc_bytes * 8))
    assert rec_tight.eval_batch_size <= max_by_ram
    rec_manual = vmax_hw.recommend_vmax_runtime_config(
        hardware=hw_tight, workload="eval", policy_type=policy_type, eval_batch_size=37,
    )
    assert rec_manual.eval_batch_size == 37


# ===========================================================================
# Group G: Evaluation, Reporting, Batched Loop, rg_ball (22 CPU-testable bugs)
# ===========================================================================


@pt.forall(
    trials=18,
    h=pt.sampled_from([15, 16, 31, 32]),
    w=pt.sampled_from([19, 24, 47, 48]),
    channels=pt.sampled_from([3, 4]),
    mixed_sizes=pt.booleans(),
    seed=pt.integers(0, 10_000),
)
def test_bug_34_pyav_write_video_odd_dims_rgba_and_zero_deprecation(
    tmp_path: Path, h: int, w: int, channels: int, mixed_sizes: bool, seed: int,
):
    """[V_MAXFX-BUG-34] write_video encodes even/odd RGB/RGBA/mixed-size frames with zero PyAV DeprecationWarnings."""
    rng = np.random.default_rng(seed)
    frames = [rng.integers(0, 256, size=(h, w, channels), dtype=np.uint8) for _ in range(3)]
    if mixed_sizes:
        frames.append(rng.integers(0, 256, size=(h + 3, w + 5, channels), dtype=np.uint8))
    run_dir = tmp_path / f"vid_{seed}"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        reporting.write_video(str(run_dir), frames, idx=seed)
    assert not [c for c in caught if issubclass(c.category, DeprecationWarning)]
    mp4 = run_dir / "mp4" / f"eval_{seed}.mp4"
    assert mp4.is_file() and mp4.stat().st_size > 100


@pt.forall(
    trials=16,
    use_custom=pt.booleans(),
    batch_size=pt.integers(1, 5),
    seed=pt.integers(0, 10_000),
)
def test_bug_41_append_episode_metrics_preserves_insertion_key_order(use_custom: bool, batch_size: int, seed: int):
    """[V_MAXFX-BUG-41] append_episode_metrics preserves exact dict key insertion order across jax.device_get."""
    rng = np.random.default_rng(seed)
    t_len = 8
    perm_keys = list(rng.permutation(list(_ALL_REPORTING_STD_KEYS)))
    if use_custom:
        perm_keys.insert(2, "z_custom_metric")

    steps_np = rng.integers(1, t_len + 1, size=(batch_size, 1), dtype=np.int32)
    ep_jax = {k: jnp.asarray(rng.uniform(0.0, 2.0, size=(batch_size, t_len)), jnp.float32) for k in perm_keys}

    # Build legacy per-item key ordering directly from _process_metric + aggregators.
    from vmax.simulator.metrics.collector import _metrics_operands

    ref_metrics: dict[str, list] = {"episode_length": [], "accuracy": []}
    for b in range(batch_size):
        s_i = int(steps_np[b, 0])
        ref_metrics["episode_length"].append(s_i)
        bm: dict = {}
        for k in perm_keys:
            op = _metrics_operands.get(k, lambda v: np.mean(v))
            reporting._process_metric(k, np.asarray(ep_jax[k]), op, b, s_i, ref_metrics, bm)
        ref_metrics["accuracy"].append(reporting._check_episode_success(bm, ("offroad", "overlap")))
        ref_metrics.setdefault("nuplan_aggregate_score", []).append(aggregators.nuplan_aggregate_score(bm))
        ref_metrics.setdefault("vmax_aggregate_score", []).append(aggregators.vmax_aggregate_score(bm))

    extra_ops = {"z_custom_metric": np.mean} if use_custom else {}
    got_metrics: dict[str, list] = {"episode_length": [], "accuracy": []}
    with mock.patch.dict(_metrics_operands, extra_ops):
        got_metrics = reporting.append_episode_metrics(
            jnp.asarray(steps_np), got_metrics, ep_jax, ("offroad", "overlap"), batch_size,
        )
    assert list(got_metrics.keys()) == list(ref_metrics.keys())


@pt.forall(
    trials=25,
    dtype_name=pt.sampled_from(["float32", "float64"]),
    nan_where=pt.sampled_from(["none", "t0_step1", "valid_multi", "post_tail"]),
    seed=pt.integers(0, 10_000),
)
def test_bug_42_nuplan_speed_compliance_nan_and_step1_parity(dtype_name: str, nan_where: str, seed: int):
    """[V_MAXFX-BUG-42] Vectorized nuplan_speed_compliance matches legacy aggregator on steps_done==1 and NaNs."""
    rng = np.random.default_rng(seed)
    dt = np.float32 if dtype_name == "float32" else np.float64
    b, t_len = 4, 10
    arr = rng.uniform(0.0, 5.0, size=(b, t_len)).astype(dt)
    steps = rng.integers(2, t_len, size=(b,), dtype=np.int32)
    if nan_where == "t0_step1":
        steps[0] = 1
        arr[0, 0] = np.nan
    elif nan_where == "valid_multi":
        steps[1] = 4
        arr[1, 2] = np.nan
    elif nan_where == "post_tail":
        steps[2] = 3
        arr[2, 5:] = np.nan

    ep = _make_full_ep_metrics(rng, b, t_len, overrides={"speed_limit": arr}, dtype=dt)
    got = reporting.append_episode_metrics(
        steps, {"episode_length": [], "accuracy": []}, ep, (), b,
    )["nuplan_speed_compliance"]
    for i in range(b):
        ref = float(aggregators.nuplan_speed_compliance(arr[i, : int(steps[i])]))
        np.testing.assert_allclose(got[i], ref, rtol=1e-5, atol=1e-6)
    if nan_where == "t0_step1":
        assert got[0] == 1.0
    elif nan_where == "valid_multi":
        assert got[1] == 0.0


@pt.forall(
    trials=18,
    flags_mask=pt.integers(1, 7),
    bs_str=pt.sampled_from(["auto", "1", "2", "4", "8"]),
    has_gpu=pt.booleans(),
)
def test_bug_48_parse_eval_args_plot_failures_batch_size_validation(flags_mask: int, bs_str: str, has_gpu: bool):
    """[V_MAXFX-BUG-48] parse_eval_args resolves auto->1 and rejects batch_size>1 when render/sdc_pov/plot-failures."""
    argv = ["--batch_size", bs_str, "--num_workers", "1", "--prefetch_size", "1"]
    if flags_mask & 1:
        argv.extend(["--render", "True"])
    if flags_mask & 2:
        argv.extend(["--sdc_pov", "True"])
    if flags_mask & 4:
        argv.append("--plot-failures")
    hw = (
        _make_hw(gpus=(_gpu(0, 24.0, 22.0),), jax_gpu_available=True)
        if has_gpu
        else _make_hw(gpus=(), jax_gpu_available=False)
    )
    if bs_str in ("auto", "1"):
        parsed = eval_mod.parse_eval_args(argv, hardware=hw)
        assert parsed.batch_size == 1
    else:
        with pytest.raises(ValueError, match="Batch size must be 1"):
            eval_mod.parse_eval_args(argv, hardware=hw)


def test_bug_51_xla_preallocate_setdefault_preserves_user_env():
    """[V_MAXFX-BUG-51] Importing evaluate.py or train.py sets XLA_PYTHON_CLIENT_PREALLOCATE='false' iff unset."""
    cases = [
        (None, "vmax.scripts.evaluate.evaluate"),
        ("true", "vmax.scripts.evaluate.evaluate"),
        (None, "vmax.scripts.training.train"),
        ("1", "vmax.scripts.training.train"),
    ]

    def _run_case(spec: tuple[str | None, str]) -> str:
        prealloc_val, target_mod = spec
        expected = "false" if prealloc_val is None else prealloc_val
        code = (
            f"import importlib, os; importlib.import_module({target_mod!r}); "
            f"assert os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE') == {expected!r}; "
            "print('PREALLOC_OK')"
        )
        if prealloc_val is None:
            return _run_py(code, unset_env=("XLA_PYTHON_CLIENT_PREALLOCATE",))
        return _run_py(code, extra_env={"XLA_PYTHON_CLIENT_PREALLOCATE": prealloc_val})

    with ThreadPoolExecutor(max_workers=4) as pool:
        outs = list(pool.map(_run_case, cases))
    assert all("PREALLOC_OK" in o for o in outs)


_RG_BALL_RUNNER_CACHE: list[tuple[object, object, object, object, object]] = []


def _get_rg_ball_runners():
    if not _RG_BALL_RUNNER_CACHE:
        env = make_env_for_evaluation(
            max_num_objects=4,
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type=None,
        )
        step_fn = eval_utils.make_step_fn(env, "constant")
        real_eval_runner = eval_mod._build_eval_runner(env, step_fn, False, False)
        with _disable_cpu_kernels():
            j_fast = jax.jit(partial(eval_utils.run_scenarios_batched, env=env, step_fn=step_fn))
            j_ref = jax.jit(jax.vmap(partial(eval_utils.run_scenario_jit, step_fn=step_fn, reset_fn=env.reset)))
        _RG_BALL_RUNNER_CACHE.append((env, step_fn, j_fast, j_ref, real_eval_runner))
    return _RG_BALL_RUNNER_CACHE[0]


@pt.forall(
    trials=10,
    bad_kind=pt.sampled_from(["pos_arg", "prebound_key", "wrong_env", "missing_policy_fn", "unknown_kw"]),
    fn_idx=pt.integers(0, 5),
    max_shrinks=5,
)
def test_bug_63_can_run_scenarios_batched_validation_and_parity(bad_kind: str, fn_idx: int):
    """[V_MAXFX-BUG-63] can_run_scenarios_batched rejects positional/bad partials and matches vmap(run_scenario_jit)."""
    env, valid_p, j_fast, j_ref, _ = _get_rg_ball_runners()
    other_env = make_env_for_evaluation(
        max_num_objects=4,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
    )
    fn = eval_utils._BATCHED_STEP_FNS[fn_idx]
    if bad_kind == "pos_arg":
        bad_p = partial(fn, env)
    elif bad_kind == "prebound_key":
        bad_p = partial(fn, env=env, key=jax.random.PRNGKey(0))
    elif bad_kind == "wrong_env":
        bad_p = partial(fn, env=other_env)
    elif bad_kind == "missing_policy_fn":
        bad_p = partial(vmax_inf.policy_step, env=env)
    else:
        bad_p = partial(fn, env=env, nonexistent_kwarg=123)
    assert eval_utils.can_run_scenarios_batched(env, bad_p) is False
    assert eval_utils.can_run_scenarios_batched(env, valid_p) is True

    sc_b = _stack_sc(
        [_make_scenario(num_objects=4, num_timesteps=14, num_rg_points=8200, num_path_points=300, seed=fn_idx)],
    )
    keys = jax.random.split(jax.random.PRNGKey(fn_idx), 1)
    with _disable_cpu_kernels():
        ep_fast, st_fast = j_fast(sc_b, keys)  # type: ignore[operator]
        ep_ref, st_ref = j_ref(sc_b, keys)  # type: ignore[operator]
    np.testing.assert_array_equal(np.asarray(st_fast), np.asarray(st_ref))
    for k in ep_ref:
        np.testing.assert_array_equal(np.asarray(ep_fast[k]), np.asarray(ep_ref[k]))


_BUG64_CACHE: list[tuple[object, object, object]] = []


@pt.forall(
    trials=3,
    seed=pt.integers(0, 1000),
    max_shrinks=5,
)
def test_bug_64_random_step_action_shape_validation_and_parity(seed: int):
    """[V_MAXFX-BUG-64] can_run_scenarios_batched accepts random_step iff action_shape==(1, D) & matches 0-ULP."""
    env, _, _, _, _ = _get_rg_ball_runners()
    for shape_cand in ((1, 2), (2,), (2, 2), (1, 1, 2), [1, 2], None):
        step_p = partial(vmax_inf.random_step, env=env, action_shape=shape_cand, action_bounds=(-0.5, 0.5))
        valid_shape = isinstance(shape_cand, tuple) and len(shape_cand) == 2 and shape_cand[0] == 1
        assert eval_utils.can_run_scenarios_batched(env, step_p) is valid_shape
        if valid_shape:
            if not _BUG64_CACHE:
                with _disable_cpu_kernels():
                    jf = jax.jit(partial(eval_utils.run_scenarios_batched, env=env, step_fn=step_p))
                    jr = jax.jit(jax.vmap(partial(eval_utils.run_scenario_jit, step_fn=step_p, reset_fn=env.reset)))  # type: ignore[attr-defined]
                _BUG64_CACHE.append((step_p, jf, jr))
            _, jf, jr = _BUG64_CACHE[0]
            sc_b = _stack_sc([_make_scenario(num_objects=4, num_timesteps=14, num_rg_points=64, seed=seed)])
            keys = jax.random.split(jax.random.PRNGKey(seed), 1)
            with _disable_cpu_kernels():
                ep_f, st_f = jf(sc_b, keys)  # type: ignore[operator]
                ep_r, st_r = jr(sc_b, keys)  # type: ignore[operator]
            np.testing.assert_array_equal(np.asarray(st_f), np.asarray(st_r))
            for k in ep_r:
                np.testing.assert_array_equal(np.asarray(ep_f[k]), np.asarray(ep_r[k]))


def _make_large_rg_scenario(kind: str, seed: int) -> wm_dt.SimulatorState:
    sc = _make_scenario(num_objects=4, num_timesteps=14, num_rg_points=8200, num_path_points=300, seed=seed)
    rg = sc.roadgraph_points
    ex = float(sc.log_trajectory.x[0, 11])
    ey = float(sc.log_trajectory.y[0, 11])
    if kind == "dense_on_ego":
        # Pack >5000 valid lane points directly on ego (x=0, y=0) so r_cert == 0 <= rg_ball_margin.
        rg = rg.replace(
            x=rg.x.at[:5000].set(0.0), y=rg.y.at[:5000].set(0.0),
            types=rg.types.at[:5000].set(2), valid=rg.valid.at[:5000].set(True),
        )
    elif kind == "far_predecessor":
        # Place road-edge point e_i directly beside ego at t=11..13 (y=ey-1.5) with dir=(-1,0) so WITHOUT its
        # predecessor it reports offroad=1.0, while its same-id predecessor e_i-1 sits +900m outside r_cert with
        # flipped dir=(+1,0) making true offroad=0.0. Pack 4500 non-edge points near ego so e_i-1 falls outside ball.
        edge_idxs = np.flatnonzero(np.asarray(wm_dt.is_road_edge(rg.types)))
        e_i = int(edge_idxs[2])
        other_mask = np.ones((8200,), dtype=bool)
        other_mask[edge_idxs] = False
        other_idxs = np.flatnonzero(other_mask)[:4500]
        rg = rg.replace(
            x=rg.x.at[other_idxs].set(
                jnp.linspace(ex - 20.0, ex + 20.0, len(other_idxs), dtype=jnp.float32),
            ).at[e_i].set(ex).at[e_i - 1].set(ex + 900.0),
            y=rg.y.at[other_idxs].set(jnp.float32(ey)).at[e_i].set(ey - 1.5).at[e_i - 1].set(ey + 900.0),
            dir_x=rg.dir_x.at[e_i].set(-1.0).at[e_i - 1].set(1.0),
            dir_y=rg.dir_y.at[e_i].set(0.0).at[e_i - 1].set(0.0),
            ids=rg.ids.at[e_i].set(99999).at[e_i - 1].set(99999),
            types=rg.types.at[e_i].set(15).at[e_i - 1].set(15),
            valid=rg.valid.at[other_idxs].set(True).at[e_i].set(True).at[e_i - 1].set(True),
        )
    elif kind == "distant_nan_z":
        # Place a valid roadgraph point far away (+900 m) with NaN z.
        rg = rg.replace(
            x=rg.x.at[5].set(900.0), y=rg.y.at[5].set(900.0),
            z=rg.z.at[5].set(jnp.nan), valid=rg.valid.at[5].set(True),
        )
    elif kind == "distant_edges":
        # Place ALL road edges far away at y=-800 with dir=(+1, 0) so SDC (y~0) is strictly ON-ROAD (off_full=0.0).
        # Meanwhile pack non-edge points at (ex, ey+20) with dir=(+1, 0) so an edge-free ball (falling back to idx 0)
        # reports offroad=1.0, proving distant-edge fallback is genuinely sensitive to broken fallback logic.
        is_edge = wm_dt.is_road_edge(rg.types)
        rg = rg.replace(
            x=jnp.where(is_edge, rg.x, jnp.float32(ex)),
            y=jnp.where(is_edge, jnp.float32(-800.0), jnp.float32(ey + 20.0)),
            dir_x=jnp.ones_like(rg.dir_x),
            dir_y=jnp.zeros_like(rg.dir_y),
            valid=jnp.ones_like(rg.valid),
        )
    return sc.replace(roadgraph_points=rg)


@pt.forall(trials=4, seed=pt.integers(0, 100), max_shrinks=3)
def test_bug_65_dense_roadgraph_rg_ball_terminates_and_matches(seed: int):
    """[V_MAXFX-BUG-65] Dense roadgraph (r_cert <= rg_ball_margin) terminates and matches full vmap 0-ULP."""
    _, _, j_fast, j_ref, _ = _get_rg_ball_runners()
    sc_b = _stack_sc([_make_large_rg_scenario("dense_on_ego", seed)])
    keys = jax.random.split(jax.random.PRNGKey(seed), 1)
    with _disable_cpu_kernels():
        ep_f, st_f = j_fast(sc_b, keys)  # type: ignore[operator]
        ep_r, st_r = j_ref(sc_b, keys)  # type: ignore[operator]
    np.testing.assert_array_equal(np.asarray(st_f), np.asarray(st_r))
    for k in ep_r:
        np.testing.assert_array_equal(np.asarray(ep_f[k]), np.asarray(ep_r[k]))


@pt.forall(trials=4, seed=pt.integers(0, 100), max_shrinks=3)
def test_bug_66_rg_ball_offroad_polyline_predecessor_rg_prior_parity(seed: int):
    """[V_MAXFX-BUG-66] Certified rg_ball preserves OffroadMetric polyline predecessor (rg_prior) 0-ULP."""
    _, _, j_fast, j_ref, _ = _get_rg_ball_runners()
    sc = _make_large_rg_scenario("far_predecessor", seed)
    # Verify scenario is genuinely sensitive to rg_prior: predecessor e_i-1 falls outside sub_rg and
    # evaluating sub_rg WITHOUT rg_prior yields offroad=1.0 while full_rg yields offroad=0.0.
    ex = float(sc.log_trajectory.x[0, 11])
    ey = float(sc.log_trajectory.y[0, 11])
    full_rg_b = jax.tree.map(lambda a: a[None, ...], sc.roadgraph_points)
    sub_rg_b, _, _, _, _ = eval_utils._build_rg_ball_batched(full_rg_b, jnp.array([ex]), jnp.array([ey]))
    sub_rg = jax.tree.map(lambda a: a[0], sub_rg_b)
    assert not bool(jnp.any(sub_rg.x > 800.0)), "Predecessor e_i-1 unexpectedly stayed inside rg_ball"
    sc_t11 = sc.replace(timestep=jnp.int32(11))
    assert float(wm_rg.OffroadMetric().compute_sdc(sc_t11).value) == 0.0
    assert float(wm_rg.OffroadMetric().compute_sdc(sc_t11.replace(roadgraph_points=sub_rg)).value) == 1.0

    sc_b = _stack_sc([sc])
    keys = jax.random.split(jax.random.PRNGKey(seed), 1)
    with _disable_cpu_kernels():
        ep_f, st_f = j_fast(sc_b, keys)  # type: ignore[operator]
        ep_r, st_r = j_ref(sc_b, keys)  # type: ignore[operator]
    assert int(st_r[0, 0]) == 3 and float(ep_r["offroad"][0, 0]) == 0.0
    np.testing.assert_array_equal(np.asarray(st_f), np.asarray(st_r))
    for k in ep_r:
        np.testing.assert_array_equal(np.asarray(ep_f[k]), np.asarray(ep_r[k]))


@pt.forall(trials=4, seed=pt.integers(0, 100), max_shrinks=3)
def test_bug_67_rg_ball_pulls_valid_nan_z_points_parity(seed: int):
    """[V_MAXFX-BUG-67] _build_rg_ball_batched keeps valid distant NaN-z points & matches full vmap 0-ULP."""
    _, _, j_fast, j_ref, _ = _get_rg_ball_runners()
    sc = _make_large_rg_scenario("distant_nan_z", seed)
    full_rg = jax.tree.map(lambda a: a[None, ...], sc.roadgraph_points)
    sub_rg, _, _, _, _ = eval_utils._build_rg_ball_batched(full_rg, jnp.array([0.0]), jnp.array([0.0]))
    assert bool(jnp.any(jnp.isnan(sub_rg.z)))

    sc_b = _stack_sc([sc])
    keys = jax.random.split(jax.random.PRNGKey(seed), 1)
    with _disable_cpu_kernels():
        ep_f, st_f = j_fast(sc_b, keys)  # type: ignore[operator]
        ep_r, st_r = j_ref(sc_b, keys)  # type: ignore[operator]
    np.testing.assert_array_equal(np.asarray(st_f), np.asarray(st_r))
    for k in ep_r:
        np.testing.assert_array_equal(np.asarray(ep_f[k]), np.asarray(ep_r[k]))


@pt.forall(trials=4, seed=pt.integers(0, 100), max_shrinks=3)
def test_bug_68_rg_ball_fallback_distant_edges_custom_observe_and_math_exact(seed: int):
    """[V_MAXFX-BUG-68] rg_ball disables in math_exact & custom observe(), and falls back on distant road edges."""
    env = make_env_for_evaluation(
        max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True, observation_type="vec", observation_config=_OBS_CFG,
    )
    with vmax.precision_mode("math_exact"):
        assert eval_utils._resolve_rg_ball_config(env, True, 8200) == (False, 0.0)

    class _CustomObsWrapper(Wrapper):
        def observe(self, state):
            return self.env.observe(state)

    env_custom = wrappers.VmapWrapper(wrappers.BraxWrapper(_CustomObsWrapper(env.env.env)))
    assert eval_utils._resolve_rg_ball_config(env_custom, True, 8200) == (False, 0.0)

    _, _, j_fast, j_ref, _ = _get_rg_ball_runners()
    sc = _make_large_rg_scenario("distant_edges", seed)
    # Verify scenario is genuinely sensitive to fallback: sub_rg has zero road edges and reports offroad=1.0,
    # whereas full_rg reports offroad=0.0 and runs all 3 steps.
    ex = float(sc.log_trajectory.x[0, 11])
    ey = float(sc.log_trajectory.y[0, 11])
    full_rg_b = jax.tree.map(lambda a: a[None, ...], sc.roadgraph_points)
    sub_rg_b, _, _, _, _ = eval_utils._build_rg_ball_batched(full_rg_b, jnp.array([ex]), jnp.array([ey]))
    sub_rg = jax.tree.map(lambda a: a[0], sub_rg_b)
    assert not bool(jnp.any(wm_dt.is_road_edge(sub_rg.types))), "Expected edge-free ball for distant_edges"
    sc_t11 = sc.replace(timestep=jnp.int32(11))
    assert float(wm_rg.OffroadMetric().compute_sdc(sc_t11).value) == 0.0
    assert float(wm_rg.OffroadMetric().compute_sdc(sc_t11.replace(roadgraph_points=sub_rg)).value) == 1.0

    sc_b = _stack_sc([sc])
    keys = jax.random.split(jax.random.PRNGKey(seed), 1)
    with _disable_cpu_kernels():
        ep_f, st_f = j_fast(sc_b, keys)  # type: ignore[operator]
        ep_r, st_r = j_ref(sc_b, keys)  # type: ignore[operator]
    assert int(st_r[0, 0]) == 3 and float(ep_r["offroad"][0, 0]) == 0.0
    np.testing.assert_array_equal(np.asarray(st_f), np.asarray(st_r))
    for k in ep_r:
        np.testing.assert_array_equal(np.asarray(ep_f[k]), np.asarray(ep_r[k]))


@pt.forall(trials=6, n_batches=pt.integers(0, 3), seed=pt.integers(0, 1000), max_shrinks=3)
def test_bug_72_async_double_buffered_run_evaluation_drains_tail(tmp_path: Path, n_batches: int, seed: int):
    """[V_MAXFX-BUG-72] Double-buffered run_evaluation drains final pending batch & matches sync aggregation 0-ULP."""
    env, step_fn, _, _, real_runner = _get_rg_ball_runners()
    batches = [
        _stack_sc([
            _make_scenario(num_objects=4, num_timesteps=14, num_rg_points=64, seed=seed + 2 * i + j)
            for j in range(2)
        ])
        for i in range(n_batches)
    ]
    out_d = tmp_path / f"ev72_{seed}_{n_batches}"
    out_d.mkdir(parents=True, exist_ok=True)
    with mock.patch.object(eval_mod, "_build_eval_runner", return_value=real_runner):
        m_async = eval_mod.run_evaluation(env, batches, step_fn, run_path=str(out_d), seed=seed, batch_size=2)
    assert len(m_async["episode_length"]) == 2 * n_batches

    rng_key = jax.random.PRNGKey(seed)
    ref_metrics: dict[str, list] = {"episode_length": [], "accuracy": []}
    for sc in batches:
        rng_key, sub = jax.random.split(rng_key)
        ep, st = real_runner(sc, jax.random.split(sub, 2))  # type: ignore[operator]
        ref_metrics = reporting.append_episode_metrics(st, ref_metrics, ep, None, 2)
    for k in ref_metrics:
        np.testing.assert_array_equal(np.asarray(m_async[k]), np.asarray(ref_metrics[k]))


_BUG80_RUNNER: list[object] = []


@pt.forall(
    trials=5,
    seed=pt.integers(0, 1000),
    max_shrinks=3,
)
def test_bug_80_rg_ball_cert_ok_uses_isposinf_not_not_isfinite(seed: int):
    """[V_MAXFX-BUG-80] _run_batched_rg_ball_loop certifies r_cert==+inf only; NaN/-inf trigger _rerun_full fallback."""
    env, step_fn, j_fast, j_ref, _ = _get_rg_ball_runners()
    if not _BUG80_RUNNER:
        orig_build = eval_utils._build_rg_ball_batched

        @jax.jit
        def _run_with_rcert(sc_b, keys, r_cert_val):
            def _fake_build(full_rg, cx, cy, k_ep=eval_utils._RG_BALL_K):
                sub_rg, rg_prior, cx_o, cy_o, _ = orig_build(full_rg, cx, cy, k_ep)
                # Perturb sub_rg offroad (+30m) so skipping fallback produces offroad=1.0 / steps=1,
                # whereas triggering _rerun_full on static_rg recovers offroad=0.0 / steps=3.
                bad_sub = sub_rg.replace(y=sub_rg.y + jnp.float32(30.0))
                return bad_sub, rg_prior, cx_o, cy_o, jnp.full_like(cx_o, r_cert_val)

            with mock.patch.object(eval_utils, "_build_rg_ball_batched", _fake_build):
                return eval_utils.run_scenarios_batched(sc_b, keys, env, step_fn)

        _BUG80_RUNNER.append(_run_with_rcert)

    run_with_rcert = _BUG80_RUNNER[0]
    sc = _make_scenario(num_objects=4, num_timesteps=14, num_rg_points=8200, num_path_points=300, seed=seed)
    sc_b = _stack_sc([sc])
    keys = jax.random.split(jax.random.PRNGKey(seed), 1)
    with _disable_cpu_kernels():
        ep_ref, st_ref = j_ref(sc_b, keys)  # type: ignore[operator]
        assert int(st_ref[0, 0]) == 3 and float(ep_ref["offroad"][0, 0]) == 0.0

        # +inf certifies unconditionally (no fallback -> perturbed ball offroad=1.0, steps=1).
        ep_posinf, st_posinf = run_with_rcert(sc_b, keys, jnp.float32(float("inf")))  # type: ignore[operator]
        assert int(st_posinf[0, 0]) == 1 and float(ep_posinf["offroad"][0, 0]) == 1.0

        # NaN, -inf, 0.0, and small finite 5.0 MUST NOT certify -> MUST trigger _rerun_full matching j_ref 0-ULP.
        for bad_rc in (float("nan"), float("-inf"), 0.0, 5.0):
            ep_got, st_got = run_with_rcert(sc_b, keys, jnp.float32(bad_rc))  # type: ignore[operator]
            np.testing.assert_array_equal(np.asarray(st_got), np.asarray(st_ref))
            for k in ep_ref:
                np.testing.assert_array_equal(np.asarray(ep_got[k]), np.asarray(ep_ref[k]))

        # Also verify real NaN ego coordinate scenario matches j_ref end-to-end.
        lt_nan = sc.log_trajectory.replace(x=sc.log_trajectory.x.at[0, 10].set(jnp.nan))
        sc_nan_b = _stack_sc([sc.replace(log_trajectory=lt_nan, sim_trajectory=lt_nan)])
        ep_nf, st_nf = j_fast(sc_nan_b, keys)  # type: ignore[operator]
        ep_nr, st_nr = j_ref(sc_nan_b, keys)  # type: ignore[operator]
        np.testing.assert_array_equal(np.asarray(st_nf), np.asarray(st_nr))
        for k in ep_nr:
            np.testing.assert_allclose(np.asarray(ep_nf[k]), np.asarray(ep_nr[k]), rtol=0, atol=0, equal_nan=True)


@pt.forall(
    trials=25,
    val=pt.floats(0.0, 40.0, allow_nan=True, special=(0.0, 1.37, 7.13, 12.345), width=32),
)
def test_bug_90_max_overspeed_kmh_float64_and_native_python_scalars(val: float):
    """[V_MAXFX-BUG-90] max_overspeed_km_per_h computes 3.6 * float64 and appends native Python scalars."""
    arr = np.full((2, 4), np.float32(val), dtype=np.float32)
    ep = _make_full_ep_metrics(np.random.default_rng(0), 2, 4, overrides={"speed_limit": arr})
    steps = np.array([4, 2], dtype=np.int32)
    out = reporting.append_episode_metrics(steps, {"episode_length": [], "accuracy": []}, ep, (), 2)
    for k, vals in out.items():
        for v in vals:
            assert type(v) in (int, float), f"Boxed NumPy scalar {type(v)} in {k}"
    expected = 3.6 * float(np.float32(val))
    if math.isnan(val):
        assert math.isnan(out["max_overspeed_km_per_h"][0])
    else:
        assert out["max_overspeed_km_per_h"][0] == pytest.approx(expected, rel=0, abs=1e-12)


@pt.forall(trials=6, valid_tail=pt.sampled_from([0, 1, 2]), seed=pt.integers(0, 1000), max_shrinks=3)
def test_bug_91_run_evaluation_zero_scenarios_and_padded_batches(tmp_path: Path, valid_tail: int, seed: int):
    """[V_MAXFX-BUG-91] run_evaluation handles 0 scenarios without ZeroDivisionError & matches padded vs unpadded."""
    env, step_fn, _, _, real_runner = _get_rg_ball_runners()
    d0 = tmp_path / f"e91_0_{seed}"
    d0.mkdir(parents=True, exist_ok=True)
    with mock.patch.object(eval_mod, "_build_eval_runner", return_value=real_runner):
        empty_res = eval_mod.run_evaluation(env, [], step_fn, run_path=str(d0), seed=seed, batch_size=2)
    assert empty_res["episode_length"] == []

    s0 = _make_scenario(num_objects=4, num_timesteps=14, num_rg_points=64, seed=seed)
    s1 = _make_scenario(num_objects=4, num_timesteps=14, num_rg_points=64, seed=seed + 1)
    padded_batch = _stack_sc([s0, s1])
    dp = tmp_path / f"e91_p_{seed}_{valid_tail}"
    dp.mkdir(parents=True, exist_ok=True)
    with mock.patch.object(eval_mod, "_build_eval_runner", return_value=real_runner):
        res_pad = eval_mod.run_evaluation(
            env, [(padded_batch, valid_tail)], step_fn, run_path=str(dp), seed=seed, batch_size=2,
        )
    assert len(res_pad["episode_length"]) == valid_tail
    if valid_tail > 0:
        unpadded_batch = _stack_sc([s0, s1])
        du = tmp_path / f"e91_u_{seed}_{valid_tail}"
        du.mkdir(parents=True, exist_ok=True)
        with mock.patch.object(eval_mod, "_build_eval_runner", return_value=real_runner):
            res_unp = eval_mod.run_evaluation(
                env, [unpadded_batch], step_fn, run_path=str(du), seed=seed, batch_size=2,
            )
        for k in res_unp:
            np.testing.assert_allclose(
                np.asarray(res_pad[k]), np.asarray(res_unp[k][:valid_tail]), rtol=0, atol=1e-5,
            )


_BUG101_X64_DONE = False


class _FakeGpuArr101:
    def __init__(self, shape: tuple[int, ...], dtype: object):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype

    def devices(self):
        return {mock.Mock(platform="gpu")}


def _check_bug101_dtype(dtype_name: str, seed: int, rng: np.random.Generator) -> None:
    from vmax.simulator.metrics.collector import _metrics_operands

    fake_dt = {
        "bool": jnp.bool_,
        "int32": jnp.int32,
        "float16": jnp.float16,
        "bfloat16": jnp.bfloat16,
        "float32": jnp.float32,
        "float64": np.dtype(np.float64),
    }[dtype_name]
    with mock.patch.object(reporting.jax, "Array", (jax.Array, _FakeGpuArr101)):
        can_gpu = reporting._can_reduce_on_gpu(
            _FakeGpuArr101((2,), jnp.int32),
            {"on_multiple_lanes": _FakeGpuArr101((2, 20), fake_dt)},
            ("on_multiple_lanes",),
            2,
        )
    assert can_gpu is (dtype_name in ("float32", "float64")), f"_can_reduce_on_gpu({dtype_name})={can_gpu}"

    if dtype_name == "float16":
        s0 = 2501 + 2 * (seed % 4)
        t_len, steps = s0 + 8, np.array([s0, 5], dtype=np.int32)
    elif dtype_name == "bfloat16":
        s0 = 257 + 2 * (seed % 4)
        t_len, steps = s0 + 8, np.array([s0, 5], dtype=np.int32)
    else:
        t_len, steps = 20, np.array([12, 3], dtype=np.int32)

    if dtype_name == "bool":
        raw = rng.choice([True, False], size=(2, t_len))
        raw[0, : int(steps[0])] = False
        raw[0, int(steps[0]) :] = True
        raw[1, int(steps[1]) :] = True
    elif dtype_name == "int32":
        raw = rng.integers(0, 3, size=(2, t_len), dtype=np.int32)
        raw[0, : int(steps[0])] = 0
        raw[0, int(steps[0]) :] = 1
        raw[1, int(steps[1]) :] = 1
    elif dtype_name == "float64":
        raw = (1.0 + rng.uniform(1e-11, 9e-11, size=(2, t_len))).astype(np.float64)
        raw[1, int(steps[1]) :] = 5.0
    else:
        raw = rng.uniform(0.2, 2.0, size=(2, t_len)).astype(np.float32)
        raw[1, int(steps[1]) :] = 1.0

    base_dt = np.float64 if dtype_name == "float64" else np.float32
    ep_np_base = _make_full_ep_metrics(rng, 2, t_len, dtype=base_dt)
    if dtype_name == "float64":
        ep: dict[str, object] = {k: v.astype(np.float64) for k, v in ep_np_base.items()}
        ep["on_multiple_lanes"], ep["offroad"], ep["log_divergence"] = raw, raw, raw
        got = reporting.append_episode_metrics(
            steps, {"episode_length": [], "accuracy": []}, ep, ("offroad",), 2,
        )
    else:
        j_dt = {
            "bool": jnp.bool_, "int32": jnp.int32, "float16": jnp.float16,
            "bfloat16": jnp.bfloat16, "float32": jnp.float32,
        }[dtype_name]
        j_arr = jnp.asarray(raw, dtype=j_dt)
        ep = {k: jnp.asarray(v, dtype=j_dt) for k, v in ep_np_base.items()}
        ep["on_multiple_lanes"] = j_arr
        ep["offroad"] = j_arr
        got = reporting.append_episode_metrics(
            jnp.asarray(steps), {"episode_length": [], "accuracy": []}, ep, ("offroad",), 2,
        )

    ref: dict[str, list] = {"episode_length": [], "accuracy": []}
    ep_np = {k: np.asarray(v) for k, v in ep.items()}
    for b in range(2):
        s_i = int(steps[b])
        ref["episode_length"].append(s_i)
        bm: dict = {}
        for k in ("on_multiple_lanes", "offroad", "log_divergence"):
            reporting._process_metric(k, ep_np[k], _metrics_operands[k], b, s_i, ref, bm)
        ref["accuracy"].append(reporting._check_episode_success(bm, ("offroad",)))

    tol = 1e-12 if dtype_name == "float64" else 1e-4
    for k in ("episode_length", "accuracy", "offroad", "time_on_multiple_lanes", "log_divergence"):
        np.testing.assert_allclose(
            np.asarray(got[k]), np.asarray(ref[k]), rtol=tol, atol=tol, err_msg=f"{dtype_name}.{k}",
        )
    if dtype_name in ("float16", "bfloat16"):
        assert abs(float(got["time_on_multiple_lanes"][0]) - 0.1 * int(steps[0])) < 1e-9


@pt.forall(
    trials=4,
    seed=pt.integers(0, 10_000),
)
def test_bug_101_reporting_dtypes_and_high_step_count_parity(seed: int):
    """[V_MAXFX-BUG-101] _can_reduce_on_gpu accepts f32/f64 & rejects others; high-step f16/bf16 & f64 match scalar."""
    global _BUG101_X64_DONE
    rng = np.random.default_rng(seed)
    for dtype_name in ("bool", "int32", "float16", "bfloat16", "float32", "float64"):
        _check_bug101_dtype(dtype_name, seed, rng)

    if not _BUG101_X64_DONE:
        x64_code = "\n".join(
            [
                "import jax, jax.numpy as jnp, numpy as np",
                "from unittest import mock",
                "from vmax.scripts.evaluate import reporting",
                "assert jnp.asarray(1.0, jnp.float64).dtype == jnp.float64",
                "class _G:",
                "    def __init__(self, sh, dt): self.shape, self.ndim, self.dtype = sh, len(sh), dt",
                "    def devices(self): return {mock.Mock(platform='gpu')}",
                "with mock.patch.object(reporting.jax, 'Array', (jax.Array, _G)):",
                "    ok = reporting._can_reduce_on_gpu(",
                "        _G((2,), jnp.int32), {'offroad': _G((2, 10), jnp.float64)}, ('offroad',), 2,",
                "    )",
                "    assert ok is True",
                "arr = jnp.asarray(np.full((2, 10), 1.0 + 3e-11, dtype=np.float64), dtype=jnp.float64)",
                "keys = (",
                "    'at_fault_collision', 'offroad', 'overlap', 'comfort', 'ttc', 'speed_limit',",
                "    'on_multiple_lanes', 'driving_direction_compliance', 'progress_ratio_nuplan',",
                "    'run_red_light', 'sdc_off_route', 'sdc_wrongway', 'sdc_progression', 'log_divergence',",
                ")",
                "ep = {k: arr for k in keys}",
                "steps = jnp.array([10, 5], jnp.int32)",
                "acc_m = {'episode_length': [], 'accuracy': []}",
                "res = reporting.append_episode_metrics(steps, acc_m, ep, ('offroad',), 2)",
                "assert abs(res['log_divergence'][0] - (1.0 + 3e-11)) < 1e-13",
                "print('X64_OK')",
            ],
        )
        assert "X64_OK" in _run_py(x64_code, extra_env={"JAX_ENABLE_X64": "1"})
        _BUG101_X64_DONE = True


@pt.forall(
    trials=12,
    render=pt.booleans(),
    sdc_pov=pt.booleans(),
    si_kind=pt.sampled_from(["none", "one", "two"]),
    seed=pt.integers(0, 500),
)
def test_bug_102_scenario_indexes_routes_to_seeded_make_data_generator(
    tmp_path: Path, render: bool, sdc_pov: bool, si_kind: str, seed: int,
):
    """[V_MAXFX-BUG-102] evaluate.main uses seeded make_data_generator whenever scenario_indexes is not None."""
    argv = [
        "--sdc_actor", "expert",
        "--render", str(render),
        "--sdc_pov", str(sdc_pov),
        "--seed", str(seed),
        "--batch_size", "1",
        "--num_workers", "1",
        "--prefetch_size", "1",
        "--src_dir", str(tmp_path),
        "--path_dataset", test_utils.ROUTE_DATA_PATH,
    ]
    if si_kind == "one":
        argv.extend(["--scenario_indexes", "0"])
    elif si_kind == "two":
        argv.extend(["--scenario_indexes", "0", "2"])

    dg_calls: list[dict] = []
    batch_dg_calls: list[dict] = []
    with (
        mock.patch.object(sys, "argv", ["evaluate.py", *argv]),
        mock.patch.object(eval_mod, "make_data_generator", side_effect=lambda **kw: (dg_calls.append(kw), iter(()))[1]),
        mock.patch.object(
            eval_mod, "make_eval_batch_generator", side_effect=lambda **kw: (batch_dg_calls.append(kw), iter(()))[1],
        ),
        mock.patch.object(
            eval_mod.utils, "setup_evaluation", return_value=(mock.Mock(), mock.Mock(), str(tmp_path), {}),
        ),
        mock.patch.object(eval_mod, "run_evaluation", return_value={"accuracy": [1.0]}),
    ):
        eval_mod.main()

    if si_kind != "none" or render or sdc_pov:
        assert len(dg_calls) == 1 and dg_calls[0]["seed"] == seed
        assert len(batch_dg_calls) == 0
    else:
        assert len(batch_dg_calls) == 1 and len(dg_calls) == 0


@pt.forall(
    trials=15,
    trailing_slash=pt.booleans(),
    has_final=pt.booleans(),
    has_pkl=pt.booleans(),
    noisy_init=pt.booleans(),
    step_hi=pt.integers(200, 5000),
    seed=pt.integers(0, 10_000),
)
def test_bug_117_get_model_path_separator_priority_and_stem(
    tmp_path: Path, trailing_slash: bool, has_final: bool, has_pkl: bool, noisy_init: bool, step_hi: int, seed: int,
):
    """[V_MAXFX-BUG-117] get_model_path joins path cleanly & setup_evaluation strips extension."""
    src_dir = tmp_path / f"src_{seed}"
    run_rel = f"run_{seed}"
    model_dir = src_dir / run_rel / "model"
    hydra_dir = src_dir / run_rel / ".hydra"
    model_dir.mkdir(parents=True)
    hydra_dir.mkdir(parents=True)
    (model_dir / "model_100.safetensors").write_bytes(b"x")
    (model_dir / f"model_{step_hi}.safetensors").write_bytes(b"x")
    if has_final:
        (model_dir / "model_final.safetensors").write_bytes(b"x")
    if has_pkl:
        (model_dir / "model_999999.pkl").write_bytes(b"x")
        (model_dir / "model_final.pkl").write_bytes(b"x")

    arg = f"{model_dir}/" if trailing_slash else str(model_dir)
    got_path, got_name = eval_utils.get_model_path(arg)
    assert Path(got_path).is_file()
    expected_name = "model_final.safetensors" if has_final else f"model_{step_hi}.safetensors"
    expected_stem = "model_final" if has_final else f"model_{step_hi}"
    assert got_name == expected_name
    assert Path(got_path).name == expected_name

    # Exercise real eval_utils.setup_evaluation to verify extension stripping (no .safetensors in eval_path).
    minimal_cfg = {
        "network": {"encoder": {"type": "mlp"}},
        "algorithm": {
            "name": "sac",
            "network": {"policy": {"type": "mlp"}, "value": {"type": "mlp"}, "action_distribution": "gaussian"},
        },
        "observation_type": "vec",
        "observation_config": _OBS_CFG,
        "termination_keys": ["offroad", "overlap"],
    }
    (hydra_dir / "config.yaml").write_text(yaml.safe_dump(minimal_cfg), encoding="utf-8")

    fake_env = mock.Mock()
    loaded_paths: list[str] = []

    def _spy_load_model(_env, _alg, _cfg, m_path):
        loaded_paths.append(m_path)
        return lambda obs, key: (jnp.zeros((obs.shape[0], 2), jnp.float32), {})

    eval_root = tmp_path / f"eval_out_{seed}"
    with (
        mock.patch.object(eval_utils, "make_env_for_evaluation", return_value=fake_env),
        mock.patch.object(eval_utils, "load_model", side_effect=_spy_load_model),
    ):
        env_ret, _, eval_path, term_keys = eval_utils.setup_evaluation(
            policy_type="ai",
            path_model=run_rel,
            source_dir=str(src_dir),
            path_dataset="womd",
            eval_name=str(eval_root),
            max_num_objects=4,
            noisy_init=noisy_init,
        )
    assert env_ret is fake_env and term_keys == ["offroad", "overlap"]
    assert ".safetensors" not in eval_path and ".pkl" not in eval_path
    expected_suffix = f"{run_rel}/{expected_stem}/noisy_init/" if noisy_init else f"{run_rel}/{expected_stem}/"
    assert eval_path.endswith(expected_suffix), f"Unexpected eval_path: {eval_path}"
    assert Path(eval_path).is_dir()
    assert len(loaded_paths) == 1 and Path(loaded_paths[0]).resolve() == (model_dir / expected_name).resolve()


_BUG118_CACHE: list[object] = []


@pt.forall(trials=6, backend=pt.sampled_from(["mmap", "pread"]), seed=pt.integers(0, 1000))
def test_bug_118_policy_only_lazy_load_skips_critic_and_raises_missing_policy(
    tmp_path: Path, backend: str, seed: int,
):
    """[V_MAXFX-BUG-118] load_params(policy_only=True) never fetches non-policy tensors & raises KeyError if absent."""
    if not _BUG118_CACHE:
        env = make_env_for_evaluation(
            max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            observation_type="vec", observation_config=_OBS_CFG,
        )
        obs_size = env.observation_spec()
        act_size = env.action_spec().data.shape[0]
        net_cfg = {
            "encoder": {
                "type": "mlp",
                "embedding_layer_sizes": [8],
                "embedding_activation": "relu",
                "dk": 8,
                "concat_layer_sizes": [8],
                "concat_activation": "relu",
            },
            "unflatten_config": _OBS_CFG,
            "action_distribution": "gaussian",
            "algorithm": {"name": "sac", "learning_rate": 3e-4},
            "policy": {
                "type": "mlp", "layer_sizes": [8], "activation": "relu",
                "final_activation": None, "num_networks": 1, "shared_encoder": False,
            },
            "value": {
                "type": "mlp", "layer_sizes": [8], "activation": "relu",
                "final_activation": None, "num_networks": 2, "shared_encoder": False,
            },
        }
        _, ts, pol_fn = sac.initialize(act_size, obs_size, env, 3e-4, net_cfg, 1, jax.random.PRNGKey(0))
        params0 = jax.tree.map(lambda x: x[0], ts.params)
        _BUG118_CACHE.append((env, obs_size, net_cfg, params0, pol_fn))

    env, obs_size, net_cfg, params0, pol_fn = _BUG118_CACHE[0]  # type: ignore[misc]
    ckpt = tmp_path / f"sac_{seed}.safetensors"
    train_utils.save_params(ckpt, params0)

    fetched: list[str] = []
    real_open = eval_utils.safe_open

    class _Spy:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

        def keys(self):
            return self._inner.keys()

        def metadata(self):
            return self._inner.metadata()

        def get_tensor(self, k: str):
            fetched.append(k)
            return self._inner.get_tensor(k)

    with mock.patch.object(eval_utils, "safe_open", side_effect=lambda *a, **kw: _Spy(real_open(*a, **kw))):
        partial_p = eval_utils.load_params(ckpt, policy_only=True, backend=backend)
    assert isinstance(partial_p, SACNetworkParams) and partial_p.value is None and partial_p.target_value is None
    assert fetched and all(k.startswith("policy/") for k in fetched)

    if len(_BUG118_CACHE) == 1:
        loaded_pol = eval_utils.load_model(env, "sac", net_cfg, str(ckpt))
        orig_pol = pol_fn(params0.policy, deterministic=True)
        j_loaded = jax.jit(lambda o: loaded_pol(o, None)[0])
        j_orig = jax.jit(lambda o: orig_pol(o, None)[0])
        _BUG118_CACHE.append((j_loaded, j_orig))
    j_loaded, j_orig = _BUG118_CACHE[1]  # type: ignore[misc]
    obs = jax.random.normal(jax.random.PRNGKey(seed + 1), (2, obs_size), jnp.float32)
    np.testing.assert_array_equal(np.asarray(j_loaded(obs)), np.asarray(j_orig(obs)))

    no_pol = tmp_path / f"nopol_{seed}.safetensors"
    train_utils.save_params(no_pol, {"critic": np.ones((2,), np.float32)})
    with pytest.raises(KeyError):
        eval_utils.load_params(no_pol, policy_only=True, backend=backend)


@pt.forall(trials=8, enable_tr=pt.booleans(), seed=pt.integers(0, 1000))
def test_bug_121_eval_trackio_default_off_rollback_and_finite_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enable_tr: bool, seed: int,
):
    """[V_MAXFX-BUG-121] Eval Trackio defaults OFF (zero import), rolls back on missing trackio, filters non-finite."""
    eval_dir = tmp_path / f"ev121_{seed}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    sample = {
        "episode_length": [80, 80], "accuracy": [1, 0],
        "overlap": [0.0, 1.0], "at_fault_collision": [0.0, 0.0],
    }
    if not enable_tr:
        # With trackio blocked from sys.modules, default trackio=False still passes cleanly.
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "trackio", None)
            reporting.write_generator_result(str(eval_dir), 2, sample, trackio=False)
            assert (eval_dir / "evaluation_results.txt").is_file()
            prev_d = str((tmp_path / "prev121").resolve())
            mp.setenv("TRACKIO_DIR", prev_d)
            with pytest.raises(ImportError, match="trackio"):
                reporting.write_generator_result(
                    str(eval_dir), 2, sample, trackio=True, trackio_dir=str(tmp_path / "t"),
                )
            assert os.environ.get("TRACKIO_DIR") == prev_d
    else:
        mixed = {
            "none_v": None, "nan_v": float("nan"), "pinf": float("inf"), "ninf": float("-inf"),
            "b_t": True, "b_f": False, "np_f32": np.float32(0.92), "int_v": 7, "bad_obj": object(),
        }
        import trackio

        logged: list[tuple[dict, int | None]] = []
        with (
            mock.patch.object(trackio, "init", return_value=mock.Mock()),
            mock.patch.object(trackio, "log", side_effect=lambda p, step=None: logged.append((dict(p), step))),
            mock.patch.object(trackio, "finish"),
        ):
            payload = train_utils.log_eval_summary_trackio(
                mixed, log_dir=eval_dir, enabled=True, trackio_dir=tmp_path / f"tr121_{seed}",
            )
        assert payload is not None and len(logged) == 1 and logged[0][1] == 0
        assert set(payload.keys()) == {"b_t", "b_f", "np_f32", "int_v"}
        assert payload["b_t"] == 1 and payload["b_f"] == 0 and payload["int_v"] == 7


@pt.forall(
    trials=5,
    outlier=pt.floats(500.0, 2000.0),
    small=pt.floats(1e-5, 5e-4),
)
def test_bug_125_reduce_vectorized_metric_fp64_accumulation(outlier: float, small: float):
    """[V_MAXFX-BUG-125] _reduce_vectorized_metric accumulates sum/mean in float64 avoiding FP32 summation drift."""
    t_len = 80
    vals = np.full((1, t_len), np.float32(small), dtype=np.float32)
    vals[0, 0] = np.float32(outlier)
    mask = np.ones((1, t_len), dtype=np.bool_)
    exact_sum = float(np.float32(outlier)) + (t_len - 1) * float(np.float32(small))
    fp32_sum = float(vals.sum(axis=1, dtype=np.float32)[0])
    for key in (
        "log_divergence", "sdc_off_route", "sdc_wrongway", "ttc",
        "speed_limit", "on_multiple_lanes", "driving_direction_compliance",
    ):
        cols: dict[str, np.ndarray] = {}
        reporting._reduce_vectorized_metric(
            key, vals, mask, np.array([0]), np.array([t_len - 1]), np.array([t_len]), cols,
        )
        if key in ("log_divergence", "sdc_off_route", "sdc_wrongway"):
            got, exact, fp32 = float(cols[key][0]), exact_sum / t_len, fp32_sum / t_len
        elif key == "ttc":
            got, exact, fp32 = float(cols["average_ttc"][0]), exact_sum / t_len, fp32_sum / t_len
        elif key == "on_multiple_lanes":
            got, exact, fp32 = float(cols["distance_on_multiple_lanes"][0]), exact_sum, fp32_sum
        elif key == "driving_direction_compliance":
            got, exact, fp32 = float(cols["distance_into_oncoming_traffic"][0]), exact_sum, fp32_sum
        else:
            exact_sc = max(0.0, 1.0 - (0.1 * exact_sum) / (2.23 * 0.1 * (t_len - 1)))
            np.testing.assert_allclose(float(cols["nuplan_speed_compliance"][0]), exact_sc, atol=1e-12)
            continue
        assert abs(got - exact) <= abs(fp32 - exact)
        assert abs(got - exact) < 1e-10


_BUG136_CACHE: dict[tuple[bool, str], tuple[object, ...]] = {}


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
@pt.forall(trials=3, seed=pt.integers(0, 500))
def test_bug_136_cpu_ai_runner_det_and_stochastic_parity(tmp_path: Path, seed: int):
    """[V_MAXFX-BUG-136] CPU AI runner matches JAX (det/stochastic), honors precision_mode, & closes session."""
    sc_b = _stack_sc(
        [_make_scenario(num_objects=4, num_timesteps=14, num_rg_points=48, seed=seed + i) for i in range(2)],
    )
    pm_pairs = [("algo_exact", "math_exact"), ("math_exact", "algo_exact")]
    for idx, stochastic in enumerate((False, True)):
        global_pm, env_pm = pm_pairs[(seed + idx) % 2]
        ck = (stochastic, env_pm)
        if ck not in _BUG136_CACHE:
            env = make_env_for_evaluation(
                max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
                sdc_paths_from_data=True, observation_type="vec", observation_config=_OBS_CFG,
                termination_keys=("offroad", "overlap"), precision_mode=env_pm,
            )
            seen_modes: list[str] = []
            if stochastic:
                def _pol(obs, rng_key, _sm=seen_modes):
                    _sm.append(vmax.get_precision_mode())
                    scale = 0.12 if vmax.is_math_exact() else 0.08
                    return jax.random.uniform(rng_key, shape=(obs.shape[0], 2), minval=-scale, maxval=scale), {}
            else:
                def _pol(obs, rng_key, _sm=seen_modes):
                    del rng_key
                    _sm.append(vmax.get_precision_mode())
                    scale = 0.08 if vmax.is_math_exact() else 0.04
                    a0 = jnp.clip(scale * jnp.mean(obs, axis=-1, keepdims=True), -0.2, 0.2)
                    return jnp.concatenate([a0, jnp.zeros_like(a0)], axis=-1), {}
                _pol._deterministic = True
            step_fn = eval_utils.make_step_fn(env, "ai", policy_fn=_pol)
            r_cpu = eval_mod._build_eval_runner(env, step_fn, False, False)
            with _disable_cpu_kernels():
                r_ref = eval_mod._build_eval_runner(env, step_fn, False, False)
            _BUG136_CACHE[ck] = (env, step_fn, r_cpu, r_ref, seen_modes)

        env, step_fn, r_cpu, r_ref, seen_modes = _BUG136_CACHE[ck]
        dc = tmp_path / f"cpu136_{seed}_{stochastic}_{env_pm}"
        dr = tmp_path / f"ref136_{seed}_{stochastic}_{env_pm}"
        dc.mkdir(parents=True, exist_ok=True)
        dr.mkdir(parents=True, exist_ok=True)

        seen_modes.clear()  # type: ignore[attr-defined]
        close_calls = {"n": 0}
        orig_close = ext_mod.BatchedEvalSession.close

        def _spy_close(self_sess, _orig=orig_close, _cc=close_calls):
            _cc["n"] += 1
            return _orig(self_sess)

        # Evaluate under opposite global precision_mode to verify env_pm propagation & normal session.close().
        with (
            vmax.precision_mode(global_pm),
            mock.patch.object(ext_mod.BatchedEvalSession, "close", _spy_close),
            mock.patch.object(eval_mod, "_build_eval_runner", return_value=r_cpu),
        ):
            m_cpu = eval_mod.run_evaluation(
                env, [(sc_b, 2)], step_fn, run_path=str(dc),
                termination_keys=["offroad", "overlap"], seed=seed, batch_size=2,
            )
        assert close_calls["n"] >= 1, "Expected session.close() in finally on normal completion"
        if seen_modes:
            assert set(seen_modes) == {env_pm}, f"Expected env precision_mode {env_pm}, got {seen_modes}"

        with (
            vmax.precision_mode(env_pm),
            _disable_cpu_kernels(),
            mock.patch.object(eval_mod, "_build_eval_runner", return_value=r_ref),
        ):
            m_ref = eval_mod.run_evaluation(
                env, [(sc_b, 2)], step_fn, run_path=str(dr),
                termination_keys=["offroad", "overlap"], seed=seed, batch_size=2,
            )
        for k in m_ref:
            np.testing.assert_allclose(np.asarray(m_cpu[k]), np.asarray(m_ref[k]), rtol=0, atol=1e-4, err_msg=k)

    # Verify session.close() runs in finally even when policy_fn raises mid-batch.
    env_err = make_env_for_evaluation(
        max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True, observation_type="vec", observation_config=_OBS_CFG,
    )

    def _boom_pol(_obs, _key):
        raise RuntimeError("ai policy boom")

    _boom_pol._deterministic = True
    step_err = eval_utils.make_step_fn(env_err, "ai", policy_fn=_boom_pol)
    err_runner = eval_mod._try_build_cpu_ai_runner(env_err, step_err, mock.Mock())
    assert err_runner is not None
    err_closed = {"n": 0}
    orig_close_err = ext_mod.BatchedEvalSession.close

    def _spy_close_err(self_sess):
        err_closed["n"] += 1
        return orig_close_err(self_sess)

    with (
        mock.patch.object(ext_mod.BatchedEvalSession, "close", _spy_close_err),
        pytest.raises(RuntimeError, match="ai policy boom"),
    ):
        err_runner(sc_b, jax.random.split(jax.random.PRNGKey(seed), 2))
    assert err_closed["n"] >= 1, "Expected session.close() in finally when policy raises"

    # Also verify _cpu_episode and external CPU spec respect env-local precision_mode over ambient global mode.
    sc91 = _stack_sc(
        [_make_scenario(num_objects=4, num_timesteps=91, num_rg_points=48, seed=seed)],
        with_extra_dim=False,
    )
    for g_pm, e_pm in (("math_exact", "algo_exact"), ("algo_exact", "math_exact")):
        env_pm_check = make_env_for_evaluation(
            max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True, observation_type=None, precision_mode=e_pm,
        )
        with vmax.precision_mode(g_pm):
            spec_ffi = cpu_ep._resolve_cpu_episode_spec(env_pm_check, sc91)
            spec_ext = ext_mod._resolve_ext_cpu_spec(env_pm_check.env, sc91)
            assert (not _cpuk.can_use_cpu_ffi()) or (
                spec_ffi is not None and spec_ffi.math_exact is (e_pm == "math_exact")
            )
            assert spec_ext is not None and spec_ext.math_exact is (e_pm == "math_exact")


# ===========================================================================
# Group H: CUDA CPU-Guards (6 CPU-testable bugs)
# ===========================================================================


_BUG81_CACHE: dict[str, object] = {}


@pt.forall(
    trials=4,
    dx_val=pt.floats(0.02, 0.25, width=32),
    seed=pt.integers(0, 1000),
    max_shrinks=3,
)
def test_bug_81_custom_jvp_autodiff_under_jit_and_scan(dx_val: float, seed: int):
    """[V_MAXFX-BUG-81] grad/grad(jit)/grad(scan)/grad(jit(scan)) produce finite gradients through custom_jvp paths."""
    st = _make_scenario(num_objects=4, num_timesteps=14, num_rg_points=32, num_path_points=16, seed=seed).replace(
        timestep=jnp.int32(10),
    )
    if not _BUG81_CACHE:
        from waymax import config as wm_config
        from waymax import metrics as wm_metrics
        from waymax.metrics import metric_factory as wm_mf

        if "driving_direction_compliance" not in wm_mf._METRICS_REGISTRY:
            wm_metrics.register_metric(
                "driving_direction_compliance",
                vmax_metrics.get_metrics("driving_direction_compliance"),
            )
        cfg = wm_config.EnvironmentConfig(
            max_num_objects=4,
            metrics=wm_config.MetricsConfig(
                metrics_to_run=("offroad", "log_divergence", "driving_direction_compliance"),
            ),
        )
        base_env = wm_env.PlanningAgentEnvironment(
            dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            config=cfg,
        )

        def _body(dx, s):
            st_p = s.replace(sim_trajectory=s.sim_trajectory.replace(x=s.sim_trajectory.x + dx))
            m, _ = vmax_metrics.compute_shared_metrics(base_env, st_p)
            full_rg = jax.tree.map(lambda a: a[None, ...], s.roadgraph_points)
            _, _, cx, _, _ = eval_utils._build_rg_ball_batched(full_rg, jnp.array([dx]), jnp.array([0.0]), k_ep=16)
            return m["log_divergence"].value + 0.1 * cx[0]

        def _scan_body(dx, s):
            _, ys = jax.lax.scan(lambda c, _: (c, _body(c, s)), dx, None, length=2)
            return jnp.mean(ys)

        _BUG81_CACHE["grad"] = jax.jit(jax.grad(_body))
        _BUG81_CACHE["grad_jit"] = jax.grad(jax.jit(_body))
        _BUG81_CACHE["grad_scan"] = jax.jit(jax.grad(_scan_body))
        _BUG81_CACHE["grad_jit_scan"] = jax.grad(jax.jit(_scan_body))

    for mode_wrap in ("grad", "grad_jit", "grad_scan", "grad_jit_scan"):
        g = float(_BUG81_CACHE[mode_wrap](jnp.float32(dx_val), st))  # type: ignore[operator]
        assert math.isfinite(g), mode_wrap


@pt.forall(trials=8, bias_val=pt.floats(-0.3, 0.3), seed=pt.integers(0, 1000))
def test_bug_86_enclosing_ad_trace_closed_over_params_jacfwd_and_grad(bias_val: float, seed: int):
    """[V_MAXFX-BUG-86] Enclosing AD trace (jacfwd/grad(jit)) sets _has_active_ad_trace True & blocks CUDA FFI."""
    st = _make_scenario(num_objects=4, num_timesteps=16, num_rg_points=32, num_path_points=30, seed=seed).replace(
        timestep=jnp.int32(10),
    )
    seen_ad: list[bool] = []
    seen_ffi: list[bool] = []

    def _loss(bias):
        seen_ad.append(_ck._has_active_ad_trace())
        seen_ffi.append(_ck.can_use_cuda_ffi(st.sim_trajectory.x))
        return jnp.mean((st.sim_trajectory.x + bias) ** 2)

    g_fwd = float(jax.jacfwd(jax.jit(_loss))(jnp.float32(bias_val)))
    g_rev = float(jax.grad(jax.jit(_loss))(jnp.float32(bias_val)))
    assert seen_ad and all(seen_ad)
    assert seen_ffi and not any(seen_ffi)
    assert math.isfinite(g_fwd) and math.isfinite(g_rev)
    np.testing.assert_allclose(g_fwd, g_rev, atol=1e-5)


_BUG87_CACHE: list[object] = []


@pt.forall(trials=4, seed=pt.integers(0, 500))
def test_bug_87_vmap_batch_trace_guard_on_run_scenarios_batched(seed: int):
    """[V_MAXFX-BUG-87] jax.jit(jax.vmap(run_scenarios_batched)) detects BatchTrace and matches unvmapped runs."""
    env, step_fn, _, _, real_runner = _get_rg_ball_runners()
    if not _BUG87_CACHE:
        seen_batch: list[bool] = []

        def _inner(s, k):
            seen_batch.append(_ck._has_active_batch_trace())
            return eval_utils.run_scenarios_batched(s, k, env, step_fn)

        _BUG87_CACHE.append((jax.jit(jax.vmap(_inner)), seen_batch))

    j_vmap, seen_batch = _BUG87_CACHE[0]  # type: ignore[misc]
    b0 = _stack_sc([_make_scenario(num_objects=4, num_timesteps=14, num_rg_points=64, seed=seed)])
    b1 = _stack_sc([_make_scenario(num_objects=4, num_timesteps=14, num_rg_points=64, seed=seed + 1)])
    stacked = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), b0, b1)
    keys = jnp.stack([jax.random.split(jax.random.PRNGKey(seed), 1), jax.random.split(jax.random.PRNGKey(seed + 1), 1)])

    ep_vm, st_vm = j_vmap(stacked, keys)
    ep0, st0 = real_runner(b0, keys[0])  # type: ignore[operator]
    ep1, st1 = real_runner(b1, keys[1])  # type: ignore[operator]
    assert seen_batch and all(seen_batch)
    np.testing.assert_array_equal(np.asarray(st_vm[0]), np.asarray(st0))
    np.testing.assert_array_equal(np.asarray(st_vm[1]), np.asarray(st1))
    for k in ep0:
        np.testing.assert_array_equal(np.asarray(ep_vm[k][0]), np.asarray(ep0[k]))
        np.testing.assert_array_equal(np.asarray(ep_vm[k][1]), np.asarray(ep1[k]))


@pt.forall(
    trials=3,
    seed=pt.integers(0, 1000),
)
def test_bug_88_cuda_episode_spec_and_policy_shape_guards(seed: int):
    """[V_MAXFX-BUG-88] _resolve_cuda_episode_spec / try_run_policy_cuda return None on invalid inputs."""
    env = make_env_for_evaluation(
        max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True, observation_type="vec", observation_config=_OBS_CFG,
    )
    sc = _stack_sc(
        [_make_scenario(num_objects=4, num_timesteps=91, num_rg_points=64, num_path_points=300, seed=seed)],
        with_extra_dim=False,
    )
    with mock.patch.object(_ck, "can_use_cuda_ffi", return_value=True):
        with vmax.precision_mode("math_exact"):
            assert cuda_ep._resolve_cuda_episode_spec(env, sc) is None

        sc6 = _stack_sc(
            [_make_scenario(num_objects=6, num_timesteps=91, num_rg_points=64, seed=seed)],
            with_extra_dim=False,
        )
        assert cuda_ep._resolve_cuda_episode_spec(env, sc6) is None
        assert cuda_ep._resolve_cuda_episode_spec(env, sc.replace(roadgraph_points=None)) is None
        assert cuda_ep._resolve_cuda_episode_spec(env, sc.replace(sdc_paths=None)) is None
        assert cuda_ep._resolve_cuda_episode_spec(env, sc.replace(log_traffic_light=None)) is None

        for bad_spec in ((1, 2), (3,), (4,), None):
            def _bad_pol(obs, key, _bs=bad_spec):
                del key
                if _bs is None:
                    raise RuntimeError("bad policy")
                return jnp.zeros((obs.shape[0], *_bs), jnp.float32), {}

            step_p = eval_utils.make_step_fn(env, "ai", policy_fn=_bad_pol)
            res = cuda_ep.try_run_policy_cuda(
                sc, jax.random.split(jax.random.PRNGKey(seed), 1), env, step_p, _bad_pol, True,
            )
            assert res is None


def _build_overridden_cuda_env(override_target: str, base: wm_env.PlanningAgentEnvironment):
    obs_w = ObservationWrapper(base, "vec", **_OBS_CFG)
    brax_w = wrappers.BraxWrapper(obs_w, termination_keys=("offroad", "overlap"))

    class _SubVmap(wrappers.VmapWrapper):
        def step(self, *a, **kw):
            return super().step(*a, **kw)

    class _SubBrax(wrappers.BraxWrapper):
        def termination(self, *a, **kw):
            return super().termination(*a, **kw)

    class _SubWrap(Wrapper):
        def step(self, *a, **kw):
            return super().step(*a, **kw)

    builders = {
        "noisy_init": lambda: wrappers.VmapWrapper(wrappers.BraxWrapper(wrappers.NoisyInitWrapper(obs_w))),
        "vmap_step": lambda: _SubVmap(brax_w),
        "brax_term": lambda: wrappers.VmapWrapper(_SubBrax(obs_w)),
        "wrap_step": lambda: wrappers.VmapWrapper(wrappers.BraxWrapper(_SubWrap(obs_w))),
    }
    return builders[override_target]()


@pt.forall(
    trials=3,
    seed=pt.integers(0, 1000),
)
def test_bug_99_cuda_wrapper_override_detection_returns_none(seed: int):
    """[V_MAXFX-BUG-99] All wrapper/env overrides (incl. NoisyInitWrapper & brax_term) force CUDA spec -> None."""
    base = make_env(
        max_num_objects=4,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        observation_type=None,
        reward_type="",
    )
    sc = _stack_sc(
        [_make_scenario(num_objects=4, num_timesteps=91, num_rg_points=64, seed=seed)],
        with_extra_dim=False,
    )
    targets = ("noisy_init", "vmap_step", "brax_term", "wrap_step", "obs_observe", "base_reset", "base_trunc")
    for override_target in targets:
        if override_target == "obs_observe":
            class _SubObs(ObservationWrapper):
                def observe(self, state):
                    return super().observe(state)

            assert cuda_ep._find_obs_wrapper(_SubObs(base, "vec", **_OBS_CFG)) is None
        elif override_target in ("base_reset", "base_trunc"):
            class _SubBase(wm_env.PlanningAgentEnvironment):
                pass

            method = "reset" if override_target == "base_reset" else "truncation"
            orig_m = getattr(wm_env.PlanningAgentEnvironment, method)
            setattr(_SubBase, method, lambda self, *a, _om=orig_m, **kw: _om(self, *a, **kw))
            sub_b = _SubBase(
                dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True), config=base.config,
            )
            assert cuda_ep._unwrap_cuda_planning_env(sub_b) is None
        else:
            vmap_w = _build_overridden_cuda_env(override_target, base)
            with mock.patch.object(_ck, "can_use_cuda_ffi", return_value=True):
                assert cuda_ep._resolve_cuda_episode_spec(vmap_w, sc) is None


@pt.forall(
    trials=3,
    neg_val=pt.integers(-10, -1),
    seed=pt.integers(0, 1000),
)
def test_bug_100_obs_config_domain_validation_in_cuda_packers(neg_val: int, seed: int):
    """[V_MAXFX-BUG-100] Both CUDA obs packers return None on every invalid ObsConfig field."""
    patches = {
        "max_meters_0": ("_max_meters", 0.0),
        "max_meters_neg": ("_max_meters", float(neg_val)),
        "max_meters_nan": ("_max_meters", float("nan")),
        "max_meters_inf": ("_max_meters", float("inf")),
        "neg_obj": ("_num_closest_objects", neg_val),
        "neg_tl": ("_num_closest_traffic_lights", neg_val),
        "gap_0": ("_points_gap", 0),
        "gap_oob": ("_points_gap", 60),  # 60 * 5 = 300 >= 299
    }
    for bad_field in (*patches.keys(), "short_path"):
        env = make_env_for_evaluation(
            max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True, observation_type="vec", observation_config=_OBS_CFG,
        )
        obs_w = cuda_ep._find_obs_wrapper(env.env.env)
        assert obs_w is not None
        fe = obs_w.features_extractor
        l_pts = 298 if bad_field == "short_path" else 300
        sc = _stack_sc(
            [_make_scenario(num_objects=4, num_timesteps=91, num_rg_points=64, num_path_points=l_pts, seed=seed)],
            with_extra_dim=False,
        )
        if bad_field in patches:
            attr, val = patches[bad_field]
            setattr(fe, attr, val)
        assert cuda_ep._resolve_cuda_obs_attrs(env, sc, 11) is None, bad_field
        packed = pack_vec_obs_cuda_attrs(obs_w, n_obj=4, max_past_steps=11, p_rg=64, l_pts=l_pts, n_tl=4)
        assert packed is None, bad_field


# ===========================================================================
# Group I: External Eval (7 CPU-testable bugs)
# ===========================================================================


def _check_wide_state_window_case(env, sc_b, t_len: int, win_steps: int) -> None:
    sess = ext_mod.BatchedEvalSession(env, obs_mode="state_window", window_steps=win_steps, framework="numpy")
    try:
        batch = sess.reset(sc_b)
        eff_win = min(win_steps, t_len)
        for _ in range(min(4, sess.num_steps)):
            sw = batch.state_window
            assert sw is not None
            assert sw.hist_vals.shape == (1, 7, 4, eff_win)
            ws = int(sw.win_start[0])
            tc = int(sw.timestep[0])
            assert 0 <= ws <= t_len - eff_win
            for h in range(eff_win):
                if ws + h > tc:
                    assert not np.any(sw.hist_valid[0, :, h])
                    assert np.all(sw.hist_vals[0, :, :, h] == -1.0)
            batch = sess.step(np.zeros((1, 2), dtype=np.float32))
    finally:
        sess.close()


@pt.forall(
    trials=3,
    seed=pt.integers(0, 1000),
)
def test_bug_108_wide_state_window_no_negative_wrap_or_future_leak(seed: int):
    """[V_MAXFX-BUG-108] Wide state_window clamps win_start >= 0 and masks ts > t_cur to -1.0/False for all agents."""
    env = make_env_for_evaluation(
        max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True, observation_type=None,
    )
    for t_len in (18, 25):
        sc_b = _stack_sc([_make_scenario(num_objects=4, num_timesteps=t_len, num_rg_points=64, seed=seed)])
        for win_steps in (1, 5, 11, 12, 22, 30):
            _check_wide_state_window_case(env, sc_b, t_len, win_steps)


def _check_early_term_session(env, sc_b, obs_mode: str, framework: str, donate: bool) -> None:
    sess = ext_mod.BatchedEvalSession(
        env, obs_mode=obs_mode, window_steps=6, framework=framework, donate_outputs=donate,
    )
    try:
        sess.reset(sc_b)
        frozen_obs = None
        frozen_step = None
        frozen_ts = None
        for _ in range(5):
            act = np.zeros((2, 2), dtype=np.float32) if framework == "numpy" else jnp.zeros((2, 2), jnp.float32)
            b = sess.step(act)
            if not bool(np.asarray(b.done)[1]):
                continue
            if frozen_step is None:
                frozen_step = int(np.asarray(b.steps)[1])
                frozen_ts = int(np.asarray(b.timestep)[1])
                if obs_mode == "vec":
                    frozen_obs = np.asarray(b.obs)[1].copy()
                elif obs_mode == "state_window":
                    frozen_obs = np.asarray(b.state_window.hist_vals)[1].copy()
                else:
                    assert b.obs is None and b.state_window is None
                continue
            assert int(np.asarray(b.steps)[1]) == frozen_step
            assert int(np.asarray(b.timestep)[1]) == frozen_ts
            if obs_mode == "vec":
                np.testing.assert_array_equal(np.asarray(b.obs)[1], frozen_obs)
            elif obs_mode == "state_window":
                np.testing.assert_array_equal(np.asarray(b.state_window.hist_vals)[1], frozen_obs)
                ws = int(np.asarray(b.state_window.win_start)[1])
                assert frozen_ts is not None and 0 <= frozen_ts - ws < 6
            else:
                assert b.obs is None and b.state_window is None
        ep, st = sess.finalize()
        assert frozen_step is not None and int(np.asarray(st)[1, 0]) == frozen_step
        assert np.all(np.asarray(ep["offroad"])[1, frozen_step:] == -2.0)
    finally:
        sess.close()


@pt.forall(
    trials=2,
    seed=pt.integers(0, 500),
)
def test_bug_109_mixed_batch_early_termination_freezes_done_scenarios(seed: int):
    """[V_MAXFX-BUG-109] Mixed-batch early termination freezes done scenarios & leaves post-done ep_metrics == -2.0."""
    s_ok = _make_scenario(num_objects=4, num_timesteps=18, num_rg_points=64, seed=seed)
    s_off = _make_scenario(num_objects=4, num_timesteps=18, num_rg_points=64, seed=seed + 1)
    s_off = s_off.replace(roadgraph_points=s_off.roadgraph_points.replace(y=s_off.roadgraph_points.y + 30.0))
    sc_b = _stack_sc([s_ok, s_off])
    for obs_mode in ("vec", "state_window", "none"):
        env = make_env_for_evaluation(
            max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True,
            observation_type="vec" if obs_mode == "vec" else None,
            observation_config=_OBS_CFG if obs_mode == "vec" else None,
            termination_keys=("offroad", "overlap"),
        )
        for framework in ("jax", "numpy"):
            for donate in (False, True):
                _check_early_term_session(env, sc_b, obs_mode, framework, donate)


def _make_stub_torch_module():
    """Zero-dependency stub torch module for testing framework='torch' buffer donation safety on CPU."""
    stub = types.ModuleType("torch")

    class _StubTensor:
        def __init__(self, arr):
            self._ref = arr
            self._np = np.asarray(arr)
            self.device = "cpu"

        def __array__(self, dtype=None):
            return np.asarray(self._np, dtype=dtype)

    stub.from_dlpack = lambda arr: _StubTensor(arr)  # type: ignore[attr-defined]
    stub.from_numpy = lambda arr: _StubTensor(arr)  # type: ignore[attr-defined]
    stub.device = lambda d: str(d)  # type: ignore[attr-defined]
    return stub


@pt.forall(trials=4, seed=pt.integers(0, 500))
def test_bug_110_default_donate_false_preserves_retained_step_batches(seed: int):
    """[V_MAXFX-BUG-110] donate_outputs=False preserves buffers; True donates in jax & disables in torch."""
    env = make_env_for_evaluation(
        max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True, observation_type="vec", observation_config=_OBS_CFG,
    )
    sc_b = _stack_sc([_make_scenario(num_objects=4, num_timesteps=18, num_rg_points=64, seed=seed)])
    dummy_spec = ext_mod._ExtCudaSpec(
        metric_keys=("offroad",), term_mask=1, init_steps=11, num_steps=7, dynamics_mode=0,
        action_dim=2, dt=0.1, max_accel=6.0, max_steering=0.3, normalize_actions=True, allow_injection=True,
    )

    # 1. Default donate_outputs=False preserves retained StepBatches on both jax and numpy.
    for framework in ("jax", "numpy"):
        sess = ext_mod.BatchedEvalSession(env, obs_mode="vec", framework=framework)
        assert sess._donate_outputs is False
        try:
            b0 = sess.reset(sc_b)
            retained = [(b0, np.asarray(b0.obs).copy())]
            for i in range(3):
                act = np.full((1, 2), 0.1 * (i + 1), dtype=np.float32)
                bi = sess.step(act if framework == "numpy" else jnp.asarray(act))
                retained.append((bi, np.asarray(bi.obs).copy()))
            for batch_obj, snap in retained:
                np.testing.assert_array_equal(np.asarray(batch_obj.obs), snap)
        finally:
            sess.close()

    # 2. donate_outputs=True on framework='jax' donates fallback buffers (0,1,2,3) & enables alias_outputs=True;
    # evaluate_policy(donate_outputs=True) matches donate_outputs=False 0-ULP.
    with _disable_cpu_kernels():
        s_don = ext_mod.BatchedEvalSession(env, obs_mode="vec", framework="jax", donate_outputs=True)
        try:
            b0_d = s_don.reset(sc_b)
            s_don.step(jnp.zeros((1, 2), jnp.float32))
            assert any(k[1] == (0, 1, 2, 3) for k in s_don._fb_cache), (
                f"Expected donate_fb=(0,1,2,3), got {s_don._fb_cache.keys()}"
            )
            assert b0_d.done.is_deleted() and b0_d.steps.is_deleted()
            s_don._get_cuda_step_jit(dummy_spec, 1, 11, None)
            assert any(k[4] is True for k in s_don._cuda_step_cache), "Expected alias_outputs=True for jax+donate"
        finally:
            s_don.close()

        def _pol_zero(b):
            return jnp.zeros((b.batch_size, 2), jnp.float32)

        m_nodon = ext_mod.evaluate_policy(
            _pol_zero, env, [sc_b], obs_mode="vec", framework="jax", donate_outputs=False, max_steps=3,
        )
        m_don = ext_mod.evaluate_policy(
            _pol_zero, env, [sc_b], obs_mode="vec", framework="jax", donate_outputs=True, max_steps=3,
        )
        for k in m_nodon:
            np.testing.assert_array_equal(np.asarray(m_don[k]), np.asarray(m_nodon[k]))

    # 3. framework='torch' with donate_outputs=True MUST disable fallback donation (1,) and CUDA alias_outputs,
    # keeping all DLPack-exported JAX buffers live and unmutated across steps.
    stub_torch = _make_stub_torch_module()
    with _disable_cpu_kernels(), mock.patch.dict(sys.modules, {"torch": stub_torch}):
        s_torch = ext_mod.BatchedEvalSession(env, obs_mode="vec", framework="torch", donate_outputs=True)
        try:
            bt0 = s_torch.reset(sc_b)
            retained_t = [(bt0, np.asarray(bt0.obs).copy(), np.asarray(bt0.done).copy())]
            for i in range(3):
                act = np.full((1, 2), 0.05 * (i + 1), dtype=np.float32)
                bti = s_torch.step(act)
                retained_t.append((bti, np.asarray(bti.obs).copy(), np.asarray(bti.done).copy()))
            assert all(k[1] == (1,) for k in s_torch._fb_cache), (
                f"Torch must disable donation, got {s_torch._fb_cache.keys()}"
            )
            s_torch._get_cuda_step_jit(dummy_spec, 1, 11, None)
            assert all(k[4] is False for k in s_torch._cuda_step_cache), "Torch must disable alias_outputs"
            for bt_obj, obs_snap, done_snap in retained_t:
                assert not bt_obj.done._ref.is_deleted() and not bt_obj.obs._ref.is_deleted()
                np.testing.assert_array_equal(np.asarray(bt_obj.obs._ref), obs_snap)
                np.testing.assert_array_equal(np.asarray(bt_obj.done._ref), done_snap)
        finally:
            s_torch.close()


@pt.forall(
    trials=10,
    override=pt.sampled_from([("offroad",), ("overlap",), ("offroad", "overlap", "run_red_light")]),
    wrap_vmap=pt.booleans(),
)
def test_bug_111_batched_eval_session_does_not_mutate_env_termination_keys(
    override: tuple[str, ...], wrap_vmap: bool,
):
    """[V_MAXFX-BUG-111] BatchedEvalSession(termination_keys=...) never mutates caller's _termination_keys."""
    env = make_env_for_evaluation(
        max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True, observation_type=None, termination_keys=("offroad", "overlap"),
    )
    target = env if wrap_vmap else env.env
    orig_keys = tuple(env.env._termination_keys)
    sess = ext_mod.BatchedEvalSession(target, obs_mode="none", termination_keys=override)
    try:
        assert sess.termination_keys == override
        assert tuple(env.env._termination_keys) == orig_keys
    finally:
        sess.close()


@pt.forall(trials=8, framework=pt.sampled_from(["jax", "numpy"]), seed=pt.integers(0, 500))
def test_bug_112_obs_mode_vec_guard_and_pytree_obs_export(framework: str, seed: int):
    """[V_MAXFX-BUG-112] obs_mode='vec' rejects raw envs; dict/tuple PyTree observations export cleanly in numpy/jax."""
    raw_env = make_env_for_evaluation(
        max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True, observation_type=None,
    )
    with pytest.raises(ValueError, match="obs_mode='vec'"):
        ext_mod.BatchedEvalSession(raw_env, obs_mode="vec", framework=framework)

    class _DictObsWrapper(Wrapper):
        def observe(self, state):
            return {"xy": state.sim_trajectory.x[:, 0], "pair": (state.timestep, state.sim_trajectory.y[:, 0])}

    custom_env = wrappers.VmapWrapper(wrappers.BraxWrapper(_DictObsWrapper(raw_env.env.env)))
    sc_b = _stack_sc([_make_scenario(num_objects=4, num_timesteps=15, num_rg_points=48, seed=seed)])
    sess = ext_mod.BatchedEvalSession(custom_env, obs_mode="vec", framework=framework)
    try:
        b0 = sess.reset(sc_b)
        assert isinstance(b0.obs, dict) and isinstance(b0.obs["pair"], tuple)
        expected_t = np.ndarray if framework == "numpy" else jax.Array
        assert isinstance(b0.obs["xy"], expected_t)
        assert isinstance(b0.obs["pair"][1], expected_t)
    finally:
        sess.close()


@pt.forall(
    trials=3,
    seed=pt.integers(0, 500),
)
def test_bug_114_external_eval_padded_tail_action_norm_and_lifecycle_guards(seed: int):
    """[V_MAXFX-BUG-114] BatchedEvalSession & evaluate_policy enforce lifecycle guards, padded tails, & actions."""
    env = make_env_for_evaluation(
        max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True, observation_type=None,
    )
    with pytest.raises(ValueError):
        ext_mod.BatchedEvalSession(env, window_steps=0)
    with pytest.raises(ValueError):
        ext_mod.BatchedEvalSession(env, obs_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ext_mod.BatchedEvalSession(env, framework="bogus")  # type: ignore[arg-type]

    sess = ext_mod.BatchedEvalSession(env, obs_mode="none", framework="numpy")
    try:
        with pytest.raises(RuntimeError):
            sess.step(np.zeros((1, 2), dtype=np.float32))
        sc2 = _stack_sc(
            [_make_scenario(num_objects=4, num_timesteps=15, num_rg_points=48, seed=seed + i) for i in range(2)],
        )
        for act_dtype, extra_dim, non_contig in (
            (np.float16, False, False),
            (np.float32, True, False),
            (np.float64, False, True),
            (np.float32, True, True),
        ):
            sess.reset(sc2)
            with pytest.raises(ValueError):
                sess.step(np.zeros((2, 3), dtype=np.float32))

            base_act = np.zeros((2, 2), dtype=act_dtype)
            if non_contig:
                base_act = np.zeros((2, 4), dtype=act_dtype)[:, ::2]
                assert not base_act.flags.c_contiguous
            if extra_dim:
                base_act = base_act[:, None, :]
            sess.step(base_act)
            for _ in range(sess.num_steps - 1):
                sess.step(np.zeros((2, 2), dtype=np.float32))
            with pytest.raises(RuntimeError):
                sess.step(np.zeros((2, 2), dtype=np.float32))
    finally:
        sess.close()

    # evaluate_policy rejects max_steps < 1 and emits exact sum(max(0, valid)) episodes across padded batches.
    with pytest.raises(ValueError):
        ext_mod.evaluate_policy(lambda b: np.zeros((b.batch_size, 2), np.float32), env, [], max_steps=0)
    sc3 = _stack_sc(
        [_make_scenario(num_objects=4, num_timesteps=14, num_rg_points=48, seed=seed + i) for i in range(3)],
    )
    res = ext_mod.evaluate_policy(
        lambda b: np.zeros((b.batch_size, 2), np.float32), env, [(sc3, 3), (sc3, 1), (sc3, 0)],
        obs_mode="none", framework="numpy", max_steps=2,
    )
    assert len(res["episode_length"]) == 4


@pt.forall(trials=6, fail_where=pt.sampled_from(["policy", "generator"]), progress=pt.booleans())
def test_bug_130_evaluate_policy_closes_session_and_pbar_on_exception(fail_where: str, progress: bool):
    """[V_MAXFX-BUG-130] evaluate_policy always closes session and tqdm progress bar on exception via try...finally."""
    env = make_env_for_evaluation(
        max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True, observation_type=None,
    )
    sc = _stack_sc([_make_scenario(num_objects=4, num_timesteps=15, num_rg_points=48)])
    closed = {"session": False, "pbar": False}
    orig_close = ext_mod.BatchedEvalSession.close

    def _spy_close(self):
        closed["session"] = True
        return orig_close(self)

    class _FakePbar:
        def update(self, _n):
            pass

        def close(self):
            closed["pbar"] = True

    def _bad_gen():
        if fail_where == "generator":
            raise RuntimeError("gen fail")
        yield (sc, 1)

    def _bad_pol(_b):
        raise RuntimeError("pol fail")

    with (
        mock.patch.object(ext_mod.BatchedEvalSession, "close", _spy_close),
        mock.patch.object(ext_mod, "tqdm", return_value=_FakePbar()),
        pytest.raises(RuntimeError),
    ):
        ext_mod.evaluate_policy(_bad_pol, env, _bad_gen(), obs_mode="none", framework="numpy", progress=progress)

    assert closed["session"] is True
    assert closed["pbar"] is progress


# ===========================================================================
# Group J: Native CPU C++ Engine (5 CPU-testable bugs)
# ===========================================================================


_BUG131_CACHE: dict[str, tuple[object, object, object]] = {}


def _run_bug_131_batch(actor: str, env, step_fn, j_ref, batch_size: int, seed: int) -> None:
    scs = [
        _make_scenario(num_objects=4, num_timesteps=91, num_rg_points=64, seed=seed + i)
        for i in range(batch_size)
    ]
    is_m = np.asarray(scs[1].object_metadata.is_sdc).copy()
    is_m[0], is_m[1] = True, True
    scs[1] = scs[1].replace(object_metadata=scs[1].object_metadata.replace(is_sdc=jnp.asarray(is_m)))
    sc_b = _stack_sc(scs)
    rk = jax.random.split(jax.random.PRNGKey(seed + batch_size), batch_size)

    # Fresh jit per (actor, batch_size) so we explicitly spy and verify C++ FFI dispatch on every trial.
    j_cpu = jax.jit(partial(eval_utils.run_scenarios_batched, env=env, step_fn=step_fn))
    with mock.patch.object(_cpuk, "expert_episode_cpu", wraps=_cpuk.expert_episode_cpu) as spy_cpu:
        ep_c, st_c = j_cpu(sc_b, rk)
    assert spy_cpu.call_count == 1, f"Expected vmax._cpu_kernels.expert_episode_cpu call for {actor} B={batch_size}"
    assert int(spy_cpu.call_args.args[0].shape[0]) == batch_size
    assert int(spy_cpu.call_args.kwargs["num_steps"]) == 80
    assert int(spy_cpu.call_args.kwargs["action_mode"]) == (0 if actor == "expert" else 1)

    ep_chunks, st_chunks = [], []
    with _disable_cpu_kernels():
        for i in range(0, batch_size, 2):
            sub_sc = jax.tree.map(lambda a: a[i : i + 2], sc_b)
            ep_i, st_i = j_ref(sub_sc, rk[i : i + 2])  # type: ignore[operator]
            ep_chunks.append(ep_i)
            st_chunks.append(st_i)
    st_r = jnp.concatenate(st_chunks, axis=0)
    ep_r = {k: jnp.concatenate([c[k] for c in ep_chunks], axis=0) for k in ep_chunks[0]}
    np.testing.assert_array_equal(np.asarray(st_c), np.asarray(st_r))
    for k in ep_r:
        np.testing.assert_allclose(np.asarray(ep_c[k]), np.asarray(ep_r[k]), rtol=0, atol=1e-5, err_msg=k)

    if actor == "expert" and batch_size == 2:
        sess = ext_mod.BatchedEvalSession(env, obs_mode="none", framework="jax")
        try:
            sess.reset(_stack_sc([scs[1]]))
            assert sess.using_native_cpu is False
        finally:
            sess.close()


@pytest.mark.skipif(not _cpuk.can_use_cpu_ffi(), reason="Native CPU XLA FFI not compiled")
@pt.forall(
    trials=2,
    seed=pt.integers(0, 100),
)
def test_bug_131_multi_sdc_no_segfault_in_cpu_ffi_and_session(seed: int):
    """[V_MAXFX-BUG-131] Multi-SDC hits C++ FFI without segfault across {2,16}x{expert,constant} & falls back."""
    for actor in ("expert", "constant"):
        if actor not in _BUG131_CACHE:
            env, const_step, _, _, _ = _get_rg_ball_runners()
            step_fn = const_step if actor == "constant" else eval_utils.make_step_fn(env, actor)
            with _disable_cpu_kernels():
                j_ref = jax.jit(partial(eval_utils.run_scenarios_batched, env=env, step_fn=step_fn))
            _BUG131_CACHE[actor] = (env, step_fn, j_ref)

        env, step_fn, j_ref = _BUG131_CACHE[actor]
        for batch_size in (2, 16):
            _run_bug_131_batch(actor, env, step_fn, j_ref, batch_size, seed)


_BUG132_SESSIONS: list[tuple[ext_mod.BatchedEvalSession, ext_mod.BatchedEvalSession]] = []


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
@pt.forall(
    trials=10,
    utm_x=pt.floats(-50_000.0, 50_000.0, special=(-9206.76, 15000.0)),
    utm_y=pt.floats(-50_000.0, 50_000.0, special=(8006.43, -25000.0)),
    seed=pt.integers(0, 1000),
)
def test_bug_132_utm_scale_grazing_relative_sat_zero_ulp(utm_x: float, utm_y: float, seed: int):
    """[V_MAXFX-BUG-132] Large UTM offsets use relative SAT with 0-ULP overlap, TTC, & at_fault_collision parity."""
    if not _BUG132_SESSIONS:
        env = make_env_for_evaluation(
            max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
            sdc_paths_from_data=True, observation_type=None, termination_keys=("offroad", "overlap"),
        )
        s_cpu = ext_mod.BatchedEvalSession(env, obs_mode="none", framework="numpy")
        s_ref = ext_mod.BatchedEvalSession(env, obs_mode="none", framework="jax")
        atexit.register(s_cpu.close)
        atexit.register(s_ref.close)
        _BUG132_SESSIONS.append((s_cpu, s_ref))
    s_cpu, s_ref = _BUG132_SESSIONS[0]

    sc = _make_scenario(num_objects=4, num_timesteps=18, num_rg_points=64, seed=seed)
    ox, oy = np.float32(utm_x), np.float32(utm_y)
    lt = sc.log_trajectory
    x = np.asarray(lt.x).copy() + ox
    y = np.asarray(lt.y).copy() + oy
    vx, vy, yaw = np.asarray(lt.vel_x).copy(), np.asarray(lt.vel_y).copy(), np.asarray(lt.yaw).copy()
    x[0, :] = ox + np.arange(18, dtype=np.float32) * 0.5
    y[0, :], vx[0, :], vy[0, :], yaw[0, :] = oy, 5.0, 0.0, 0.0
    x[1, :], y[1, :], vx[1, :], vy[1, :], yaw[1, :] = ox + 10.0, oy + 1.9992, 0.0, 0.0, 0.0
    x[1, 13:] = x[0, 13:] + 4.4992
    lt_new = lt.replace(
        x=jnp.asarray(x), y=jnp.asarray(y), vel_x=jnp.asarray(vx), vel_y=jnp.asarray(vy), yaw=jnp.asarray(yaw),
    )
    sc_u = sc.replace(
        log_trajectory=lt_new, sim_trajectory=lt_new,
        roadgraph_points=sc.roadgraph_points.replace(x=sc.roadgraph_points.x + ox, y=sc.roadgraph_points.y + oy),
        sdc_paths=sc.sdc_paths.replace(x=sc.sdc_paths.x + ox, y=sc.sdc_paths.y + oy),
    )
    sc_b = _stack_sc([sc_u])
    s_cpu.reset(sc_b)
    with _disable_cpu_kernels():
        s_ref.reset(sc_b)
    for _ in range(6):
        s_cpu.step(np.zeros((1, 2), np.float32))
        with _disable_cpu_kernels():
            s_ref.step(jnp.zeros((1, 2), jnp.float32))
    ep_c, st_c = s_cpu.finalize()
    with _disable_cpu_kernels():
        ep_r, st_r = s_ref.finalize()
    np.testing.assert_array_equal(np.asarray(st_c), np.asarray(st_r))
    for k in ("overlap", "ttc", "at_fault_collision"):
        np.testing.assert_array_equal(np.asarray(ep_c[k]), np.asarray(ep_r[k]))


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
@pt.forall(trials=8, b_sz=pt.sampled_from([1, 3]), t_len=pt.sampled_from([26, 28]), seed=pt.integers(0, 500))
def test_bug_133_odd_plane_finalize_64b_aligned_cpu_dlpack(b_sz: int, t_len: int, seed: int):
    """[V_MAXFX-BUG-133] Odd (B * num_steps) finalized metric planes are 64-byte aligned for zero-copy CPU DLPack."""
    env = make_env_for_evaluation(
        max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True, observation_type=None,
    )
    sc_b = _stack_sc(
        [_make_scenario(num_objects=4, num_timesteps=t_len, num_rg_points=64, seed=seed + i) for i in range(b_sz)],
    )
    sess = ext_mod.BatchedEvalSession(env, obs_mode="none", framework="jax")
    try:
        sess.reset(sc_b)
        assert sess.using_native_cpu is True
        for _ in range(3):
            sess.step(jnp.zeros((b_sz, 2), jnp.float32))
        ep, st = sess.finalize()
    finally:
        sess.close()
    expected_s = t_len - 11
    assert expected_s % 2 == 1 and (b_sz * expected_s * 4) % 64 != 0
    for k, arr in ep.items():
        assert isinstance(arr, jax.Array) and arr.shape == (b_sz, expected_s), k
        assert np.all(np.isfinite(np.asarray(arr)))
    assert st.shape == (b_sz, 1)


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
@pt.forall(trials=4, thread_seq=pt.lists(pt.sampled_from([1, 2, 4, 6]), min_size=3, max_size=5))
def test_bug_134_cuda_disable_isolation_thread_resize_and_slab_lru(
    monkeypatch: pytest.MonkeyPatch, thread_seq: list[int],
):
    """[V_MAXFX-BUG-134] VMAX_DISABLE_CUDA_KERNELS does not disable CPU; thread resize & slab LRU work cleanly."""
    env = make_env_for_evaluation(
        max_num_objects=4, dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True, observation_type=None,
    )
    sc_b = _stack_sc([_make_scenario(num_objects=4, num_timesteps=15, num_rg_points=64)])
    monkeypatch.setenv("VMAX_DISABLE_CUDA_KERNELS", "1")
    assert _cpuk.is_available() is True

    ext = _cpuk.get_ext()
    assert ext is not None
    for nt in [*thread_seq, 1]:
        monkeypatch.setenv("VMAX_CPU_THREADS", str(nt))
        assert _cpuk.is_available() and ext.get_num_threads() == nt
        sess = ext_mod.BatchedEvalSession(env, obs_mode="none", framework="numpy")
        try:
            sess.reset(sc_b)
            assert sess.using_native_cpu is True
            sess.step(np.zeros((1, 2), np.float32))
        finally:
            sess.close()

    ext.clear_aligned_slab_pool()
    ext.set_aligned_slab_pool_limit(32 * 1024 * 1024)
    try:
        for sz_mb in (20, 4, 5, 6, 7, 8, 20, 4):
            slab = ext.alloc_aligned_slab(sz_mb * 1024 * 1024)
            mv = memoryview(slab)
            assert len(mv) == sz_mb * 1024 * 1024
            mv.release()
            del slab
    finally:
        ext.clear_aligned_slab_pool()
        ext.set_aligned_slab_pool_limit(_cpuk._resolve_slab_pool_bytes())


_BUG135_SESSIONS: dict[bool, tuple[object, ext_mod.BatchedEvalSession, ext_mod.BatchedEvalSession, object, object]] = {}


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
@pt.forall(
    trials=4,
    acc=pt.floats(0.1, 0.8),
    steer=pt.floats(0.02, 0.08),
    v_const=pt.floats(6.3, 14.7, special=(7.3, 13.7, 9.1)),
    yaw_const=pt.floats(-1.2, 1.2, special=(0.5, 1.1, -0.7)),
)
def test_bug_135_math_exact_fp64_ode_lower_error_than_fp32_jax(
    acc: float, steer: float, v_const: float, yaw_const: float,
):
    """[V_MAXFX-BUG-135] Native CPU math_exact FP64 ODE beats FP32 JAX for BOTH norm_act & vmax_expert_episode_cpu."""
    sc_base = _make_scenario(num_objects=4, num_timesteps=91, num_rg_points=64)
    lt0 = sc_base.log_trajectory
    lt_arc = lt0.replace(
        x=lt0.x.at[0, :11].set(0.0), y=lt0.y.at[0, :11].set(0.0),
        vel_x=lt0.vel_x.at[0, :11].set(10.0), vel_y=lt0.vel_y.at[0, :11].set(0.0), yaw=lt0.yaw.at[0, :11].set(0.0),
    )
    sc_arc_b = _stack_sc([sc_base.replace(log_trajectory=lt_arc, sim_trajectory=lt_arc)])

    # 1. VmaxCpuSession: BOTH norm_act=False and norm_act=True achieve strictly lower 80-step error than FP32 JAX.
    for norm_act in (False, True):
        if norm_act not in _BUG135_SESSIONS:
            dyn = wm_dyn.InvertibleBicycleModel(normalize_actions=norm_act)
            env = make_env_for_evaluation(
                max_num_objects=4, dynamics_model=dyn, sdc_paths_from_data=True,
                observation_type=None, termination_keys=(), precision_mode="math_exact",
            )
            s_cpu = ext_mod.BatchedEvalSession(env, obs_mode="none", framework="numpy")
            s_jax = ext_mod.BatchedEvalSession(env, obs_mode="none", framework="numpy")
            atexit.register(s_cpu.close)
            atexit.register(s_jax.close)
            step_const = eval_utils.make_step_fn(env, "constant")
            with vmax.precision_mode("math_exact"):
                j_ffi_cpu = jax.jit(partial(eval_utils.run_scenarios_batched, env=env, step_fn=step_const))
                with _disable_cpu_kernels():
                    j_ffi_jax = jax.jit(partial(eval_utils.run_scenarios_batched, env=env, step_fn=step_const))
            _BUG135_SESSIONS[norm_act] = (dyn, s_cpu, s_jax, j_ffi_cpu, j_ffi_jax)
        dyn, s_cpu, s_jax, j_ffi_cpu, j_ffi_jax = _BUG135_SESSIONS[norm_act]

        if norm_act:
            act = np.array([[acc / dyn._max_accel, steer / dyn._max_steering]], dtype=np.float32)  # type: ignore[attr-defined]
            eff_acc = float(np.float32(act[0, 0])) * float(dyn._max_accel)  # type: ignore[attr-defined]
            eff_steer = float(np.float32(act[0, 1])) * float(dyn._max_steering)  # type: ignore[attr-defined]
        else:
            act = np.array([[acc, steer]], dtype=np.float32)
            eff_acc = float(np.float32(acc))
            eff_steer = float(np.float32(steer))

        s_tot = 10.0 * 8.0 + 0.5 * eff_acc * (8.0**2)
        x_exact = math.sin(eff_steer * s_tot) / eff_steer
        y_exact = (1.0 - math.cos(eff_steer * s_tot)) / eff_steer

        with vmax.precision_mode("math_exact"):
            s_cpu.reset(sc_arc_b)
            assert s_cpu.using_native_cpu is True
            for _ in range(80):
                s_cpu.step(act)
            traj_cpu = s_cpu.sdc_trajectory

        with vmax.precision_mode("math_exact"), _disable_cpu_kernels():
            s_jax.reset(sc_arc_b)
            for _ in range(80):
                s_jax.step(act)
            traj_jax = s_jax.sdc_trajectory

        err_cpu = math.hypot(float(traj_cpu[0, 0, 90]) - x_exact, float(traj_cpu[0, 1, 90]) - y_exact)
        err_jax = math.hypot(float(traj_jax[0, 0, 90]) - x_exact, float(traj_jax[0, 1, 90]) - y_exact)
        assert err_cpu < 1e-3
        assert err_cpu < err_jax, f"norm_act={norm_act}: expected FP64 CPU err ({err_cpu}) < FP32 JAX err ({err_jax})"

    # 2. vmax_expert_episode_cpu FFI: dt=0.1 FP64 snapping & persistent FP64 ODE beat FP32 JAX over 80 steps.
    if _cpuk.can_use_cpu_ffi():
        _, _, _, j_ffi_cpu, j_ffi_jax = _BUG135_SESSIONS[False]
        vx0 = float(np.float32(v_const * math.cos(yaw_const)))
        vy0 = float(np.float32(v_const * math.sin(yaw_const)))
        yaw_f = float(np.float32(math.atan2(vy0, vx0)))
        tau = np.maximum(0.0, np.arange(91, dtype=np.float64) * 0.1 - 1.0)
        lt_line = lt0.replace(
            x=lt0.x.at[0].set(jnp.asarray(vx0 * tau, jnp.float32)),
            y=lt0.y.at[0].set(jnp.asarray(vy0 * tau, jnp.float32)),
            vel_x=lt0.vel_x.at[0].set(jnp.float32(vx0)),
            vel_y=lt0.vel_y.at[0].set(jnp.float32(vy0)),
            yaw=lt0.yaw.at[0].set(jnp.float32(yaw_f)),
        )
        sc_line_b = _stack_sc([sc_base.replace(log_trajectory=lt_line, sim_trajectory=lt_line)])
        rk = jax.random.split(jax.random.PRNGKey(0), 1)
        with vmax.precision_mode("math_exact"):
            ep_ffi_cpu, st_ffi_cpu = j_ffi_cpu(sc_line_b, rk)  # type: ignore[operator]
            with _disable_cpu_kernels():
                ep_ffi_jax, st_ffi_jax = j_ffi_jax(sc_line_b, rk)  # type: ignore[operator]
        assert int(st_ffi_cpu[0, 0]) == 80 and int(st_ffi_jax[0, 0]) == 80
        ffi_err_cpu = float(ep_ffi_cpu["log_divergence"][0, 79])
        ffi_err_jax = float(ep_ffi_jax["log_divergence"][0, 79])
        assert ffi_err_cpu < 1e-5
        assert ffi_err_cpu < ffi_err_jax, f"vmax_expert_episode_cpu err ({ffi_err_cpu}) >= FP32 JAX err ({ffi_err_jax})"


# ===========================================================================
# Gate 2 Regression Tests
# ===========================================================================


@pytest.mark.parametrize("param_dtype", [jnp.float32, jnp.bfloat16])
def test_gate2_flat_adam_bf16_grads_finite_and_matches_optax(param_dtype):
    """flat_adam_step & FlatAdamOptimizer.update remain finite and match optax.adam on bfloat16 gradients."""
    params = {"w": jnp.array([1.0, -2.0, 0.5], dtype=param_dtype)}
    grads = {"w": jnp.array([0.1, -0.2, 0.05], dtype=jnp.bfloat16)}

    opt_flat = vmax_grad.flat_adam(1e-3)
    opt_ref = optax.adam(1e-3)
    st_flat = opt_flat.init(params)
    st_ref = opt_ref.init(params)

    u_flat, st_flat_next = opt_flat.update(grads, st_flat, params)
    u_ref, _ = opt_ref.update(grads, st_ref, params)
    assert np.all(np.isfinite(np.asarray(u_flat["w"], dtype=np.float32)))
    assert np.all(np.isfinite(np.asarray(st_flat_next.mu, dtype=np.float32)))
    assert np.all(np.isfinite(np.asarray(st_flat_next.nu, dtype=np.float32)))
    tol = 1e-4 if param_dtype == jnp.float32 else 2e-3
    np.testing.assert_allclose(
        np.asarray(u_flat["w"], dtype=np.float32),
        np.asarray(u_ref["w"], dtype=np.float32),
        atol=tol,
        rtol=1e-2,
    )

    new_fp, st_step_next = vmax_grad.flat_adam_step(params["w"], grads["w"], st_flat, 1e-3)
    expected_fp = params["w"] + u_ref["w"].astype(param_dtype)
    assert np.all(np.isfinite(np.asarray(new_fp, dtype=np.float32)))
    assert np.all(np.isfinite(np.asarray(st_step_next.mu, dtype=np.float32)))
    assert np.all(np.isfinite(np.asarray(st_step_next.nu, dtype=np.float32)))
    np.testing.assert_allclose(
        np.asarray(new_fp, dtype=np.float32),
        np.asarray(expected_fp, dtype=np.float32),
        atol=tol,
        rtol=1e-2,
    )


def test_gate2_ffi_wrappers_have_no_var_positional_args():
    """vmax._cpu_kernels.expert_episode_cpu and vmax._cuda_kernels FFI wrappers expose explicit signatures."""
    cpu_params = inspect.signature(_cpuk.expert_episode_cpu).parameters.values()
    assert not any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in cpu_params)

    cuda_wrappers = (
        _ck.fused_rg_scan_cuda,
        _ck.all14_metrics_algo_cuda,
        _ck.rg_topk_sorted_cuda,
        _ck.rg_grid_build_cuda,
        _ck.expert_episode_cuda,
        _ck.ai_init_cuda,
        _ck.ai_step_cuda,
        _ck.all14_metrics_grid_cuda,
        _ck.vec_obs_grid_cuda,
        _ck.ext_init_cuda,
        _ck.ext_step_cuda,
    )
    for fn in cuda_wrappers:
        params = inspect.signature(fn).parameters.values()
        assert not any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params), (
            f"{fn.__name__} must not use *args"
        )
