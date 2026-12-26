# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Hardware-adaptive conservative ceiling, CLI/Hydra, and numerical-invariance tests (CPU-only)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from waymax import config as wm_config
from waymax import dataloader as wm_dl
from waymax import dynamics as wm_dyn
from waymax.utils import test_utils

import vmax
from vmax import hardware as vmax_hw
from vmax.scripts.evaluate import evaluate as eval_script
from vmax.scripts.evaluate import utils as eval_utils
from vmax.scripts.training import train_utils
from vmax.simulator import make_data_generator, make_env_for_evaluation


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
    c_accelerator_available: bool = True,
    xla_mem_fraction: float | None = None,
    xla_preallocate: bool = False,
) -> vmax_hw.HardwareProfile:
    eff_cores = float(physical_cores)
    if cgroup_cpu_limit is not None:
        eff_cores = min(eff_cores, cgroup_cpu_limit)
    return vmax_hw.HardwareProfile(
        logical_cpus=logical_cpus,
        physical_cores=physical_cores,
        cgroup_cpu_limit=cgroup_cpu_limit,
        effective_cores=eff_cores,
        total_ram_bytes=int(total_ram_gib * vmax_hw.GIB),
        available_ram_bytes=int(available_ram_gib * vmax_hw.GIB),
        cgroup_memory_limit_bytes=(
            None if cgroup_memory_limit_gib is None else int(cgroup_memory_limit_gib * vmax_hw.GIB)
        ),
        gpus=gpus,
        jax_gpu_available=jax_gpu_available and bool(gpus),
        c_accelerator_available=c_accelerator_available,
        xla_mem_fraction=xla_mem_fraction,
        xla_preallocate=xla_preallocate,
    )


def _gpu(index: int, total_gib: float, free_gib: float, name: str = "Mock GPU") -> vmax_hw.GpuDeviceInfo:
    return vmax_hw.GpuDeviceInfo(
        index=index,
        name=name,
        total_vram_bytes=int(total_gib * vmax_hw.GIB),
        free_vram_bytes=int(free_gib * vmax_hw.GIB),
        uuid=f"GPU-vmax-{index:04d}",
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
    base_cfg["path_dataset"] = test_utils.ROUTE_DATA_PATH
    base_cfg["path_dataset_eval"] = test_utils.ROUTE_DATA_PATH
    base_cfg["algorithm"] = alg_cfg
    base_cfg["network"] = {
        "encoder": enc_cfg,
        "policy": net_cfg.get("policy", alg_cfg["network"]["policy"]),
        "value": alg_cfg["network"]["value"],
    }
    return base_cfg


def test_vmax_gpu_vram_scaling_eval_and_train():
    """Empirically calibrated eval batch_size and training num_envs scale across 8-80 GiB GPUs."""
    # (total_gib, free_gib, name, exp_ai_bs, exp_rule_bs, exp_num_envs) under prealloc=False
    tiers = [
        (8.0, 7.5, "RTX 4060", 160, 224, 8),
        (12.0, 11.5, "RTX 4070", 256, 384, 16),
        (16.0, 15.5, "RTX 4080", 384, 512, 24),
        (24.0, 23.0, "RTX 4090", 384, 512, 32),
        (48.0, 46.0, "L40S", 384, 512, 64),
        (80.0, 78.0, "H100 80GB", 384, 512, 64),
    ]
    prev_ai = 0
    prev_rule = 0
    prev_envs = 0
    for total_gib, free_gib, name, exp_ai, exp_rule, exp_envs in tiers:
        hw = _make_hw(
            physical_cores=16,
            available_ram_gib=256.0,
            gpus=(_gpu(0, total_gib, free_gib, name),),
            xla_preallocate=False,
        )
        rec_ai = vmax.recommend_vmax_runtime_config(
            hardware=hw,
            workload="eval",
            policy_type="ai",
            max_num_objects=64,
        )
        rec_rule = vmax.recommend_vmax_runtime_config(
            hardware=hw,
            workload="eval",
            policy_type="expert",
            max_num_objects=64,
        )
        assert rec_ai.backend == "gpu"
        assert rec_ai.num_devices == 1
        assert rec_ai.eval_batch_size == exp_ai, name
        assert rec_rule.eval_batch_size == exp_rule, name
        assert rec_ai.num_envs == exp_envs, name
        assert rec_ai.eval_batch_size % 8 == 0
        assert rec_rule.eval_batch_size % 8 == 0
        assert rec_ai.num_envs % 8 == 0
        assert rec_ai.eval_batch_size >= prev_ai
        assert rec_rule.eval_batch_size >= prev_rule
        assert rec_ai.num_envs >= prev_envs
        assert rec_ai.num_workers == 12
        assert rec_ai.prefetch_size == 4
        prev_ai = rec_ai.eval_batch_size
        prev_rule = rec_rule.eval_batch_size
        prev_envs = rec_ai.num_envs


def test_vmax_eval_num_scenarios_auto_clamping():
    """Auto eval_batch_size clamps cleanly to smaller num_scenarios; manual override wins."""
    hw_4090 = _make_hw(
        physical_cores=16,
        available_ram_gib=128.0,
        gpus=(_gpu(0, 24.0, 23.0, "RTX 4090"),),
    )
    # Tiny smoke dataset (20 scenarios): auto GPU batch_size clamps to mult-of-8 <= 20 -> 16.
    rec_20 = vmax_hw.recommend_vmax_runtime_config(
        hardware=hw_4090, workload="eval", policy_type="ai", num_scenarios=20,
    )
    assert rec_20.eval_batch_size == 16
    assert rec_20.eval_batch_size % 8 == 0

    # Very tiny smoke dataset (< 8 scenarios): exact count.
    rec_5 = vmax_hw.recommend_vmax_runtime_config(
        hardware=hw_4090, workload="eval", policy_type="expert", num_scenarios=5,
    )
    assert rec_5.eval_batch_size == 5

    # Explicit manual eval_batch_size is NEVER clamped by num_scenarios.
    rec_manual = vmax_hw.recommend_vmax_runtime_config(
        hardware=hw_4090, workload="eval", policy_type="ai", eval_batch_size=64, num_scenarios=20,
    )
    assert rec_manual.eval_batch_size == 64
    assert "eval_batch_size" in rec_manual.overrides

    # CPU clamping preserves small counts without overshoot.
    hw_cpu = _make_hw(physical_cores=16, available_ram_gib=32.0, gpus=(), jax_gpu_available=False)
    rec_cpu = vmax_hw.recommend_vmax_runtime_config(
        hardware=hw_cpu, workload="eval", policy_type="expert", num_scenarios=3,
    )
    assert rec_cpu.eval_batch_size == 3


def test_vmax_multi_gpu_cpu_only_and_cgroup_throttling():
    """Handles multi-GPU, CPU-only fallback, and cgroup-throttled containers conservatively."""
    # 4x RTX 4090 distributed training.
    hw_4x = _make_hw(
        physical_cores=32,
        available_ram_gib=256.0,
        gpus=tuple(_gpu(i, 24.0, 23.0, "RTX 4090") for i in range(4)),
    )
    rec_4x = vmax_hw.recommend_vmax_runtime_config(hardware=hw_4x, workload="train")
    assert rec_4x.backend == "gpu"
    assert rec_4x.distributed is True
    assert rec_4x.num_devices == 4
    assert rec_4x.num_envs == 32
    assert rec_4x.num_workers == 16

    # Heterogeneous 2-GPU (24 GiB + 8 GiB): training num_envs bounded by 8 GiB GPU.
    hw_het = _make_hw(
        physical_cores=16,
        available_ram_gib=128.0,
        gpus=(_gpu(0, 24.0, 23.0, "RTX 4090"), _gpu(1, 8.0, 7.5, "RTX 4060")),
    )
    rec_het = vmax_hw.recommend_vmax_runtime_config(hardware=hw_het, workload="train")
    assert rec_het.num_devices == 2
    assert rec_het.num_envs == 8

    # CPU-only fallback.
    hw_cpu = _make_hw(physical_cores=8, available_ram_gib=32.0, gpus=(), jax_gpu_available=False)
    rec_cpu_ai = vmax_hw.recommend_vmax_runtime_config(hardware=hw_cpu, policy_type="ai")
    rec_cpu_rule = vmax_hw.recommend_vmax_runtime_config(hardware=hw_cpu, policy_type="expert")
    assert rec_cpu_ai.backend == "cpu"
    assert rec_cpu_ai.num_devices == 1
    assert rec_cpu_ai.eval_batch_size == 2
    assert rec_cpu_ai.num_envs == 1
    assert rec_cpu_ai.num_workers == 4
    expected_rule_bs = 8 if vmax_hw._has_vmax_cpu_eval_accelerator() else 4
    assert rec_cpu_rule.eval_batch_size == expected_rule_bs

    # Larger CPU host scales num_envs gently while staying capped <= 4.
    hw_cpu_32 = _make_hw(physical_cores=32, available_ram_gib=128.0, gpus=(), jax_gpu_available=False)
    rec_cpu_32 = vmax_hw.recommend_vmax_runtime_config(hardware=hw_cpu_32, policy_type="ai")
    assert rec_cpu_32.num_envs == 4
    assert rec_cpu_32.num_workers == 8

    # Cgroup-throttled 2-CPU / 1.5 GiB container on 80 GiB GPU host caps workers and batch.
    hw_cg = _make_hw(
        physical_cores=64,
        cgroup_cpu_limit=2.0,
        total_ram_gib=2.0,
        available_ram_gib=1.5,
        cgroup_memory_limit_gib=2.0,
        gpus=(_gpu(0, 80.0, 78.0, "H100"),),
    )
    rec_cg = vmax_hw.recommend_vmax_runtime_config(hardware=hw_cg, workload="eval")
    assert rec_cg.num_workers == 1
    assert rec_cg.eval_batch_size <= 16


def test_vmax_manual_overrides_always_win():
    """Explicit manual values ALWAYS override hardware recommendations."""
    hw_h100 = _make_hw(
        physical_cores=32,
        available_ram_gib=256.0,
        gpus=tuple(_gpu(i, 80.0, 78.0, "H100") for i in range(4)),
    )
    rec = vmax_hw.recommend_vmax_runtime_config(
        hardware=hw_h100,
        backend="cpu",
        eval_batch_size=11,
        num_envs=7,
        num_devices=3,
        num_workers=2,
        prefetch_size=5,
        distributed=False,
    )
    assert rec.backend == "cpu"
    assert rec.eval_batch_size == 11
    assert rec.num_envs == 7
    assert rec.num_devices == 3
    assert rec.num_workers == 2
    assert rec.prefetch_size == 5
    assert rec.distributed is False
    assert {"backend", "eval_batch_size", "num_envs", "num_devices", "num_workers", "prefetch_size"} <= set(
        rec.overrides,
    )


def test_evaluate_cli_auto_and_manual_override_precedence():
    """evaluate.py CLI supports default/explicit 'auto' and preserves manual override behavior."""
    hw_4090 = _make_hw(
        physical_cores=16,
        available_ram_gib=128.0,
        gpus=(_gpu(0, 24.0, 23.0, "RTX 4090"),),
    )
    hw_8g = _make_hw(
        physical_cores=8,
        available_ram_gib=32.0,
        gpus=(_gpu(0, 8.0, 7.5, "RTX 4060"),),
    )
    hw_cpu = _make_hw(physical_cores=4, available_ram_gib=16.0, gpus=(), jax_gpu_available=False)

    # Default --batch_size is auto -> adapts to hardware.
    args_4090 = eval_script.parse_eval_args(
        ["--sdc_actor", "ai", "--path_model", "demo_run"],
        hardware=hw_4090,
    )
    assert args_4090.batch_size == 384
    assert args_4090.num_workers == 12
    assert args_4090.prefetch_size == 4

    args_4090_exp = eval_script.parse_eval_args(
        ["--sdc_actor", "expert"],
        hardware=hw_4090,
    )
    assert args_4090_exp.batch_size == 512

    args_8g = eval_script.parse_eval_args(
        ["--sdc_actor", "ai", "--path_model", "demo_run", "--batch_size", "auto"],
        hardware=hw_8g,
    )
    assert args_8g.batch_size == 160
    assert args_8g.num_workers == 6

    args_cpu = eval_script.parse_eval_args(["--sdc_actor", "expert"], hardware=hw_cpu)
    expected_cpu4_bs = 4 if vmax_hw._has_vmax_cpu_eval_accelerator() else 2
    assert args_cpu.batch_size == expected_cpu4_bs
    assert args_cpu.num_workers == 2

    # Explicit manual overrides ALWAYS win.
    args_manual = eval_script.parse_eval_args(
        [
            "--sdc_actor",
            "ai",
            "--path_model",
            "demo_run",
            "--batch_size",
            "1",
            "--num_workers",
            "1",
            "--prefetch_size",
            "3",
        ],
        hardware=hw_4090,
    )
    assert args_manual.batch_size == 1
    assert args_manual.num_workers == 1
    assert args_manual.prefetch_size == 3

    # Rendering / plot-failures / scenario_indexes with auto resolves cleanly to batch_size=1.
    for extra in (["--render", "True"], ["--sdc_pov", "True"], ["--plot-failures"], ["--scenario_indexes", "0", "3"]):
        args_single = eval_script.parse_eval_args(["--sdc_actor", "expert", *extra], hardware=hw_4090)
        assert args_single.batch_size == 1

    # Explicit --render / --sdc_pov / --plot-failures with --batch_size > 1 must raise ValueError.
    with pytest.raises(ValueError, match="Batch size must be 1"):
        eval_script.parse_eval_args(["--render", "True", "--batch_size", "8"], hardware=hw_4090)
    with pytest.raises(ValueError, match="Batch size must be 1"):
        eval_script.parse_eval_args(["--plot-failures", "--batch_size", "4"], hardware=hw_4090)

    # Invalid batch_size rejected by argparse.
    with pytest.raises(SystemExit):
        eval_script.parse_eval_args(["--batch_size", "0"], hardware=hw_4090)


def test_hydra_training_config_auto_and_backward_compat():
    """base_config.yaml adapts num_envs/distributed via 'auto' while preserving manual overrides."""
    hw_8g = _make_hw(
        physical_cores=8,
        available_ram_gib=32.0,
        gpus=(_gpu(0, 8.0, 7.5, "RTX 4060"),),
    )
    hw_12g = _make_hw(
        physical_cores=16,
        available_ram_gib=32.0,
        gpus=(_gpu(0, 12.0, 11.5, "RTX 4070"),),
    )
    hw_24g = _make_hw(
        physical_cores=16,
        available_ram_gib=64.0,
        gpus=(_gpu(0, 24.0, 23.0, "RTX 4090"),),
    )
    hw_80g = _make_hw(
        physical_cores=32,
        available_ram_gib=256.0,
        gpus=(_gpu(0, 80.0, 78.0, "H100"),),
    )

    # 1. Default base_config.yaml uses num_envs='auto' & distributed='auto' safely across tiers.
    cfg_default = _base_train_config()
    assert cfg_default["num_envs"] == "auto"
    assert cfg_default["distributed"] == "auto"
    orig_snapshot = copy.deepcopy(cfg_default)
    env_cfg, run_cfg = train_utils.build_config_dicts(cfg_default, hardware=hw_8g)
    assert env_cfg["num_envs"] == 8
    assert run_cfg["num_envs"] == 8
    assert env_cfg["num_scenario_per_eval"] == 256
    assert run_cfg["num_scenario_per_eval"] == 256
    assert env_cfg["num_workers"] == 6
    assert env_cfg["prefetch_size"] == 4
    assert env_cfg["distributed"] is False
    # Must NOT leak dataloader-only keys into trainer run_config.
    assert "num_workers" not in run_cfg
    assert "prefetch_size" not in run_cfg
    assert "num_devices" not in run_cfg
    assert "distributed" not in run_cfg
    # Must not mutate caller's nested dicts (algorithm or network).
    assert "network" in cfg_default["algorithm"]
    assert cfg_default["num_envs"] == orig_snapshot["num_envs"]
    assert cfg_default["network"] == orig_snapshot["network"]

    # Tier check for default num_envs='auto': 8G->8, 12G->16, 24G->32, 80G->64.
    for hw_tier, exp_envs in ((hw_8g, 8), (hw_12g, 16), (hw_24g, 32), (hw_80g, 64)):
        e_t, r_t = train_utils.build_config_dicts(cfg_default, hardware=hw_tier)
        assert e_t["num_envs"] == exp_envs
        assert r_t["num_envs"] == exp_envs

    # Calling build_config_dicts twice when network.value.layer_sizes is None
    # must not mutate caller's config["network"].
    cfg_no_val = _base_train_config()
    cfg_no_val["network"]["value"] = {"layer_sizes": None}
    no_val_snapshot = copy.deepcopy(cfg_no_val["network"])
    _, run_nv1 = train_utils.build_config_dicts(cfg_no_val, hardware=hw_8g)
    _, run_nv2 = train_utils.build_config_dicts(cfg_no_val, hardware=hw_8g)
    assert "value" not in run_nv1["network_config"]
    assert "value" not in run_nv2["network_config"]
    assert cfg_no_val["network"] == no_val_snapshot

    # 2. Hydra overrides num_envs=auto, num_scenario_per_eval=auto adapt to hardware.
    cfg_auto = _base_train_config()
    cfg_auto["num_envs"] = "auto"
    cfg_auto["num_scenario_per_eval"] = "auto"
    env_8g, run_8g = train_utils.build_config_dicts(cfg_auto, hardware=hw_8g)
    assert env_8g["num_envs"] == 8
    assert run_8g["num_envs"] == 8
    assert env_8g["num_scenario_per_eval"] == 160
    assert env_8g["num_scenario_per_eval"] % 8 == 0

    env_80g, run_80g = train_utils.build_config_dicts(cfg_auto, hardware=hw_80g)
    assert env_80g["num_envs"] == 64
    assert run_80g["num_envs"] == 64
    assert env_80g["num_scenario_per_eval"] == 384
    assert env_80g["num_scenario_per_eval"] % 8 == 0

    # 3. Manual overrides on num_envs/workers/prefetch/distributed always win.
    cfg_manual = _base_train_config()
    cfg_manual["num_envs"] = 16
    cfg_manual["num_workers"] = 2
    cfg_manual["prefetch_size"] = 1
    cfg_manual["distributed"] = True
    env_man, run_man = train_utils.build_config_dicts(cfg_manual, hardware=hw_80g)
    assert env_man["num_envs"] == 16
    assert run_man["num_envs"] == 16
    assert env_man["num_workers"] == 2
    assert env_man["prefetch_size"] == 1
    assert env_man["distributed"] is True

    # 4. Real Hydra composition with base_config.yaml + CLI overrides (num_envs=auto, num_workers=3).
    import hydra
    from omegaconf import OmegaConf

    with hydra.initialize_config_dir(version_base=None, config_dir=str(Path(vmax.PATH_TO_APP) / "config")):
        h_cfg = hydra.compose(
            config_name="base_config",
            overrides=[
                "algorithm=sac",
                f"path_dataset={test_utils.ROUTE_DATA_PATH}",
                f"path_dataset_eval={test_utils.ROUTE_DATA_PATH}",
                "num_envs=auto",
                "num_workers=3",
                "prefetch_size=auto",
            ],
        )
    container = OmegaConf.to_container(h_cfg, resolve=True, throw_on_missing=True)
    env_h, run_h = train_utils.build_config_dicts(container, hardware=hw_8g)
    assert env_h["num_envs"] == 8
    assert run_h["num_envs"] == 8
    assert env_h["num_workers"] == 3
    assert env_h["prefetch_size"] == 4
    assert env_h["distributed"] is False


def test_resolve_training_config_consistent_parsing():
    """resolve_training_config uses parse_auto_or_positive_int consistently on all worker/eval fields."""
    hw_24g = _make_hw(
        physical_cores=16,
        available_ram_gib=128.0,
        gpus=(_gpu(0, 24.0, 23.0, "RTX 4090"),),
    )

    cfg_str = _base_train_config()
    cfg_str["num_envs"] = "12"
    cfg_str["num_workers"] = "8"
    cfg_str["prefetch_size"] = "3"
    cfg_str["num_scenario_per_eval"] = "128"
    resolved = vmax_hw.resolve_training_config(cfg_str, hardware=hw_24g)
    assert resolved["num_envs"] == 12
    assert resolved["num_workers"] == 8
    assert resolved["prefetch_size"] == 3
    assert resolved["num_scenario_per_eval"] == 128

    for field in ("num_envs", "num_workers", "prefetch_size", "num_scenario_per_eval", "num_devices"):
        for bad in (0, -1, True, False, "0", "-2", "invalid"):
            bad_cfg = _base_train_config()
            bad_cfg[field] = bad
            with pytest.raises(ValueError):
                vmax_hw.resolve_training_config(bad_cfg, hardware=hw_24g)

    for bad_dist in (2, "maybe"):
        bad_cfg = _base_train_config()
        bad_cfg["distributed"] = bad_dist
        with pytest.raises(ValueError):
            vmax_hw.resolve_training_config(bad_cfg, hardware=hw_24g)


def test_train_script_probes_hardware_before_jax_device_init(tmp_path, monkeypatch):
    """train.py resolves hardware config strictly before JAX device init and logs resolved values."""
    import hydra

    from vmax.scripts.training import train as train_script

    monkeypatch.chdir(tmp_path)

    hw_24g = _make_hw(
        physical_cores=16,
        available_ram_gib=128.0,
        gpus=(_gpu(0, 24.0, 23.0, "RTX 4090"),),
    )
    with hydra.initialize_config_dir(version_base=None, config_dir=str(Path(vmax.PATH_TO_APP) / "config")):
        cfg = hydra.compose(
            config_name="base_config",
            overrides=[
                "algorithm=sac",
                f"path_dataset={test_utils.ROUTE_DATA_PATH}",
                f"path_dataset_eval={test_utils.ROUTE_DATA_PATH}",
                "num_envs=auto",
                "num_workers=auto",
                "prefetch_size=auto",
                "num_scenario_per_eval=auto",
                "eval_freq=0",
            ],
        )

    events: list[str] = []
    printed_cfgs: list[dict] = []
    tracked_cfgs: list[dict] = []
    real_build = train_utils.build_config_dicts

    def _spy_build(c: dict):
        assert "jax_device_init" not in events, "JAX device init happened before hardware probe!"
        events.append("build_config_dicts")
        return real_build(c, hardware=hw_24g)

    def _spy_jax_init(*_args, **_kwargs):
        events.append("jax_device_init")
        return [mock.MagicMock()]

    def _spy_print_hparams(c: dict):
        events.append("print_hyperparameters")
        printed_cfgs.append(copy.deepcopy(c))

    fake_writer = mock.MagicMock()

    def _spy_setup_tracker(run_path: str, config: dict | None = None):
        tracked_cfgs.append(copy.deepcopy(config))
        return fake_writer

    fake_hydra_cfg = mock.MagicMock()
    fake_hydra_cfg.runtime.output_dir = str(tmp_path / "exp" / "run1")
    fake_train_fn = mock.MagicMock()

    def _spy_backend():
        events.append("jax_device_init")
        return "gpu"

    def _spy_device_count():
        events.append("jax_device_init")
        return 1

    datagen_calls: list[dict] = []

    def _spy_make_datagen(**kwargs):
        datagen_calls.append(dict(kwargs))
        return iter(())

    with (
        mock.patch.object(train_utils, "apply_xla_flags"),
        mock.patch.object(train_utils, "build_config_dicts", side_effect=_spy_build),
        mock.patch.object(train_utils, "print_hyperparameters", side_effect=_spy_print_hparams),
        mock.patch.object(train_utils, "setup_tracker", side_effect=_spy_setup_tracker),
        mock.patch.object(train_utils.jax, "default_backend", side_effect=_spy_backend),
        mock.patch.object(train_utils.jax, "local_device_count", side_effect=_spy_device_count),
        mock.patch.object(train_utils.jax, "local_devices", side_effect=_spy_jax_init),
        mock.patch.object(train_script.simulator, "make_data_generator", side_effect=_spy_make_datagen),
        mock.patch.object(train_script.simulator, "make_env_for_training", return_value=mock.MagicMock()),
        mock.patch.object(train_script.hydra.core.hydra_config.HydraConfig, "get", return_value=fake_hydra_cfg),
        mock.patch.object(train_script.learning, "get_train_fn", return_value=fake_train_fn),
    ):
        train_script.run.__wrapped__(cfg)

    assert "build_config_dicts" in events
    assert "jax_device_init" in events
    assert events.index("build_config_dicts") < events.index("jax_device_init")
    assert len(printed_cfgs) == 1
    assert len(tracked_cfgs) == 1
    for logged in (printed_cfgs[0], tracked_cfgs[0]):
        assert logged["num_envs"] == 32
        assert logged["num_scenario_per_eval"] == 384
        assert logged["distributed"] is False
        assert isinstance(logged["num_workers"], int)
        assert logged["num_workers"] == 12
        assert logged["prefetch_size"] == 4
    # Single-GPU distributed='auto' uses distributed=False + leading (1, ...) axis.
    assert len(datagen_calls) == 1
    assert datagen_calls[0]["distributed"] is False
    assert datagen_calls[0]["batch_dims"] == (1, 32, 4)
    fake_writer.finish.assert_called_once()

    # Multi-GPU distributed='auto' enables distributed=True with unprefixed (num_envs, num_ep).
    hw_2x = _make_hw(
        physical_cores=16,
        available_ram_gib=128.0,
        gpus=(_gpu(0, 24.0, 23.0, "RTX 4090"), _gpu(1, 24.0, 23.0, "RTX 4090")),
    )
    datagen_calls_2x: list[dict] = []
    with (
        mock.patch.object(train_utils, "apply_xla_flags"),
        mock.patch.object(train_utils, "build_config_dicts", side_effect=lambda c: real_build(c, hardware=hw_2x)),
        mock.patch.object(train_utils, "print_hyperparameters"),
        mock.patch.object(train_utils, "setup_tracker", return_value=mock.MagicMock()),
        mock.patch.object(train_utils.jax, "default_backend", return_value="gpu"),
        mock.patch.object(train_utils.jax, "local_device_count", return_value=2),
        mock.patch.object(train_utils.jax, "local_devices", return_value=[mock.MagicMock(), mock.MagicMock()]),
        mock.patch.object(
            train_script.simulator,
            "make_data_generator",
            side_effect=lambda **kw: (datagen_calls_2x.append(dict(kw)), iter(()))[1],
        ),
        mock.patch.object(train_script.simulator, "make_env_for_training", return_value=mock.MagicMock()),
        mock.patch.object(train_script.hydra.core.hydra_config.HydraConfig, "get", return_value=fake_hydra_cfg),
        mock.patch.object(train_script.learning, "get_train_fn", return_value=fake_train_fn),
    ):
        train_script.run.__wrapped__(cfg)
    assert len(datagen_calls_2x) == 1
    assert datagen_calls_2x[0]["distributed"] is True
    assert datagen_calls_2x[0]["batch_dims"] == (32, 4)


def test_train_script_multi_gpu_explicit_distributed_false_logs_effective_and_warns(tmp_path, monkeypatch, caplog):
    """Multi-GPU train.py logs effective distributed=True and warns when overriding explicit distributed=False."""
    import logging

    import hydra

    from vmax.scripts.training import train as train_script

    monkeypatch.chdir(tmp_path)
    hw_2x = _make_hw(
        physical_cores=16,
        available_ram_gib=128.0,
        gpus=(_gpu(0, 24.0, 23.0, "RTX 4090"), _gpu(1, 24.0, 23.0, "RTX 4090")),
    )
    with hydra.initialize_config_dir(version_base=None, config_dir=str(Path(vmax.PATH_TO_APP) / "config")):
        cfg_false = hydra.compose(
            config_name="base_config",
            overrides=[
                "algorithm=sac",
                f"path_dataset={test_utils.ROUTE_DATA_PATH}",
                f"path_dataset_eval={test_utils.ROUTE_DATA_PATH}",
                "distributed=false",
                "num_envs=16",
                "num_workers=2",
                "prefetch_size=2",
                "eval_freq=0",
            ],
        )

    printed_cfgs: list[dict] = []
    tracked_cfgs: list[dict] = []
    datagen_calls: list[dict] = []
    real_build = train_utils.build_config_dicts
    fake_hydra_cfg = mock.MagicMock()
    fake_hydra_cfg.runtime.output_dir = str(tmp_path / "exp" / "run_warn")
    fake_writer = mock.MagicMock()
    fake_train_fn = mock.MagicMock()

    with (
        caplog.at_level(logging.WARNING, logger=train_script.__name__),
        mock.patch.object(train_utils, "apply_xla_flags"),
        mock.patch.object(train_utils, "build_config_dicts", side_effect=lambda c: real_build(c, hardware=hw_2x)),
        mock.patch.object(
            train_utils,
            "print_hyperparameters",
            side_effect=lambda c: printed_cfgs.append(copy.deepcopy(c)),
        ),
        mock.patch.object(
            train_utils,
            "setup_tracker",
            side_effect=lambda _p, config=None: (tracked_cfgs.append(copy.deepcopy(config)), fake_writer)[1],
        ),
        mock.patch.object(train_utils.jax, "default_backend", return_value="gpu"),
        mock.patch.object(train_utils.jax, "local_device_count", return_value=2),
        mock.patch.object(train_utils.jax, "local_devices", return_value=[mock.MagicMock(), mock.MagicMock()]),
        mock.patch.object(
            train_script.simulator,
            "make_data_generator",
            side_effect=lambda **kw: (datagen_calls.append(dict(kw)), iter(()))[1],
        ),
        mock.patch.object(train_script.simulator, "make_env_for_training", return_value=mock.MagicMock()),
        mock.patch.object(train_script.hydra.core.hydra_config.HydraConfig, "get", return_value=fake_hydra_cfg),
        mock.patch.object(train_script.learning, "get_train_fn", return_value=fake_train_fn),
    ):
        train_script.run.__wrapped__(cfg_false)

    assert len(printed_cfgs) == 1
    assert len(tracked_cfgs) == 1
    assert printed_cfgs[0]["distributed"] is True
    assert tracked_cfgs[0]["distributed"] is True
    assert len(datagen_calls) == 1
    assert datagen_calls[0]["distributed"] is True
    assert datagen_calls[0]["batch_dims"] == (16, 4)
    assert any("Overriding distributed=False to True" in rec.message for rec in caplog.records)


def test_scripts_xla_preallocate_setdefault_and_zero_xla_backend_init():
    """evaluate.py and train.py respect user XLA_PYTHON_CLIENT_PREALLOCATE and hardware avoids XLA init."""
    import subprocess
    import sys

    base_env = {k: v for k, v in os.environ.items() if k != "XLA_PYTHON_CLIENT_PREALLOCATE"}
    base_env["CUDA_VISIBLE_DEVICES"] = ""
    base_env["JAX_PLATFORMS"] = "cpu"

    for mod in ("vmax.scripts.evaluate.evaluate", "vmax.scripts.training.train"):
        # Unset -> defaults to "false".
        p_def = subprocess.run(
            [sys.executable, "-c", f"import os, {mod}; print(os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'))"],
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_def.returncode == 0, p_def.stderr
        assert p_def.stdout.strip().splitlines()[-1] == "false", mod

        # Explicit user override ("true") MUST be preserved via setdefault.
        p_ovr = subprocess.run(
            [sys.executable, "-c", f"import os, {mod}; print(os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'))"],
            env={**base_env, "XLA_PYTHON_CLIENT_PREALLOCATE": "true"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_ovr.returncode == 0, p_ovr.stderr
        assert p_ovr.stdout.strip().splitlines()[-1] == "true", mod

    # Zero XLA/CUDA backend init AND zero jax import when importing vmax.hardware & recommending configs.
    p_zero = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import vmax; "
                "import vmax.hardware as h; "
                "p = h.detect_hardware(); "
                "rec = h.recommend_vmax_runtime_config(hardware=p); "
                "jax_mods = [m for m in sys.modules if m.startswith('jax')]; "
                "assert 'jax' not in sys.modules, f'jax imported: {jax_mods}'; "
                "assert 'waymax.dataloader' not in sys.modules, 'waymax.dataloader eagerly imported'; "
                "assert set(vmax.__all__).issubset(dir(vmax)); "
                "assert rec.num_workers >= 1; "
                "import jax._src.xla_bridge as xb; "
                "assert list(xb._backends) == [], f'XLA initialized: {list(xb._backends)}'"
            ),
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_zero.returncode == 0, p_zero.stderr or p_zero.stdout


def test_vmax_gpu_dense_vram_multiple_of_8_invariant():
    """All auto GPU eval_batch_size and num_envs >= 8 are clean multiples of 8."""
    for prealloc in (False, True):
        for policy in ("ai", "expert"):
            for vram_gib in (2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0, 48.0, 80.0):
                hw = _make_hw(
                    physical_cores=16,
                    available_ram_gib=256.0,
                    gpus=(_gpu(0, vram_gib, max(1.6, vram_gib - 0.5)),),
                    xla_preallocate=prealloc,
                )
                rec = vmax_hw.recommend_vmax_runtime_config(
                    hardware=hw, workload="eval", policy_type=policy, max_num_objects=64,
                )
                if rec.eval_batch_size >= 8:
                    assert rec.eval_batch_size % 8 == 0, (prealloc, policy, vram_gib, rec.eval_batch_size)
                if rec.num_envs >= 8:
                    assert rec.num_envs % 8 == 0, (prealloc, policy, vram_gib, rec.num_envs)


def test_vmax_eval_zero_numerical_invariance_and_no_gpu_init():
    """Auto vs manual dataloader workers produce 0.0-diff V-Max rollouts and never touch GPU."""
    with (
        mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"}),
        mock.patch.object(jax, "devices", side_effect=AssertionError("must not init JAX")),
    ):
        live_hw = vmax.detect_hardware()
        assert live_hw.gpus == ()
        assert live_hw.preferred_backend == "cpu"

    # Use test_utils.ROUTE_DATA_PATH (30 paths x 200 pts) with explicit DatasetConfig + make_data_generator.
    # Verify make_data_generator forwards num_workers and prefetch_size cleanly with 0.0 diff.
    gen_ref = make_data_generator(
        path=test_utils.ROUTE_DATA_PATH,
        max_num_objects=32,
        include_sdc_paths=False,
        batch_dims=(2, 1),
        repeat=1,
        num_workers=1,
        prefetch_size=1,
    )
    gen_auto = make_data_generator(
        path=test_utils.ROUTE_DATA_PATH,
        max_num_objects=32,
        include_sdc_paths=False,
        batch_dims=(2, 1),
        repeat=1,
        num_workers="auto",
        prefetch_size="auto",
    )
    sc_ref = next(gen_ref)
    sc_auto = next(gen_auto)
    gen_ref.close()
    gen_auto.close()

    identical = jax.tree_util.tree_all(
        jax.tree_util.tree_map(lambda a, b: bool(np.array_equal(np.asarray(a), np.asarray(b))), sc_ref, sc_auto),
    )
    assert identical

    # Run full V-Max evaluation rollout (vmap + run_scenario_jit) on ref vs auto batches -> 0.0 diff.
    ds_cfg_ref = wm_config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        max_num_objects=32,
        include_sdc_paths=True,
        num_paths=test_utils.ROUTE_NUM_PATHS,
        num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
        batch_dims=(2, 1),
        repeat=1,
        num_workers=1,
        prefetch_size=1,
    )
    ds_cfg_auto = wm_config.DatasetConfig(
        path=test_utils.ROUTE_DATA_PATH,
        max_num_objects=32,
        include_sdc_paths=True,
        num_paths=test_utils.ROUTE_NUM_PATHS,
        num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
        batch_dims=(2, 1),
        repeat=1,
        num_workers="auto",
        prefetch_size="auto",
    )
    def _pad_paths(state, min_points: int = 300):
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

    st_ref = _pad_paths(next(wm_dl.simulator_state_generator(ds_cfg_ref)))
    st_auto = _pad_paths(next(wm_dl.simulator_state_generator(ds_cfg_auto)))

    env = make_env_for_evaluation(
        max_num_objects=32,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="gt",
    )
    step_fn = eval_utils.make_step_fn(env, "expert")
    run_fn = jax.jit(jax.vmap(lambda sc, k: eval_utils.run_scenario_jit(sc, k, step_fn, env.reset)))
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    m_ref, steps_ref = run_fn(st_ref, keys)
    m_auto, steps_auto = run_fn(st_auto, keys)

    assert np.array_equal(np.asarray(steps_ref), np.asarray(steps_auto))
    for k in m_ref:
        np.testing.assert_array_equal(np.asarray(m_ref[k]), np.asarray(m_auto[k]))


def test_vmax_native_cpu_eval_scaling_ram_caps_and_disable_env(monkeypatch):
    """Native C++ CPU engine scales multi-core external/rule defaults safely up to 64."""
    # 1. With native CPU engine disabled -> exact conservative legacy ceilings (ai/ext<=4, rule<=8).
    monkeypatch.setenv("VMAX_DISABLE_CPU_KERNELS", "1")
    assert vmax_hw._has_vmax_cpu_eval_accelerator() is False
    hw_64 = _make_hw(physical_cores=64, available_ram_gib=128.0, gpus=(), jax_gpu_available=False)
    assert vmax_hw.recommend_vmax_runtime_config(hardware=hw_64, policy_type="external").eval_batch_size == 4
    assert vmax_hw.recommend_vmax_runtime_config(hardware=hw_64, policy_type="ai").eval_batch_size == 4
    assert vmax_hw.recommend_vmax_runtime_config(hardware=hw_64, policy_type="expert").eval_batch_size == 8
    hw_4 = _make_hw(physical_cores=4, available_ram_gib=16.0, gpus=(), jax_gpu_available=False)
    assert vmax_hw.recommend_vmax_runtime_config(hardware=hw_4, policy_type="expert").eval_batch_size == 2

    # 2. With native CPU engine enabled -> monotonic scaling matching worker thread count,
    #    keeping heavy JAX CPU AI neural-network eval <= 16 and training num_envs <= 4.
    monkeypatch.delenv("VMAX_DISABLE_CPU_KERNELS", raising=False)
    monkeypatch.setattr(vmax_hw, "_has_vmax_cpu_eval_accelerator", lambda env=None: True)
    for cores, exp_ext, exp_ai in (
        (4, 4, 1),
        (8, 8, 2),
        (16, 16, 4),
        (32, 32, 8),
        (64, 64, 16),
        (72, 64, 16),
    ):
        hw_c = _make_hw(physical_cores=cores, available_ram_gib=128.0, gpus=(), jax_gpu_available=False)
        rec_ext = vmax_hw.recommend_vmax_runtime_config(hardware=hw_c, policy_type="external")
        rec_rule = vmax_hw.recommend_vmax_runtime_config(hardware=hw_c, policy_type="expert")
        rec_ai = vmax_hw.recommend_vmax_runtime_config(hardware=hw_c, policy_type="ai")
        assert rec_ext.eval_batch_size == exp_ext, f"cores={cores}"
        assert rec_rule.eval_batch_size == exp_ext, f"cores={cores}"
        assert rec_ai.eval_batch_size == exp_ai, f"cores={cores}"
        assert rec_ai.num_envs <= 4

    # 3. Tight cgroup RAM strictly clamps native CPU batch_size to prevent OOM.
    hw_tight = _make_hw(
        physical_cores=64,
        total_ram_gib=2.0,
        available_ram_gib=1.5,
        cgroup_memory_limit_gib=2.0,
        gpus=(),
        jax_gpu_available=False,
    )
    rec_tight = vmax_hw.recommend_vmax_runtime_config(hardware=hw_tight, policy_type="external")
    assert rec_tight.eval_batch_size <= 16

    # 4. Explicit manual override always wins.
    rec_man = vmax_hw.recommend_vmax_runtime_config(
        hardware=hw_64, policy_type="external", eval_batch_size=9,
    )
    assert rec_man.eval_batch_size == 9
    assert "eval_batch_size" in rec_man.overrides

    # 5. Linked-mode waymaxFX cpu_eval_accelerator_available must NOT alter CPU training num_envs.
    hw_8 = _make_hw(physical_cores=8, available_ram_gib=16.0, gpus=(), jax_gpu_available=False)
    rec_train_off = vmax_hw.recommend_vmax_runtime_config(hardware=hw_8, workload="train")
    if hasattr(hw_8, "cpu_eval_accelerator_available"):
        import dataclasses

        hw_8_linked = dataclasses.replace(hw_8, cpu_eval_accelerator_available=True)
        rec_train_on = vmax_hw.recommend_vmax_runtime_config(hardware=hw_8_linked, workload="train")
        assert rec_train_on.num_envs == rec_train_off.num_envs == 1

