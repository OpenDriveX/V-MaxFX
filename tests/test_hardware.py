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
    """Eval batch_size and training num_envs scale smoothly across 8/16/24/48/80 GiB GPUs."""
    tiers = [
        (8.0, 7.5, "RTX 4060", 16, 4),
        (16.0, 15.5, "RTX 4080", 32, 8),
        (24.0, 23.0, "RTX 4090", 64, 16),
        (48.0, 46.0, "L40S", 128, 32),
        (80.0, 78.0, "H100 80GB", 256, 64),
    ]
    prev_eval = 0
    prev_envs = 0
    for total_gib, free_gib, name, exp_eval, exp_envs in tiers:
        hw = _make_hw(
            physical_cores=16,
            available_ram_gib=256.0,
            gpus=(_gpu(0, total_gib, free_gib, name),),
        )
        rec = vmax.recommend_vmax_runtime_config(
            hardware=hw,
            workload="eval",
            policy_type="ai",
            max_num_objects=64,
        )
        assert rec.backend == "gpu"
        assert rec.num_devices == 1
        assert rec.eval_batch_size == exp_eval, name
        assert rec.num_envs == exp_envs, name
        assert rec.eval_batch_size > prev_eval
        assert rec.num_envs > prev_envs
        assert 8 <= rec.num_workers <= 12
        assert rec.prefetch_size == 4
        prev_eval = rec.eval_batch_size
        prev_envs = rec.num_envs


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
    assert rec_4x.num_envs == 16
    assert rec_4x.num_workers == 16

    # Heterogeneous 2-GPU (24 GiB + 8 GiB): training num_envs bounded by 8 GiB GPU.
    hw_het = _make_hw(
        physical_cores=16,
        available_ram_gib=128.0,
        gpus=(_gpu(0, 24.0, 23.0, "RTX 4090"), _gpu(1, 8.0, 7.5, "RTX 4060")),
    )
    rec_het = vmax_hw.recommend_vmax_runtime_config(hardware=hw_het, workload="train")
    assert rec_het.num_devices == 2
    assert rec_het.num_envs == 4

    # CPU-only fallback.
    hw_cpu = _make_hw(physical_cores=8, available_ram_gib=32.0, gpus=(), jax_gpu_available=False)
    rec_cpu_ai = vmax_hw.recommend_vmax_runtime_config(hardware=hw_cpu, policy_type="ai")
    rec_cpu_rule = vmax_hw.recommend_vmax_runtime_config(hardware=hw_cpu, policy_type="expert")
    assert rec_cpu_ai.backend == "cpu"
    assert rec_cpu_ai.num_devices == 1
    assert rec_cpu_ai.eval_batch_size == 2
    assert rec_cpu_ai.num_envs == 1
    assert rec_cpu_ai.num_workers == 4
    assert rec_cpu_rule.eval_batch_size == 4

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
    assert args_4090.batch_size == 64
    assert 8 <= args_4090.num_workers <= 12
    assert args_4090.prefetch_size == 4

    args_8g = eval_script.parse_eval_args(
        ["--sdc_actor", "ai", "--path_model", "demo_run", "--batch_size", "auto"],
        hardware=hw_8g,
    )
    assert args_8g.batch_size == 16

    args_cpu = eval_script.parse_eval_args(["--sdc_actor", "expert"], hardware=hw_cpu)
    assert args_cpu.batch_size == 2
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

    # Explicit --render True --batch_size 8 must still raise ValueError (backward compatible!).
    with pytest.raises(ValueError, match="Batch size must be 1"):
        eval_script.parse_eval_args(["--render", "True", "--batch_size", "8"], hardware=hw_4090)

    # Invalid batch_size rejected by argparse.
    with pytest.raises(SystemExit):
        eval_script.parse_eval_args(["--batch_size", "0"], hardware=hw_4090)


def test_hydra_training_config_auto_and_backward_compat():
    """build_config_dicts preserves explicit defaults and resolves 'auto' Hydra overrides cleanly."""
    hw_8g = _make_hw(
        physical_cores=8,
        available_ram_gib=32.0,
        gpus=(_gpu(0, 8.0, 7.5, "RTX 4060"),),
    )
    hw_80g = _make_hw(
        physical_cores=32,
        available_ram_gib=256.0,
        gpus=(_gpu(0, 80.0, 78.0, "H100"),),
    )

    # 1. Default base_config.yaml preserves explicit num_envs=16 & num_scenario_per_eval=256.
    cfg_default = _base_train_config()
    orig_snapshot = copy.deepcopy(cfg_default)
    env_cfg, run_cfg = train_utils.build_config_dicts(cfg_default, hardware=hw_8g)
    assert env_cfg["num_envs"] == 16
    assert run_cfg["num_envs"] == 16
    assert env_cfg["num_scenario_per_eval"] == 256
    assert run_cfg["num_scenario_per_eval"] == 256
    assert env_cfg["num_workers"] == 5
    assert env_cfg["prefetch_size"] == 4
    # Must NOT leak dataloader-only keys into trainer run_config.
    assert "num_workers" not in run_cfg
    assert "prefetch_size" not in run_cfg
    assert "num_devices" not in run_cfg
    # Must not delete algorithm.network from caller's dict.
    assert "network" in cfg_default["algorithm"]
    assert cfg_default["num_envs"] == orig_snapshot["num_envs"]

    # 2. Hydra overrides num_envs=auto, num_scenario_per_eval=auto adapt to hardware.
    cfg_auto = _base_train_config()
    cfg_auto["num_envs"] = "auto"
    cfg_auto["num_scenario_per_eval"] = "auto"
    env_8g, run_8g = train_utils.build_config_dicts(cfg_auto, hardware=hw_8g)
    assert env_8g["num_envs"] == 4
    assert run_8g["num_envs"] == 4
    assert env_8g["num_scenario_per_eval"] == 64
    assert env_8g["num_scenario_per_eval"] % 8 == 0

    env_80g, run_80g = train_utils.build_config_dicts(cfg_auto, hardware=hw_80g)
    assert env_80g["num_envs"] == 64
    assert run_80g["num_envs"] == 64
    assert env_80g["num_scenario_per_eval"] == 1024

    # 3. Manual overrides on workers/prefetch win.
    cfg_manual = _base_train_config()
    cfg_manual["num_envs"] = 6
    cfg_manual["num_workers"] = 2
    cfg_manual["prefetch_size"] = 1
    env_man, run_man = train_utils.build_config_dicts(cfg_manual, hardware=hw_80g)
    assert env_man["num_envs"] == 6
    assert run_man["num_envs"] == 6
    assert env_man["num_workers"] == 2
    assert env_man["prefetch_size"] == 1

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
    assert env_h["num_envs"] == 4
    assert run_h["num_envs"] == 4
    assert env_h["num_workers"] == 3
    assert env_h["prefetch_size"] == 4


def test_vmax_eval_zero_numerical_invariance_and_no_gpu_init():
    """Auto vs manual dataloader workers produce 0.0-diff V-Max rollouts and never touch GPU."""
    assert os.environ.get("JAX_PLATFORMS", "").lower() == "cpu"
    with mock.patch.object(jax, "devices", side_effect=AssertionError("must not init JAX")):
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
