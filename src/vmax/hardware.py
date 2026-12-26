# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Hardware-adaptive conservative ceiling adapter for V-MaxFX.

Reuses ``waymax.hardware`` for zero-CUDA-init host CPU, cgroup, RAM, and GPU/VRAM
probing while adding V-Max-specific conservative ceilings for batched policy
evaluation (``eval_batch_size``), multi-device RL/IL training (``num_envs``,
``num_devices``), and TFRecord dataloader threading (``num_workers``,
``prefetch_size``). Explicit user overrides always take precedence.
"""

from __future__ import annotations

import dataclasses
import importlib.machinery
import math
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from waymax.hardware import (
    AUTO,
    GIB,
    MIB,
    GpuDeviceInfo,
    HardwareProfile,
    _align_batch_size,
    _floor_power_of_2,
    _validate_positive_int,
    clear_hardware_cache,
    detect_hardware,
    estimate_scenario_host_bytes,
    is_auto,
    recommend_runtime_config,
)


# Empirically calibrated on an exclusive 24 GiB RTX 4090 WOMD v1.3.1 sweep:
# - vmax_expert (rule): peaks at bs=384-512 (5,665 / 5,618 sc/s, smi_peak=2.84 GiB,
#   ~5.5 MiB/sc marginal) -> 18 MiB/sc (>3x safety margin), max_bs=512.
# - vmax_ai (Wayformer 1.35M): peaks at bs=256-384 (2,071 / 2,067 sc/s, smi_peak=2.87 GiB,
#   ~7.5 MiB/sc marginal) -> 24 MiB/sc (>3x safety margin), max_bs=384.
_EVAL_GPU_BASE_OVERHEAD_BYTES = int(1.25 * GIB)
_EVAL_GPU_SAFETY_FRACTION = 0.70
_EVAL_GPU_AI_SCENARIO_MIB = 24
_EVAL_GPU_RULE_SCENARIO_MIB = 18
_EVAL_GPU_EXTERNAL_BASE_OVERHEAD_BYTES = int(2.0 * GIB)
_EVAL_GPU_EXTERNAL_SAFETY_FRACTION = 0.55
_EVAL_GPU_EXTERNAL_SCENARIO_MIB = 32
_EVAL_MAX_GPU_BATCH_SIZE_AI = 384
_EVAL_MAX_GPU_BATCH_SIZE_EXTERNAL = 384
_EVAL_MAX_GPU_BATCH_SIZE_RULE = 512
_EVAL_MAX_GPU_BATCH_SIZE = _EVAL_MAX_GPU_BATCH_SIZE_RULE
_EVAL_MAX_CPU_AI_BATCH_SIZE = 4
_EVAL_MAX_CPU_RULE_BATCH_SIZE = 8
# Empirically calibrated on a 72-core WOMD v1.3.1 CPU sweep with vmax._cpu_eval_c:
# external/rule bs=64 delivers 4,230 sc/s (9.2x faster than bs=4) with only
# +125 MiB peak RSS (1,256 -> 1,380 MiB), while built-in JAX CPU AI policies
# stay capped conservatively at <= 16 to avoid heavy CPU NN memory/cache pressure.
_EVAL_MAX_CPU_NATIVE_AI_BATCH_SIZE = 16
_EVAL_MAX_CPU_NATIVE_RULE_BATCH_SIZE = 64
_EVAL_MAX_CPU_NATIVE_EXTERNAL_BATCH_SIZE = 64

_TRAIN_GPU_BASE_OVERHEAD_BYTES = int(1.5 * GIB)
_TRAIN_GPU_SAFETY_FRACTION = 0.60
_TRAIN_GPU_SCENARIO_MIB = 72
_TRAIN_MAX_GPU_NUM_ENVS = 64
_TRAIN_MAX_CPU_NUM_ENVS = 4


@dataclasses.dataclass(frozen=True)
class VMaxRuntimeConfig:
    """Conservative hardware-adaptive runtime ceilings for V-MaxFX."""

    backend: Literal["gpu", "cpu"]
    num_devices: int
    eval_batch_size: int
    num_envs: int
    num_workers: int
    prefetch_size: int
    distributed: bool
    hardware: HardwareProfile
    overrides: tuple[str, ...] = ()


def parse_auto_or_positive_int(value: Any, name: str = "value") -> int | str:
    """Parses an integer >= 1 or the ``'auto'`` sentinel (for CLI / Hydra)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer or {AUTO!r}, got {value!r}.")
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() == AUTO:
            return AUTO
        try:
            parsed = int(stripped)
        except ValueError as exc:
            raise ValueError(f"{name} must be a positive integer or {AUTO!r}, got {value!r}.") from exc
        if parsed < 1:
            raise ValueError(f"{name} must be >= 1 or {AUTO!r}, got {value!r}.")
        return parsed
    if isinstance(value, int):
        if value < 1:
            raise ValueError(f"{name} must be >= 1 or {AUTO!r}, got {value!r}.")
        return value
    raise ValueError(f"{name} must be a positive integer or {AUTO!r}, got {value!r}.")


def _parse_auto_or_bool(value: Any, name: str = "distributed") -> bool | str:
    """Parses a boolean or the ``'auto'`` sentinel (for Hydra / config dicts)."""
    if is_auto(value):
        return AUTO
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("true", "1", "yes"):
            return True
        if norm in ("false", "0", "no"):
            return False
    raise ValueError(f"{name} must be a bool or {AUTO!r}, got {value!r}.")


def _object_memory_scale(max_num_objects: int) -> float:
    return min(1.5, max(0.75, (max(1, int(max_num_objects)) / 64.0) * 0.35 + 0.65))


def _has_vmax_cpu_eval_accelerator(env: Mapping[str, str] | None = None) -> bool:
    """Detects native ``vmax._cpu_eval_c`` without importing JAX or CUDA."""
    environ = os.environ if env is None else env
    disabled = environ.get("VMAX_DISABLE_CPU_KERNELS", "").strip().lower()
    if disabled in ("1", "true", "yes", "on"):
        return False
    if "vmax._cpu_eval_c" in sys.modules:
        return sys.modules["vmax._cpu_eval_c"] is not None
    pkg_dir = Path(__file__).resolve().parent
    try:
        return any(
            (pkg_dir / f"_cpu_eval_c{suffix}").is_file()
            for suffix in importlib.machinery.EXTENSION_SUFFIXES
        )
    except OSError:
        return False


def _clamp_eval_batch_to_scenarios(
    batch_size: int,
    num_scenarios: int | None,
    backend: Literal["gpu", "cpu"],
) -> int:
    if num_scenarios is None:
        return batch_size
    n_sc = _validate_positive_int("num_scenarios", num_scenarios)
    if batch_size <= n_sc:
        return batch_size
    if backend == "gpu":
        return _align_batch_size(n_sc, min_val=1, max_val=n_sc)
    return n_sc


def _resolve_eval_batch_size(
    hw: HardwareProfile,
    backend: Literal["gpu", "cpu"],
    policy_type: str,
    max_num_objects: int,
    include_sdc_paths: bool,
    render: bool,
    eval_batch_size: int | str | None,
    num_scenarios: int | None = None,
) -> tuple[int, bool]:
    if not is_auto(eval_batch_size):
        return _validate_positive_int("eval_batch_size", eval_batch_size), True
    if render:
        return 1, False

    obj_scale = _object_memory_scale(max_num_objects)
    norm_policy = str(policy_type).strip().lower()
    is_external = norm_policy in ("external", "custom", "torch")
    is_ai = norm_policy == "ai" or is_external
    if backend == "gpu" and hw.gpus:
        if is_external:
            base_mib = _EVAL_GPU_EXTERNAL_SCENARIO_MIB
            max_gpu_bs = _EVAL_MAX_GPU_BATCH_SIZE_EXTERNAL
            base_overhead = _EVAL_GPU_EXTERNAL_BASE_OVERHEAD_BYTES
            safety_frac = _EVAL_GPU_EXTERNAL_SAFETY_FRACTION
        else:
            base_mib = _EVAL_GPU_AI_SCENARIO_MIB if is_ai else _EVAL_GPU_RULE_SCENARIO_MIB
            max_gpu_bs = _EVAL_MAX_GPU_BATCH_SIZE_AI if is_ai else _EVAL_MAX_GPU_BATCH_SIZE_RULE
            base_overhead = _EVAL_GPU_BASE_OVERHEAD_BYTES
            safety_frac = _EVAL_GPU_SAFETY_FRACTION
        rec = recommend_runtime_config(
            hardware=hw,
            backend="gpu",
            distributed=False,
            max_num_objects=max_num_objects,
            include_sdc_paths=include_sdc_paths,
            per_scenario_vram_bytes=int(base_mib * MIB * obj_scale),
            gpu_base_overhead_bytes=base_overhead,
            gpu_safety_fraction=safety_frac,
            max_gpu_batch_size=max_gpu_bs,
        )
        return _clamp_eval_batch_to_scenarios(rec.batch_size, num_scenarios, "gpu"), False

    eff_cores = max(1, math.floor(hw.effective_cores))
    native_cpu = _has_vmax_cpu_eval_accelerator()
    if native_cpu:
        if is_external:
            max_cpu_bs = _EVAL_MAX_CPU_NATIVE_EXTERNAL_BATCH_SIZE
            core_bs = _floor_power_of_2(max(1, eff_cores), 1, max_cpu_bs)
        elif norm_policy == "ai":
            max_cpu_bs = _EVAL_MAX_CPU_NATIVE_AI_BATCH_SIZE
            core_bs = _floor_power_of_2(max(1, eff_cores // 4), 1, max_cpu_bs)
        else:
            max_cpu_bs = _EVAL_MAX_CPU_NATIVE_RULE_BATCH_SIZE
            core_bs = _floor_power_of_2(max(1, eff_cores), 1, max_cpu_bs)
    else:
        max_cpu_bs = _EVAL_MAX_CPU_AI_BATCH_SIZE if is_ai else _EVAL_MAX_CPU_RULE_BATCH_SIZE
        core_bs = _floor_power_of_2(max(1, eff_cores // (4 if is_ai else 2)), 1, max_cpu_bs)
    scenario_host_bytes = estimate_scenario_host_bytes(
        max_num_objects=max_num_objects,
        include_sdc_paths=include_sdc_paths,
    )
    host_budget = max(64 * MIB, int(hw.available_ram_bytes * 0.25))
    # Reserve 8x scenario footprint per batch element (prefetch + C++ spatial grids
    # + aligned slabs + user custom model headroom) so tight containers never OOM.
    max_by_ram = max(1, host_budget // max(1, scenario_host_bytes * 8))
    ram_bs = _floor_power_of_2(max_by_ram, 1, max_cpu_bs)
    return _clamp_eval_batch_to_scenarios(min(core_bs, ram_bs), num_scenarios, "cpu"), False


def _resolve_train_num_envs(
    hw: HardwareProfile,
    backend: Literal["gpu", "cpu"],
    num_devices: int,
    distributed: bool,
    num_episode_per_epoch: int,
    max_num_objects: int,
    include_sdc_paths: bool,
    num_envs: int | str | None,
) -> tuple[int, bool]:
    if not is_auto(num_envs):
        return _validate_positive_int("num_envs", num_envs), True

    ep_per_epoch = max(1, int(num_episode_per_epoch))
    obj_scale = _object_memory_scale(max_num_objects)
    if backend == "gpu" and hw.gpus:
        rec = recommend_runtime_config(
            hardware=hw,
            backend="gpu",
            num_devices=num_devices,
            distributed=distributed,
            batch_dims=(AUTO, ep_per_epoch),
            max_num_objects=max_num_objects,
            include_sdc_paths=include_sdc_paths,
            per_scenario_vram_bytes=int(_TRAIN_GPU_SCENARIO_MIB * MIB * obj_scale),
            gpu_base_overhead_bytes=_TRAIN_GPU_BASE_OVERHEAD_BYTES,
            gpu_safety_fraction=_TRAIN_GPU_SAFETY_FRACTION,
            max_gpu_batch_size=_TRAIN_MAX_GPU_NUM_ENVS * ep_per_epoch,
        )
        return min(_TRAIN_MAX_GPU_NUM_ENVS, max(1, rec.batch_dims[0])), False

    # CPU training does not use waymaxFX's native C++ eval accelerator; disable
    # its batch boost so standalone and linked modes produce identical num_envs.
    train_hw = (
        dataclasses.replace(hw, cpu_eval_accelerator_available=False)
        if hasattr(hw, "cpu_eval_accelerator_available")
        else hw
    )
    ram_rec = recommend_runtime_config(
        hardware=train_hw,
        backend="cpu",
        distributed=False,
        batch_dims=(AUTO, ep_per_epoch),
        max_num_objects=max_num_objects,
        include_sdc_paths=include_sdc_paths,
        max_cpu_batch_size=_TRAIN_MAX_CPU_NUM_ENVS * ep_per_epoch,
    )
    return min(_TRAIN_MAX_CPU_NUM_ENVS, max(1, ram_rec.batch_dims[0])), False


def _self_jax_pool_free_bytes(num_gpus: int) -> list[int]:
    """Return unallocated bytes inside this process's already-initialized JAX GPU BFC pools."""
    reclaim = [0] * num_gpus
    jax_mod = sys.modules.get("jax")
    if jax_mod is None:
        return reclaim
    xb = getattr(getattr(jax_mod, "_src", None), "xla_bridge", None)
    if xb is None or not callable(getattr(xb, "backends_are_initialized", None)):
        return reclaim
    if not xb.backends_are_initialized():
        return reclaim
    backends = getattr(xb, "_backends", {})
    if not any(k in backends for k in ("cuda", "gpu")):
        return reclaim
    try:
        devs = jax_mod.local_devices(backend="gpu")
    except Exception:
        return reclaim
    for i, dev in enumerate(devs[:num_gpus]):
        try:
            stats = dev.memory_stats() or {}
            pool = int(stats.get("pool_bytes", 0))
            in_use = int(stats.get("bytes_in_use", 0))
            if pool > in_use:
                reclaim[i] += pool - in_use
        except Exception:
            continue
    return reclaim


def _self_torch_cache_free_bytes(num_gpus: int) -> list[int]:
    """Return cached-but-unallocated bytes inside this process's PyTorch CUDA allocator."""
    reclaim = [0] * num_gpus
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return reclaim
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None or not callable(getattr(cuda_mod, "is_initialized", None)) or not cuda_mod.is_initialized():
        return reclaim
    try:
        n_dev = min(num_gpus, int(cuda_mod.device_count()))
        for i in range(n_dev):
            res = int(cuda_mod.memory_reserved(i))
            alloc = int(cuda_mod.memory_allocated(i))
            if res > alloc:
                reclaim[i] += res - alloc
    except Exception:
        return reclaim
    return reclaim


def _adjust_hardware_for_self_allocators(hw: HardwareProfile) -> HardwareProfile:
    """Credit free pool headroom owned by this process's already-initialized JAX/PyTorch allocators."""
    if not hw.gpus:
        return hw
    n = len(hw.gpus)
    jax_free = _self_jax_pool_free_bytes(n)
    torch_free = _self_torch_cache_free_bytes(n)
    if not any(jax_free) and not any(torch_free):
        return hw
    new_gpus = tuple(
        dataclasses.replace(
            g,
            free_vram_bytes=min(g.total_vram_bytes, g.free_vram_bytes + jax_free[i] + torch_free[i]),
        )
        for i, g in enumerate(hw.gpus)
    )
    return dataclasses.replace(hw, gpus=new_gpus)


def recommend_vmax_runtime_config(
    *,
    hardware: HardwareProfile | None = None,
    backend: str | None = AUTO,
    workload: Literal["eval", "train"] = "eval",
    policy_type: str = "ai",
    max_num_objects: int = 64,
    include_sdc_paths: bool = True,
    num_episode_per_epoch: int = 4,
    render: bool = False,
    num_scenarios: int | None = None,
    eval_batch_size: int | str | None = AUTO,
    num_envs: int | str | None = AUTO,
    num_devices: int | str | None = AUTO,
    num_workers: int | str | None = AUTO,
    prefetch_size: int | str | None = AUTO,
    distributed: bool | str | None = AUTO,
    use_cache: bool = False,
) -> VMaxRuntimeConfig:
    """Computes conservative hardware-adaptive ceilings for V-MaxFX eval & training."""
    hw = _adjust_hardware_for_self_allocators(detect_hardware(use_cache=use_cache)) if hardware is None else hardware
    base_rec = recommend_runtime_config(
        hardware=hw,
        backend=backend,
        num_devices=num_devices,
        distributed=distributed,
        num_workers=num_workers,
        prefetch_size=prefetch_size,
        max_num_objects=max_num_objects,
        include_sdc_paths=include_sdc_paths,
    )
    overrides = list(base_rec.overrides)

    resolved_eval_bs, eval_overridden = _resolve_eval_batch_size(
        hw=hw,
        backend=base_rec.backend,
        policy_type=policy_type,
        max_num_objects=max_num_objects,
        include_sdc_paths=include_sdc_paths,
        render=render,
        eval_batch_size=eval_batch_size,
        num_scenarios=num_scenarios,
    )
    if eval_overridden:
        overrides.append("eval_batch_size")

    resolved_num_envs, envs_overridden = _resolve_train_num_envs(
        hw=hw,
        backend=base_rec.backend,
        num_devices=base_rec.num_devices,
        distributed=base_rec.distributed,
        num_episode_per_epoch=num_episode_per_epoch,
        max_num_objects=max_num_objects,
        include_sdc_paths=include_sdc_paths,
        num_envs=num_envs,
    )
    if envs_overridden:
        overrides.append("num_envs")

    active_batch = (
        (resolved_num_envs, max(1, int(num_episode_per_epoch)))
        if workload == "train"
        else (resolved_eval_bs, 1)
    )
    dl_rec = recommend_runtime_config(
        hardware=hw,
        backend=base_rec.backend,
        num_devices=base_rec.num_devices,
        distributed=base_rec.distributed if workload == "train" else False,
        batch_dims=active_batch,
        num_workers=num_workers,
        prefetch_size=prefetch_size,
        max_num_objects=max_num_objects,
        include_sdc_paths=include_sdc_paths,
    )

    return VMaxRuntimeConfig(
        backend=base_rec.backend,
        num_devices=base_rec.num_devices,
        eval_batch_size=resolved_eval_bs,
        num_envs=resolved_num_envs,
        num_workers=dl_rec.num_workers,
        prefetch_size=dl_rec.prefetch_size,
        distributed=base_rec.distributed,
        hardware=hw,
        overrides=tuple(dict.fromkeys(overrides)),
    )


resolve_vmax_runtime_config = recommend_vmax_runtime_config


def _parse_optional_auto_or_positive_int(value: Any, name: str) -> int | str:
    return AUTO if value is None else parse_auto_or_positive_int(value, name)


def resolve_training_config(
    config: Mapping[str, Any],
    *,
    hardware: HardwareProfile | None = None,
) -> dict[str, Any]:
    """Resolves any ``'auto'`` entries in a V-Max Hydra training config dict.

    Returns a shallow copy without mutating ``config``. Every explicit manual
    override (e.g. integer ``num_envs=N``, ``num_workers``, ``distributed``) is
    preserved verbatim.
    """
    resolved = dict(config)
    raw_num_envs = resolved.get("num_envs", AUTO)
    raw_num_devices = resolved.get("num_devices", AUTO)
    raw_num_workers = resolved.get("num_workers", AUTO)
    raw_prefetch_size = resolved.get("prefetch_size", AUTO)
    raw_num_eval = resolved.get("num_scenario_per_eval", 256)
    raw_distributed = resolved.get("distributed", AUTO)

    parsed_num_envs = _parse_optional_auto_or_positive_int(raw_num_envs, "num_envs")
    parsed_num_devices = _parse_optional_auto_or_positive_int(raw_num_devices, "num_devices")
    parsed_num_workers = _parse_optional_auto_or_positive_int(raw_num_workers, "num_workers")
    parsed_prefetch_size = _parse_optional_auto_or_positive_int(raw_prefetch_size, "prefetch_size")
    parsed_num_eval = _parse_optional_auto_or_positive_int(raw_num_eval, "num_scenario_per_eval")
    parsed_distributed = _parse_auto_or_bool(raw_distributed, "distributed")

    rec = recommend_vmax_runtime_config(
        hardware=hardware,
        workload="train",
        policy_type="ai",
        max_num_objects=int(resolved.get("max_num_objects", 64)),
        include_sdc_paths=not bool(resolved.get("waymo_dataset", False)),
        num_episode_per_epoch=int(resolved.get("num_episode_per_epoch", 4)),
        num_envs=parsed_num_envs,
        num_devices=parsed_num_devices,
        num_workers=parsed_num_workers,
        prefetch_size=parsed_prefetch_size,
        distributed=parsed_distributed,
    )

    resolved["num_envs"] = rec.num_envs
    resolved["num_workers"] = rec.num_workers
    resolved["prefetch_size"] = rec.prefetch_size
    resolved["distributed"] = rec.distributed
    if "num_devices" in resolved:
        resolved["num_devices"] = rec.num_devices
    if is_auto(parsed_num_eval):
        # Multiple of 8 so train.py's (8, num_scenario_per_eval // 8) stays exact.
        resolved["num_scenario_per_eval"] = max(8, (rec.eval_batch_size // 8) * 8)
    else:
        resolved["num_scenario_per_eval"] = int(parsed_num_eval)

    return resolved


__all__ = [
    "AUTO",
    "GIB",
    "MIB",
    "GpuDeviceInfo",
    "HardwareProfile",
    "VMaxRuntimeConfig",
    "clear_hardware_cache",
    "detect_hardware",
    "is_auto",
    "parse_auto_or_positive_int",
    "recommend_vmax_runtime_config",
    "resolve_training_config",
    "resolve_vmax_runtime_config",
]
