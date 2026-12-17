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
import math
from collections.abc import Mapping
from typing import Any, Literal

from waymax.hardware import (
    AUTO,
    GIB,
    MIB,
    GpuDeviceInfo,
    HardwareProfile,
    _floor_power_of_2,
    _validate_positive_int,
    clear_hardware_cache,
    detect_hardware,
    is_auto,
    recommend_runtime_config,
)


_EVAL_GPU_BASE_OVERHEAD_BYTES = int(2.0 * GIB)
_EVAL_GPU_SAFETY_FRACTION = 0.60
_EVAL_MAX_GPU_BATCH_SIZE = 256
_EVAL_MAX_CPU_AI_BATCH_SIZE = 4
_EVAL_MAX_CPU_RULE_BATCH_SIZE = 8

_TRAIN_GPU_BASE_OVERHEAD_BYTES = int(2.5 * GIB)
_TRAIN_GPU_SAFETY_FRACTION = 0.55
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


def _object_memory_scale(max_num_objects: int) -> float:
    return min(1.5, max(0.75, (max(1, int(max_num_objects)) / 64.0) * 0.35 + 0.65))


def _resolve_eval_batch_size(
    hw: HardwareProfile,
    backend: Literal["gpu", "cpu"],
    policy_type: str,
    max_num_objects: int,
    include_sdc_paths: bool,
    render: bool,
    eval_batch_size: int | str | None,
) -> tuple[int, bool]:
    if not is_auto(eval_batch_size):
        return _validate_positive_int("eval_batch_size", eval_batch_size), True
    if render:
        return 1, False

    obj_scale = _object_memory_scale(max_num_objects)
    is_ai = str(policy_type).strip().lower() == "ai"
    if backend == "gpu" and hw.gpus:
        base_mib = 180 if is_ai else 120
        rec = recommend_runtime_config(
            hardware=hw,
            backend="gpu",
            distributed=False,
            max_num_objects=max_num_objects,
            include_sdc_paths=include_sdc_paths,
            per_scenario_vram_bytes=int(base_mib * MIB * obj_scale),
            gpu_base_overhead_bytes=_EVAL_GPU_BASE_OVERHEAD_BYTES,
            gpu_safety_fraction=_EVAL_GPU_SAFETY_FRACTION,
            max_gpu_batch_size=_EVAL_MAX_GPU_BATCH_SIZE,
        )
        return rec.batch_size, False

    eff_cores = max(1, math.floor(hw.effective_cores))
    max_cpu_bs = _EVAL_MAX_CPU_AI_BATCH_SIZE if is_ai else _EVAL_MAX_CPU_RULE_BATCH_SIZE
    core_bs = _floor_power_of_2(max(1, eff_cores // (4 if is_ai else 2)), 1, max_cpu_bs)
    ram_rec = recommend_runtime_config(
        hardware=hw,
        backend="cpu",
        distributed=False,
        max_num_objects=max_num_objects,
        include_sdc_paths=include_sdc_paths,
        max_cpu_batch_size=max_cpu_bs,
    )
    return min(core_bs, ram_rec.batch_size), False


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
            per_scenario_vram_bytes=int(160 * MIB * obj_scale),
            gpu_base_overhead_bytes=_TRAIN_GPU_BASE_OVERHEAD_BYTES,
            gpu_safety_fraction=_TRAIN_GPU_SAFETY_FRACTION,
            max_gpu_batch_size=_TRAIN_MAX_GPU_NUM_ENVS * ep_per_epoch,
        )
        return min(_TRAIN_MAX_GPU_NUM_ENVS, max(1, rec.batch_dims[0])), False

    ram_rec = recommend_runtime_config(
        hardware=hw,
        backend="cpu",
        distributed=False,
        batch_dims=(AUTO, ep_per_epoch),
        max_num_objects=max_num_objects,
        include_sdc_paths=include_sdc_paths,
        max_cpu_batch_size=_TRAIN_MAX_CPU_NUM_ENVS * ep_per_epoch,
    )
    return min(_TRAIN_MAX_CPU_NUM_ENVS, max(1, ram_rec.batch_dims[0])), False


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
    eval_batch_size: int | str | None = AUTO,
    num_envs: int | str | None = AUTO,
    num_devices: int | str | None = AUTO,
    num_workers: int | str | None = AUTO,
    prefetch_size: int | str | None = AUTO,
    distributed: bool | str | None = AUTO,
    use_cache: bool = False,
) -> VMaxRuntimeConfig:
    """Computes conservative hardware-adaptive ceilings for V-MaxFX eval & training."""
    hw = detect_hardware(use_cache=use_cache) if hardware is None else hardware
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
    integer override (including default ``num_envs=16``) is preserved verbatim.
    """
    resolved = dict(config)
    raw_num_envs = resolved.get("num_envs", AUTO)
    raw_num_devices = resolved.get("num_devices", AUTO)
    raw_num_workers = resolved.get("num_workers", AUTO)
    raw_prefetch_size = resolved.get("prefetch_size", AUTO)
    raw_num_eval = resolved.get("num_scenario_per_eval", 256)

    parsed_num_envs = _parse_optional_auto_or_positive_int(raw_num_envs, "num_envs")
    parsed_num_devices = _parse_optional_auto_or_positive_int(raw_num_devices, "num_devices")
    parsed_num_workers = _parse_optional_auto_or_positive_int(raw_num_workers, "num_workers")
    parsed_prefetch_size = _parse_optional_auto_or_positive_int(raw_prefetch_size, "prefetch_size")
    parsed_num_eval = _parse_optional_auto_or_positive_int(raw_num_eval, "num_scenario_per_eval")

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
        distributed=AUTO,
    )

    resolved["num_envs"] = rec.num_envs
    resolved["num_workers"] = rec.num_workers
    resolved["prefetch_size"] = rec.prefetch_size
    if "num_devices" in resolved:
        resolved["num_devices"] = rec.num_devices
    if is_auto(parsed_num_eval):
        # Multiple of 8 so train.py's (8, num_scenario_per_eval // 8) stays exact.
        resolved["num_scenario_per_eval"] = max(8, ((rec.eval_batch_size * 4) // 8) * 8)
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
