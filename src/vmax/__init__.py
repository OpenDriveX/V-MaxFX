# Copyright 2025 Valeo.

"""Initialization module for the vmax package."""

import pathlib

from vmax.hardware import (
    GpuDeviceInfo,
    HardwareProfile,
    VMaxRuntimeConfig,
    detect_hardware,
    recommend_vmax_runtime_config,
    resolve_training_config,
    resolve_vmax_runtime_config,
)
from vmax.mode import (
    PrecisionMode,
    compute_dtype,
    get_compute_dtype,
    get_precision_mode,
    is_math_exact,
    precision_mode,
    set_compute_dtype,
    set_precision_mode,
)
from vmax.mode import mode_aware_jit as jit
from vmax.mode import mode_aware_pmap as pmap


PATH_TO_APP = str(pathlib.Path(__file__).resolve().parent)
PATH_TO_PROJECT = str(pathlib.Path(__file__).resolve().parents[2])

_LAZY_EXTERNAL_EVAL = frozenset(
    {
        "BatchedEvalSession",
        "StateWindow",
        "StepBatch",
        "evaluate_policy",
        "recommend_external_eval_config",
    },
)


def __getattr__(name: str):
    if name in _LAZY_EXTERNAL_EVAL:
        from vmax.scripts.evaluate import external as _ext

        return getattr(_ext, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "PATH_TO_APP",
    "PATH_TO_PROJECT",
    "BatchedEvalSession",
    "GpuDeviceInfo",
    "HardwareProfile",
    "PrecisionMode",
    "StateWindow",
    "StepBatch",
    "VMaxRuntimeConfig",
    "compute_dtype",
    "detect_hardware",
    "evaluate_policy",
    "get_compute_dtype",
    "get_precision_mode",
    "is_math_exact",
    "jit",
    "pmap",
    "precision_mode",
    "recommend_external_eval_config",
    "recommend_vmax_runtime_config",
    "resolve_training_config",
    "resolve_vmax_runtime_config",
    "set_compute_dtype",
    "set_precision_mode",
]
