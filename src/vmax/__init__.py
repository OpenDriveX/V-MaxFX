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

__all__ = [
    "PATH_TO_APP",
    "PATH_TO_PROJECT",
    "GpuDeviceInfo",
    "HardwareProfile",
    "PrecisionMode",
    "VMaxRuntimeConfig",
    "compute_dtype",
    "detect_hardware",
    "get_compute_dtype",
    "get_precision_mode",
    "is_math_exact",
    "jit",
    "pmap",
    "precision_mode",
    "recommend_vmax_runtime_config",
    "resolve_training_config",
    "resolve_vmax_runtime_config",
    "set_compute_dtype",
    "set_precision_mode",
]
