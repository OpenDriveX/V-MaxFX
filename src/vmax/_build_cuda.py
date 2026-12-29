# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Optional reproducible builder for V-MaxFX XLA FFI CUDA kernels (``libvmax_cuda.so``)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path


_DEFAULT_ARCHS = ("80", "86", "89", "90")


def find_nvcc() -> str | None:
    """Locate ``nvcc`` without initializing CUDA."""
    override = os.environ.get("VMAX_NVCC", "").strip()
    if override and Path(override).is_file():
        return override
    found = shutil.which("nvcc")
    if found:
        return found
    for candidate in ("/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"):
        if Path(candidate).is_file():
            return candidate
    return None


def _has_ffi_header(inc: Path) -> bool:
    return (inc / "xla" / "ffi" / "api" / "ffi.h").is_file()


def _iter_candidate_venv_roots() -> list[Path]:
    roots: list[Path] = [Path(sys.prefix)]
    for env_key in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        val = os.environ.get(env_key, "").strip()
        if val:
            roots.append(Path(val))
    for p_dir in os.environ.get("PATH", "").split(os.pathsep):
        p = Path(p_dir) if p_dir else None
        if p is not None and p.name in ("bin", "Scripts") and p.parent != p:
            roots.append(p.parent)
    return list(dict.fromkeys(r for r in roots if r.is_dir()))


def find_xla_ffi_include_dir() -> Path | None:
    """Locate XLA FFI C++ headers without initializing JAX or CUDA devices."""
    override = os.environ.get("VMAX_XLA_FFI_INCLUDE_DIR", "").strip()
    if override and _has_ffi_header(Path(override)):
        return Path(override)
    spec = importlib.util.find_spec("jaxlib")
    if spec is not None and spec.origin is not None:
        inc = Path(spec.origin).resolve().parent / "include"
        if _has_ffi_header(inc):
            return inc
    # Fallback for isolated PEP-517 builds: inspect active VIRTUAL_ENV / CONDA_PREFIX / PATH venvs.
    for root in _iter_candidate_venv_roots():
        for match in sorted(root.glob("lib/python*/site-packages/jaxlib/include")):
            if _has_ffi_header(match):
                return match
    return None


def _parse_archs() -> tuple[str, ...]:
    raw = os.environ.get("VMAX_CUDA_ARCHS", "").strip()
    if not raw:
        return _DEFAULT_ARCHS
    archs = tuple(a.strip().removeprefix("sm_").removeprefix("compute_") for a in raw.split(",") if a.strip())
    return archs or _DEFAULT_ARCHS


def build_cuda_library(
    cu_path: Path | None = None,
    output_path: Path | None = None,
    *,
    verbose: bool = True,
) -> Path | None:
    """Compile ``_cuda_kernels.cu`` into ``libvmax_cuda.so`` if ``nvcc`` and XLA FFI headers exist.

    Returns the built ``Path`` on success, or ``None`` when CUDA tooling/headers are unavailable
    (cross-platform safe: CPU-only, macOS, and Windows environments skip cleanly).
    """
    if sys.platform != "linux":
        return None
    if os.environ.get("VMAX_SKIP_CUDA_BUILD", "").strip().lower() in ("1", "true", "yes", "on"):
        return None

    pkg_dir = Path(__file__).resolve().parent
    src_cu = pkg_dir / "_cuda_kernels.cu" if cu_path is None else Path(cu_path).resolve()
    dst_so = pkg_dir / "libvmax_cuda.so" if output_path is None else Path(output_path).resolve()
    if not src_cu.is_file():
        return None

    nvcc = find_nvcc()
    inc_dir = find_xla_ffi_include_dir()
    if nvcc is None or inc_dir is None:
        if verbose:
            missing = "nvcc" if nvcc is None else "jaxlib XLA FFI headers"
            print(f"[V-MaxFX] Skipping optional CUDA FFI build ({missing} not found); pure-JAX fallback active.")
        return None

    archs = _parse_archs()
    gencodes: list[str] = []
    for arch in archs:
        gencodes.extend(["-gencode", f"arch=compute_{arch},code=sm_{arch}"])
    gencodes.extend(["-gencode", f"arch=compute_{archs[-1]},code=compute_{archs[-1]}"])

    dst_so.parent.mkdir(parents=True, exist_ok=True)
    tmp_so = dst_so.with_suffix(".so.tmp")
    cmd = [
        nvcc,
        "-O3",
        "--fmad=false",
        "-std=c++17",
        "--shared",
        "--compiler-options",
        "-fPIC",
        "-diag-suppress",
        "940,2473",
        *gencodes,
        f"-I{inc_dir}",
        f"-I{src_cu.parent}",
        str(src_cu),
        "-o",
        str(tmp_so),
    ]
    if verbose:
        print(f"[V-MaxFX] Building optional CUDA FFI kernels -> {dst_so} (archs={','.join(archs)})")
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp_so, dst_so)
    except Exception:
        tmp_so.unlink(missing_ok=True)
        raise
    return dst_so


if __name__ == "__main__":
    built = build_cuda_library(verbose=True)
    if built is not None:
        print(f"[V-MaxFX] Built {built}")
