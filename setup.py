# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Optional CUDA & CPU C++17 XLA FFI build hooks for V-MaxFX (cross-platform safe)."""

from __future__ import annotations

import glob
import importlib.util
import os
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
from setuptools.command.build_py import build_py as _build_py


_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def _find_jax_ffi_include_dir() -> str | None:
    env_inc = os.environ.get("VMAX_JAX_FFI_INCLUDE_DIR", "").strip()
    if env_inc and os.path.isfile(os.path.join(env_inc, "xla", "ffi", "api", "ffi.h")):
        return env_inc
    try:
        import jax.ffi  # type: ignore[import-not-found]

        inc = jax.ffi.include_dir()
        if inc and os.path.isfile(os.path.join(inc, "xla", "ffi", "api", "ffi.h")):
            return inc
    except Exception:
        pass
    search_roots: list[str] = [sys.prefix]
    for env_key in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        val = os.environ.get(env_key, "").strip()
        if val:
            search_roots.append(val)
    search_roots.append(os.path.join(_REPO_ROOT, ".venv"))
    seen: set[str] = set()
    for root in search_roots:
        if root in seen:
            continue
        seen.add(root)
        for match in sorted(glob.glob(os.path.join(root, "lib", "python*", "site-packages", "jaxlib", "include"))):
            if os.path.isfile(os.path.join(match, "xla", "ffi", "api", "ffi.h")):
                return match
    return None


def _load_build_cuda():
    mod_path = Path(__file__).resolve().parent / "src" / "vmax" / "_build_cuda.py"
    spec = importlib.util.spec_from_file_location("_vmax_build_cuda", mod_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BuildPyWithOptionalCuda(_build_py):
    """Build Python package and optionally compile ``vmax/libvmax_cuda.so`` when CUDA is present."""

    def initialize_options(self) -> None:
        super().initialize_options()
        self._built_cuda_so: Path | None = None

    def run(self) -> None:
        super().run()
        mod = _load_build_cuda()
        if mod is None:
            return
        src_cu = Path(__file__).resolve().parent / "src" / "vmax" / "_cuda_kernels.cu"
        if getattr(self, "editable_mode", False):
            out_so = src_cu.with_name("libvmax_cuda.so")
        else:
            out_so = Path(self.build_lib) / "vmax" / "libvmax_cuda.so"
        try:
            self._built_cuda_so = mod.build_cuda_library(cu_path=src_cu, output_path=out_so, verbose=True)
        except Exception as exc:
            print(f"[V-MaxFX] Optional CUDA FFI build failed ({exc}); falling back to pure JAX.")

    def get_outputs(self, include_bytecode: int = 1) -> list[str]:
        outputs = super().get_outputs(include_bytecode=include_bytecode)
        if self._built_cuda_so is not None and self._built_cuda_so.is_file():
            so_str = str(self._built_cuda_so)
            if so_str not in outputs:
                outputs.append(so_str)
        return outputs


class BdistWheelWithOptionalCuda(_bdist_wheel):
    """Emit a platform-tagged non-pure wheel whenever native CUDA/CPU libs are bundled."""

    def initialize_options(self) -> None:
        super().initialize_options()
        self._has_cpython_ext = False

    def run(self) -> None:
        if not self.skip_build:
            self.run_command("build")
        build_py = self.distribution.get_command_obj("build_py")
        built_so = getattr(build_py, "_built_cuda_so", None)
        has_cuda_so = built_so is not None and Path(built_so).is_file()
        build_ext_cmd = self.distribution.get_command_obj("build_ext")
        ext_outputs = build_ext_cmd.get_outputs() if build_ext_cmd is not None else []
        self._has_cpython_ext = any(Path(p).is_file() for p in ext_outputs)
        orig_skip = self.skip_build
        orig_has_ext = self.distribution.has_ext_modules
        self.skip_build = True
        if has_cuda_so or self._has_cpython_ext:
            self.root_is_pure = False
            self.distribution.has_ext_modules = lambda: True
        try:
            super().run()
        finally:
            self.skip_build = orig_skip
            self.distribution.has_ext_modules = orig_has_ext

    def get_tag(self) -> tuple[str, str, str]:
        if not self.root_is_pure and not self._has_cpython_ext:
            _, _, plat_tag = super().get_tag()
            return ("py3", "none", plat_tag)
        return super().get_tag()


_cpu_compile_args: list[str] = []
_cpu_link_args: list[str] = []
_cpu_libraries: list[str] = []
_cpu_include_dirs: list[str] = []
_cpu_define_macros: list[tuple[str, str | None]] = []

if sys.platform != "win32":
    _cpu_compile_args = [
        "-O3",
        "-std=c++17",
        "-ffp-contract=off",
        "-DNDEBUG",
        "-fno-ident",
        "-fvisibility=hidden",
        f"-ffile-prefix-map={_REPO_ROOT}=.",
        "-pthread",
    ]
    _cpu_libraries = ["m"]
    _cpu_link_args = ["-Wl,-s", "-pthread"] if sys.platform.startswith("linux") else ["-pthread"]
else:
    _cpu_compile_args = ["/std:c++17", "/O2", "/fp:precise"]

_FFI_INC = _find_jax_ffi_include_dir()
if _FFI_INC:
    _cpu_include_dirs.append(_FFI_INC)
    _cpu_define_macros.append(("VMAX_HAVE_XLA_FFI", None))

setup(
    cmdclass={"build_py": BuildPyWithOptionalCuda, "bdist_wheel": BdistWheelWithOptionalCuda},
    ext_modules=[
        Extension(
            "vmax._cpu_eval_c",
            sources=["src/vmax/_cpu_eval_c.cpp"],
            language="c++",
            optional=True,
            include_dirs=_cpu_include_dirs,
            define_macros=_cpu_define_macros,
            libraries=_cpu_libraries,
            extra_compile_args=_cpu_compile_args,
            extra_link_args=_cpu_link_args,
        ),
    ],
)
