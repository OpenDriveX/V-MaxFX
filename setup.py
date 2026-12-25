# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Optional CUDA XLA FFI build hook for V-MaxFX (cross-platform safe)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
from setuptools.command.build_py import build_py as _build_py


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
    """Emit a platform-tagged non-pure wheel whenever ``libvmax_cuda.so`` is bundled."""

    def run(self) -> None:
        if not self.skip_build:
            self.run_command("build")
        build_py = self.distribution.get_command_obj("build_py")
        built_so = getattr(build_py, "_built_cuda_so", None)
        has_cuda_so = built_so is not None and Path(built_so).is_file()
        orig_skip = self.skip_build
        orig_has_ext = self.distribution.has_ext_modules
        self.skip_build = True
        if has_cuda_so:
            self.root_is_pure = False
            self.distribution.has_ext_modules = lambda: True
        try:
            super().run()
        finally:
            self.skip_build = orig_skip
            self.distribution.has_ext_modules = orig_has_ext

    def get_tag(self) -> tuple[str, str, str]:
        if not self.root_is_pure:
            _, _, plat_tag = super().get_tag()
            return ("py3", "none", plat_tag)
        return super().get_tag()


setup(cmdclass={"build_py": BuildPyWithOptionalCuda, "bdist_wheel": BdistWheelWithOptionalCuda})
