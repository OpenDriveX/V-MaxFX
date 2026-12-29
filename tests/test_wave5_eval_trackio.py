# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Wave 5 tests for opt-in local-only Trackio evaluation summary telemetry in V-MaxFX."""

from __future__ import annotations

import ast
import importlib
import json
import os
import sqlite3
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from vmax.scripts.evaluate import evaluate as eval_cli
from vmax.scripts.evaluate import reporting
from vmax.scripts.training import train_utils


REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_eval_metrics() -> dict[str, list]:
    return {
        "episode_length": [80, 80],
        "accuracy": [1, 0],
        "overlap": [0.0, 1.0],
        "at_fault_collision": [0.0, 0.0],
        "vmax_aggregate_score": [np.float32(0.92), np.float32(0.48)],
        "nuplan_aggregate_score": [np.float32(0.88), np.float32(0.52)],
    }


def test_default_off_zero_trackio_import_and_cli_defaults(tmp_path: Path) -> None:
    """Default OFF imports zero trackio, preserves exact CSV/TXT outputs, and keeps CLI flags OFF."""
    # 1. Static AST check: no top-level trackio or torch imports
    for py_path in (
        REPO_ROOT / "src" / "vmax" / "scripts" / "evaluate" / "reporting.py",
        REPO_ROOT / "src" / "vmax" / "scripts" / "evaluate" / "evaluate.py",
        REPO_ROOT / "src" / "vmax" / "scripts" / "training" / "train_utils.py",
    ):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in ("trackio", "torch"), py_path
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in ("trackio", "torch"), py_path

    # 2. Clean subprocess verifies write_generator_result(default OFF) imports zero trackio & zero torch
    out_dir = tmp_path / "eval_off"
    out_dir.mkdir()
    script = f"""
import sys
from vmax.scripts.evaluate import reporting
reporting.write_generator_result(
    {str(out_dir)!r},
    2,
    {{"episode_length": [80, 80], "accuracy": [1, 0], "overlap": [0.0, 1.0], "at_fault_collision": [0.0, 0.0]}},
)
assert "trackio" not in sys.modules, "trackio imported when OFF!"
assert "torch" not in sys.modules, "torch imported!"
print("DEFAULT_OFF_OK")
"""
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_PLATFORMS": "cpu",
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, env=env)
    assert "DEFAULT_OFF_OK" in proc.stdout
    assert (out_dir / "evaluation_episodes.csv").is_file()
    assert (out_dir / "evaluation_results.txt").is_file()
    assert not (out_dir / "trackio").exists()

    # 3. evaluate.py CLI defaults to --trackio OFF and supports opt-in flags
    args_off = eval_cli.parse_eval_args(["--batch_size", "1", "--num_workers", "1", "--prefetch_size", "1"])
    assert args_off.trackio is False
    assert args_off.trackio_dir is None
    assert args_off.trackio_project == "vmaxfx-eval"
    assert args_off.trackio_run_name is None

    args_on = eval_cli.parse_eval_args(
        [
            "--batch_size",
            "1",
            "--num_workers",
            "1",
            "--prefetch_size",
            "1",
            "--trackio",
            "--trackio-dir",
            str(tmp_path / "tr"),
            "--trackio-project",
            "vmax-proj",
            "--trackio-run-name",
            "eval-run",
        ],
    )
    assert args_on.trackio is True
    assert args_on.trackio_dir == str(tmp_path / "tr")
    assert args_on.trackio_project == "vmax-proj"
    assert args_on.trackio_run_name == "eval-run"


def test_real_trackio_sqlite_reporting_hardening_and_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabled ON writes hardened local SQLite DB via single batched step=0 log, restores TRACKIO_DIR, bans remote."""
    import trackio

    stale_dir = (tmp_path / "stale_a").resolve()
    target_dir = (tmp_path / "isolated_b").resolve()
    eval_dir = (tmp_path / "eval_out").resolve()
    eval_dir.mkdir(parents=True)

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRACKIO_DIR", str(stale_dir))
    train_utils.sync_trackio_dir(stale_dir)

    cached_mods = [
        importlib.import_module(m)
        for m in (
            "trackio",
            "trackio.utils",
            "trackio.sqlite_storage",
            "trackio.bucket_storage",
            "trackio.registry_bucket",
        )
    ]
    for m in cached_mods:
        assert stale_dir == m.TRACKIO_DIR

    # Remote space_id/bucket_id/URLs rejected with ValueError
    for bad_kw in (
        {"space_id": "org/space"},
        {"bucket_id": "org/bucket"},
        {"server_url": "https://remote.invalid"},
        {"webhook_url": "https://hooks.invalid/x"},
    ):
        with pytest.raises(ValueError, match="Remote Trackio uploads"):
            train_utils.log_eval_summary_trackio(
                {"eval/accuracy": 0.5},
                log_dir=eval_dir,
                enabled=True,
                trackio_dir=target_dir,
                **bad_kw,
            )

    orig_init = trackio.init
    orig_log = trackio.log
    orig_finish = trackio.finish
    init_kwargs: list[dict] = []
    log_calls: list[tuple[dict, int | None]] = []
    finish_count = 0

    def _spy_init(**kwargs):
        init_kwargs.append(dict(kwargs))
        assert os.environ.get("TRACKIO_DIR") == str(target_dir)
        assert os.environ.get("TRACKIO_LOGBOOK_AUTONOTE") == "0"
        for m in cached_mods:
            assert target_dir == m.TRACKIO_DIR
        return orig_init(**kwargs)

    def _spy_log(payload, step=None):
        log_calls.append((dict(payload), step))
        return orig_log(payload, step=step)

    def _spy_finish():
        nonlocal finish_count
        finish_count += 1
        return orig_finish()

    with (
        patch.object(trackio, "init", side_effect=_spy_init),
        patch.object(trackio, "log", side_effect=_spy_log),
        patch.object(trackio, "finish", side_effect=_spy_finish),
    ):
        reporting.write_generator_result(
            str(eval_dir),
            2,
            _sample_eval_metrics(),
            trackio=True,
            trackio_dir=str(target_dir),
            trackio_project="vmax-w5-eval",
            trackio_run_name="run-0",
            trackio_config={"sdc_actor": "expert"},
        )

    assert len(init_kwargs) == 1
    assert init_kwargs[0]["auto_log_gpu"] is False
    assert init_kwargs[0]["auto_log_cpu"] is False
    assert init_kwargs[0]["embed"] is False
    assert init_kwargs[0]["space_id"] is None
    assert init_kwargs[0]["bucket_id"] is None
    assert init_kwargs[0]["server_url"] is None
    assert init_kwargs[0]["webhook_url"] is None

    assert len(log_calls) == 1
    logged_payload, logged_step = log_calls[0]
    assert logged_step == 0
    assert logged_payload["eval/num_scenarios"] == 2
    assert logged_payload["eval/accuracy"] == pytest.approx(0.5)
    assert logged_payload["eval/accuracy_only_at_fault"] == pytest.approx(1.0)
    assert logged_payload["eval/vmax_aggregate_score"] == pytest.approx(0.7, abs=1e-5)
    assert finish_count == 1

    # TRACKIO_DIR restored cleanly in env and all 5 cached modules
    assert os.environ.get("TRACKIO_DIR") == str(stale_dir)
    for m in cached_mods:
        assert stale_dir == m.TRACKIO_DIR

    # Local SQLite DB strictly written into target_dir (never stale_dir)
    assert list(stale_dir.glob("*.db")) == []
    dbs = list(target_dir.glob("*.db"))
    assert len(dbs) == 1
    conn = sqlite3.connect(str(dbs[0]))
    try:
        rows = conn.execute("SELECT metrics FROM metrics").fetchall()
    finally:
        conn.close()
    assert len(rows) >= 1
    stored = json.loads(rows[-1][0])
    assert stored["eval/num_scenarios"] == 2
    assert stored["eval/accuracy"] == pytest.approx(0.5)


def test_degraded_missing_trackio_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing trackio leaves default reporting passing and raises actionable ImportError when enabled."""
    eval_dir = tmp_path / "degraded_eval"
    eval_dir.mkdir()
    prev_dir = str((tmp_path / "prev").resolve())
    monkeypatch.setenv("TRACKIO_DIR", prev_dir)

    for mod_name in list(sys.modules):
        if mod_name == "trackio" or mod_name.startswith("trackio."):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "trackio", None)

    # Default OFF passes with 0 errors
    reporting.write_generator_result(str(eval_dir), 2, _sample_eval_metrics(), trackio=False)
    assert (eval_dir / "evaluation_results.txt").is_file()

    # Enabled ON raises clear ImportError and restores TRACKIO_DIR
    with pytest.raises(ImportError, match="trackio"):
        reporting.write_generator_result(
            str(eval_dir),
            2,
            _sample_eval_metrics(),
            trackio=True,
            trackio_dir=str(tmp_path / "missing_tr"),
        )
    assert os.environ.get("TRACKIO_DIR") == prev_dir


def test_zero_pytorch_hf_deps_in_vmax() -> None:
    """Verify V-MaxFX pyproject.toml and uv.lock contain strictly zero PyTorch/HF training libraries."""
    forbidden = {"torch", "transformers", "trl", "peft", "accelerate", "timm", "kernels"}
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    all_deps = list(pyproject["project"]["dependencies"])
    for extra_deps in pyproject["project"].get("optional-dependencies", {}).values():
        all_deps.extend(extra_deps)
    for dep in all_deps:
        pkg = dep.lower().split(">")[0].split("<")[0].split("=")[0].split("[")[0].strip()
        assert pkg not in forbidden, f"Forbidden PyTorch/HF dep in V-MaxFX pyproject.toml: {dep}"

    lock_data = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked_names = {p["name"] for p in lock_data["package"]}
    leaked = locked_names & forbidden
    assert not leaked, f"Forbidden PyTorch/HF libs in V-MaxFX/uv.lock: {leaked}"
