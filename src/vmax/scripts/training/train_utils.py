# Copyright 2025 Valeo.


"""Utility functions for training scripts."""

import contextlib
import dataclasses
import json
import logging
import os
import re
import sys
from argparse import ArgumentTypeError
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Self

import jax
import numpy as np
from flax.traverse_util import flatten_dict
from safetensors.flax import save_file as _flax_save_file

from vmax import hardware as _hardware
from vmax.simulator import datasets


logger = logging.getLogger(__name__)

_SAFETENSORS_FORMAT_VERSION = "vmax_flax_safetensors_v1"
_RESERVED_METADATA_KEYS = frozenset({"format", "params_cls", "fields", "none_fields", "scalars"})
_TRACKIO_REMOTE_ENV_VARS = (
    "TRACKIO_SPACE_ID",
    "TRACKIO_BUCKET_ID",
    "TRACKIO_DATASET_ID",
    "TRACKIO_SERVER_URL",
    "TRACKIO_REGISTRY_BUCKET_ID",
    "TRACKIO_WEBHOOK_URL",
)


def resolve_output_dir(
    algorithm_name: str,
    observation_type: str,
    encoder_config: dict,
    name_run: str,
    name_exp: str,
) -> str:
    """Determine the output directory based on training parameters.

    Args:
        algorithm_name: The name of the algorithm.
        observation_type: The observation type.
        reward_type: The reward type.
        encoder_config: The encoder configuration.
        name_run: The run name.
        name_exp: The experiment name.

    Returns:
        The output directory path.

    """
    _name_exp = "runs" if name_exp is None else name_exp

    if name_run is None:
        _name_run = f"{algorithm_name.upper()}_{observation_type.upper()}"

        encoder_type = encoder_config["type"]
        if encoder_type != "none":
            _name_run += f"_{encoder_type.upper()}"

        _name_run += f"_{datetime.now().strftime('%d-%m_%H:%M:%S')}/"
    else:
        _name_run = name_run

    return f"{_name_exp}/{_name_run}"


def apply_xla_flags(config: dict) -> None:
    """Apply XLA flags for performance, debugging, and caching.

    Args:
        config: Training configuration.

    """
    extra_flags: list[str] = []

    if config["debug_flag"]:
        extra_flags.append("--xla_gpu_autotune_level=0")  # SEEDING
    if config["perf_flag"]:
        extra_flags.extend(
            [
                "--xla_gpu_enable_pipelined_reduce_scatter=true",
                "--xla_gpu_enable_triton_softmax_fusion=true",
                "--xla_gpu_triton_gemm_any=true",
            ],
        )

    existing = os.environ.get("XLA_FLAGS", "").strip()
    existing_tokens = existing.split() if existing else []
    merged = existing_tokens + [f for f in extra_flags if f not in existing_tokens]
    if merged:
        os.environ["XLA_FLAGS"] = " ".join(merged)

    if config["cache_flag"]:
        cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")
        jax.config.update("jax_compilation_cache_dir", cache_dir)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


def _sanitize_trackio_name(name: str, default: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z._-]+", "_", name).strip("._-")
    return cleaned or default


_TRACKIO_DIR_MODULES = (
    "trackio",
    "trackio.utils",
    "trackio.sqlite_storage",
    "trackio.bucket_storage",
    "trackio.registry_bucket",
    "trackio.media.media",
    "trackio.media.utils",
    "trackio.ui.main",
    "trackio.run",
    "trackio.table",
)


def _set_trackio_module_dirs(trackio_dir: Path) -> None:
    """Update loaded ``trackio.*`` module directory constants without mutating ``os.environ``.

    Covers all Trackio 0.47.1 modules that cache ``TRACKIO_DIR`` on import
    (``trackio``, ``trackio.utils``, ``trackio.sqlite_storage``,
    ``trackio.bucket_storage``, ``trackio.registry_bucket``) as well as
    ``MEDIA_DIR`` / ``ARTIFACTS_DIR`` caches (``trackio.media.media``,
    ``trackio.media.utils``, ``trackio.ui.main``, ``trackio.run``, ``trackio.table``).
    """
    media_dir = trackio_dir / "media"
    artifacts_dir = trackio_dir / "artifacts"
    seen: set[str] = set()
    for mod_name in _TRACKIO_DIR_MODULES:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            seen.add(mod_name)
            if hasattr(mod, "TRACKIO_DIR"):
                mod.TRACKIO_DIR = trackio_dir
            if hasattr(mod, "MEDIA_DIR"):
                mod.MEDIA_DIR = media_dir
            if hasattr(mod, "ARTIFACTS_DIR"):
                mod.ARTIFACTS_DIR = artifacts_dir
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod_name in seen or not (mod_name == "trackio" or mod_name.startswith("trackio.")):
            continue
        if hasattr(mod, "TRACKIO_DIR"):
            mod.TRACKIO_DIR = trackio_dir
        if hasattr(mod, "MEDIA_DIR"):
            mod.MEDIA_DIR = media_dir
        if hasattr(mod, "ARTIFACTS_DIR"):
            mod.ARTIFACTS_DIR = artifacts_dir


def sync_trackio_dir(trackio_dir: str | Path) -> Path:
    """Point Trackio storage strictly at ``trackio_dir`` even after ``trackio`` was imported."""
    resolved = Path(trackio_dir).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(resolved, 0o700)
    os.environ["TRACKIO_DIR"] = str(resolved)
    os.environ["TRACKIO_LOGBOOK_AUTONOTE"] = "0"
    os.environ.setdefault("TRACKIO_STORAGE_MODE", "sqlite")
    _set_trackio_module_dirs(resolved)
    return resolved


_sync_trackio_dir = sync_trackio_dir


def _validate_local_trackio_options(
    *,
    space_id: str | None = None,
    bucket_id: str | None = None,
    server_url: str | None = None,
    dataset_id: str | None = None,
    webhook_url: str | None = None,
) -> None:
    """Reject remote Trackio upload arguments to enforce local-only tracking."""
    remote_args = {
        "space_id": space_id,
        "bucket_id": bucket_id,
        "server_url": server_url,
        "dataset_id": dataset_id,
        "webhook_url": webhook_url,
    }
    disallowed = [name for name, val in remote_args.items() if val is not None]
    if disallowed:
        joined = ", ".join(disallowed)
        raise ValueError(
            f"Remote Trackio uploads ({joined}) are disabled in V-MaxFX; use local TRACKIO_DIR storage only.",
        )


def _resolve_trackio_storage_dir(log_path: Path, trackio_dir: str | Path | None) -> Path:
    if trackio_dir is not None:
        storage_dir = Path(trackio_dir).resolve()
    elif os.environ.get("TRACKIO_DIR"):
        storage_dir = Path(os.environ["TRACKIO_DIR"]).resolve()
    else:
        storage_dir = log_path / "trackio"
    storage_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(storage_dir, 0o700)
    return storage_dir


def _to_scalar(value: Any) -> float | int:
    if hasattr(value, "item"):
        value = value.item()
    return float(value) if not isinstance(value, (int, float)) else value


class TrackioWriter:
    """Local-first Trackio experiment tracker replacing ``tensorboardX.SummaryWriter``."""

    def __init__(
        self,
        log_dir: str | Path,
        project: str | None = None,
        run_name: str | None = None,
        config: dict[str, Any] | None = None,
        trackio_dir: str | Path | None = None,
        auto_log_gpu: bool = False,
        auto_log_cpu: bool = False,
        *,
        space_id: str | None = None,
        bucket_id: str | None = None,
        server_url: str | None = None,
        dataset_id: str | None = None,
        webhook_url: str | None = None,
        embed: bool = False,
    ) -> None:
        _validate_local_trackio_options(
            space_id=space_id,
            bucket_id=bucket_id,
            server_url=server_url,
            dataset_id=dataset_id,
            webhook_url=webhook_url,
        )
        if auto_log_gpu or auto_log_cpu or embed:
            logger.warning(
                "TrackioWriter enforces auto_log_gpu=False, auto_log_cpu=False, embed=False; ignoring override.",
            )

        log_path = Path(log_dir).resolve()
        log_path.mkdir(parents=True, exist_ok=True)
        storage_dir = _resolve_trackio_storage_dir(log_path, trackio_dir)

        self.log_dir = str(log_path)
        self.trackio_dir = storage_dir
        self.project = _sanitize_trackio_name(project or log_path.parent.name, "vmax")
        self.run_name = _sanitize_trackio_name(run_name or log_path.name, "run")
        self._is_primary = jax.process_index() == 0
        self._closed = False
        self._run = None
        self._prev_env = {
            k: os.environ.get(k)
            for k in ("TRACKIO_DIR", "TRACKIO_LOGBOOK_AUTONOTE", "TRACKIO_STORAGE_MODE", *_TRACKIO_REMOTE_ENV_VARS)
        }
        prev_tu = sys.modules.get("trackio.utils")
        self._prev_trackio_dir = getattr(prev_tu, "TRACKIO_DIR", None) if prev_tu is not None else None

        if self._is_primary:
            try:
                for env_key in _TRACKIO_REMOTE_ENV_VARS:
                    os.environ.pop(env_key, None)
                sync_trackio_dir(storage_dir)
                try:
                    import trackio
                except ImportError as exc:
                    raise ImportError(
                        "Trackio telemetry requires 'trackio>=0.47.1'. "
                        "Install it with: pip install 'trackio>=0.47.1' (or uv sync).",
                    ) from exc

                sync_trackio_dir(storage_dir)
                clean_cfg = None
                if config is not None:
                    clean_cfg = {str(k): v for k, v in config.items() if not str(k).startswith("_")}
                self._run = trackio.init(
                    project=self.project,
                    name=self.run_name,
                    config=clean_cfg,
                    resume="allow",
                    space_id=None,
                    bucket_id=None,
                    server_url=None,
                    dataset_id=None,
                    webhook_url=None,
                    embed=False,
                    auto_log_gpu=False,
                    auto_log_cpu=False,
                )
            except BaseException:
                self._closed = True
                self._restore_env_and_dirs()
                raise

    def _restore_env_and_dirs(self) -> None:
        """Restore ``os.environ`` keys and loaded ``trackio.*`` module directory constants."""
        for key, prev_val in self._prev_env.items():
            if prev_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev_val
        restore_dir: Path | None = None
        if self._prev_trackio_dir is not None:
            restore_dir = Path(self._prev_trackio_dir)
        elif self._prev_env.get("TRACKIO_DIR"):
            restore_dir = Path(self._prev_env["TRACKIO_DIR"]).resolve()
        else:
            tu = sys.modules.get("trackio.utils")
            if tu is not None and hasattr(tu, "_get_trackio_dir"):
                restore_dir = Path(tu._get_trackio_dir())
        if restore_dir is not None:
            _set_trackio_module_dirs(restore_dir)

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Log a batch of scalar metrics to the local Trackio SQLite database."""
        if not self._is_primary or self._closed or not metrics:
            return
        payload = {str(k): _to_scalar(v) for k, v in metrics.items()}
        try:
            import trackio

            trackio.log(payload, step=int(step) if step is not None else None)
        except Exception as exc:
            logger.warning("Trackio log failed (continuing training): %s", exc)

    def add_scalar(self, tag: str, scalar_value: Any, global_step: int | None = None) -> None:
        """TensorBoard-compatible single-scalar logging helper."""
        self.log({tag: scalar_value}, step=global_step)

    def finish(self) -> None:
        """Flush buffered logs, finalize the local Trackio run, and restore env state."""
        if not self._is_primary or self._closed:
            return
        self._closed = True
        try:
            import trackio

            trackio.finish()
        except Exception as exc:
            logger.warning("Trackio finish failed: %s", exc)
        finally:
            self._restore_env_and_dirs()

    close = finish

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.finish()


def log_eval_summary_trackio(
    metrics: Mapping[str, Any],
    *,
    log_dir: str | Path,
    enabled: bool = False,
    project: str | None = "vmaxfx-eval",
    run_name: str | None = None,
    trackio_dir: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    space_id: str | None = None,
    bucket_id: str | None = None,
    server_url: str | None = None,
    dataset_id: str | None = None,
    webhook_url: str | None = None,
) -> dict[str, float | int] | None:
    """Log one batched evaluation summary to hardened local-only Trackio.

    When ``enabled=False`` (default), performs zero ``trackio`` imports and zero I/O.
    """
    if not enabled:
        return None

    payload: dict[str, float | int] = {}
    for key, val in metrics.items():
        if val is None:
            continue
        if hasattr(val, "item") and callable(val.item):
            try:
                val = val.item()
            except Exception:
                continue
        if isinstance(val, bool):
            payload[str(key)] = int(val)
        elif isinstance(val, int) or (isinstance(val, float) and np.isfinite(val)):
            payload[str(key)] = val

    with TrackioWriter(
        log_dir=log_dir,
        project=project or "vmaxfx-eval",
        run_name=run_name,
        config=dict(config) if config is not None else None,
        trackio_dir=trackio_dir,
        auto_log_gpu=False,
        auto_log_cpu=False,
        embed=False,
        space_id=space_id,
        bucket_id=bucket_id,
        server_url=server_url,
        dataset_id=dataset_id,
        webhook_url=webhook_url,
    ) as writer:
        if payload:
            writer.log(payload, step=0)
    return payload


def log_metrics(
    num_steps: int | None = None,
    metrics: dict | None = None,
    total_timesteps: int | None = None,
    writer: TrackioWriter | Any = None,
) -> None:
    """Log and print training/evaluation metrics and send them to Trackio.

    Args:
        num_steps: Number of steps.
        metrics: Dictionary of metric names and values.
        total_timesteps: Total timesteps (``None`` indicates evaluation metrics).
        writer: TrackioWriter (or any writer exposing ``log`` or ``add_scalar``).

    """
    if metrics is None:
        metrics = {}
    if total_timesteps is not None:
        logger.info(f"-> Step {num_steps}/{total_timesteps} - {(num_steps / total_timesteps) * 100:.2f}%")
        logger.info(f"-> Data time     : {metrics['runtime/data_time']:.2f}s")
        logger.info(f"-> Training time : {metrics['runtime/training_time']:.2f}s")
        logger.info(f"-> Log time      : {metrics['runtime/log_time']:.2f}s")
        logger.info(f"-> Eval time     : {metrics['runtime/eval_time']:.2f}s")

    payload: dict[str, Any] = {}
    for key, value in metrics.items():
        if total_timesteps is None:
            prefix = "evaluation/" if "/" not in key else ""
        else:
            prefix = "metrics/" if "/" not in key else ""
            if "ep_len_mean" in key or "ep_rew_mean" in key:
                prefix = "rollout/"
        payload[f"{prefix}{key}"] = value
        logger.info(f"{key}: {value}")

    if writer is not None and payload:
        if hasattr(writer, "log"):
            writer.log(payload, step=num_steps)
        else:
            for tag, val in payload.items():
                writer.add_scalar(tag, val, num_steps)


def build_config_dicts(
    config: dict,
    *,
    hardware: _hardware.HardwareProfile | None = None,
) -> tuple[dict, dict]:
    """Build separate configuration dictionaries for the environment and runtime.

    Resolves any ``'auto'`` hardware-adaptive entries (``num_envs``,
    ``num_workers``, ``prefetch_size``, ``num_scenario_per_eval``,
    ``num_devices``) while preserving all explicit manual overrides verbatim.

    Args:
        config: The complete training configuration.
        hardware: Optional pre-probed ``HardwareProfile`` (for testing/injection).

    Returns:
        A tuple containing the environment configuration and run configuration.

    """
    resolved = _hardware.resolve_training_config(config, hardware=hardware)
    path_dataset = datasets.get_dataset(resolved["path_dataset"])
    path_dataset_eval = datasets.get_dataset(resolved["path_dataset_eval"])

    sdc_paths_from_data = not resolved["waymo_dataset"]

    env_config = {
        "path_dataset": path_dataset,
        "path_dataset_eval": path_dataset_eval,
        "sdc_paths_from_data": sdc_paths_from_data,
        "termination_keys": resolved["termination_keys"],
        "max_num_objects": resolved["max_num_objects"],
        "reward_type": resolved["reward_type"],
        "reward_config": resolved["reward_config"],
        "observation_type": resolved["observation_type"],
        "observation_config": resolved["observation_config"],
        "num_envs": resolved["num_envs"],
        "num_episode_per_epoch": resolved["num_episode_per_epoch"],
        "num_scenario_per_eval": resolved["num_scenario_per_eval"],
        "num_workers": resolved["num_workers"],
        "prefetch_size": resolved["prefetch_size"],
        "distributed": resolved["distributed"],
        "seed": resolved["seed"],
    }

    network_config = dict(resolved["network"])
    if network_config["encoder"]["type"] != "none":
        network_config["unflatten_config"] = resolved["observation_config"]

    algorithm_cfg = dict(resolved["algorithm"])
    algorithm_cfg.pop("network", None)

    if "value" in network_config and network_config["value"]["layer_sizes"] is None:
        del network_config["value"]

    run_config = {
        "total_timesteps": resolved["total_timesteps"],
        "scenario_length": resolved["scenario_length"],
        "log_freq": resolved["log_freq"],
        "save_freq": resolved["save_freq"],
        "num_envs": resolved["num_envs"],
        "num_episode_per_epoch": resolved["num_episode_per_epoch"],
        "num_scenario_per_eval": resolved["num_scenario_per_eval"],
        "seed": resolved["seed"],
        "eval_freq": resolved["eval_freq"],
        **algorithm_cfg,
        "network_config": network_config,
    }
    del run_config["name"]

    return env_config, run_config


def print_hyperparameters(args: dict) -> None:
    """Print hyperparameters in a structured and readable format.

    Args:
        args: Dictionary of hyperparameters.

    """
    print(" Experiment Summary ".center(40, "="))
    print(f"- Algorithm          : {args['algorithm']['name']}")
    print(f"- Observation Type   : {args['observation_type']}")
    print(f"- Dataset Path       : {args['path_dataset']}")
    print(f"- Total Timesteps    : {args['total_timesteps']}")


def get_and_print_device_info() -> int:
    """Display and return the count of local JAX devices."""
    n_devices = jax.local_device_count()
    print(" Devices ".center(40, "="))
    print(f"- Backend: {jax.default_backend()}")
    print(f"- Devices: {n_devices} -> {jax.local_devices()}")
    return n_devices


def _normalize_tensor_leaf(key: str, value: Any) -> jax.Array | np.ndarray:
    if isinstance(value, jax.Array):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype("O"):
            raise ValueError(f"Safetensors does not support dtype=object arrays (key={key!r}).")
        return np.ascontiguousarray(value) if not value.flags["C_CONTIGUOUS"] else value
    if isinstance(value, np.generic):
        arr = np.asarray(value)
        if arr.dtype == np.dtype("O"):
            raise ValueError(f"Safetensors does not support dtype=object arrays (key={key!r}).")
        return arr
    raise TypeError(f"Unsupported non-tensor leaf at {key!r} (type={type(value).__name__}).")


def _flatten_mapping_into(
    mapping: Mapping[str, Any],
    prefix: str,
    flat_tensors: dict[str, Any],
    scalars: dict[str, Any],
    *,
    allow_scalars: bool,
) -> None:
    for sub_key, leaf in flatten_dict(mapping, sep="/").items():
        full_key = f"{prefix}/{sub_key}" if prefix else sub_key
        if isinstance(leaf, (jax.Array, np.ndarray, np.generic)):
            flat_tensors[full_key] = _normalize_tensor_leaf(full_key, leaf)
        elif allow_scalars and isinstance(leaf, (bool, int, float, str, type(None))):
            scalars[full_key] = leaf
        else:
            raise TypeError(
                f"Unsupported non-tensor leaf at {full_key!r} (type={type(leaf).__name__}); "
                "pickle serialization has been removed.",
            )


def _serialize_params_to_safetensors(
    params: Any,
    extra_metadata: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    flat_tensors: dict[str, Any] = {}
    scalars: dict[str, Any] = {}
    meta: dict[str, str] = {"format": _SAFETENSORS_FORMAT_VERSION}

    if dataclasses.is_dataclass(params) and not isinstance(params, type):
        fields = [f.name for f in dataclasses.fields(params)]
        none_fields: list[str] = []
        meta["params_cls"] = type(params).__name__
        meta["fields"] = json.dumps(fields)
        for field_name in fields:
            field_val = getattr(params, field_name)
            if field_val is None:
                none_fields.append(field_name)
            elif isinstance(field_val, Mapping):
                _flatten_mapping_into(field_val, field_name, flat_tensors, scalars, allow_scalars=False)
            else:
                flat_tensors[field_name] = _normalize_tensor_leaf(field_name, field_val)
        if none_fields:
            meta["none_fields"] = json.dumps(none_fields)
    elif isinstance(params, Mapping):
        meta["params_cls"] = "dict"
        _flatten_mapping_into(params, "", flat_tensors, scalars, allow_scalars=True)
        if scalars:
            meta["scalars"] = json.dumps(scalars)
    else:
        raise TypeError(
            f"Unsupported params container type {type(params).__name__}; expected a Flax dataclass or mapping.",
        )

    if extra_metadata:
        for k, v in extra_metadata.items():
            key_str = str(k)
            if key_str not in _RESERVED_METADATA_KEYS:
                meta[key_str] = str(v)

    return flat_tensors, meta


def save_params(path: str | Path, params: Any, *, metadata: dict[str, str] | None = None) -> None:
    """Serialize and atomically save Flax/JAX model parameters in Safetensors format."""
    out_path = Path(path)
    if out_path.suffix.lower() == ".pkl":
        raise ValueError(
            f"Refusing to write legacy pickle checkpoint {str(out_path)!r}; use a .safetensors path instead.",
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flat_tensors, meta = _serialize_params_to_safetensors(params, extra_metadata=metadata)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp"
    try:
        _flax_save_file(flat_tensors, str(tmp_path), metadata=meta)
        os.replace(tmp_path, out_path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def setup_tracker(
    run_path: str,
    project: str | None = None,
    run_name: str | None = None,
    config: dict[str, Any] | None = None,
    trackio_dir: str | Path | None = None,
    *,
    space_id: str | None = None,
    bucket_id: str | None = None,
    server_url: str | None = None,
    dataset_id: str | None = None,
    webhook_url: str | None = None,
) -> TrackioWriter:
    """Initialize and return a local Trackio experiment tracker."""
    return TrackioWriter(
        log_dir=run_path,
        project=project,
        run_name=run_name,
        config=config,
        trackio_dir=trackio_dir,
        space_id=space_id,
        bucket_id=bucket_id,
        server_url=server_url,
        dataset_id=dataset_id,
        webhook_url=webhook_url,
    )


def setup_tensorboard(run_path: str) -> TrackioWriter:
    """Backward-compatible alias returning a local Trackio tracker."""
    return setup_tracker(run_path)


def str2bool(v) -> bool:
    """Convert a string literal to a boolean."""
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise ArgumentTypeError("Boolean value expected.")
