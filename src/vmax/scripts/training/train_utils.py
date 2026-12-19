# Copyright 2025 Valeo.


"""Utility functions for training scripts."""

import contextlib
import logging
import os
import pickle
import re
import sys
from argparse import ArgumentTypeError
from datetime import datetime
from pathlib import Path
from typing import Any, Self

import jax

from vmax import hardware as _hardware
from vmax.simulator import datasets


logger = logging.getLogger(__name__)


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
    xla_flags = ""

    if config["debug_flag"]:
        xla_flags += "--xla_gpu_autotune_level=0 "  # SEEDING
    if config["perf_flag"]:
        xla_flags += "--xla_gpu_enable_pipelined_reduce_scatter=true "
        xla_flags += "--xla_gpu_enable_triton_softmax_fusion=true "
        xla_flags += "--xla_gpu_triton_gemm_any=true "

    os.environ["XLA_FLAGS"] = xla_flags

    if config["cache_flag"]:
        cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")
        jax.config.update("jax_compilation_cache_dir", cache_dir)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


def _sanitize_trackio_name(name: str, default: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z._-]+", "_", name).strip("._-")
    return cleaned or default


def _set_trackio_module_dirs(trackio_dir: Path) -> None:
    """Update loaded ``trackio.*`` module directory constants without mutating ``os.environ``."""
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not (mod_name == "trackio" or mod_name.startswith("trackio.")):
            continue
        if hasattr(mod, "TRACKIO_DIR"):
            mod.TRACKIO_DIR = trackio_dir
        if hasattr(mod, "MEDIA_DIR"):
            mod.MEDIA_DIR = trackio_dir / "media"
        if hasattr(mod, "ARTIFACTS_DIR"):
            mod.ARTIFACTS_DIR = trackio_dir / "artifacts"


def _sync_trackio_dir(trackio_dir: Path) -> None:
    """Point Trackio storage strictly at ``trackio_dir`` even if already imported."""
    os.environ["TRACKIO_DIR"] = str(trackio_dir)
    os.environ.setdefault("TRACKIO_LOGBOOK_AUTONOTE", "0")
    os.environ.setdefault("TRACKIO_STORAGE_MODE", "sqlite")
    _set_trackio_module_dirs(trackio_dir)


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
    ) -> None:
        log_path = Path(log_dir).resolve()
        log_path.mkdir(parents=True, exist_ok=True)
        if trackio_dir is not None:
            storage_dir = Path(trackio_dir).resolve()
        elif os.environ.get("TRACKIO_DIR"):
            storage_dir = Path(os.environ["TRACKIO_DIR"]).resolve()
        else:
            storage_dir = log_path / "trackio"
        storage_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(storage_dir, 0o700)

        self.log_dir = str(log_path)
        self.trackio_dir = storage_dir
        self.project = _sanitize_trackio_name(project or log_path.parent.name, "vmax")
        self.run_name = _sanitize_trackio_name(run_name or log_path.name, "run")
        self._is_primary = jax.process_index() == 0
        self._closed = False
        self._run = None
        self._prev_env = {
            k: os.environ.get(k)
            for k in ("TRACKIO_DIR", "TRACKIO_LOGBOOK_AUTONOTE", "TRACKIO_STORAGE_MODE")
        }
        prev_tu = sys.modules.get("trackio.utils")
        self._prev_trackio_dir = getattr(prev_tu, "TRACKIO_DIR", None) if prev_tu is not None else None

        if self._is_primary:
            try:
                _sync_trackio_dir(storage_dir)
                import trackio

                _sync_trackio_dir(storage_dir)
                clean_cfg = None
                if config is not None:
                    clean_cfg = {str(k): v for k, v in config.items() if not str(k).startswith("_")}
                self._run = trackio.init(
                    project=self.project,
                    name=self.run_name,
                    config=clean_cfg,
                    resume="allow",
                    embed=False,
                    auto_log_gpu=auto_log_gpu,
                    auto_log_cpu=auto_log_cpu,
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


def save_params(path: str, params: Any) -> None:
    """Serialize and save model parameters to a specified file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fout:
        fout.write(pickle.dumps(params))


def setup_tracker(
    run_path: str,
    project: str | None = None,
    run_name: str | None = None,
    config: dict[str, Any] | None = None,
    trackio_dir: str | Path | None = None,
) -> TrackioWriter:
    """Initialize and return a local Trackio experiment tracker."""
    return TrackioWriter(
        log_dir=run_path,
        project=project,
        run_name=run_name,
        config=config,
        trackio_dir=trackio_dir,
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
