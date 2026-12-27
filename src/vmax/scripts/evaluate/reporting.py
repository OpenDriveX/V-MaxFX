# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Evaluation reporting, video rendering, and per-episode metric aggregation."""

import functools
import os
from typing import Any

import av
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from PIL import Image

from vmax import mode as _mode
from vmax.simulator import constants, overrides, visualization
from vmax.simulator.metrics.aggregators import nuplan_aggregate_score, vmax_aggregate_score
from vmax.simulator.metrics.collector import _metrics_operands


def write_video(run_path: str, episode_images: list, idx: int, is_noisy: bool = False):
    """Write and save a video with optimized memory handling."""
    if not episode_images:
        return

    # Create path dynamically
    video_path = run_path + "/mp4/" + ("noisy/" if is_noisy else "")
    os.makedirs(video_path, exist_ok=True)

    # Use Pillow + PyAV for lightweight, zero-mediapy MP4 video encoding.
    try:
        output_path = video_path + "eval_" + str(idx) + ".mp4"
        first = np.asarray(episode_images[0], dtype=np.uint8)
        height, width = first.shape[0], first.shape[1]
        # libx264 requires even frame dimensions.
        even_w = width - (width % 2)
        even_h = height - (height % 2)
        with av.open(output_path, mode="w") as container:
            stream = container.add_stream("libx264", rate=10)
            cctx = getattr(stream, "cctx", None) or stream.codec_context
            cctx.width = even_w
            cctx.height = even_h
            cctx.pix_fmt = "yuv420p"
            for img in episode_images:
                arr = np.asarray(img, dtype=np.uint8)
                if arr.ndim == 3 and arr.shape[2] == 4:
                    arr = np.asarray(Image.fromarray(arr).convert("RGB"))
                if arr.shape[0] != even_h or arr.shape[1] != even_w:
                    arr = np.asarray(Image.fromarray(arr).resize((even_w, even_h)))
                frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    except Exception as e:
        print(f"Error writing video: {e}")


def _extract_metric_array(values: list) -> np.ndarray:
    return np.asarray([val.item() if isinstance(val, np.ndarray) else val for val in values], dtype=np.float64)


def _compute_accuracy_only_at_fault(
    metrics: dict,
    termination_keys: tuple[str, ...] | list[str] | None,
) -> float:
    acc_arr = _extract_metric_array(metrics["accuracy"])
    ov_arr = _extract_metric_array(metrics["overlap"])
    afc_arr = _extract_metric_array(metrics["at_fault_collision"])
    acc_ok = np.isfinite(acc_arr) & (acc_arr > 0.0)
    if termination_keys is not None:
        other_term_keys = [tk for tk in termination_keys if tk != "overlap" and metrics.get(tk)]
    else:
        other_term_keys = [
            cand
            for cand in ("offroad", "run_red_light")
            if metrics.get(cand) and not np.any(acc_ok & ~(_extract_metric_array(metrics[cand]) <= 0.0))
        ]
    other_fail = np.zeros_like(acc_arr, dtype=bool)
    for tk in other_term_keys:
        other_fail |= ~(_extract_metric_array(metrics[tk]) <= 0.0)
    afc_fail = ~(afc_arr <= 0.0)
    ov_hit = ~(ov_arr <= 0.0)
    ep_acc_only_af = np.where((acc_ok & ~afc_fail) | (ov_hit & ~afc_fail & ~other_fail), 1.0, 0.0)
    return float(np.mean(ep_acc_only_af))


def write_generator_result(
    save_path: str,
    num_scenarios: int,
    metrics: dict,
    *,
    termination_keys: tuple[str, ...] | list[str] | None = None,
    trackio: bool = False,
    trackio_dir: str | None = None,
    trackio_project: str | None = None,
    trackio_run_name: str | None = None,
    trackio_config: dict[str, Any] | None = None,
):
    """Save evaluation results and metrics (plus optional opt-in local Trackio summary)."""
    # Create DataFrame directly from metrics
    df = pd.DataFrame(metrics)
    df.index.name = "scenario_index"

    # CSV writing
    df.to_csv(save_path + "/evaluation_episodes.csv", index=True)

    # Calculate aggregated metrics.
    metrics_mean = {}
    for key, values in metrics.items():
        if values:
            # Handle both numpy arrays and regular values.
            metrics_mean[key] = np.mean([val.item() if isinstance(val, np.ndarray) else val for val in values])

    # Add derived metrics (computed per episode so multi-vehicle collisions cannot go negative
    # and offroad/other termination failures cannot be masked by non-at-fault overlaps).
    if "accuracy" in metrics_mean and "overlap" in metrics_mean and "at_fault_collision" in metrics_mean:
        metrics_mean["accuracy_only_at_fault"] = _compute_accuracy_only_at_fault(metrics, termination_keys)

    # Format and write results.
    key_width = max((len(key) for key in metrics_mean), default=len("Metric"))
    value_width = 10

    with open(save_path + "/evaluation_results.txt", "w") as txtfile:
        txtfile.write("=" * 50 + "\n")
        txtfile.write(f"Evaluation - {num_scenarios} scenarios :\n")
        txtfile.write("=" * 50 + "\n")
        txtfile.write(f"{'Metric':<{key_width}} {'Value':>{value_width}}\n")
        txtfile.write("-" * (key_width + value_width + 1) + "\n")

        for key, value in metrics_mean.items():
            txtfile.write(f"{key:<{key_width}} {value:>{value_width}.5f}\n")

    if trackio:
        from vmax.scripts.training.train_utils import log_eval_summary_trackio

        summary_payload: dict[str, Any] = {"eval/num_scenarios": int(num_scenarios)}
        for key, value in metrics_mean.items():
            summary_payload[f"eval/{key}"] = value
        cfg = {"num_scenarios": int(num_scenarios), "save_path": str(save_path)}
        if trackio_config:
            cfg.update(trackio_config)
        log_eval_summary_trackio(
            summary_payload,
            log_dir=save_path,
            enabled=True,
            project=trackio_project or "vmaxfx-eval",
            run_name=trackio_run_name,
            trackio_dir=trackio_dir,
            config=cfg,
        )


def plot_scene(env, env_transition, sdc_pov: bool):
    """Generate and return a plot image."""
    if sdc_pov:
        return visualization.plot_input_agent(env_transition.state, env, batch_idx=0)
    else:
        return overrides.plot_simulator_state(env_transition.state, use_log_traj=False, batch_idx=0)


def _process_metric(key, value, operand, batch_index, steps, eval_metrics, batch_metrics):
    """Process a single metric and update the metrics dictionaries."""
    batch_value = value[batch_index][:steps]

    if not isinstance(operand, dict):
        # Apply operand to values directly
        new_value = operand(batch_value)
        if key not in eval_metrics:
            eval_metrics[key] = []
        eval_metrics[key].append(new_value)
        batch_metrics[key] = new_value
    else:
        # Handle nested metrics
        for sub_key, sub_operand in operand.items():
            new_value = sub_operand(batch_value)
            if sub_key not in eval_metrics:
                eval_metrics[sub_key] = []
            eval_metrics[sub_key].append(new_value)
            batch_metrics[sub_key] = new_value

    return eval_metrics, batch_metrics


def _check_episode_success(batch_metrics, term_keys):
    """Determine if an episode was successful based on termination criteria."""
    for key in term_keys:
        if key in batch_metrics:
            val = float(np.sum(batch_metrics[key]))
            if not np.isfinite(val) or val > 0.0:
                return 0
    return 1


_STANDARD_VECTORIZED_KEYS = frozenset(
    {
        "ep_len_mean",
        "ep_rew_mean",
        "log_divergence",
        "offroad",
        "overlap",
        "sdc_off_route",
        "sdc_progression",
        "progress_ratio_nuplan",
        "sdc_wrongway",
        "run_red_light",
        "ttc",
        "at_fault_collision",
        "comfort",
        "speed_limit",
        "on_multiple_lanes",
        "driving_direction_compliance",
    },
)


def _reduce_vectorized_metric(key, arr, mask, b_idx, last_idx, steps_int, batch_cols):
    """Reduce one standard 2D ``(B, T)`` metric array into ``batch_cols``."""
    dt = constants.TIME_DELTA
    if key in ("ep_len_mean", "ep_rew_mean", "sdc_progression"):
        batch_cols[key] = arr[b_idx, last_idx]
        return
    if key in ("log_divergence", "sdc_off_route", "sdc_wrongway"):
        batch_cols[key] = np.where(mask, arr, 0.0).sum(axis=1, dtype=np.float64) / steps_int.astype(np.float64)
        return
    if key in ("offroad", "overlap", "at_fault_collision", "run_red_light"):
        batch_cols[key] = np.where(mask, arr, -np.inf).max(axis=1).astype(arr.dtype)
        return
    if key == "comfort":
        batch_cols[key] = np.where(mask, arr, np.inf).min(axis=1).astype(arr.dtype)
        return
    if key == "progress_ratio_nuplan":
        last = arr[b_idx, last_idx]
        batch_cols["progress_ratio"] = last
        batch_cols["making_progress"] = ((last >= 0.2) & (last <= np.inf)).astype(np.float32)
        return
    if key == "ttc":
        batch_cols["min_ttc"] = np.where(mask, arr, np.inf).min(axis=1).astype(arr.dtype)
        batch_cols["average_ttc"] = np.where(mask, arr, 0.0).sum(axis=1, dtype=np.float64) / steps_int.astype(
            np.float64,
        )
        batch_cols["ttc_within_bound"] = np.all(
            np.where(mask, (arr >= 0.95) & (arr <= np.inf), True),
            axis=1,
        ).astype(np.float32)
        return
    if key == "speed_limit":
        max_ov = np.where(mask, arr, -np.inf).max(axis=1).astype(arr.dtype)
        batch_cols["max_overspeed_m_per_s"] = max_ov
        batch_cols["max_overspeed_km_per_h"] = 3.6 * max_ov.astype(np.float64)
        dur = dt * (steps_int - 1)
        safe_dur = np.where(dur == 0, 1.0, dur)
        s_sum = np.where(mask, arr, 0.0).sum(axis=1, dtype=np.float64)
        raw_score = 1.0 - (dt * s_sum) / (2.23 * safe_dur)
        batch_cols["nuplan_speed_compliance"] = np.where(
            dur == 0,
            1.0,
            np.where(raw_score > 0.0, raw_score, 0.0),
        )
        return
    if key == "on_multiple_lanes":
        batch_cols["distance_on_multiple_lanes"] = np.where(mask, arr, 0.0).sum(axis=1, dtype=np.float64)
        t_spent = dt * np.sum(mask & (arr > 0), axis=1)
        batch_cols["time_on_multiple_lanes"] = t_spent
        ml_lo = 3.4 if _mode.is_math_exact() else 3.0
        batch_cols["multiple_lanes_score"] = 1.0 * (t_spent <= 3.4) + 0.5 * (t_spent > ml_lo) * (t_spent <= 5.7)
        return
    if key == "driving_direction_compliance":
        d_on = np.where(mask, arr, 0.0).sum(axis=1, dtype=np.float64)
        batch_cols["distance_into_oncoming_traffic"] = d_on
        batch_cols["nuplan_driving_direction_compliance"] = 1.0 * (d_on <= 2.0) + 0.5 * (d_on > 2.0) * (d_on <= 6.0)


def _append_episode_metrics_vectorized(steps_1d, eval_metrics, episode_metrics_np, term_keys, batch_size):
    """Vectorized NumPy batch aggregation matching _process_metric and aggregators exactly."""
    steps_int = steps_1d.astype(np.int64)
    first_arr = next(iter(episode_metrics_np.values()))
    max_t = first_arr.shape[1]
    t_idx = np.arange(max_t, dtype=np.int64)[None, :]
    mask = t_idx < steps_int[:, None]
    b_idx = np.arange(batch_size, dtype=np.int64)
    last_idx = np.clip(steps_int - 1, 0, max_t - 1)

    batch_cols = {"episode_length": steps_1d}
    for key, arr in episode_metrics_np.items():
        _reduce_vectorized_metric(key, arr[:batch_size], mask, b_idx, last_idx, steps_int, batch_cols)

    term_fail = np.zeros(batch_size, dtype=bool)
    for tk in term_keys or ():
        if tk in batch_cols:
            term_fail |= ~(batch_cols[tk] <= 0.0)
    batch_cols["accuracy"] = (~term_fail).astype(np.int64)
    batch_cols["nuplan_aggregate_score"] = nuplan_aggregate_score(batch_cols)
    batch_cols["vmax_aggregate_score"] = vmax_aggregate_score(batch_cols)

    for col_key, col_vals in batch_cols.items():
        eval_metrics.setdefault(col_key, []).extend(col_vals.tolist())

    return eval_metrics


@functools.lru_cache(maxsize=32)
def _get_gpu_episode_reducer(orig_keys: tuple[str, ...]):
    """Compile a cached GPU-side 2D->1D episode metric reducer (64x less D2H traffic)."""

    @jax.jit
    def _reduce_on_device(steps_done: jax.Array, arrs: tuple[jax.Array, ...]):
        steps_1d = steps_done[:, 0] if steps_done.ndim >= 2 else steps_done
        steps_i32 = steps_1d.astype(jnp.int32)
        max_t = arrs[0].shape[1]
        t_idx = jnp.arange(max_t, dtype=jnp.int32)[None, :]
        mask = t_idx < steps_i32[:, None]
        b_idx = jnp.arange(steps_i32.shape[0], dtype=jnp.int32)
        last_idx = jnp.clip(steps_i32 - 1, 0, max_t - 1)
        reduced: list[jax.Array] = []
        for key, arr in zip(orig_keys, arrs, strict=True):
            zero = jnp.zeros((), dtype=arr.dtype)
            pos_inf = jnp.asarray(jnp.inf, dtype=arr.dtype)
            neg_inf = jnp.asarray(-jnp.inf, dtype=arr.dtype)
            if key in ("ep_len_mean", "ep_rew_mean", "sdc_progression", "progress_ratio_nuplan"):
                reduced.append(arr[b_idx, last_idx])
            elif key in ("log_divergence", "sdc_off_route", "sdc_wrongway", "driving_direction_compliance"):
                reduced.append(jnp.where(mask, arr, zero).sum(axis=1, dtype=arr.dtype))
            elif key in ("offroad", "overlap", "at_fault_collision", "run_red_light"):
                reduced.append(jnp.where(mask, arr, neg_inf).max(axis=1))
            elif key == "comfort":
                reduced.append(jnp.where(mask, arr, pos_inf).min(axis=1))
            elif key == "ttc":
                reduced.append(jnp.where(mask, arr, pos_inf).min(axis=1))
                reduced.append(jnp.where(mask, arr, zero).sum(axis=1, dtype=arr.dtype))
                reduced.append(
                    jnp.all(jnp.where(mask, (arr >= 0.95) & (arr <= pos_inf), True), axis=1).astype(arr.dtype),
                )
            elif key == "speed_limit":
                reduced.append(jnp.where(mask, arr, neg_inf).max(axis=1))
                reduced.append(jnp.where(mask, arr, zero).sum(axis=1, dtype=arr.dtype))
            elif key == "on_multiple_lanes":
                reduced.append(jnp.where(mask, arr, zero).sum(axis=1, dtype=arr.dtype))
                reduced.append(jnp.sum(mask & (arr > 0), axis=1, dtype=jnp.int32).astype(arr.dtype))
        return steps_1d, jnp.stack(reduced, axis=0)

    return _reduce_on_device


def _can_reduce_on_gpu(
    steps_done: Any,
    episode_metrics: dict[str, Any],
    orig_keys: tuple[str, ...],
    batch_size: int,
) -> bool:
    if (
        batch_size <= 0
        or not orig_keys
        or not isinstance(steps_done, jax.Array)
        or isinstance(steps_done, jax.core.Tracer)
        or steps_done.ndim not in (1, 2)
        or steps_done.shape[0] < batch_size
        or (steps_done.ndim == 2 and steps_done.shape[1] < 1)
    ):
        return False
    if any(k not in _STANDARD_VECTORIZED_KEYS for k in orig_keys):
        return False
    try:
        devs = steps_done.devices()
        if not devs or next(iter(devs)).platform != "gpu":
            return False
    except Exception:
        return False
    first = episode_metrics[orig_keys[0]]
    if (
        not isinstance(first, jax.Array)
        or isinstance(first, jax.core.Tracer)
        or first.ndim != 2
        or first.shape[0] < batch_size
        or first.shape[1] <= 0
        or first.dtype not in (jnp.float32, jnp.float64)
    ):
        return False
    max_t = first.shape[1]
    if max_t > (1 << 23):
        return False
    return all(
        isinstance(episode_metrics[k], jax.Array)
        and not isinstance(episode_metrics[k], jax.core.Tracer)
        and episode_metrics[k].ndim == 2
        and episode_metrics[k].shape == (first.shape[0], max_t)
        and episode_metrics[k].dtype == first.dtype
        for k in orig_keys
    )


def _consume_gpu_reduced_key(
    key: str,
    reduced_host: np.ndarray,
    pos: int,
    steps_int: np.ndarray,
    batch_size: int,
    batch_cols: dict[str, np.ndarray],
) -> int:
    dt = constants.TIME_DELTA
    if key in (
        "ep_len_mean",
        "ep_rew_mean",
        "sdc_progression",
        "offroad",
        "overlap",
        "at_fault_collision",
        "run_red_light",
        "comfort",
    ):
        batch_cols[key] = reduced_host[pos, :batch_size]
        return pos + 1
    if key in ("log_divergence", "sdc_off_route", "sdc_wrongway"):
        s_val = reduced_host[pos, :batch_size]
        batch_cols[key] = s_val / steps_int.astype(s_val.dtype)
        return pos + 1
    if key == "progress_ratio_nuplan":
        last = reduced_host[pos, :batch_size]
        batch_cols["progress_ratio"] = last
        batch_cols["making_progress"] = ((last >= 0.2) & (last <= np.inf)).astype(np.float32)
        return pos + 1
    if key == "ttc":
        min_ttc = reduced_host[pos, :batch_size]
        sum_ttc = reduced_host[pos + 1, :batch_size]
        in_bnd = reduced_host[pos + 2, :batch_size]
        batch_cols["min_ttc"] = min_ttc
        batch_cols["average_ttc"] = sum_ttc / steps_int.astype(sum_ttc.dtype)
        batch_cols["ttc_within_bound"] = in_bnd.astype(np.float32)
        return pos + 3
    if key == "speed_limit":
        max_ov = reduced_host[pos, :batch_size]
        s_sum = reduced_host[pos + 1, :batch_size]
        batch_cols["max_overspeed_m_per_s"] = max_ov
        batch_cols["max_overspeed_km_per_h"] = 3.6 * max_ov.astype(np.float64)
        dur = dt * (steps_int - 1)
        safe_dur = np.where(dur == 0, 1.0, dur)
        raw_score = 1.0 - (dt * s_sum) / (2.23 * safe_dur)
        batch_cols["nuplan_speed_compliance"] = np.where(dur == 0, 1.0, np.where(raw_score > 0.0, raw_score, 0.0))
        return pos + 2
    if key == "on_multiple_lanes":
        dist_ml = reduced_host[pos, :batch_size]
        cnt_ml = reduced_host[pos + 1, :batch_size].astype(np.int64)
        t_spent = dt * cnt_ml
        batch_cols["distance_on_multiple_lanes"] = dist_ml
        batch_cols["time_on_multiple_lanes"] = t_spent
        ml_lo = 3.4 if _mode.is_math_exact() else 3.0
        batch_cols["multiple_lanes_score"] = 1.0 * (t_spent <= 3.4) + 0.5 * (t_spent > ml_lo) * (t_spent <= 5.7)
        return pos + 2
    if key == "driving_direction_compliance":
        d_on = reduced_host[pos, :batch_size]
        batch_cols["distance_into_oncoming_traffic"] = d_on
        batch_cols["nuplan_driving_direction_compliance"] = (
            1.0 * (d_on <= 2.0) + 0.5 * (d_on > 2.0) * (d_on <= 6.0)
        )
        return pos + 1
    return pos


def _finalize_gpu_reduced_metrics(
    steps_1d: np.ndarray,
    reduced_host: np.ndarray,
    orig_keys: tuple[str, ...],
    eval_metrics: dict,
    term_keys,
    batch_size: int,
):
    """Finish trivial 1D float64 derived scores on CPU from GPU-reduced episode scalars."""
    steps_sub = np.asarray(steps_1d)[:batch_size]
    steps_int = steps_sub.astype(np.int64)
    reduced_arr = np.asarray(reduced_host)
    batch_cols: dict[str, np.ndarray] = {"episode_length": steps_sub}
    pos = 0
    for key in orig_keys:
        pos = _consume_gpu_reduced_key(key, reduced_arr, pos, steps_int, batch_size, batch_cols)

    term_fail = np.zeros(batch_size, dtype=bool)
    for tk in term_keys or ():
        if tk in batch_cols:
            term_fail |= ~(batch_cols[tk] <= 0.0)
    batch_cols["accuracy"] = (~term_fail).astype(np.int64)
    batch_cols["nuplan_aggregate_score"] = nuplan_aggregate_score(batch_cols)
    batch_cols["vmax_aggregate_score"] = vmax_aggregate_score(batch_cols)

    for col_key, col_vals in batch_cols.items():
        eval_metrics.setdefault(col_key, []).extend(col_vals.tolist())
    return eval_metrics


def append_episode_metrics(steps_done, eval_metrics, episode_metrics, term_keys, batch_size):
    """Aggregate episode metrics with GPU-side 2D->1D reduction (or vectorized NumPy on CPU)."""
    orig_keys = tuple(episode_metrics.keys())
    if _can_reduce_on_gpu(steps_done, episode_metrics, orig_keys, batch_size):
        max_t = int(episode_metrics[orig_keys[0]].shape[1])
        reducer = _get_gpu_episode_reducer(orig_keys)
        steps_dev, reduced_dev = reducer(steps_done, tuple(episode_metrics[k] for k in orig_keys))
        steps_host, reduced_host = jax.device_get((steps_dev, reduced_dev))
        steps_sub = np.asarray(steps_host)[:batch_size]
        if bool(np.all(steps_sub > 0)) and int(np.max(steps_sub)) <= max_t:
            return _finalize_gpu_reduced_metrics(
                steps_sub, reduced_host, orig_keys, eval_metrics, term_keys, batch_size,
            )

    if isinstance(steps_done, np.ndarray) and all(isinstance(episode_metrics[k], np.ndarray) for k in orig_keys):
        steps_np = steps_done
        metrics_np = {k: episode_metrics[k] for k in orig_keys}
    else:
        steps_host, metrics_host = jax.device_get((steps_done, episode_metrics))
        steps_np = np.asarray(steps_host)
        metrics_np = {k: np.asarray(metrics_host[k]) for k in orig_keys}

    if batch_size > 0 and metrics_np:
        steps_1d = steps_np[:batch_size, 0] if steps_np.ndim >= 2 else steps_np[:batch_size]
        can_vectorize = (
            bool(np.all(steps_1d > 0))
            and all(k in _STANDARD_VECTORIZED_KEYS for k in metrics_np)
            and all(
                v.ndim == 2 and v.shape[0] >= batch_size and v.dtype in (np.float32, np.float64)
                for v in metrics_np.values()
            )
            and len({v.shape[1] for v in metrics_np.values()}) == 1
            and int(np.max(steps_1d)) <= next(iter(metrics_np.values())).shape[1]
        )
        if can_vectorize:
            return _append_episode_metrics_vectorized(steps_1d, eval_metrics, metrics_np, term_keys, batch_size)

    # Fallback for custom metric keys or non-standard shapes (still host-only NumPy).
    for idx in range(batch_size):
        batch_metrics = {}
        steps = steps_np[idx][0] if steps_np.ndim >= 2 else steps_np[idx]

        eval_metrics["episode_length"].append(steps)
        batch_metrics["episode_length"] = steps

        for key, value in metrics_np.items():
            operand = _metrics_operands[key]
            eval_metrics, batch_metrics = _process_metric(
                key,
                value,
                operand,
                idx,
                steps,
                eval_metrics,
                batch_metrics,
            )

        accuracy = _check_episode_success(batch_metrics, term_keys)
        eval_metrics["accuracy"].append(accuracy)
        batch_metrics["accuracy"] = accuracy

        if "nuplan_aggregate_score" not in eval_metrics:
            eval_metrics["nuplan_aggregate_score"] = []
        eval_metrics["nuplan_aggregate_score"].append(nuplan_aggregate_score(batch_metrics))

        if "vmax_aggregate_score" not in eval_metrics:
            eval_metrics["vmax_aggregate_score"] = []
        eval_metrics["vmax_aggregate_score"].append(vmax_aggregate_score(batch_metrics))

    return eval_metrics
