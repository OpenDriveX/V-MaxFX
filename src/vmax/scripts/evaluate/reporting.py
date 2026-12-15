# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Evaluation reporting, video rendering, and per-episode metric aggregation."""

import os

import av
import numpy as np
import pandas as pd
from PIL import Image

from vmax.simulator import overrides, visualization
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


def write_generator_result(save_path: str, num_scenarios: int, metrics: dict):
    """Save evaluation results and metrics."""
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

    # Add derived metrics.
    if "accuracy" in metrics_mean and "overlap" in metrics_mean and "at_fault_collision" in metrics_mean:
        metrics_mean["accuracy_only_at_fault"] = metrics_mean["accuracy"] + (
            metrics_mean["overlap"] - metrics_mean["at_fault_collision"]
        )

    # Format and write results.
    key_width = max(len(key) for key in metrics_mean)
    value_width = 10

    with open(save_path + "/evaluation_results.txt", "w") as txtfile:
        txtfile.write("=" * 50 + "\n")
        txtfile.write(f"Evaluation - {num_scenarios} scenarios :\n")
        txtfile.write("=" * 50 + "\n")
        txtfile.write(f"{'Metric':<{key_width}} {'Value':>{value_width}}\n")
        txtfile.write("-" * (key_width + value_width + 1) + "\n")

        for key, value in metrics_mean.items():
            txtfile.write(f"{key:<{key_width}} {value:>{value_width}.5f}\n")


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
    is_episode_not_finished = 0
    for key in term_keys:
        if key in batch_metrics:
            is_episode_not_finished += np.sum(batch_metrics[key])

    # Return accuracy (1 if successful, 0 otherwise)
    return 1 - (is_episode_not_finished > 0)


def append_episode_metrics(steps_done, eval_metrics, episode_metrics, term_keys, batch_size):
    """Aggregate episode metrics with support for batched data."""
    # Process each item in the batch
    for idx in range(batch_size):
        batch_metrics = {}  # Metrics for current batch item
        steps = steps_done[idx][0]

        eval_metrics["episode_length"].append(steps)
        batch_metrics["episode_length"] = steps

        # Process metric values
        for key, value in episode_metrics.items():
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

        # Calculate episode success for this batch item
        accuracy = _check_episode_success(batch_metrics, term_keys)
        eval_metrics["accuracy"].append(accuracy)
        batch_metrics["accuracy"] = accuracy

        # Calculate and add aggregate scores
        if "nuplan_aggregate_score" not in eval_metrics:
            eval_metrics["nuplan_aggregate_score"] = []
        eval_metrics["nuplan_aggregate_score"].append(nuplan_aggregate_score(batch_metrics))

        if "vmax_aggregate_score" not in eval_metrics:
            eval_metrics["vmax_aggregate_score"] = []
        eval_metrics["vmax_aggregate_score"].append(vmax_aggregate_score(batch_metrics))

    return eval_metrics
