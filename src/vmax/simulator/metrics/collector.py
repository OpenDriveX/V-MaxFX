# Copyright 2025 Valeo.


"""Module to collect and aggregate simulation metrics."""

from functools import partial

import numpy as np

from vmax.simulator.metrics import aggregators


_metrics_operands = {
    "ep_len_mean": aggregators.final,  # cumulative number of steps
    "ep_rew_mean": aggregators.final,  # cumulative reward at each timestep
    # Waymax metrics
    "log_divergence": np.mean,  # average L2 distance from expert log trajectory
    "offroad": np.max,  # 1.0 if offroad then stop as termination
    "overlap": np.max,  # 1.0 if collision then stop as termination
    "sdc_off_route": np.mean,  # average distance to the closest on-route path
    "sdc_progression": aggregators.final,
    "progress_ratio_nuplan": {
        "progress_ratio": aggregators.final,
        "making_progress": partial(aggregators.final_within_bound, min_value=0.2),
    },
    "sdc_wrongway": np.mean,  # average distance for wrong way driving
    # V-Max metrics
    "run_red_light": np.max,  # 1.0 if red light run then terminate
    "ttc": {
        "min_ttc": np.min,
        "average_ttc": np.mean,
        "ttc_within_bound": partial(aggregators.all_within_bound, min_value=0.95),
    },
    "at_fault_collision": np.max,  # 1.0 if collision is at fault
    "comfort": np.min,  # comfort metric value (0 if thresholds violated)
    "speed_limit": {
        "max_overspeed_m_per_s": np.max,
        "max_overspeed_km_per_h": lambda x: 3.6 * np.max(x),
        "nuplan_speed_compliance": aggregators.nuplan_speed_compliance,
    },
    "on_multiple_lanes": {
        "distance_on_multiple_lanes": np.sum,
        "time_on_multiple_lanes": aggregators.time_spent,
        "multiple_lanes_score": aggregators.multiple_lanes_aggregator,
    },
    "driving_direction_compliance": {
        "distance_into_oncoming_traffic": np.sum,
        "nuplan_driving_direction_compliance": aggregators.nuplan_driving_direction_compliance,
    },
}


_NUPLAN_AGG_KEYS = (
    "ttc_within_bound",
    "progress_ratio",
    "nuplan_speed_compliance",
    "comfort",
    "at_fault_collision",
    "offroad",
    "making_progress",
    "nuplan_driving_direction_compliance",
)
_VMAX_AGG_KEYS = (*_NUPLAN_AGG_KEYS, "multiple_lanes_score", "run_red_light")


def collect(metrics: dict, key_metric: str) -> dict:
    """Aggregate the episode metrics from the simulation.

    Args:
        metrics: The simulation metrics.
        key_metric: The key used to split episodes.

    Returns:
        Aggregated metrics per episode.

    """
    steps_arr = np.asarray(metrics[key_metric])
    ref_len = len(steps_arr)
    split_indices = _get_split_indices(steps_arr)
    episode_metrics = {}
    per_episode_values: dict[str, np.ndarray] = {}

    for key, metric in metrics.items():
        arr = np.asarray(metric)
        _key = key.split("/")[-1]
        operand = _metrics_operands.get(_key, np.mean)

        # Do not split training loss/gradient sequences using rollout episode boundaries.
        is_rollout_aligned = (not key.startswith("train/")) and (len(arr) == ref_len)
        if not is_rollout_aligned:
            episode_metrics[key] = float(np.mean(arr)) if arr.size > 0 else float("nan")
            continue

        list_metric = np.split(arr, split_indices)
        non_empty = [l_metric for l_metric in list_metric if len(l_metric) > 0]

        if not isinstance(operand, dict):
            episode_values = np.array([operand(l_metric) for l_metric in non_empty])
            episode_metrics[key] = np.mean(episode_values) if episode_values.size > 0 else np.nan
            per_episode_values[_key] = episode_values
        else:
            for sub_key, sub_operand in operand.items():
                episode_values = np.array([sub_operand(l_metric) for l_metric in non_empty])
                episode_metrics[sub_key] = np.mean(episode_values) if episode_values.size > 0 else np.nan
                per_episode_values[sub_key] = episode_values

    if all(k in per_episode_values for k in _NUPLAN_AGG_KEYS):
        nuplan_ep = aggregators.nuplan_aggregate_score(per_episode_values)
        episode_metrics["nuplan_aggregate_score"] = np.mean(nuplan_ep) if np.size(nuplan_ep) > 0 else np.nan
    if all(k in per_episode_values for k in _VMAX_AGG_KEYS):
        vmax_ep = aggregators.vmax_aggregate_score(per_episode_values)
        episode_metrics["vmax_aggregate_score"] = np.mean(vmax_ep) if np.size(vmax_ep) > 0 else np.nan

    return episode_metrics


def _get_split_indices(steps: np.ndarray) -> np.ndarray:
    """Determine the indices at which to split the metric for each episode.

    Args:
        steps: An array representing the step metric over time.

    Returns:
        An array of indices for splitting episodes.

    """
    steps_arr = np.asarray(steps)
    indices = np.flatnonzero(steps_arr == 1)
    return indices[indices > 0]
