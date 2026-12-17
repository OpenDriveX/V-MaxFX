# Copyright 2025 Valeo.


"""Module for added metrics in the simulator."""

from typing import Any

import jax
import jax.numpy as jnp
from waymax import datatypes
from waymax import env as waymax_env
from waymax.metrics import abstract_metric
from waymax.metrics import metric_factory as _wm_metric_factory
from waymax.metrics import roadgraph as _wm_rg_metrics
from waymax.metrics import route as _wm_route_metrics
from waymax.utils import geometry

from vmax import mode as _mode
from vmax.simulator import constants, operations
from vmax.simulator.metrics import comfort as _comfort_mod
from vmax.simulator.metrics import driving_direction_compliance as _ddc_mod
from vmax.simulator.metrics import on_multiple_lanes as _oml_mod
from vmax.simulator.metrics import utils as _metric_utils

from .at_fault_collision import AtFaultCollisionMetric
from .collector import collect
from .comfort import ComfortMetric
from .driving_direction_compliance import DrivingDirectionComplianceMetric
from .on_multiple_lanes import OnMultipleLanesMetric
from .progress_ratio import ProgressRatioMetric
from .red_light import RunRedLightMetric, get_id_red_for_sdc
from .route import OffRouteMetric
from .speed_limit import SpeedLimitViolationMetric, infer_speed_limit_from_simulator_state
from .ttc import TimeToCollisionMetric


__all__ = [
    "AtFaultCollisionMetric",
    "ComfortMetric",
    "DesiredSpeedMetric",
    "DrivingDirectionComplianceMetric",
    "FollowLaneMetric",
    "OffRouteMetric",
    "OnMultipleLanesMetric",
    "ProgressRatioMetric",
    "RunRedLightMetric",
    "SpeedLimitViolationMetric",
    "TimeToCollisionMetric",
    "collect",
    "compute_distance_lane_to_follow",
    "desired_speed_constant_ttc",
    "get_id_red_for_sdc",
    "infer_speed_limit_from_simulator_state",
]

_VMAX_METRICS_REGISTRY: dict[str, abstract_metric.AbstractMetric] = {
    "run_red_light": RunRedLightMetric(),
    "ttc": TimeToCollisionMetric(),
    "at_fault_collision": AtFaultCollisionMetric(),
    "comfort": ComfortMetric(),
    "speed_limit": SpeedLimitViolationMetric(),
    "on_multiple_lanes": OnMultipleLanesMetric(),
    "driving_direction_compliance": DrivingDirectionComplianceMetric(),
    "progress_ratio_nuplan": ProgressRatioMetric(),
}

_SHARED_VMAX_CLASSES = {
    "speed_limit": SpeedLimitViolationMetric,
    "on_multiple_lanes": OnMultipleLanesMetric,
    "at_fault_collision": AtFaultCollisionMetric,
    "driving_direction_compliance": DrivingDirectionComplianceMetric,
    "comfort": ComfortMetric,
}


def _unwrap_planning_env(env: Any) -> waymax_env.PlanningAgentEnvironment | None:
    from vmax.simulator.wrappers.base import Wrapper

    cur = env
    while hasattr(cur, "env"):
        if not (isinstance(cur, Wrapper) and type(cur).metrics is Wrapper.metrics):
            return None
        cur = cur.env
    if (
        isinstance(cur, waymax_env.PlanningAgentEnvironment)
        and type(cur).metrics is waymax_env.PlanningAgentEnvironment.metrics
        and hasattr(cur, "config")
        and hasattr(cur, "_compute_metrics_impl")
    ):
        return cur
    return None


def _partition_shared_metrics(
    metrics_to_run: tuple[str, ...],
) -> tuple[dict[str, abstract_metric.AbstractMetric], list[str]]:
    shared_objs: dict[str, abstract_metric.AbstractMetric] = {}
    other_names: list[str] = []
    for name in metrics_to_run:
        expected_cls = _SHARED_VMAX_CLASSES.get(name)
        if expected_cls is not None:
            reg_obj = _wm_metric_factory._METRICS_REGISTRY.get(name)
            if isinstance(reg_obj, expected_cls):
                shared_objs[name] = reg_obj
                continue
        other_names.append(name)
    return shared_objs, other_names


def _eval_shared_lane_and_comfort_metrics(
    state: datatypes.SimulatorState,
    shared_objs: dict[str, abstract_metric.AbstractMetric],
    *,
    need_comfort_reward: bool,
) -> tuple[dict[str, abstract_metric.MetricResult], dict[str, jax.Array]]:
    metric_dict: dict[str, abstract_metric.MetricResult] = {}
    extras: dict[str, jax.Array] = {}

    sdc_index = operations.get_index(state.object_metadata.is_sdc)
    t = state.timestep
    sim_traj = state.sim_trajectory
    ego_x = sim_traj.x[sdc_index, t]
    ego_y = sim_traj.y[sdc_index, t]
    ego_z = sim_traj.z[sdc_index, t]
    ego_yaw = sim_traj.yaw[sdc_index, t]
    ego_speed = jnp.hypot(sim_traj.vel_x[sdc_index, t], sim_traj.vel_y[sdc_index, t])

    ego_corners_xy = None
    if any(k in shared_objs for k in ("on_multiple_lanes", "at_fault_collision", "driving_direction_compliance")):
        ego_5dof = jnp.array(
            [ego_x, ego_y, sim_traj.length[sdc_index, t], sim_traj.width[sdc_index, t], ego_yaw],
        )
        ego_corners_xy = geometry.corners_from_bbox(ego_5dof)

    nearest_lane_idx = None
    if any(k in shared_objs for k in ("speed_limit", "on_multiple_lanes", "at_fault_collision")):
        ego_xyz = jnp.array([ego_x, ego_y, ego_z])
        nearest_lane_idx = _metric_utils.get_closest_lane_center_idx(ego_xyz, state.roadgraph_points)

    ego_on_ml = None
    if "on_multiple_lanes" in shared_objs or "at_fault_collision" in shared_objs:
        ego_on_ml = _oml_mod._is_ego_on_multiple_lanes_from_lane_idx(
            ego_corners_xy,
            state.roadgraph_points,
            nearest_lane_idx,
        )

    if "speed_limit" in shared_objs:
        metric_dict["speed_limit"] = shared_objs["speed_limit"]._compute_with_lane_idx(
            state,
            ego_speed,
            nearest_lane_idx,
        )
    if "on_multiple_lanes" in shared_objs:
        metric_dict["on_multiple_lanes"] = shared_objs["on_multiple_lanes"]._from_ego_flag(ego_speed, ego_on_ml)
    if "at_fault_collision" in shared_objs:
        metric_dict["at_fault_collision"] = shared_objs["at_fault_collision"]._compute_with_shared(
            state,
            ego_on_multiple_lanes=ego_on_ml,
        )
    if "driving_direction_compliance" in shared_objs:
        ego_wrongway = _ddc_mod._is_ego_driving_into_oncoming_from_ego(
            ego_corners_xy,
            ego_z,
            ego_yaw,
            state.roadgraph_points,
        )
        metric_dict["driving_direction_compliance"] = shared_objs["driving_direction_compliance"]._from_ego_wrongway(
            ego_speed,
            ego_wrongway,
        )
    if "comfort" in shared_objs:
        sdc_past = _comfort_mod._extract_sdc_past_traj(state)
        kin = _comfort_mod._compute_comfort_kinematics(sdc_past, constants.TIME_DELTA)
        comfort_valid = jnp.all(sdc_past.valid)
        comfort_obj = shared_objs["comfort"]
        metric_dict["comfort"] = comfort_obj._metric_from_kinematics(kin, comfort_valid)
        if need_comfort_reward:
            extras["comfort_reward"] = comfort_obj._reward_from_kinematics(kin, comfort_valid).value

    return metric_dict, extras


def _eval_shared_route_metrics_with_prev(
    state: datatypes.SimulatorState,
    route_names: list[str],
) -> tuple[dict[str, abstract_metric.MetricResult], jax.Array]:
    """Computes active default Waymax route metrics + prev_progression in ONE sdc_paths scan."""
    sdc_paths = state.sdc_paths
    is_sdc = state.object_metadata.is_sdc
    sdc_idx = jnp.argmax(is_sdc, axis=-1)
    has_sdc = jnp.any(is_sdc, axis=-1)

    def _gather_row(arr: jax.Array) -> jax.Array:
        return jnp.where(has_sdc, arr[sdc_idx], jnp.zeros(arr.shape[-1], dtype=arr.dtype))

    sim_t = state.sim_trajectory
    sdc_x_row = _gather_row(sim_t.x)
    sdc_y_row = _gather_row(sim_t.y)
    sdc_v_row = _gather_row(sim_t.valid)
    cur_x, cur_y, cur_v = datatypes.dynamic_slice((sdc_x_row, sdc_y_row, sdc_v_row), state.timestep, 1, axis=-1)
    prev_x, prev_y, prev_v = datatypes.dynamic_slice((sdc_x_row, sdc_y_row, sdc_v_row), state.timestep - 1, 1, axis=-1)
    cur_x, cur_y, cur_v = cur_x[..., 0], cur_y[..., 0], cur_v[..., 0]
    prev_x, prev_y, prev_v = prev_x[..., 0], prev_y[..., 0], prev_v[..., 0]

    q2x = jnp.stack((cur_x, prev_x), axis=0)
    q2y = jnp.stack((cur_y, prev_y), axis=0)
    if _mode.is_math_exact():
        num_paths = sdc_paths.num_paths
        q2x_b = jnp.broadcast_to(q2x[:, jnp.newaxis], (2, num_paths))
        q2y_b = jnp.broadcast_to(q2y[:, jnp.newaxis], (2, num_paths))
        min_sq_2 = geometry._polyline_min_sq_xy(
            q2x_b,
            q2y_b,
            sdc_paths.x[jnp.newaxis, :, :],
            sdc_paths.y[jnp.newaxis, :, :],
            sdc_paths.valid[jnp.newaxis, :, :],
            sdc_paths.ids[jnp.newaxis, :, :],
        )
    else:
        dx = sdc_paths.x[jnp.newaxis, :, :] - q2x[:, jnp.newaxis, jnp.newaxis]
        dy = sdc_paths.y[jnp.newaxis, :, :] - q2y[:, jnp.newaxis, jnp.newaxis]
        min_sq_2 = jnp.min(jnp.where(sdc_paths.valid[jnp.newaxis, :, :], dx * dx + dy * dy, jnp.inf), axis=-1)

    cur_min_sq = min_sq_2[0]
    prev_min_sq = min_sq_2[1]

    log_t = state.log_trajectory
    log_x_row = _gather_row(log_t.x)
    log_y_row = _gather_row(log_t.y)
    start_end_xy = (log_x_row[..., 0], log_y_row[..., 0], log_x_row[..., -1], log_y_row[..., -1])

    out: dict[str, abstract_metric.MetricResult] = {}
    prog_obj = _wm_metric_factory._METRICS_REGISTRY["sdc_progression"]
    for name in route_names:
        if name == "sdc_wrongway":
            out[name] = _wm_metric_factory._METRICS_REGISTRY[name]._compute_from_min_sq(cur_min_sq)
        elif name == "sdc_progression":
            out[name] = prog_obj._compute_from_min_sq(
                state, cur_x, cur_y, cur_v, cur_min_sq, sdc_start_end_xy=start_end_xy,
            )
        elif name == "sdc_off_route":
            out[name] = _wm_metric_factory._METRICS_REGISTRY[name]._compute_from_min_sq(
                sdc_paths, cur_v, cur_min_sq,
            )
    prev_prog = prog_obj._compute_from_min_sq(
        state, prev_x, prev_y, prev_v, prev_min_sq, sdc_start_end_xy=start_end_xy,
    ).value
    return out, prev_prog


def compute_shared_metrics(
    env: Any,
    state: datatypes.SimulatorState,
    *,
    need_comfort_reward: bool = False,
    need_prev_progression: bool = False,
) -> tuple[dict[str, abstract_metric.MetricResult], dict[str, jax.Array]]:
    """Compute environment metrics sharing ego state, lane-center lookup, route scans, and SavGol kinematics.

    Falls back transparently to ``env.metrics(state)`` if the environment is not
    backed by ``PlanningAgentEnvironment`` or custom metric classes override the
    default V-Max metrics.
    """
    base_env = _unwrap_planning_env(env)
    if base_env is None:
        return env.metrics(state), {}

    shared_objs, other_names = _partition_shared_metrics(tuple(base_env.config.metrics.metrics_to_run))
    can_fuse_prev_prog = (
        need_prev_progression
        and state.shape == ()
        and state.sdc_paths is not None
        and "sdc_progression" in other_names
        and isinstance(_wm_metric_factory._METRICS_REGISTRY.get("sdc_progression"), _wm_route_metrics.ProgressionMetric)
    )
    if len(shared_objs) < 2 and not (need_comfort_reward and "comfort" in shared_objs) and not can_fuse_prev_prog:
        return env.metrics(state), {}

    route_names: list[str] = []
    if can_fuse_prev_prog:
        remaining_other: list[str] = []
        for name in other_names:
            reg = _wm_metric_factory._METRICS_REGISTRY.get(name)
            if (
                (name == "sdc_wrongway" and isinstance(reg, _wm_rg_metrics.WrongWayMetric))
                or (name == "sdc_progression" and isinstance(reg, _wm_route_metrics.ProgressionMetric))
                or (name == "sdc_off_route" and isinstance(reg, _wm_route_metrics.OffRouteMetric))
            ):
                route_names.append(name)
            else:
                remaining_other.append(name)
        other_names = remaining_other

    with _mode.precision_mode(_mode.get_precision_mode(base_env.config.precision_mode)):
        metric_dict: dict[str, abstract_metric.MetricResult] = {}
        extras: dict[str, jax.Array] = {}
        if other_names:
            metric_dict.update(base_env._compute_metrics_impl(state, metrics_to_run=other_names))
        if route_names:
            route_dict, prev_prog = _eval_shared_route_metrics_with_prev(state, route_names)
            metric_dict.update(route_dict)
            extras["prev_progression"] = prev_prog
        if shared_objs:
            shared_dict, shared_extras = _eval_shared_lane_and_comfort_metrics(
                state,
                shared_objs,
                need_comfort_reward=need_comfort_reward,
            )
            metric_dict.update(shared_dict)
            extras.update(shared_extras)
        return metric_dict, extras


def get_metrics(metric_name: str) -> abstract_metric.AbstractMetric:
    if metric_name in _VMAX_METRICS_REGISTRY:
        return _VMAX_METRICS_REGISTRY[metric_name]
    else:
        raise ValueError(f"Metric {metric_name} not registered.")
