# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Run red light metric module."""

import jax
from jax import numpy as jnp
from waymax import datatypes
from waymax.metrics import abstract_metric

from vmax import mode as _mode
from vmax.simulator import operations


class RunRedLightMetric(abstract_metric.AbstractMetric):
    """Metric to detect red light violations by the ego vehicle."""

    def compute(self, simulator_state: datatypes.SimulatorState) -> abstract_metric.MetricResult:
        """Compute the red light metric indicating if the ego vehicle has run a red light."""
        value = _has_runned_red_light(simulator_state)
        valid = jnp.ones_like(value, dtype=bool)

        return abstract_metric.MetricResult.create_and_validate(value, valid)


def _has_runned_red_light(state: datatypes.SimulatorState) -> float:
    """Check if the ego vehicle ran a red light at the current time step."""
    sdc_idx = operations.get_index(state.object_metadata.is_sdc)

    idx_selected_path = operations.select_longest_sdc_path_id(state.sdc_paths)
    last_rg_id, current_rg_id = _get_current_and_last_lane_id(state, sdc_idx, idx_selected_path)

    has_changed_lane = last_rg_id != current_rg_id

    time_step = state.timestep
    traf_light = state.log_traffic_light
    tl_state = traf_light.state[:, time_step]
    mask_is_red = (tl_state == 1) | (tl_state == 4) | (tl_state == 7)
    if _mode.is_math_exact():
        mask_is_red = mask_is_red & traf_light.valid[:, time_step]
    is_current_rg_on_closed_line = jnp.any(mask_is_red & (traf_light.lane_ids[:, time_step] == current_rg_id))

    has_runned_rl = jnp.logical_and(has_changed_lane, is_current_rg_on_closed_line).sum() > 0
    if _mode.is_math_exact():
        has_runned_rl = has_runned_rl & jnp.any(state.object_metadata.is_sdc)

    return has_runned_rl.astype(jnp.float32)


def get_id_red_for_sdc(sdc_obs: datatypes.Observation) -> jax.Array:
    """Get the identifier for the red light the ego vehicle is expected to encounter."""
    path_id = operations.select_longest_sdc_path_id(sdc_obs.sdc_paths)
    lane_ids = sdc_obs.sdc_paths.ids[path_id]

    traffic_lights_ids = sdc_obs.traffic_lights.lane_ids[:, 0]
    tl_xy = sdc_obs.traffic_lights.xy[:, 0, :]
    sq_dists = tl_xy[:, 0] ** 2 + tl_xy[:, 1] ** 2
    traffic_lights_ids = traffic_lights_ids[jnp.argsort(sq_dists)]

    mask_traffic_lights_ids = jnp.isin(traffic_lights_ids, lane_ids)
    id_ = traffic_lights_ids[jnp.argmax(mask_traffic_lights_ids)]

    tf = jnp.argwhere(sdc_obs.traffic_lights.lane_ids[:, 0] == id_, size=1).squeeze()

    return jnp.where(jnp.sum(mask_traffic_lights_ids) == 0, -1, tf)


def _closest_rg_id_on_path_arrays(
    path_x: jax.Array,
    path_y: jax.Array,
    path_valid: jax.Array,
    path_ids: jax.Array,
    reference_point: jax.Array,
) -> jax.Array:
    """Return the closest roadgraph point identifier on pre-indexed path arrays."""
    if _mode.is_math_exact():
        # Overflow-free continuous projection onto consecutive valid path segments.
        p0x, p0y = path_x[:-1], path_y[:-1]
        p1x, p1y = path_x[1:], path_y[1:]
        seg_valid = path_valid[:-1] & path_valid[1:]
        vx = p1x - p0x
        vy = p1y - p0y
        seg_len = jnp.hypot(vx, vy)
        pos_len = seg_len > 1e-6
        safe_len = jnp.where(pos_len, seg_len, 1.0)
        ux = vx / safe_len
        uy = vy / safe_len
        t = jnp.clip(
            ((reference_point[0] - p0x) * ux + (reference_point[1] - p0y) * uy) / safe_len,
            0.0,
            1.0,
        )
        t = jnp.where(pos_len, t, 0.0)
        proj_x = p0x + t * vx
        proj_y = p0y + t * vy
        seg_d = jnp.hypot(reference_point[0] - proj_x, reference_point[1] - proj_y)
        seg_d = jnp.where(seg_valid, seg_d, jnp.inf)
        best_seg = jnp.argmin(seg_d)
        use_end = t[best_seg] > 0.5
        seg_id = jnp.where(use_end, path_ids[best_seg + 1], path_ids[best_seg])
        # Fallback to nearest point if no valid segment exists.
        pt_d = jnp.where(
            path_valid,
            jnp.hypot(reference_point[0] - path_x, reference_point[1] - path_y),
            jnp.inf,
        )
        pt_id = path_ids[jnp.argmin(pt_d)]
        has_seg = jnp.any(seg_valid)
        return jnp.where(has_seg, seg_id, pt_id).reshape((1,))

    # algo_exact: squared distance preserves exact argmin without 800 sqrts.
    dx = reference_point[0] - path_x
    dy = reference_point[1] - path_y
    sq_distances = jnp.where(path_valid, dx * dx + dy * dy, jnp.inf)
    top_idx = operations.get_index(-sq_distances)
    closest_rg_id = path_ids[top_idx]
    return closest_rg_id.flatten()


def get_closest_rg_id_on_selected_path(
    state: datatypes.SimulatorState,
    reference_point: jax.Array,
    idx_selected_path: int,
) -> jax.Array:
    """Return the closest roadgraph point identifier on the selected path to a reference point."""
    path_x = state.sdc_paths.x[idx_selected_path]
    path_y = state.sdc_paths.y[idx_selected_path]
    path_valid = state.sdc_paths.valid[idx_selected_path]
    path_ids = state.sdc_paths.ids[idx_selected_path]
    return _closest_rg_id_on_path_arrays(path_x, path_y, path_valid, path_ids, reference_point)


def _closed_line_time_t(state: datatypes.SimulatorState) -> jax.Array:
    """Get IDs of lanes with a current red traffic light at the current time step."""
    time_step = state.timestep
    traf_light = state.log_traffic_light
    tl_state = traf_light.state[:, time_step]
    mask_is_red_light_red = (tl_state == 1) | (tl_state == 4) | (tl_state == 7)
    return jnp.where(mask_is_red_light_red, traf_light.lane_ids[:, time_step], -2)


def get_previous_lane_id_before_closed_line_idx(selected_path: jax.Array, closed_line_ids: jax.Array) -> jax.Array:
    """Fetch the lane identifier preceding a closed lane on the selected path."""
    is_point_id_of_closed_line = jnp.isin(selected_path, closed_line_ids)
    first_idx = jnp.argmax(is_point_id_of_closed_line)

    if _mode.is_math_exact():
        has_closed = is_point_id_of_closed_line[first_idx]
        prev_idx = jnp.maximum(0, first_idx - 1)
        return jnp.where(has_closed, selected_path[prev_idx], jnp.int32(-1))

    idx = jax.lax.cond(
        is_point_id_of_closed_line[first_idx] != 0,
        lambda x: jnp.maximum(0, x - 1),
        lambda x: -1,
        first_idx,
    )
    return selected_path[idx]


def _get_current_and_last_lane_id(
    state: datatypes.SimulatorState,
    sdc_idx: int,
    idx_selected_path: int,
) -> tuple[jax.Array, jax.Array]:
    """Retrieve the current and previous lane identifiers for the ego vehicle in one path slice."""
    sdc_xy_t = _get_front_position_sdc(state.sim_trajectory, sdc_idx, state.timestep)
    sdc_xy_t_minus_1 = _get_front_position_sdc(state.sim_trajectory, sdc_idx, state.timestep - 1)

    path_x = state.sdc_paths.x[idx_selected_path]
    path_y = state.sdc_paths.y[idx_selected_path]
    path_valid = state.sdc_paths.valid[idx_selected_path]
    path_ids = state.sdc_paths.ids[idx_selected_path]

    last_rg_id = _closest_rg_id_on_path_arrays(path_x, path_y, path_valid, path_ids, sdc_xy_t_minus_1)
    current_rg_id = _closest_rg_id_on_path_arrays(path_x, path_y, path_valid, path_ids, sdc_xy_t)

    return last_rg_id, current_rg_id


def _get_front_position_sdc(trajectory: datatypes.Trajectory, sdc_idx: int, timestep: int) -> jax.Array:
    """Get the front-bumper midpoint of the ego vehicle directly in O(1)."""
    cx = trajectory.x[sdc_idx, timestep]
    cy = trajectory.y[sdc_idx, timestep]
    hl = 0.5 * trajectory.length[sdc_idx, timestep]
    yaw = trajectory.yaw[sdc_idx, timestep]
    return jnp.array([cx + hl * jnp.cos(yaw), cy + hl * jnp.sin(yaw)])
