# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""On-multiple-lanes metric."""

import jax.numpy as jnp
from waymax import datatypes
from waymax.metrics import abstract_metric
from waymax.utils import geometry

from vmax import mode as _mode
from vmax.simulator import constants, operations
from vmax.simulator.metrics import utils


class OnMultipleLanesMetric(abstract_metric.AbstractMetric):
    """Metric to detect if the ego vehicle is on multiple lanes."""

    def compute(self, simulator_state: datatypes.SimulatorState) -> abstract_metric.MetricResult:
        """Compute the on multiple lanes metric."""
        sdc_index = operations.get_index(simulator_state.object_metadata.is_sdc)
        on_multiple_lanes = is_ego_on_multiple_lanes(simulator_state)
        t = simulator_state.timestep
        vx = simulator_state.sim_trajectory.vel_x[sdc_index, t]
        vy = simulator_state.sim_trajectory.vel_y[sdc_index, t]
        ego_speed = jnp.hypot(vx, vy)
        res = self._from_ego_flag(ego_speed, on_multiple_lanes)
        if _mode.is_math_exact():
            has_sdc = jnp.any(simulator_state.object_metadata.is_sdc)
            return abstract_metric.MetricResult.create_and_validate(
                jnp.where(has_sdc, res.value, jnp.float32(0.0)),
                res.valid,
            )
        return res

    def _from_ego_flag(self, ego_speed, on_multiple_lanes) -> abstract_metric.MetricResult:
        value = ego_speed * on_multiple_lanes * constants.TIME_DELTA
        valid = jnp.ones_like(value, dtype=jnp.bool_)
        return abstract_metric.MetricResult.create_and_validate(value.astype(jnp.float32), valid)


def _is_ego_on_multiple_lanes_from_lane_idx(ego_corners, roadgraph_points, nearest_lane_center_idx):
    """Evaluate multi-lane flag from precomputed corners and closest lane center index."""
    corners_distance_to_lane_center = utils.get_corners_distance_to_lane_center(
        None,
        ego_corners,
        roadgraph_points,
        nearest_lane_center_idx,
    )
    return jnp.max(corners_distance_to_lane_center) > utils.LANE_WIDTH / 2 + utils.MARGIN


def is_ego_on_multiple_lanes(state: datatypes.SimulatorState):
    """Check if the ego vehicle is on multiple lanes (SDC-only O(1) bbox corners)."""
    sdc_index = operations.get_index(state.object_metadata.is_sdc)
    t = state.timestep
    sim_traj = state.sim_trajectory
    ego_x = sim_traj.x[sdc_index, t]
    ego_y = sim_traj.y[sdc_index, t]
    ego_z = sim_traj.z[sdc_index, t]
    ego_5dof = jnp.array(
        [ego_x, ego_y, sim_traj.length[sdc_index, t], sim_traj.width[sdc_index, t], sim_traj.yaw[sdc_index, t]],
    )
    ego_xyz = jnp.array([ego_x, ego_y, ego_z])
    ego_corners = geometry.corners_from_bbox(ego_5dof)
    nearest_lane_center_idx = utils.get_closest_lane_center_idx(ego_xyz, state.roadgraph_points)
    return _is_ego_on_multiple_lanes_from_lane_idx(ego_corners, state.roadgraph_points, nearest_lane_center_idx)
