# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Module for driving direction compliance metric."""

import jax.numpy as jnp
from waymax import datatypes
from waymax.metrics import abstract_metric
from waymax.utils import geometry

from vmax.simulator import constants, operations
from vmax.simulator.metrics import utils


class DrivingDirectionComplianceMetric(abstract_metric.AbstractMetric):
    """Indicates if the ego vehicle is driving into oncoming traffic, and if so, what distance was parcoured."""

    def compute(self, simulator_state: datatypes.SimulatorState) -> abstract_metric.MetricResult:
        sdc_index = operations.get_index(simulator_state.object_metadata.is_sdc)
        ego_wrongway = is_ego_driving_into_oncoming_traffic(simulator_state)
        t = simulator_state.timestep
        vx = simulator_state.sim_trajectory.vel_x[sdc_index, t]
        vy = simulator_state.sim_trajectory.vel_y[sdc_index, t]
        ego_speed = jnp.hypot(vx, vy)

        value = constants.TIME_DELTA * ego_speed * ego_wrongway
        valid = jnp.ones_like(value)
        return abstract_metric.MetricResult(value=value, valid=valid)


def is_ego_driving_into_oncoming_traffic(state: datatypes.SimulatorState):
    """Check whether the SDC is driving on an oncoming lane (SDC-only corners)."""
    sdc_index = operations.get_index(state.object_metadata.is_sdc)
    t = state.timestep
    sim_traj = state.sim_trajectory
    ego_yaw = sim_traj.yaw[sdc_index, t]
    ego_z = sim_traj.z[sdc_index, t]
    ego_5dof = jnp.array(
        [
            sim_traj.x[sdc_index, t],
            sim_traj.y[sdc_index, t],
            sim_traj.length[sdc_index, t],
            sim_traj.width[sdc_index, t],
            ego_yaw,
        ],
    )
    ego_corners_xy = geometry.corners_from_bbox(ego_5dof)  # (4, 2)

    roadgraph_points = state.roadgraph_points

    z = jnp.full((4, 1), ego_z, dtype=ego_corners_xy.dtype)
    ego_corners = jnp.concatenate([ego_corners_xy, z], axis=-1)
    squared_distances = utils.get_corners_distance_to_lane_centers(ego_corners, roadgraph_points)

    ego_dir_x = jnp.cos(ego_yaw)
    ego_dir_y = jnp.sin(ego_yaw)
    dot_dir = roadgraph_points.dir_x * ego_dir_x + roadgraph_points.dir_y * ego_dir_y
    aligned_lanes = (dot_dir >= 0) & roadgraph_points.valid

    aligned_distances = jnp.where(aligned_lanes[None, :], squared_distances, jnp.inf)

    closest_aligned_lane_idx = jnp.argmin(aligned_distances, axis=-1)  # (4,)
    selected_lane_centers = roadgraph_points.xy[closest_aligned_lane_idx]  # (4, 2)
    selected_lane_dirs = roadgraph_points.dir_xy[closest_aligned_lane_idx]  # (4, 2)
    selected_lane_normals = jnp.stack([-selected_lane_dirs[..., 1], selected_lane_dirs[..., 0]], axis=-1)

    corners_to_centers = ego_corners_xy - selected_lane_centers
    corners_to_centers = jnp.abs(jnp.sum(corners_to_centers * selected_lane_normals, axis=-1))

    threshold = utils.LANE_WIDTH / 2 + utils.MARGIN
    no_aligned_lanes = jnp.max(corners_to_centers) > threshold

    misaligned_lanes = (~aligned_lanes) & roadgraph_points.valid
    misaligned_distances = jnp.where(misaligned_lanes[None, :], squared_distances, jnp.inf)

    closest_misaligned_lane_idx = jnp.argmin(misaligned_distances, axis=-1)  # (4,)
    selected_lane_centers = roadgraph_points.xy[closest_misaligned_lane_idx]
    selected_lane_dirs = roadgraph_points.dir_xy[closest_misaligned_lane_idx]
    selected_lane_normals = jnp.stack([-selected_lane_dirs[..., 1], selected_lane_dirs[..., 0]], axis=-1)

    corners_to_centers = ego_corners_xy - selected_lane_centers
    corners_to_centers = jnp.abs(jnp.sum(corners_to_centers * selected_lane_normals, axis=-1))

    yes_misaligned_lanes = jnp.max(corners_to_centers) <= threshold

    return no_aligned_lanes & yes_misaligned_lanes
