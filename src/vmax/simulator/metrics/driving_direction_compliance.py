# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Module for driving direction compliance metric."""

import jax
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
        t = simulator_state.timestep
        sim_traj = simulator_state.sim_trajectory
        vx = sim_traj.vel_x[sdc_index, t]
        vy = sim_traj.vel_y[sdc_index, t]
        ego_speed = jnp.hypot(vx, vy)
        ego_wrongway = is_ego_driving_into_oncoming_traffic(simulator_state)
        return self._from_ego_wrongway(ego_speed, ego_wrongway)

    def _from_ego_wrongway(self, ego_speed: jax.Array, ego_wrongway: jax.Array) -> abstract_metric.MetricResult:
        value = constants.TIME_DELTA * ego_speed * ego_wrongway
        valid = jnp.ones_like(value)
        return abstract_metric.MetricResult(value=value, valid=valid)


def _argmin_2way(a, b):
    da1, ia1, dm1, im1 = a
    da2, ia2, dm2, im2 = b
    a1_nan = jnp.isnan(da1)
    a2_nan = jnp.isnan(da2)
    take_a2 = (a2_nan & (~a1_nan)) | ((a1_nan & a2_nan) & (ia2 < ia1)) | (da2 < da1) | ((da2 == da1) & (ia2 < ia1))
    m1_nan = jnp.isnan(dm1)
    m2_nan = jnp.isnan(dm2)
    take_m2 = (m2_nan & (~m1_nan)) | ((m1_nan & m2_nan) & (im2 < im1)) | (dm2 < dm1) | ((dm2 == dm1) & (im2 < im1))
    return (
        jnp.where(take_a2, da2, da1),
        jnp.where(take_a2, ia2, ia1),
        jnp.where(take_m2, dm2, dm1),
        jnp.where(take_m2, im2, im1),
    )


def _argmin_2way_canon(a, b):
    """2-way (dist, idx) argmin reducer assuming NaNs were pre-mapped to -inf."""
    da1, ia1, dm1, im1 = a
    da2, ia2, dm2, im2 = b
    take_a2 = (da2 < da1) | ((da2 == da1) & (ia2 < ia1))
    take_m2 = (dm2 < dm1) | ((dm2 == dm1) & (im2 < im1))
    return (
        jnp.where(take_a2, da2, da1),
        jnp.where(take_a2, ia2, ia1),
        jnp.where(take_m2, dm2, dm1),
        jnp.where(take_m2, im2, im1),
    )


def _is_ego_driving_into_oncoming_from_ego(
    ego_corners_xy: jax.Array,
    ego_z: jax.Array,
    ego_yaw: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
) -> jax.Array:
    """Single-pass 2-way fused reduce avoiding (4, P) HBM materialization."""
    ego_dir_x = jnp.cos(ego_yaw)
    ego_dir_y = jnp.sin(ego_yaw)
    is_lane_center = ((roadgraph_points.types == 1) | (roadgraph_points.types == 2)) & roadgraph_points.valid
    dot_ge = (roadgraph_points.dir_x * ego_dir_x + roadgraph_points.dir_y * ego_dir_y) >= 0
    aligned = is_lane_center & dot_ge
    misaligned = is_lane_center & (~dot_ge)

    dx = roadgraph_points.x[None, :] - ego_corners_xy[:, 0:1]
    dy = roadgraph_points.y[None, :] - ego_corners_xy[:, 1:2]
    dz = (roadgraph_points.z[None, :] - ego_z) * 2.0
    sq = dx * dx + dy * dy + dz * dz
    # Pre-map NaN -> -inf so NaN wins identically to jnp.argmin without per-step isnan in reduce.
    neg_inf = jnp.asarray(-jnp.inf, dtype=sq.dtype)
    d_al_raw = jnp.where(aligned[None, :], sq, jnp.inf)
    d_mi_raw = jnp.where(misaligned[None, :], sq, jnp.inf)
    d_al = jnp.where(jnp.isnan(d_al_raw), neg_inf, d_al_raw)
    d_mi = jnp.where(jnp.isnan(d_mi_raw), neg_inf, d_mi_raw)
    idx_grid = jnp.broadcast_to(
        jnp.arange(roadgraph_points.x.shape[0], dtype=jnp.int32)[None, :],
        d_al.shape,
    )

    inf_val = jnp.asarray(jnp.inf, dtype=d_al.dtype)
    max_idx = jnp.int32(jnp.iinfo(jnp.int32).max)
    init = (inf_val, max_idx, inf_val, max_idx)
    _, idx_al, _, idx_mi = jax.lax.reduce((d_al, idx_grid, d_mi, idx_grid), init, _argmin_2way_canon, dimensions=(1,))

    threshold = utils.LANE_WIDTH / 2 + utils.MARGIN

    def _max_lat(idx: jax.Array) -> jax.Array:
        cx = roadgraph_points.x[idx]
        cy = roadgraph_points.y[idx]
        tx = roadgraph_points.dir_x[idx]
        ty = roadgraph_points.dir_y[idx]
        return jnp.max(jnp.abs((ego_corners_xy[:, 0] - cx) * (-ty) + (ego_corners_xy[:, 1] - cy) * tx))

    return (_max_lat(idx_al) > threshold) & (_max_lat(idx_mi) <= threshold)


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
    return _is_ego_driving_into_oncoming_from_ego(ego_corners_xy, ego_z, ego_yaw, state.roadgraph_points)
