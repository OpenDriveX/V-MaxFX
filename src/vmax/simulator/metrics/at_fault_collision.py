# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Module for the AtFaultCollisionMetric metric."""

import jax
import jax.numpy as jnp
from waymax import datatypes
from waymax.metrics import abstract_metric
from waymax.utils import geometry

from vmax import mode as _mode
from vmax.simulator import operations
from vmax.simulator.metrics import on_multiple_lanes, utils


LANE_WIDTH = 3.0


def _upstream_corner_overlap_one_to_all(box_a: jax.Array, boxes_b: jax.Array) -> jax.Array:
    """O(N) 1-vs-N replica of upstream corner-projection SAT for algo_exact zero-length bumper parity."""
    corners_a = geometry.corners_from_bbox(box_a)  # (4, 2)
    corners_b = geometry.corners_from_bboxes(boxes_b)  # (N, 4, 2)

    def _check_on_axes(yaw: jax.Array, c1: jax.Array, c2: jax.Array) -> jax.Array:
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        normals_t = jnp.stack(
            [jnp.stack([c, -s], axis=-1), jnp.stack([s, c], axis=-1)],
            axis=-2,
        )
        p1 = jnp.matmul(c1, normals_t, precision="float32")
        p2 = jnp.matmul(c2, normals_t, precision="float32")
        dist = jnp.minimum(jnp.max(p1, axis=-2), jnp.max(p2, axis=-2)) - jnp.maximum(
            jnp.min(p1, axis=-2),
            jnp.min(p2, axis=-2),
        )
        return jnp.all(dist > 0, axis=-1)

    ov_ab = _check_on_axes(box_a[4], corners_a[jnp.newaxis, :, :], corners_b)
    ov_ba = _check_on_axes(boxes_b[:, 4], corners_b, corners_a[jnp.newaxis, :, :])
    return ov_ab & ov_ba


class AtFaultCollisionMetric(abstract_metric.AbstractMetric):
    """Compute collisions attributable to the ego vehicle's actions."""

    def compute(self, simulator_state: datatypes.SimulatorState) -> abstract_metric.MetricResult:
        """Compute the at-fault collision metric."""
        return self._compute_with_shared(simulator_state)

    def _compute_with_shared(
        self,
        simulator_state: datatypes.SimulatorState,
        ego_on_multiple_lanes: jax.Array | None = None,
        *,
        precomputed_overlaps: jax.Array | None = None,
        cur_fields: tuple[jax.Array, ...] | None = None,
    ) -> abstract_metric.MetricResult:
        """Compute at-fault collision, optionally reusing precomputed lane flag and OBB overlaps."""
        sdc_index = operations.get_index(simulator_state.object_metadata.is_sdc)
        if cur_fields is not None:
            cur_x, cur_y, cur_vx, cur_vy, cur_l, cur_w, cur_yaw, valid = cur_fields
            traj_5dof = jnp.stack([cur_x, cur_y, cur_l, cur_w, cur_yaw], axis=-1)
            positions = jnp.stack([cur_x, cur_y], axis=-1)
            ego_yaw = cur_yaw[sdc_index]
            ego_length = cur_l[sdc_index]
            ego_width = cur_w[sdc_index]
            stopped_all = (cur_vx * cur_vx + cur_vy * cur_vy) < (5e-2 * 5e-2)
        else:
            current_object_state = datatypes.dynamic_slice(
                simulator_state.sim_trajectory,
                simulator_state.timestep,
                1,
                -1,
            )
            traj_5dof = current_object_state.stack_fields(["x", "y", "length", "width", "yaw"])[..., 0, :]
            positions = current_object_state.xy[:, 0, :]
            ego_yaw = current_object_state.yaw[sdc_index, 0]
            ego_length = current_object_state.length[sdc_index, 0]
            ego_width = current_object_state.width[sdc_index, 0]
            valid = current_object_state.valid[..., 0]
            stopped_all = self._is_vehicle_stopped(current_object_state)

        not_self = jnp.arange(traj_5dof.shape[0]) != sdc_index
        if precomputed_overlaps is not None:
            collisions = precomputed_overlaps & not_self & valid
        else:
            ego_5dof = traj_5dof[sdc_index]
            collisions = geometry.compute_one_to_all_overlaps(ego_5dof, traj_5dof) & not_self & valid

        rear_collisions, front_collisions, lateral_collisions = self._classify_collision_arrays(
            positions,
            ego_yaw,
            ego_length,
            ego_width,
            sdc_index,
            traj_5dof,
            not_self,
        )

        obj_types = simulator_state.object_metadata.object_types
        is_vru = (obj_types == 2) | (obj_types == 3)
        is_vru = is_vru & valid & collisions

        rear_collisions = rear_collisions & collisions
        front_collisions = front_collisions & collisions
        lateral_collisions = lateral_collisions & collisions

        ego_stopped = stopped_all[sdc_index]
        stopped = stopped_all & collisions

        if ego_on_multiple_lanes is None:
            ego_on_multiple_lanes = on_multiple_lanes.is_ego_on_multiple_lanes(simulator_state)

        at_fault = is_vru + stopped + (~ego_stopped) * (front_collisions + lateral_collisions * ego_on_multiple_lanes)

        if _mode.is_math_exact():
            has_sdc = jnp.any(simulator_state.object_metadata.is_sdc)
            value = jnp.where(
                has_sdc,
                jnp.sum(jnp.where(not_self, at_fault, 0).astype(jnp.float32)),
                jnp.float32(0.0),
            )
        else:
            # Preserve exact upstream slice [1:] in algo_exact.
            value = jnp.sum((at_fault[1:]).astype(jnp.float32))
        valid_out = jnp.ones_like(value, dtype=bool)

        return abstract_metric.MetricResult.create_and_validate(value, valid_out)

    def _classify_collision_arrays(
        self,
        positions: jax.Array,
        ego_yaw: jax.Array,
        ego_length: jax.Array,
        ego_width: jax.Array,
        sdc_index: int | jax.Array,
        traj_5dof: jax.Array,
        not_self: jax.Array,
    ):
        """Classify collisions as rear, front, or lateral from pre-sliced current-step arrays."""
        ego_direction = jnp.array([jnp.cos(ego_yaw), jnp.sin(ego_yaw)])

        # Rear collisions, nuPlan definition is behind axle (~0.8 of car length)
        ego_rear_axle = positions[sdc_index] - (ego_length * 0.4) * ego_direction
        rear_collisions = utils.is_agent_behind(ego_rear_axle, ego_yaw, positions)

        # Front collisions, nuPlan definition using ego's front bumper (length = 0)
        ego_front_bumper = positions[sdc_index] + (ego_length * 0.5) * ego_direction
        bumper_5dof = jnp.array([ego_front_bumper[0], ego_front_bumper[1], 0.0, ego_width, ego_yaw])

        if _mode.is_math_exact():
            # Rotation-invariant exact line-segment vs OBB intersection.
            front_collisions = (
                geometry.compute_one_to_all_overlaps(bumper_5dof, traj_5dof, allow_degenerate=True) & not_self
            )
        else:
            # Exact O(N) replica of upstream corner-projection SAT on zero-length bumper.
            front_collisions = _upstream_corner_overlap_one_to_all(bumper_5dof, traj_5dof) & not_self

        # Lateral collisions = remaining
        lateral_collisions = ~(rear_collisions + front_collisions)

        return rear_collisions, front_collisions, lateral_collisions

    def _collides_with_ego(
        self,
        current_traj: datatypes.Trajectory,
        sdc_index: int,
        traj_5dof: jax.Array | None = None,
    ):
        """Determine objects colliding with the ego vehicle (O(N) 1-vs-N SAT)."""
        if traj_5dof is None:
            traj_5dof = current_traj.stack_fields(["x", "y", "length", "width", "yaw"])[..., 0, :]
        ego_5dof = traj_5dof[sdc_index]
        overlaps = geometry.compute_one_to_all_overlaps(ego_5dof, traj_5dof)
        not_self = jnp.arange(traj_5dof.shape[0]) != sdc_index
        valid = current_traj.valid[..., 0]

        collisions = overlaps & not_self & valid
        return collisions, valid

    def _classify_collision(
        self,
        current_traj: datatypes.Trajectory,
        sdc_index: int,
        traj_5dof: jax.Array | None = None,
    ):
        """Classify collisions as rear, front, or lateral (O(N) 1-vs-N SAT)."""
        ego_yaw = current_traj.yaw[sdc_index, 0]
        ego_length = current_traj.length[sdc_index, 0]
        ego_width = current_traj.width[sdc_index, 0]

        positions = current_traj.xy[:, 0, :]
        ego_direction = jnp.array([jnp.cos(ego_yaw), jnp.sin(ego_yaw)])

        # Rear collisions, nuPlan definition is behind axle (~0.8 of car length)
        ego_rear_axle = positions[sdc_index] - (ego_length * 0.4) * ego_direction
        rear_collisions = utils.is_agent_behind(ego_rear_axle, ego_yaw, positions)

        # Front collisions, nuPlan definition using ego's front bumper (length = 0)
        if traj_5dof is None:
            traj_5dof = current_traj.stack_fields(["x", "y", "length", "width", "yaw"])[:, 0, :]
        ego_front_bumper = positions[sdc_index] + (ego_length * 0.5) * ego_direction
        bumper_5dof = jnp.array([ego_front_bumper[0], ego_front_bumper[1], 0.0, ego_width, ego_yaw])

        not_self = jnp.arange(traj_5dof.shape[0]) != sdc_index
        if _mode.is_math_exact():
            # Rotation-invariant exact line-segment vs OBB intersection.
            front_collisions = (
                geometry.compute_one_to_all_overlaps(bumper_5dof, traj_5dof, allow_degenerate=True) & not_self
            )
        else:
            # Exact O(N) replica of upstream corner-projection SAT on zero-length bumper.
            front_collisions = _upstream_corner_overlap_one_to_all(bumper_5dof, traj_5dof) & not_self

        # Lateral collisions = remaining
        lateral_collisions = ~(rear_collisions + front_collisions)

        return rear_collisions, front_collisions, lateral_collisions

    def _is_vehicle_stopped(self, current_traj):
        """Determine if the vehicle is effectively stopped."""
        almost_zero = 5e-2
        vx = current_traj.vel_x[:, 0]
        vy = current_traj.vel_y[:, 0]
        return (vx * vx + vy * vy) < (almost_zero * almost_zero)
