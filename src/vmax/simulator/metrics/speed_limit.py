# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Speed limit violation metric."""

import jax.numpy as jnp
from waymax import datatypes
from waymax.metrics import abstract_metric

from vmax import mode as _mode
from vmax.simulator import operations
from vmax.simulator.metrics import utils


SPEED_LIMITS_PER_LANE_TYPE = {1: 70.0, 2: 45.0}  # miles per hour


class SpeedLimitViolationMetric(abstract_metric.AbstractMetric):
    """Metric to measure ego vehicle speed limit violation in m/s."""

    def compute(self, simulator_state: datatypes.SimulatorState) -> abstract_metric.MetricResult:
        """Compute the speed limit violation metric."""
        speed_limit = infer_speed_limit_from_simulator_state(simulator_state)
        sdc_index = operations.get_index(simulator_state.object_metadata.is_sdc)
        t = simulator_state.timestep
        vx = simulator_state.sim_trajectory.vel_x[sdc_index, t]
        vy = simulator_state.sim_trajectory.vel_y[sdc_index, t]
        ego_speed = jnp.hypot(vx, vy)
        res = self._from_speed_and_limit(ego_speed, speed_limit)
        if _mode.is_math_exact():
            has_sdc = jnp.any(simulator_state.object_metadata.is_sdc)
            return abstract_metric.MetricResult.create_and_validate(
                jnp.where(has_sdc, res.value, jnp.float32(0.0)),
                res.valid,
            )
        return res

    def _from_speed_and_limit(self, ego_speed, speed_limit) -> abstract_metric.MetricResult:
        value = ego_speed - speed_limit
        value = jnp.where(value > 0, value, 0)
        valid = jnp.ones_like(value, dtype=jnp.bool_)
        return abstract_metric.MetricResult.create_and_validate(jnp.float32(value), valid)

    def _compute_with_lane_idx(
        self,
        simulator_state: datatypes.SimulatorState,
        ego_speed,
        nearest_lane_center_idx,
    ) -> abstract_metric.MetricResult:
        lane_type = simulator_state.roadgraph_points.types[nearest_lane_center_idx]
        speed_limit_mph = jnp.where(lane_type == 1, SPEED_LIMITS_PER_LANE_TYPE[1], SPEED_LIMITS_PER_LANE_TYPE[2])
        speed_limit_roadgraph = speed_limit_mph / 2.237
        speed_limit_expert = infer_speed_limit_from_log_trajectory(simulator_state)
        speed_limit = jnp.where(
            lane_type == 1,
            jnp.maximum(speed_limit_roadgraph, speed_limit_expert),
            jnp.minimum(speed_limit_roadgraph, speed_limit_expert),
        )
        res = self._from_speed_and_limit(ego_speed, speed_limit)
        if _mode.is_math_exact():
            has_sdc = jnp.any(simulator_state.object_metadata.is_sdc)
            return abstract_metric.MetricResult.create_and_validate(
                jnp.where(has_sdc, res.value, jnp.float32(0.0)),
                res.valid,
            )
        return res


def infer_speed_limit_from_simulator_state(state: datatypes.SimulatorState):
    """Infer the speed limit from the simulator state."""
    speed_limit_roadgraph, lane_type = infer_speed_limit_from_roadgraph(state)
    speed_limit_expert = infer_speed_limit_from_log_trajectory(state)

    # Never go more than 45 mph on surface street or less than 70mph on freeway
    return jnp.where(
        lane_type == 1,
        jnp.maximum(speed_limit_roadgraph, speed_limit_expert),
        jnp.minimum(speed_limit_roadgraph, speed_limit_expert),
    )


def infer_speed_limit_from_roadgraph(state: datatypes.SimulatorState):
    """Infer the speed limit based on roadgraph data."""
    sdc_index = operations.get_index(state.object_metadata.is_sdc)
    t = state.timestep
    ego_xyz = jnp.array(
        [
            state.sim_trajectory.x[sdc_index, t],
            state.sim_trajectory.y[sdc_index, t],
            state.sim_trajectory.z[sdc_index, t],
        ],
    )
    roadgraph_points = state.roadgraph_points

    nearest_lane_center_idx = utils.get_closest_lane_center_idx(ego_xyz, roadgraph_points)
    lane_type = roadgraph_points.types[nearest_lane_center_idx]

    speed_limit_mph = jnp.where(lane_type == 1, SPEED_LIMITS_PER_LANE_TYPE[1], SPEED_LIMITS_PER_LANE_TYPE[2])
    return speed_limit_mph / 2.237, lane_type


def infer_speed_limit_from_log_trajectory(state: datatypes.SimulatorState):
    """Infer the speed limit based on the expert (logged) trajectory (SDC-only O(T))."""
    sdc_index = operations.get_index(state.object_metadata.is_sdc)
    vx = state.log_trajectory.vel_x[sdc_index]
    vy = state.log_trajectory.vel_y[sdc_index]
    max_expert_speed = jnp.sqrt(jnp.max(vx * vx + vy * vy))

    speed_limits_mph = jnp.array([25.0, 35.0, 45.0, 70.0], dtype=jnp.float32)
    speed_limits_m_s = speed_limits_mph / 2.237

    # Exact equivalent of jnp.searchsorted(speed_limits_m_s, max_expert_speed), including NaN, without loop kernel.
    speed_limit_idx = jnp.sum(~(speed_limits_m_s >= max_expert_speed))
    if _mode.is_math_exact():
        speed_limit_idx = jnp.minimum(speed_limit_idx, speed_limits_m_s.shape[0] - 1)
    return speed_limits_m_s[speed_limit_idx]
