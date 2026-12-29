# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Comfort metric under nuPlan standards."""

import jax
import jax.numpy as jnp
from waymax import datatypes
from waymax.metrics import abstract_metric

from vmax import mode as _mode
from vmax.simulator import constants, operations
from vmax.simulator.metrics import utils


def _extract_sdc_past_traj(simulator_state: datatypes.SimulatorState) -> datatypes.Trajectory:
    past_traj = datatypes.dynamic_slice(
        simulator_state.sim_trajectory,
        simulator_state.timestep - 9,
        10,
        -1,
    )
    sdc_index = operations.get_index(simulator_state.object_metadata.is_sdc)
    return jax.tree.map(lambda x: x[sdc_index], past_traj)


def _compute_comfort_kinematics(sdc_traj: datatypes.Trajectory, dt: float):
    """Compute all 5 comfort kinematic signals in a single shared pass.

    In ``algo_exact`` mode, reproduces upstream formulas exactly using precomputed
    Savitzky-Golay filter kernels (zero runtime SVD, no redundant velocity/yaw passes).

    In ``math_exact`` mode, uses true body-frame projection of world acceleration
    ``a_lon = dvx*cos(yaw) + dvy*sin(yaw)``, ``a_lat = -dvx*sin(yaw) + dvy*cos(yaw)``
    (properly capturing centripetal acceleration ``v * yaw_rate`` on curves) and
    exact polynomial-boundary Savitzky-Golay derivatives (``mode='interp'``).
    """
    yaw = sdc_traj.yaw
    vx = sdc_traj.vel_x
    vy = sdc_traj.vel_y
    cos_y = jnp.cos(yaw)
    sin_y = jnp.sin(yaw)
    unwrapped_yaw = phase_unwrap(yaw)

    if _mode.is_math_exact():
        dvx = utils.savgol_filter_jax(vx, window_length=5, polyorder=3, deriv=1, delta=dt)
        dvy = utils.savgol_filter_jax(vy, window_length=5, polyorder=3, deriv=1, delta=dt)
        lateral_accel = -sin_y * dvx + cos_y * dvy
        long_accel = cos_y * dvx + sin_y * dvy
        long_vel = cos_y * vx + sin_y * vy
        long_jerk = utils.savgol_filter_jax(long_vel, window_length=5, polyorder=3, deriv=2, delta=dt)
        yaw_rate = utils.savgol_filter_jax(unwrapped_yaw, window_length=5, polyorder=3, deriv=1, delta=dt)
        yaw_accel = utils.savgol_filter_jax(unwrapped_yaw, window_length=5, polyorder=3, deriv=2, delta=dt)
        return lateral_accel, long_accel, long_jerk, yaw_rate, yaw_accel

    lat_vel = -sin_y * vx + cos_y * vy
    long_vel = cos_y * vx + sin_y * vy
    lateral_accel = utils.savgol_filter_jax(lat_vel, window_length=5, polyorder=2, deriv=1, delta=dt)
    long_accel = utils.savgol_filter_jax(long_vel, window_length=5, polyorder=2, deriv=1, delta=dt)
    long_jerk = utils.savgol_filter_jax(long_vel, window_length=5, polyorder=3, deriv=2, delta=dt)
    yaw_rate = utils.savgol_filter_jax(unwrapped_yaw, window_length=5, polyorder=2, deriv=1, delta=dt)
    yaw_accel = utils.savgol_filter_jax(unwrapped_yaw, window_length=5, polyorder=3, deriv=2, delta=dt)
    return lateral_accel, long_accel, long_jerk, yaw_rate, yaw_accel


class ComfortMetric(abstract_metric.AbstractMetric):
    """Comfort metric under nuPlan standards."""

    def compute(self, simulator_state: datatypes.SimulatorState) -> abstract_metric.MetricResult:
        """Compute the comfort metric for the simulation."""
        sdc_traj = _extract_sdc_past_traj(simulator_state)
        kin = _compute_comfort_kinematics(sdc_traj, constants.TIME_DELTA)
        res = self._metric_from_kinematics(kin, jnp.all(sdc_traj.valid))
        if _mode.is_math_exact():
            has_sdc = jnp.any(simulator_state.object_metadata.is_sdc)
            return abstract_metric.MetricResult.create_and_validate(
                jnp.where(has_sdc, res.value, jnp.float32(0.0)),
                res.valid & has_sdc,
            )
        return res

    def _metric_from_kinematics(self, kin, valid) -> abstract_metric.MetricResult:
        lateral_accel, long_accel, long_jerk, yaw_rate, yaw_accel = kin
        value = (jnp.max(jnp.abs(lateral_accel)) <= 2.0).astype(jnp.float32)
        value *= jnp.min(long_accel) >= -4.05
        value *= jnp.max(long_accel) <= 2.40
        value *= jnp.max(jnp.abs(long_jerk)) <= 8.3
        value *= jnp.max(jnp.abs(yaw_accel)) <= 2.2
        value *= jnp.max(jnp.abs(yaw_rate)) <= 0.95
        return abstract_metric.MetricResult.create_and_validate(value, valid)

    def _reward_from_kinematics(self, kin, valid) -> abstract_metric.MetricResult:
        lateral_accel, long_accel, long_jerk, yaw_rate, yaw_accel = kin
        value_lateral_accel = jnp.exp(-(jnp.maximum(0, jnp.max(jnp.abs(lateral_accel)) - 2.0)))
        value_long_accel = jnp.exp(-(jnp.maximum(0, -jnp.min(long_accel) - 4.05))) * jnp.exp(
            -(jnp.maximum(0, jnp.max(long_accel) - 2.40)),
        )
        value_long_jerk = jnp.exp(-(jnp.maximum(0, jnp.max(jnp.abs(long_jerk)) - 8.3)))
        value_yaw_accel = jnp.exp(-(jnp.maximum(0, jnp.max(jnp.abs(yaw_accel)) - 2.2)))
        value_yaw_rate = jnp.exp(-(jnp.maximum(0, jnp.max(jnp.abs(yaw_rate)) - 0.95)))

        values = jnp.stack([value_lateral_accel, value_long_accel, value_long_jerk, value_yaw_accel, value_yaw_rate])
        weights = jnp.exp(-values)

        value = jnp.average(values, weights=weights)
        return abstract_metric.MetricResult.create_and_validate(value, valid)

    def compute_reward(self, simulator_state: datatypes.SimulatorState) -> abstract_metric.MetricResult:
        """Compute the smooth comfort reward for the simulation."""
        sdc_traj = _extract_sdc_past_traj(simulator_state)
        kin = _compute_comfort_kinematics(sdc_traj, constants.TIME_DELTA)
        return self._reward_from_kinematics(kin, jnp.all(sdc_traj.valid))


def _compute_lateral_acceleration(sdc_traj: datatypes.Trajectory, dt: float):
    """Compute lateral acceleration using the vehicle trajectory."""
    lateral_accel, _, _, _, _ = _compute_comfort_kinematics(sdc_traj, dt)
    return lateral_accel


def _compute_longitudinal_acceleration(sdc_traj: datatypes.Trajectory, dt: float):
    """Compute the longitudinal acceleration along the vehicle trajectory."""
    _, long_accel, _, _, _ = _compute_comfort_kinematics(sdc_traj, dt)
    return long_accel


def _compute_longitudinal_jerk(sdc_traj: datatypes.Trajectory, dt: float):
    """Compute the longitudinal jerk over the vehicle trajectory."""
    _, _, long_jerk, _, _ = _compute_comfort_kinematics(sdc_traj, dt)
    return long_jerk


def _compute_ego_yaw_rate(sdc_traj: datatypes.Trajectory, dt: float):
    """Compute the yaw rate of the ego vehicle."""
    _, _, _, yaw_rate, _ = _compute_comfort_kinematics(sdc_traj, dt)
    return yaw_rate


def _compute_ego_yaw_acceleration(sdc_traj: datatypes.Trajectory, dt: float):
    """Compute the yaw acceleration of the ego vehicle."""
    _, _, _, _, yaw_accel = _compute_comfort_kinematics(sdc_traj, dt)
    return yaw_accel


def phase_unwrap(headings):
    """Unwrap the heading angles to avoid discontinuities."""
    two_pi = 2.0 * jnp.pi
    adjustments = jnp.concatenate([jnp.zeros(1, dtype=jnp.float32), jnp.cumsum(jnp.round(jnp.diff(headings) / two_pi))])
    unwrapped = headings - two_pi * adjustments
    return unwrapped
