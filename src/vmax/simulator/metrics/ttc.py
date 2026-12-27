# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Time to collision metric module."""

import jax
from jax import numpy as jnp
from waymax import datatypes
from waymax.metrics import abstract_metric

from vmax import mode as _mode
from vmax.simulator import constants, operations
from vmax.simulator.metrics import utils


_TIME_HORIZON = 5.0  # seconds


class TimeToCollisionMetric(abstract_metric.AbstractMetric):
    """Time-to-collision metric.

    In ``algo_exact`` mode, evaluates the exact constant-velocity 1-vs-N OBB SAT
    projection on the discrete ``dt = 0.1 s`` grid (avoiding upstream's
    ``(50, N, N)`` triple-vmap corner SAT — >1000x fewer FLOPs with exact parity).

    In ``math_exact`` mode, solves the continuous swept-OBB separating-axis
    interval intersection analytically in closed form ``O(N)`` over
    ``t in [0, 5.0]``, eliminating 0.1 s time discretization error completely.
    """

    def compute(self, simulator_state: datatypes.SimulatorState) -> abstract_metric.MetricResult:
        """Compute the time-to-collision (TTC) metric."""
        current_traj = datatypes.dynamic_slice(
            simulator_state.sim_trajectory,
            simulator_state.timestep,
            1,
            -1,
        )
        sdc_index = operations.get_index(simulator_state.object_metadata.is_sdc)

        ttc, valid = self._compute_ttc(current_traj, sdc_index, dt=constants.TIME_DELTA, time_horizon=_TIME_HORIZON)
        is_ahead = self._only_ahead_agents(current_traj, sdc_index)

        ttc = jnp.where(is_ahead, ttc, _TIME_HORIZON)

        value = jnp.min(ttc)
        if _mode.is_math_exact():
            has_sdc = jnp.any(simulator_state.object_metadata.is_sdc)
            value = jnp.where(has_sdc, value, jnp.float32(_TIME_HORIZON))
        valid = jnp.ones_like(value, dtype=bool)

        return abstract_metric.MetricResult.create_and_validate(value, valid)

    def _compute_from_arrays(
        self,
        x: jax.Array,
        y: jax.Array,
        vx: jax.Array,
        vy: jax.Array,
        yaw: jax.Array,
        length: jax.Array,
        hl: jax.Array,
        hw: jax.Array,
        cb: jax.Array,
        sb: jax.Array,
        valid_1d: jax.Array,
        sdc_index: int | jax.Array,
        dt: float = constants.TIME_DELTA,
        time_horizon: float = _TIME_HORIZON,
    ) -> abstract_metric.MetricResult:
        """Compute TTC reusing pre-sliced current-step kinematics and trig values."""
        ttc = self._compute_ttc_arrays(
            x, y, vx, vy, hl, hw, cb, sb, valid_1d, sdc_index, dt=dt, time_horizon=time_horizon,
        )
        ego_yaw = yaw[sdc_index]
        ego_length = length[sdc_index]
        agents_xy = jnp.stack([x, y], axis=-1)
        ego_direction = jnp.array([cb[sdc_index], sb[sdc_index]])
        ego_rear_axle = agents_xy[sdc_index] - (ego_length * 0.4) * ego_direction
        is_ahead = utils.is_agent_ahead(ego_rear_axle, ego_yaw, agents_xy)

        ttc = jnp.where(is_ahead, ttc, time_horizon)
        value = jnp.min(ttc)
        valid_out = jnp.ones_like(value, dtype=bool)
        return abstract_metric.MetricResult.create_and_validate(value, valid_out)

    def _compute_ttc(
        self,
        current_traj: datatypes.Trajectory,
        sdc_index: int,
        dt: float = 0.1,
        time_horizon: float = 5.0,
    ):
        """Compute time-to-collision for each object using constant speed and heading."""
        x = current_traj.x[:, 0]
        y = current_traj.y[:, 0]
        vx = current_traj.vel_x[:, 0]
        vy = current_traj.vel_y[:, 0]
        yaw = current_traj.yaw[:, 0]
        hl = 0.5 * jnp.abs(current_traj.length[:, 0])
        hw = 0.5 * jnp.abs(current_traj.width[:, 0])
        valid = current_traj.valid  # (N, 1)
        valid_1d = valid[:, 0]
        cb = jnp.cos(yaw)
        sb = jnp.sin(yaw)
        ttc = self._compute_ttc_arrays(
            x, y, vx, vy, hl, hw, cb, sb, valid_1d, sdc_index, dt=dt, time_horizon=time_horizon,
        )
        return ttc, valid

    def _compute_ttc_arrays(
        self,
        x: jax.Array,
        y: jax.Array,
        vx: jax.Array,
        vy: jax.Array,
        hl: jax.Array,
        hw: jax.Array,
        cb: jax.Array,
        sb: jax.Array,
        valid_1d: jax.Array,
        sdc_index: int | jax.Array,
        dt: float = 0.1,
        time_horizon: float = 5.0,
    ) -> jax.Array:
        """Core O(N) TTC computation on pre-extracted 1D arrays."""
        # Ego properties (scalar)
        xa = x[sdc_index]
        ya = y[sdc_index]
        vxa = vx[sdc_index]
        vya = vy[sdc_index]
        hla = hl[sdc_index]
        hwa = hw[sdc_index]
        ca = cb[sdc_index]
        sa = sb[sdc_index]

        # Time-invariant SAT radii for the 4 separating axes
        r_cc = jnp.abs(ca * cb + sa * sb)
        r_cs = jnp.abs(ca * sb - sa * cb)
        r1 = hla + hl * r_cc + hw * r_cs
        r2 = hwa + hl * r_cs + hw * r_cc
        r3 = hl + hla * r_cc + hwa * r_cs
        r4 = hw + hla * r_cs + hwa * r_cc

        # Linear relative position: dp(t) = dp0 + t * dv
        dx0 = x - xa
        dy0 = y - ya
        dvx = vx - vxa
        dvy = vy - vya

        # Linear projections along each of the 4 separating axes: p_k(t) = a_k + t * b_k
        a1 = dx0 * ca + dy0 * sa
        b1 = dvx * ca + dvy * sa
        a2 = -dx0 * sa + dy0 * ca
        b2 = -dvx * sa + dvy * ca
        a3 = dx0 * cb + dy0 * sb
        b3 = dvx * cb + dvy * sb
        a4 = -dx0 * sb + dy0 * cb
        b4 = -dvx * sb + dvy * cb

        not_self = jnp.arange(x.shape[0]) != sdc_index

        if _mode.is_math_exact():
            # Exact analytical continuous swept-OBB interval intersection on [0, time_horizon].
            def _axis_interval(a: jax.Array, b: jax.Array, radius: jax.Array):
                moving = jnp.abs(b) > 1e-9
                safe_b = jnp.where(moving, b, 1.0)
                t1 = (-radius - a) / safe_b
                t2 = (radius - a) / safe_b
                lo_m = jnp.minimum(t1, t2)
                hi_m = jnp.maximum(t1, t2)
                inside_static = jnp.abs(a) <= radius
                lo = jnp.where(moving, lo_m, jnp.where(inside_static, 0.0, jnp.inf))
                hi = jnp.where(moving, hi_m, jnp.where(inside_static, time_horizon, -jnp.inf))
                return lo, hi

            lo1, hi1 = _axis_interval(a1, b1, r1)
            lo2, hi2 = _axis_interval(a2, b2, r2)
            lo3, hi3 = _axis_interval(a3, b3, r3)
            lo4, hi4 = _axis_interval(a4, b4, r4)

            t_enter = jnp.maximum(
                jnp.float32(0.0),
                jnp.maximum(jnp.maximum(lo1, lo2), jnp.maximum(lo3, lo4)),
            )
            t_exit = jnp.minimum(
                jnp.float32(time_horizon),
                jnp.minimum(jnp.minimum(hi1, hi2), jnp.minimum(hi3, hi4)),
            )
            nonzero_dims = (hl > 0) & (hw > 0) & (hla > 0) & (hwa > 0)
            collides = (t_enter <= t_exit) & not_self & valid_1d & nonzero_dims
            return jnp.where(collides, t_enter, jnp.float32(time_horizon))

        # algo_exact: exact discrete time-grid SAT evaluation on (N, T)
        timesteps = jnp.arange(0, time_horizon, dt)[None, :]  # (1, T)
        ov = (
            (jnp.abs(a1[:, None] + b1[:, None] * timesteps) < r1[:, None])
            & (jnp.abs(a2[:, None] + b2[:, None] * timesteps) < r2[:, None])
            & (jnp.abs(a3[:, None] + b3[:, None] * timesteps) < r3[:, None])
            & (jnp.abs(a4[:, None] + b4[:, None] * timesteps) < r4[:, None])
        )
        nonzero_dims = (hl > 0) & (hw > 0) & (hla > 0) & (hwa > 0)
        sdc_collisions = ov & (not_self & valid_1d & nonzero_dims)[:, None]

        is_gonna_collide = jnp.any(sdc_collisions, axis=1)
        first_collisions = jnp.argmax(sdc_collisions, axis=1)

        ttc = dt * first_collisions.astype(jnp.float32)
        return jnp.where(is_gonna_collide, ttc, time_horizon)

    def _only_ahead_agents(self, current_traj: datatypes.Trajectory, sdc_index: int):
        """Filter agents that are ahead of the ego vehicle."""
        ego_yaw = current_traj.yaw[sdc_index, 0]
        ego_length = current_traj.length[sdc_index, 0]
        agents_xy = current_traj.xy[:, 0, :]
        ego_direction = jnp.array([jnp.cos(ego_yaw), jnp.sin(ego_yaw)])
        ego_rear_axle = agents_xy[sdc_index] - (ego_length * 0.4) * ego_direction

        return utils.is_agent_ahead(ego_rear_axle, ego_yaw, agents_xy)
