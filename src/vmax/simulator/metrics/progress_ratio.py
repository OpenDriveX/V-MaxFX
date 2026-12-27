# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Progress ratio metric."""

import jax
import jax.numpy as jnp
from waymax import datatypes
from waymax.metrics import abstract_metric
from waymax.utils import geometry

from vmax import mode as _mode
from vmax.simulator import operations


class ProgressRatioMetric(abstract_metric.AbstractMetric):
    """Metric to compute the progress ratio compared to an expert trajectory."""

    def compute(self, simulator_state: datatypes.SimulatorState) -> abstract_metric.MetricResult:
        """Compute the progress ratio metric based on the expert trajectory."""
        sdc_index = operations.get_index(simulator_state.object_metadata.is_sdc)
        sdc_traj = jax.tree.map(lambda x: x[sdc_index], simulator_state.sim_trajectory)
        expert_traj = jax.tree.map(lambda x: x[sdc_index], simulator_state.log_trajectory)

        value = progress_ratio(sdc_traj, expert_traj)
        if _mode.is_math_exact():
            has_sdc = jnp.any(simulator_state.object_metadata.is_sdc)
            value = jnp.where(has_sdc, value, jnp.float32(0.0))
        valid = jnp.ones_like(value, dtype=jnp.bool_)

        return abstract_metric.MetricResult.create_and_validate(value, valid)


def progress_ratio(sdc_traj: datatypes.Trajectory, expert_traj: datatypes.Trajectory):
    """Calculate the progress ratio based on the distance traveled along the expert trajectory."""
    # Ignore the first 10 timesteps
    sdc_x = sdc_traj.x[10:]
    sdc_y = sdc_traj.y[10:]
    sdc_valid = sdc_traj.valid[10:]
    exp_x = expert_traj.x[10:]
    exp_y = expert_traj.y[10:]
    exp_valid = expert_traj.valid[10:]

    dx_exp = jnp.diff(exp_x)
    dy_exp = jnp.diff(exp_y)
    expert_dist = jnp.hypot(dx_exp, dy_exp)
    expert_cum_dist = jnp.concatenate([jnp.array([0.0], dtype=expert_dist.dtype), jnp.cumsum(expert_dist)])

    if _mode.is_math_exact():
        exp_xy = jnp.stack([exp_x, exp_y], axis=-1)
        sdc_xy = jnp.stack([sdc_x, sdc_y], axis=-1)
        n_exp = exp_x.shape[0]
        _, seg_idx, seg_t, is_seg = geometry.project_point_to_polyline(
            sdc_xy,
            jnp.broadcast_to(exp_xy[None, :, :], (sdc_xy.shape[0], n_exp, 2)),
            jnp.broadcast_to(exp_valid[None, :], (sdc_xy.shape[0], n_exp)),
        )
        next_idx = jnp.minimum(seg_idx + 1, n_exp - 1)
        s0 = expert_cum_dist[seg_idx]
        s1 = expert_cum_dist[next_idx]
        sdc_progress = jnp.where(is_seg, s0 + seg_t * (s1 - s0), s0)
        sdc_progress = jnp.where(sdc_valid & jnp.isfinite(sdc_progress), sdc_progress, 0.0)
    else:
        # algo_exact: squared distances preserve exact argmin without T^2 sqrts.
        dx = sdc_x[:, None] - exp_x[None, :]
        dy = sdc_y[:, None] - exp_y[None, :]
        min_idx = jnp.argmin(dx * dx + dy * dy, axis=-1)
        sdc_progress = jnp.where(sdc_valid, expert_cum_dist[min_idx], 0.0)

    total_expert = expert_cum_dist[-1]
    safe_total = jnp.where(total_expert < 0.5, 1.0, total_expert)
    ratio = jnp.max(sdc_progress) / safe_total
    return jnp.where(total_expert < 0.5, 1.0, ratio)
