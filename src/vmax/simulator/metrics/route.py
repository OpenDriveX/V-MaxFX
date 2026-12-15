# Copyright 2023 The Waymax Authors.
# Modifications Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# Use (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     https://github.com/waymo-research/waymax/blob/main/LICENSE

"""Metrics relating to route."""

from jax import numpy as jnp
from waymax import datatypes
from waymax.metrics import abstract_metric
from waymax.utils import geometry

from vmax import mode as _mode
from vmax.simulator.metrics import utils


class OffRouteMetric(abstract_metric.AbstractMetric):
    """Off-route metric for the SDC."""

    MAX_DISTANCE_TO_ROUTE_PATH = utils.LANE_WIDTH / 2 + utils.MARGIN  # Meters.
    MAX_RELATIVE_DISTANCE_TO_OFF_ROUTE_PATH = MAX_DISTANCE_TO_ROUTE_PATH / 2 + utils.MARGIN  # Meters.

    def compute(self, simulator_state: datatypes.SimulatorState) -> abstract_metric.MetricResult:
        """Computes the off route metric."""
        sdc_paths = simulator_state.sdc_paths
        if sdc_paths is None:
            raise ValueError("SimulatorState.sdc_paths required to compute the off-route metric.")

        obj_xy = datatypes.dynamic_slice(
            simulator_state.sim_trajectory.xy,
            simulator_state.timestep,
            1,
            axis=-2,
        )
        sdc_xy = datatypes.select_by_onehot(
            obj_xy[..., 0, :],
            simulator_state.object_metadata.is_sdc,
            keepdims=False,
        )
        obj_valid = datatypes.dynamic_slice(
            simulator_state.sim_trajectory.valid,
            simulator_state.timestep,
            1,
            axis=-1,
        )
        sdc_valid = datatypes.select_by_onehot(
            obj_valid[..., 0],
            simulator_state.object_metadata.is_sdc,
            keepdims=False,
        )

        if _mode.is_math_exact():
            # Continuous point-to-polyline distance per path, respecting path feature IDs.
            on_route = jnp.squeeze(sdc_paths.on_route, axis=-1)
            q_xy = jnp.broadcast_to(sdc_xy[..., jnp.newaxis, :], sdc_paths.x.shape[:-1] + (2,))
            min_sq, _, _, _ = geometry.project_point_to_polyline(
                q_xy,
                sdc_paths.xy,
                sdc_paths.valid,
                poly_ids=sdc_paths.ids,
            )
            min_sq = jnp.where(jnp.expand_dims(sdc_valid, -1), min_sq, jnp.inf)
            sq_on = jnp.where(on_route, min_sq, jnp.inf)
            sq_off = jnp.where(~on_route, min_sq, jnp.inf)
            min_sdc_dist_to_valid_on_route_paths = jnp.sqrt(jnp.min(sq_on, axis=-1))
            min_sdc_dist_to_valid_off_route_paths = jnp.sqrt(jnp.min(sq_off, axis=-1))
        else:
            # algo_exact: squared distance for min, sqrt only on the 2 reduced scalars.
            dx = sdc_xy[..., jnp.newaxis, jnp.newaxis, 0] - sdc_paths.x
            dy = sdc_xy[..., jnp.newaxis, jnp.newaxis, 1] - sdc_paths.y
            sq_dists = dx * dx + dy * dy
            valid_mask = sdc_paths.valid & jnp.expand_dims(sdc_valid, (-1, -2))
            sq_valid = jnp.where(valid_mask, sq_dists, jnp.inf)
            sq_on = jnp.where(sdc_paths.on_route, sq_valid, jnp.inf)
            sq_off = jnp.where(~sdc_paths.on_route, sq_valid, jnp.inf)
            min_sdc_dist_to_valid_on_route_paths = jnp.sqrt(jnp.min(sq_on, axis=(-1, -2)))
            min_sdc_dist_to_valid_off_route_paths = jnp.sqrt(jnp.min(sq_off, axis=(-1, -2)))

        sdc_off_route = (min_sdc_dist_to_valid_on_route_paths > self.MAX_DISTANCE_TO_ROUTE_PATH) | (
            min_sdc_dist_to_valid_on_route_paths - min_sdc_dist_to_valid_off_route_paths
            > self.MAX_RELATIVE_DISTANCE_TO_OFF_ROUTE_PATH
        )

        off_route = jnp.where(sdc_off_route, min_sdc_dist_to_valid_on_route_paths, 0.0)
        valid = jnp.isfinite(off_route)
        off_route = jnp.where(valid, off_route, 0.0)
        return abstract_metric.MetricResult.create_and_validate(off_route, valid)
