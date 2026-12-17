# Copyright 2023 The Waymax Authors.
#
# Licensed under the Waymax License Agreement for Non-commercial Use
# Use (the "License"); you may not use this file except in compliance
# with the License. You may obtain a copy of the License at
#
#     https://github.com/waymo-research/waymax/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Datastructure and helper functions for Waymax Observation functions."""

import jax
import jax.numpy as jnp
from waymax import config
from waymax.datatypes import operations as _wm_ops
from waymax.datatypes import route, simulator_state
from waymax.datatypes.observation import (
    ObjectPose2D,
    Observation,
    _tree_expand_and_repeat,
    combine_two_object_pose_2d,
    transform_roadgraph_points,
    transform_traffic_lights,
    transform_trajectory,
)
from waymax.utils import checks as _wm_checks
from waymax.utils import geometry

from .roadgraph import filter_box_roadgraph_points, filter_topk_roadgraph_points
from .route import filter_sdc_paths


def transform_sdc_paths(paths: route.Paths, pose2d: ObjectPose2D) -> route.Paths:
    """Transform SDC paths into the coordinate frame defined by a given pose.

    Applies the given transformation to path coordinates and updates their validity.

    Args:
        paths: SDC paths data structure.
        pose2d: Pose defining the target coordinate frame.

    """
    _wm_checks.assert_equal(paths.shape, pose2d.shape + paths.shape[-2:])

    dst_xy = geometry.transform_points(
        pts=paths.xy,
        pose_matrix=pose2d.matrix,
    )
    valid = jnp.logical_and(paths.valid, pose2d.valid[..., None, None])

    return paths.replace(x=dst_xy[..., 0], y=dst_xy[..., 1], valid=valid)


def transform_observation(
    observation: Observation,
    pose2d: ObjectPose2D,
) -> Observation:
    """Transform a Observation into coordinates specified by pose2d.

    Args:
      observation: Has shape (..., num_observations)
      pose2d: Has shape (..., num_observations)

    Returns:
      Transformed observation in local coordinates per-observation defined by the
      pose.

    """
    _wm_checks.assert_equal_shape([observation, pose2d])

    pose = combine_two_object_pose_2d(src_pose=observation.pose2d, dst_pose=pose2d)
    return _transform_observation_with_pose(observation, pose, dst_pose=pose2d)


def _transform_observation_with_pose(
    observation: Observation,
    pose: ObjectPose2D,
    dst_pose: ObjectPose2D,
) -> Observation:
    """Transform an observation directly with a pre-computed pose."""
    transf_traj = transform_trajectory(observation.trajectory, pose)
    transf_rg = transform_roadgraph_points(observation.roadgraph_static_points, pose)
    transf_tls = transform_traffic_lights(observation.traffic_lights, pose)

    transf_sdc_paths = None
    if observation.sdc_paths is not None:
        transf_sdc_paths = transform_sdc_paths(observation.sdc_paths, pose)

    obs = observation.replace(
        trajectory=transf_traj,
        roadgraph_static_points=transf_rg,
        traffic_lights=transf_tls,
        sdc_paths=transf_sdc_paths,
        pose2d=dst_pose,
    )
    obs.validate()
    return obs


@jax.named_scope("sdc_observation_from_state")
def sdc_observation_from_state(
    state: simulator_state.SimulatorState,
    obs_num_steps: int = 1,
    roadgraph_top_k: int | None = 1000,
    meters_box: dict[int] | None = None,
    coordinate_frame: config.CoordinateFrame = (config.CoordinateFrame.SDC),
) -> Observation:
    """Construct Observation from SimulatorState for SDC only (jit-able).

    Args:
      state: a SimulatorState, with shape (...)
      obs_num_steps: number of steps history included in observation. Last
        timestep is state.timestep.
      roadgraph_top_k: number of topk roadgraph observed by each object.
      coordinate_frame: which coordinate frame the returned observation is using.
      meters_box: A dictionary containing the front, back, left, and right meters

    Returns:
      SDC Observation at current timestep from given simulator state, with shape
      (..., 1), where the last object dimension is 1 as there is only one SDC. It
      is not sequeezed to be consistent with multi-agent cases and compatible for
      other utils fnctions.

    """
    # Select the XY position at the current timestep without slicing full Trajectory.
    cur_t = state.timestep
    sdc_idx = jnp.argmax(state.object_metadata.is_sdc, axis=-1)[..., jnp.newaxis]
    obj_x = _wm_ops.dynamic_slice(state.sim_trajectory.x, cur_t, 1, axis=-1)[..., 0]
    obj_y = _wm_ops.dynamic_slice(state.sim_trajectory.y, cur_t, 1, axis=-1)[..., 0]
    obj_yaw = _wm_ops.dynamic_slice(state.sim_trajectory.yaw, cur_t, 1, axis=-1)[..., 0]
    obj_valid = _wm_ops.dynamic_slice(state.sim_trajectory.valid, cur_t, 1, axis=-1)[..., 0]

    sdc_x = jnp.take_along_axis(obj_x, sdc_idx, axis=-1)
    sdc_y = jnp.take_along_axis(obj_y, sdc_idx, axis=-1)
    sdc_xy = jnp.stack([sdc_x, sdc_y], axis=-1)
    sdc_yaw = jnp.take_along_axis(obj_yaw, sdc_idx, axis=-1)
    sdc_valid = jnp.take_along_axis(obj_valid, sdc_idx, axis=-1)

    # Expand directly along obj_dim_idx (zero-copy view, avoiding jnp.repeat copies
    # over 30k roadgraph points and unused dummy sdc_paths).
    num_obj = 1
    obj_dim_idx = len(state.shape)
    start_t = cur_t - obs_num_steps + 1
    global_traj = jax.tree.map(
        lambda x: jnp.expand_dims(_wm_ops.dynamic_slice(x, start_t, obs_num_steps, axis=-1), axis=obj_dim_idx),
        state.sim_trajectory,
    )
    global_tls = jax.tree.map(
        lambda x: jnp.expand_dims(_wm_ops.dynamic_slice(x, start_t, obs_num_steps, axis=-1), axis=obj_dim_idx),
        state.log_traffic_light,
    )
    global_rg = jax.tree.map(lambda x: jnp.expand_dims(x, axis=obj_dim_idx), state.roadgraph_points)
    metadata = jax.tree.map(lambda x: jnp.expand_dims(x, axis=obj_dim_idx), state.object_metadata)
    is_ego = state.object_metadata.is_sdc[..., jnp.newaxis, :]

    if meters_box is None:
        filtered_rg = filter_topk_roadgraph_points(global_rg, sdc_xy, roadgraph_top_k)
    else:
        filtered_rg = filter_box_roadgraph_points(global_rg, sdc_xy, sdc_yaw, meters_box, roadgraph_top_k)

    if state.sdc_paths is not None:
        # (num_paths, num_points_per_path)
        sdc_paths = state.sdc_paths
        num_points_per_path_filter = 299  # TODO: Remove hard-coded value.

        # (num_obj, num_paths, num_points_per_path_filter)
        sdc_paths_expanded = _tree_expand_and_repeat(sdc_paths, num_obj, obj_dim_idx)
        # (num_paths, num_obj, num_points_per_path_filter)
        sdc_paths_expanded = jax.tree.map(lambda x: x.swapaxes(0, 1), sdc_paths_expanded)
        # (num_paths, num_obj, num_points_per_path_filter)
        sdc_paths_filtered = jax.vmap(filter_sdc_paths, in_axes=(0, None, None))(
            sdc_paths_expanded,
            sdc_xy,
            num_points_per_path_filter,
        )
        # (num_obj, num_paths, num_points_per_path_filter)
        sdc_paths_out = jax.tree.map(lambda x: x.swapaxes(0, 1), sdc_paths_filtered)
    else:
        sdc_paths_shape = state.shape + (1, 1, 1)
        sdc_paths_out = route.Paths(
            x=jnp.zeros(shape=sdc_paths_shape),
            y=jnp.zeros(shape=sdc_paths_shape),
            z=jnp.zeros(shape=sdc_paths_shape),
            ids=jnp.zeros(shape=sdc_paths_shape, dtype=jnp.int32),
            valid=jnp.zeros(shape=sdc_paths_shape, dtype=jnp.bool_),
            arc_length=jnp.zeros(shape=sdc_paths_shape),
            on_route=jnp.zeros(shape=sdc_paths_shape, dtype=jnp.bool_),
        )

    global_pose = ObjectPose2D.from_center_and_yaw(
        xy=jnp.zeros(shape=state.shape + (1, 2)),
        yaw=jnp.zeros(shape=state.shape + (1,)),
        valid=jnp.ones(shape=state.shape + (1,), dtype=jnp.bool_),
    )
    global_obs_filter = Observation(
        trajectory=global_traj,
        pose2d=global_pose,
        metadata=metadata,
        roadgraph_static_points=filtered_rg,
        traffic_lights=global_tls,
        sdc_paths=sdc_paths_out,
        is_ego=is_ego,
    )
    global_obs_filter.validate()

    if coordinate_frame in (config.CoordinateFrame.OBJECT, config.CoordinateFrame.SDC):
        pose2d = ObjectPose2D.from_center_and_yaw(xy=sdc_xy, yaw=sdc_yaw, valid=sdc_valid)
        _wm_checks.assert_equal(pose2d.shape, state.shape + (1,))
        return _transform_observation_with_pose(global_obs_filter, pose2d, dst_pose=pose2d)
    elif coordinate_frame == config.CoordinateFrame.GLOBAL:
        return global_obs_filter
    else:
        raise NotImplementedError(f"Coordinate frame {coordinate_frame} not supported.")
