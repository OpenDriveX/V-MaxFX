# Copyright 2025 Valeo.

"""Base class for feature extractors."""

import math
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.axes
from waymax import datatypes
from waymax.datatypes import observation as _wm_obs
from waymax.datatypes import operations as _wm_ops
from waymax.datatypes import roadgraph as _wm_rg
from waymax.utils import geometry as _wm_geometry

from vmax import _cuda_kernels as _ck
from vmax import mode as _mode
from vmax.simulator import features, operations, overrides
from vmax.simulator.features import extractor
from vmax.simulator.features.extractor.vec_schema import FEATURE_MAP, TYPE_MAP
from vmax.simulator.overrides.datatypes import roadgraph as _vmax_rg


class VecFeaturesExtractor(extractor.AbstractFeaturesExtractor):
    """Base class for feature extractors."""

    def __init__(
        self,
        obs_past_num_steps: int | None = None,
        objects_config: dict[str, Any] | None = None,
        roadgraphs_config: dict[str, Any] | None = None,
        traffic_lights_config: dict[str, Any] | None = None,
        path_target_config: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the base features extractor.

        Args:
            obs_past_num_steps: Number of past steps to consider.
            objects_config: Configuration for object features.
            roadgraphs_config: Configuration for roadgraph features.
                Can include 'element_types' to filter roadgraph elements.
                Example values:
                - For lane features: [datatypes.MapElementIds.LANE_SURFACE_STREET]
                - For road features: [datatypes.MapElementIds.ROAD_EDGE_BOUNDARY,
                                     datatypes.MapElementIds.ROAD_EDGE_MEDIAN]
                - For meta-types: ["lane_center", "road_edge"]
            traffic_lights_config: Configuration for traffic light features.
            path_target_config: Configuration for path target features.
        """
        self._obs_past_num_steps = obs_past_num_steps or 1

        # Set default configs if None
        self._objects_config = objects_config or {"features": []}
        self._roadgraphs_config = roadgraphs_config or {"features": []}
        self._traffic_light_config = traffic_lights_config or {"features": []}
        self._path_target_config = path_target_config or {"features": []}

        # Extract roadgraph element types from config and process them
        self._roadgraph_element_types = None
        raw_element_types = self._roadgraphs_config.get("element_types", None)
        if raw_element_types is not None:
            self._roadgraph_element_types = []
            for element_type in raw_element_types:
                if isinstance(element_type, int):
                    # Direct integer type
                    self._roadgraph_element_types.append(element_type)
                elif isinstance(element_type, str) and element_type in TYPE_MAP:
                    # String meta-type that needs to be converted using TYPE_MAP
                    self._roadgraph_element_types.extend(TYPE_MAP[element_type])
                else:
                    print(f"Warning: Unknown element type '{element_type}'")

        # Extract parameters with defaults
        # Objects
        self._num_closest_objects = self._objects_config.get("num_closest_objects", 8)

        # Roadgraph points
        self._meters_box = self._roadgraphs_config.get("meters_box")
        self._roadgraph_top_k = self._roadgraphs_config.get("roadgraph_top_k", 1000)
        self._roadgraph_interval = self._roadgraphs_config.get("interval", 1)
        self._max_meters = self._roadgraphs_config.get("max_meters", 50)

        if self._meters_box is None:
            self._roadgraph_top_k_prefilter = max(self._roadgraph_top_k, 2000)
        else:
            self._roadgraph_top_k_prefilter = (self._meters_box["front"] + self._meters_box["back"]) * (
                self._meters_box["left"] + self._meters_box["right"]
            )

        # Traffic lights
        self._num_closest_traffic_lights = self._traffic_light_config.get("num_closest_traffic_lights", 16)

        # Path target
        self._num_target_path_points = self._path_target_config.get("num_points", 10)
        self._points_gap = self._path_target_config.get("points_gap", 5)

        self._dict_mapping = {
            "types": extractor.utils.RG_MAPPING,  # roadgraph
            "state": extractor.utils.TL_MAPPING,  # trafficlight
            "object_types": extractor.utils.OBJECT_MAPPING,  # objects
        }

        # Build feature keys
        self._object_features_key = self._extract_feature_keys(self._objects_config["features"])
        self._roadgraph_features_key = self._extract_feature_keys(self._roadgraphs_config["features"])
        self._traffic_lights_features_key = self._extract_feature_keys(self._traffic_light_config["features"])
        self._path_target_features_key = self._extract_feature_keys(self._path_target_config["features"])

    def _extract_feature_keys(self, feature_names: list[str]) -> list[str]:
        """Extract feature keys from feature names using FEATURE_MAP.

        Args:
            feature_names: List of feature names to extract.

        Returns:
            List of actual feature keys.
        """
        result = []
        for key in feature_names:
            if key not in FEATURE_MAP:
                # Log warning or raise error for unknown feature names
                print(f"Warning: Unknown feature name '{key}' not found in FEATURE_MAP")
                continue
            result.extend(FEATURE_MAP[key])
        return result

    @property
    def obs_past_num_steps(self) -> int:
        """Return the number of past steps considered for observation."""
        return self._obs_past_num_steps

    def _get_sdc_observation(
        self,
        state: datatypes.SimulatorState,
        key: jax.Array = None,
        *,
        roadgraph_top_k: int | None = None,
    ) -> datatypes.Observation:
        """Retrieve the SDC observation from the simulator state.

        Args:
            state: The simulator state.
            key: Random key for noise and masking.
            roadgraph_top_k: Optional override for roadgraph prefilter size.

        Returns:
            The observation corresponding to the SDC.
        """
        sdc_observation = overrides.sdc_observation_from_state(
            state,
            self._obs_past_num_steps,
            self._roadgraph_top_k_prefilter if roadgraph_top_k is None else roadgraph_top_k,
            self._meters_box,
        )

        sdc_observation = jax.tree.map(lambda x: x[0], sdc_observation)

        if key is not None:
            gaussian_key, masking_key = jax.random.split(key, 2)
            sdc_observation = features.apply_obstruction(sdc_observation)
            sdc_observation = features.apply_gaussian_noise(sdc_observation, gaussian_key)
            sdc_observation = features.apply_random_masking(sdc_observation, masking_key)

        return sdc_observation

    def get_features_size(self, feature_keys: str) -> int:
        """Calculate the total feature size for given feature keys.

        Args:
            feature_keys: The key or keys representing the features.

        Returns:
            The sum of feature sizes.

        """
        return sum([extractor.get_feature_size(key, self._dict_mapping) for key in feature_keys])

    def extract_features(
        self,
        state: datatypes.SimulatorState,
        key: jax.Array = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Extract features from the simulator state.

        Args:
            state: The simulator state.
            key: Random key for noise sampling.

        Returns:
            A tuple containing:
              - SDC object features.
              - Other objects features.
              - Roadgraph features.
              - Traffic lights features.
              - Path target features.

        """
        # Fast path for plain VecFeaturesExtractor without stochastic noise:
        # selects closest objects, traffic lights, roadgraph points, and target
        # path points directly from SimulatorState before transforming only the
        # surviving K items into the SDC frame (avoiding full-scene transforms).
        if type(self) is VecFeaturesExtractor and key is None and state.shape == ():
            return self._extract_features_direct(state)

        sdc_observation = self._get_sdc_observation(state, key)

        objects_features = self._build_objects_features(sdc_observation)
        roadgraphs_features = self._build_roadgraph_features(sdc_observation)
        traffic_lights_features = self._build_traffic_lights_features(sdc_observation)
        path_target_features = self._build_target_features(sdc_observation)

        # (num_agents + 1, obs_past_num_steps, num_trajectories_features)
        stack_object_features = objects_features.stack_fields()
        # (obs_past_num_steps, num_trajectories_features), assuming the SDC is always the first object
        sdc_object_features = stack_object_features[0, :, :]
        # (num_closest_agents, obs_past_num_steps, num_trajectories_features)
        other_objects_features = stack_object_features[1:, :, :]

        return (
            sdc_object_features,
            other_objects_features,
            roadgraphs_features.stack_fields(),
            traffic_lights_features.stack_fields(),
            path_target_features.data,
        )

    def _extract_features_direct(
        self,
        state: datatypes.SimulatorState,
        *,
        return_max_rg_sq: bool = False,
    ) -> tuple[jax.Array, ...] | tuple[tuple[jax.Array, ...], jax.Array]:
        """Direct deterministic feature extraction avoiding unused whole-scene transforms."""
        t = state.timestep
        sdc_i = jnp.argmax(state.object_metadata.is_sdc)
        sdc_x = state.sim_trajectory.x[sdc_i, t]
        sdc_y = state.sim_trajectory.y[sdc_i, t]
        sdc_xy = jnp.stack([sdc_x, sdc_y], axis=-1)
        sdc_yaw = state.sim_trajectory.yaw[sdc_i, t]
        sdc_valid = state.sim_trajectory.valid[sdc_i, t]
        if _mode.is_math_exact():
            sdc_valid = sdc_valid & jnp.any(state.object_metadata.is_sdc)
        pose2d = _wm_obs.ObjectPose2D.from_center_and_yaw(xy=sdc_xy, yaw=sdc_yaw, valid=sdc_valid)

        objects_features = self._build_objects_features_direct(state, pose2d)
        if return_max_rg_sq:
            roadgraphs_features, max_rg_sq = self._build_roadgraph_features_direct(
                state,
                sdc_xy,
                sdc_yaw,
                pose2d,
                return_max_sq=True,
            )
        else:
            roadgraphs_features = self._build_roadgraph_features_direct(state, sdc_xy, sdc_yaw, pose2d)
            max_rg_sq = None
        traffic_lights_features = self._build_traffic_lights_features_direct(state, pose2d)
        if state.sdc_paths is not None:
            path_target_features = self._build_target_features_direct(state, pose2d, sdc_i=sdc_i)
        else:
            path_target_features = self._build_empty_target_features()

        stack_object_features = objects_features.stack_fields()
        sdc_object_features = stack_object_features[0, :, :]
        other_objects_features = stack_object_features[1:, :, :]
        result = (
            sdc_object_features,
            other_objects_features,
            roadgraphs_features.stack_fields(),
            traffic_lights_features.stack_fields(),
            path_target_features.data,
        )
        if return_max_rg_sq:
            return result, max_rg_sq
        return result

    def _build_empty_target_features(self) -> features.PathTargetFeatures:
        if not self._path_target_features_key:
            return features.PathTargetFeatures()
        dummy_xy = jnp.zeros((self._num_target_path_points, 2), dtype=jnp.float32)
        return features.PathTargetFeatures(xy=extractor.normalize_path(dummy_xy, self._max_meters))

    def _build_objects_features_direct(
        self,
        state: datatypes.SimulatorState,
        pose2d: _wm_obs.ObjectPose2D,
    ) -> features.ObjectFeatures:
        object_features = features.ObjectFeatures(field_names=self._object_features_key)
        if not self._object_features_key:
            return object_features

        start_t = state.timestep - self._obs_past_num_steps + 1
        traj = jax.tree.map(
            lambda x: _wm_ops.dynamic_slice(x, start_t, self._obs_past_num_steps, axis=-1),
            state.sim_trajectory,
        )
        # Transform only the current timestep XY to select closest K+1 objects bit-exact.
        cur_xy = jnp.stack([traj.x[:, -1], traj.y[:, -1]], axis=-1)
        local_cur_xy = _wm_geometry.transform_points(pose_matrix=pose2d.matrix, pts=cur_xy)
        sq_dists = local_cur_xy[:, 0] ** 2 + local_cur_xy[:, 1] ** 2
        cur_valid = traj.valid[:, -1] & pose2d.valid
        closest_idxs = operations.get_index(
            -jnp.where(cur_valid, sq_dists, jnp.inf),
            k=self._num_closest_objects + 1,
            squeeze=False,
        )

        sub_traj = jax.tree.map(lambda x: x[closest_idxs], traj)
        sub_traj = _wm_obs.transform_trajectory(sub_traj, pose2d)
        for key in self._object_features_key:
            if key == "object_types":
                feature = state.object_metadata.object_types[closest_idxs]
            else:
                feature = getattr(sub_traj, key)
            feature = extractor.normalize_by_feature(feature, key, self._max_meters, self._dict_mapping)
            if feature.ndim == 2:
                feature = jnp.expand_dims(feature, axis=-1)
            setattr(object_features, key, feature)
        return object_features

    def _build_traffic_lights_features_direct(
        self,
        state: datatypes.SimulatorState,
        pose2d: _wm_obs.ObjectPose2D,
    ) -> features.TrafficLightFeatures:
        tl_features = features.TrafficLightFeatures(field_names=self._traffic_lights_features_key)
        if not self._traffic_lights_features_key:
            return tl_features

        start_t = state.timestep - self._obs_past_num_steps + 1
        tls = jax.tree.map(
            lambda x: _wm_ops.dynamic_slice(x, start_t, self._obs_past_num_steps, axis=-1),
            state.log_traffic_light,
        )
        cur_xy = jnp.stack([tls.x[:, -1], tls.y[:, -1]], axis=-1)
        local_cur_xy = _wm_geometry.transform_points(pose_matrix=pose2d.matrix, pts=cur_xy)
        sq_dists = local_cur_xy[:, 0] ** 2 + local_cur_xy[:, 1] ** 2
        cur_valid = tls.valid[:, -1] & pose2d.valid
        closest_idxs = operations.get_index(
            -jnp.where(cur_valid, sq_dists, jnp.inf),
            k=self._num_closest_traffic_lights,
            squeeze=False,
        )

        sub_tls = jax.tree.map(lambda x: x[closest_idxs], tls)
        sub_tls = _wm_obs.transform_traffic_lights(sub_tls, pose2d)
        for key in self._traffic_lights_features_key:
            feature = getattr(sub_tls, key)
            feature = extractor.normalize_by_feature(feature, key, self._max_meters, self._dict_mapping)
            if feature.ndim == 2:
                feature = jnp.expand_dims(feature, axis=-1)
            setattr(tl_features, key, feature)
        return tl_features

    def _prefilter_roadgraph_indices(
        self,
        rg: datatypes.RoadgraphPoints,
        sdc_xy: jax.Array,
        sdc_yaw: jax.Array,
        *,
        return_max_sq: bool = False,
    ) -> tuple[jax.Array, ...]:
        """Select sorted prefilter indices and validity mask from global roadgraph points."""
        prefilter_k = (
            min(self._roadgraph_top_k, self._roadgraph_top_k_prefilter)
            if (self._roadgraph_element_types is None and self._roadgraph_interval == 1)
            else self._roadgraph_top_k_prefilter
        )
        if prefilter_k > rg.num_points:
            raise NotImplementedError("Not enough points in roadgraph.")

        if self._meters_box is not None:
            rg_1 = jax.tree.map(lambda x: x[jnp.newaxis, ...], rg)
            new_valid_1, sq_d_1 = _vmax_rg._box_roadgraph_mask_and_sq_dist(
                rg_1,
                sdc_xy[jnp.newaxis, :],
                sdc_yaw[jnp.newaxis],
                self._meters_box,
            )
            new_valid = new_valid_1[0]
            box_rad = math.hypot(
                max(float(self._meters_box["front"]), float(self._meters_box["back"])),
                max(float(self._meters_box["left"]), float(self._meters_box["right"])),
            )
            max_sq = jnp.float32(box_rad * box_rad)
            if prefilter_k < rg.num_points:
                top_idx = _wm_rg._topk_smallest_indices(
                    jnp.where(new_valid, sq_d_1[0], jnp.inf),
                    prefilter_k,
                )
                sorted_idx = jnp.sort(top_idx, axis=-1)
            else:
                sorted_idx = jnp.arange(rg.num_points, dtype=jnp.int32)
            return (sorted_idx, new_valid, max_sq) if return_max_sq else (sorted_idx, new_valid)

        if prefilter_k < rg.num_points:
            if (
                rg.x.ndim == 1
                and rg.num_points > 4096
                and rg.x.dtype == jnp.float32
                and rg.y.dtype == jnp.float32
                and rg.z.dtype == jnp.float32
                and rg.valid.dtype == jnp.bool_
                and sdc_xy.dtype == jnp.float32
                and _ck.can_use_cuda_ffi(rg.x, rg.y, rg.z, sdc_xy)
            ):
                sorted_idx, kth_sq = _ck.rg_topk_sorted_cuda(
                    rg.x,
                    rg.y,
                    rg.z,
                    rg.valid,
                    sdc_xy[0],
                    sdc_xy[1],
                    k=prefilter_k,
                    pull_z_nan=False,
                    return_kplus1=False,
                )
                return (sorted_idx, rg.valid, kth_sq) if return_max_sq else (sorted_idx, rg.valid)
            dx = sdc_xy[0] - rg.x
            dy = sdc_xy[1] - rg.y
            sq = jnp.where(rg.valid, dx * dx + dy * dy, jnp.inf)
            if return_max_sq:
                vals, top_idx = jax.lax.top_k(-sq, prefilter_k)
                return jnp.sort(top_idx, axis=-1), rg.valid, -vals[-1]
            top_idx = _wm_rg._topk_smallest_indices(sq, prefilter_k)
            return jnp.sort(top_idx, axis=-1), rg.valid
        sorted_idx = jnp.arange(rg.num_points, dtype=jnp.int32)
        return (sorted_idx, rg.valid, jnp.float32(jnp.inf)) if return_max_sq else (sorted_idx, rg.valid)

    def _build_roadgraph_features_direct(
        self,
        state: datatypes.SimulatorState,
        sdc_xy: jax.Array,
        sdc_yaw: jax.Array,
        pose2d: _wm_obs.ObjectPose2D,
        *,
        return_max_sq: bool = False,
    ) -> features.RoadgraphFeatures | tuple[features.RoadgraphFeatures, jax.Array]:
        roadgraph_features = features.RoadgraphFeatures(field_names=self._roadgraph_features_key)
        if not self._roadgraph_features_key:
            return (roadgraph_features, jnp.float32(0.0)) if return_max_sq else roadgraph_features

        rg = state.roadgraph_points
        if return_max_sq:
            top_idx, new_valid, max_sq = self._prefilter_roadgraph_indices(rg, sdc_xy, sdc_yaw, return_max_sq=True)
        else:
            top_idx, new_valid = self._prefilter_roadgraph_indices(rg, sdc_xy, sdc_yaw)
            max_sq = None

        sub_valid = new_valid[top_idx] & pose2d.valid
        sub_types = rg.types[top_idx]
        if self._roadgraph_element_types is not None:
            type_mask = jnp.zeros_like(sub_valid, dtype=bool)
            for element_type in self._roadgraph_element_types:
                type_mask = type_mask | (sub_types == element_type)
            sub_valid = sub_valid & type_mask

        # Transform only XY for the prefiltered subset so local squared distances
        # match upstream top_k tie-breaking bit-exact without gathering unused fields.
        sub_xy = jnp.stack([rg.x[top_idx], rg.y[top_idx]], axis=-1)
        local_sub_xy = _wm_geometry.transform_points(pose_matrix=pose2d.matrix, pts=sub_xy)
        sq_dist = jnp.where(sub_valid, local_sub_xy[:, 0] ** 2 + local_sub_xy[:, 1] ** 2, jnp.inf)
        if self._roadgraph_interval > 1:
            idx_to_keep = jnp.arange(0, sq_dist.shape[0], self._roadgraph_interval)
            iv_mask = jnp.zeros_like(sq_dist, dtype=bool).at[idx_to_keep].set(True)
            masked_dist = jnp.where(iv_mask, sq_dist, jnp.inf)
        else:
            masked_dist = sq_dist

        _, sel_idx = jax.lax.top_k(-masked_dist, min(self._roadgraph_top_k, masked_dist.size))
        final_idx = top_idx[sel_idx]
        field_values: dict[str, jax.Array] = {
            "xy": local_sub_xy[sel_idx],
            "types": sub_types[sel_idx],
            "valid": sub_valid[sel_idx],
        }
        if "dir_xy" in self._roadgraph_features_key:
            raw_dir_xy = jnp.stack([rg.dir_x[final_idx], rg.dir_y[final_idx]], axis=-1)
            field_values["dir_xy"] = _wm_geometry.transform_direction(pose_matrix=pose2d.matrix, pts_dir=raw_dir_xy)

        for key in self._roadgraph_features_key:
            feature = field_values.get(key)
            if feature is None:
                feature = getattr(rg, key)[final_idx]
            feature = extractor.normalize_by_feature(feature, key, self._max_meters, self._dict_mapping)
            if feature.ndim == 1:
                feature = jnp.expand_dims(feature, axis=-1)
            setattr(roadgraph_features, key, feature)
        if return_max_sq:
            return roadgraph_features, max_sq
        return roadgraph_features

    def unflatten_features(self, vectorized_obs: jax.Array) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
        """Unflatten a vectorized observation into features and masks.

        Args:
            vectorized_obs: The vectorized observation.

        Returns:
            A tuple that contains:
              - A tuple of features.
              - A tuple of masks.

        """
        batch_dims = vectorized_obs.shape[-3:-1]
        flatten_size = vectorized_obs.shape[-1]
        unflatten_size = 0

        object_features_size = self.get_features_size(self._object_features_key)
        roadgraph_features_size = self.get_features_size(self._roadgraph_features_key)
        traffic_lights_features_size = self.get_features_size(self._traffic_lights_features_key)
        path_target_feature_size = self.get_features_size(self._path_target_features_key)

        sdc_object_size = 1 * self._obs_past_num_steps * object_features_size
        sdc_object_features = vectorized_obs[..., unflatten_size : unflatten_size + sdc_object_size]
        sdc_object_features = sdc_object_features.reshape(
            *batch_dims,
            1,
            self._obs_past_num_steps,
            object_features_size,
        )
        unflatten_size += sdc_object_size

        other_objects_size = self._num_closest_objects * self._obs_past_num_steps * object_features_size
        other_objects_features = vectorized_obs[..., unflatten_size : unflatten_size + other_objects_size]
        other_objects_features = other_objects_features.reshape(
            *batch_dims,
            self._num_closest_objects,
            self._obs_past_num_steps,
            object_features_size,
        )
        unflatten_size += other_objects_size

        roadgraph_size = self._roadgraph_top_k * roadgraph_features_size
        roadgraphs_features = vectorized_obs[..., unflatten_size : unflatten_size + roadgraph_size]
        roadgraphs_features = roadgraphs_features.reshape(
            *batch_dims,
            self._roadgraph_top_k,
            roadgraph_features_size,
        )
        unflatten_size += roadgraph_size

        traffic_lights_size = self._num_closest_traffic_lights * self._obs_past_num_steps * traffic_lights_features_size
        traffic_lights_features = vectorized_obs[..., unflatten_size : unflatten_size + traffic_lights_size]
        traffic_lights_features = traffic_lights_features.reshape(
            *batch_dims,
            self._num_closest_traffic_lights,
            self._obs_past_num_steps,
            traffic_lights_features_size,
        )
        unflatten_size += traffic_lights_size

        path_target_size = self._num_target_path_points * path_target_feature_size
        path_target_features = vectorized_obs[..., unflatten_size : unflatten_size + path_target_size]
        path_target_features = path_target_features.reshape(
            *batch_dims,
            self._num_target_path_points,
            path_target_feature_size,
        )
        unflatten_size += path_target_size

        assert flatten_size == unflatten_size, f"Unflatten size {unflatten_size} does not match {flatten_size}"

        def _split_valid(arr: jax.Array, feat_keys: list[str]) -> tuple[jax.Array, jax.Array]:
            if not feat_keys:
                return arr, jnp.ones(arr.shape[:-1], dtype=bool)
            if feat_keys[-1] == "valid":
                return arr[..., :-1], arr[..., -1].astype(bool)
            if "valid" not in feat_keys:
                return arr, jnp.ones(arr.shape[:-1], dtype=bool)
            offset = 0
            for k in feat_keys:
                sz = extractor.get_feature_size(k, self._dict_mapping)
                if k == "valid":
                    mask = arr[..., offset].astype(bool)
                    rest = jnp.concatenate([arr[..., :offset], arr[..., offset + sz :]], axis=-1)
                    return rest, mask
                offset += sz
            return arr, jnp.ones(arr.shape[:-1], dtype=bool)

        sdc_feat, sdc_mask = _split_valid(sdc_object_features, self._object_features_key)
        other_feat, other_mask = _split_valid(other_objects_features, self._object_features_key)
        rg_feat, rg_mask = _split_valid(roadgraphs_features, self._roadgraph_features_key)
        tl_feat, tl_mask = _split_valid(traffic_lights_features, self._traffic_lights_features_key)

        features = (
            sdc_feat,
            other_feat,
            rg_feat,
            tl_feat,
            path_target_features,
        )
        masks = (
            sdc_mask,
            other_mask,
            rg_mask,
            tl_mask,
        )

        return features, masks

    def plot_features(self, state: datatypes.SimulatorState, ax: mpl.axes.Axes) -> None:
        """Plot all extracted features on the provided axes.

        Args:
            state: The simulator state.
            ax: The matplotlib axes to plot on.

        """
        sdc_observation = self._get_sdc_observation(state)

        objects_features = self._build_objects_features(sdc_observation)
        roadgraphs_features = self._build_roadgraph_features(sdc_observation)
        traffic_lights_features = self._build_traffic_lights_features(sdc_observation)
        path_target_features = self._build_target_features(sdc_observation)

        # 1. Plot objects trajectories and bbox
        objects_features.plot(ax)

        # 2. Plot roadgraph points
        roadgraphs_features.plot(ax)

        # 3. Plot traffic lights
        traffic_lights_features.plot(ax)

        # 4. Plot path target
        path_target_features.plot(ax)

    def _build_objects_features(self, sdc_obs: datatypes.Observation) -> features.ObjectFeatures:
        """Create features for dynamic objects.

        The objects are selected based on the closest distance to the SDC.

        Args:
            sdc_obs: The SDC observation.

        Returns:
            An instance of ObjectFeatures.
        """
        object_features = features.ObjectFeatures(field_names=self._object_features_key)

        if not self._object_features_key:
            return object_features

        # Calculate squared distances and find closest objects (exact same top_k order, no sqrt)
        obj_xy = sdc_obs.trajectory.xy[:, -1, :]
        sq_dists = obj_xy[:, 0] ** 2 + obj_xy[:, 1] ** 2
        distances_ego_valid_objects = jnp.where(sdc_obs.trajectory.valid[:, -1], sq_dists, jnp.inf)

        # Get indices of closest objects
        closest_object_idxs = operations.get_index(
            -distances_ego_valid_objects,
            k=self._num_closest_objects + 1,
            squeeze=False,
        )

        object_features = features.ObjectFeatures(field_names=self._object_features_key)
        for key in self._object_features_key:
            feature = getattr(sdc_obs.metadata, key) if key == "object_types" else getattr(sdc_obs.trajectory, key)
            feature = feature[closest_object_idxs]
            feature = extractor.normalize_by_feature(feature, key, self._max_meters, self._dict_mapping)

            if feature.ndim == 2:
                feature = jnp.expand_dims(feature, axis=-1)

            setattr(object_features, key, feature)

        return object_features

    def _build_roadgraph_features(self, sdc_obs: datatypes.Observation) -> features.RoadgraphFeatures:
        """Create roadgraph features from the SDC observation.

        Args:
            sdc_obs: The SDC observation.

        Returns:
            An instance of RoadgraphFeatures.

        """
        roadgraph_features = features.RoadgraphFeatures(field_names=self._roadgraph_features_key)

        if len(self._roadgraph_features_key) == 0:
            return roadgraph_features

        roadgraph_points = self._reduce_and_filter_roadgraph_points(sdc_obs.roadgraph_static_points)

        for key in self._roadgraph_features_key:
            feature = getattr(roadgraph_points, key)
            feature = extractor.normalize_by_feature(feature, key, self._max_meters, self._dict_mapping)

            if feature.ndim == 1:
                feature = jnp.expand_dims(feature, axis=-1)

            setattr(roadgraph_features, key, feature)

        return roadgraph_features

    def _build_traffic_lights_features(self, sdc_obs: datatypes.Observation) -> features.TrafficLightFeatures:
        """Create traffic light features from the SDC observation.

        Args:
            sdc_obs: The SDC observation.

        Returns:
            An instance of TrafficLightFeatures.

        """
        traffic_light_features = features.TrafficLightFeatures(field_names=self._traffic_lights_features_key)

        if len(self._traffic_lights_features_key) == 0:
            return traffic_light_features

        tl_xy = sdc_obs.traffic_lights.xy[:, -1, :]
        distances_traffic_lights = tl_xy[:, 0] ** 2 + tl_xy[:, 1] ** 2
        # (num_agents,)
        distances_traffic_lights_valid = jnp.where(
            sdc_obs.traffic_lights.valid[:, -1],
            distances_traffic_lights,
            jnp.inf,
        )
        # (num_closest_agents + 1,)
        closest_tl_idxs = operations.get_index(
            -distances_traffic_lights_valid,
            k=self._num_closest_traffic_lights,
            squeeze=False,
        )

        for key in self._traffic_lights_features_key:
            feature = getattr(sdc_obs.traffic_lights, key)[closest_tl_idxs]
            feature = extractor.normalize_by_feature(feature, key, self._max_meters, self._dict_mapping)

            if feature.ndim == 2:
                feature = jnp.expand_dims(feature, axis=-1)

            setattr(traffic_light_features, key, feature)

        return traffic_light_features

    def _build_target_features(self, sdc_obs: datatypes.Observation) -> features.PathTargetFeatures:
        """Build path target features from the SDC observation.

        Args:
            sdc_obs: The SDC observation.

        Returns:
            An instance of PathTargetFeatures with target path points.
        """
        # Don't override the class attribute - use the existing configuration
        if not self._path_target_features_key:
            return features.PathTargetFeatures()

        # (1, num_paths, num_points_per_path)
        sdc_paths = sdc_obs.sdc_paths
        # (1, num_paths, 1)
        on_route = sdc_paths.on_route
        # (1, num_paths, num_points_per_path)
        on_route = jnp.repeat(on_route, sdc_paths.num_points_per_path, axis=-1)
        # (1, num_paths, num_points_per_path)
        mask = jnp.logical_and(on_route, sdc_paths.valid)
        longest_path_idx = jnp.argmax(jnp.sum(mask, axis=-1))

        sdc_paths_xy = datatypes.MaskedArray.create_and_validate(
            value=sdc_paths.xy,
            valid=jnp.stack([mask, mask], axis=-1),
        )
        sdc_paths_xy = sdc_paths_xy.masked_value()

        sdc_path = sdc_paths_xy[longest_path_idx]

        indices = jnp.arange(self._points_gap, sdc_path.shape[0], self._points_gap)
        indices = indices[: self._num_target_path_points]
        path_target = jnp.take(sdc_path, indices, axis=0)

        path_target = extractor.normalize_path(path_target, self._max_meters)

        return features.PathTargetFeatures(xy=path_target)

    def _build_target_features_direct(
        self,
        state: datatypes.SimulatorState,
        pose2d: datatypes.ObjectPose2D,
        *,
        sdc_i: jax.Array | None = None,
    ) -> features.PathTargetFeatures:
        """Direct 10-point target extraction avoiding full (num_paths, 299) gather & transform."""
        if not self._path_target_features_key:
            return features.PathTargetFeatures()

        sdc_paths = state.sdc_paths
        num_points_per_path = sdc_paths.num_points_per_path
        num_points_filter = 299
        if num_points_filter > num_points_per_path:
            raise NotImplementedError("Not enough points in roadgraph.")

        if sdc_i is None:
            sdc_i = jnp.argmax(state.object_metadata.is_sdc)
        t = state.timestep
        sdc_x = state.sim_trajectory.x[sdc_i, t]
        sdc_y = state.sim_trajectory.y[sdc_i, t]

        paths_valid = jnp.asarray(sdc_paths.valid, dtype=jnp.bool_)
        paths_on_route = jnp.asarray(sdc_paths.on_route, dtype=jnp.bool_)
        if paths_on_route.ndim == 1:
            paths_on_route = paths_on_route[:, jnp.newaxis]
        pose_valid = jnp.asarray(pose2d.valid, dtype=jnp.bool_)

        if num_points_filter < num_points_per_path:
            dx = sdc_x - sdc_paths.x
            dy = sdc_y - sdc_paths.y
            nearest_idx = jnp.argmin(dx * dx + dy * dy, axis=-1)  # (num_paths,)
            offsets = jnp.arange(num_points_filter, dtype=jnp.int32)
            idx_grid = nearest_idx[:, jnp.newaxis] + 1 + offsets[jnp.newaxis, :]  # (num_paths, 299)
            in_bounds = idx_grid < num_points_per_path
            safe_idx = jnp.minimum(idx_grid, num_points_per_path - 1)
            gathered_valid = jnp.take_along_axis(paths_valid, safe_idx, axis=-1)
            # Preserve exact algo_exact (-1.0 fill -> truthy) vs math_exact (False fill) semantics.
            if _mode.is_math_exact():
                valid_filtered = in_bounds & gathered_valid
            else:
                valid_filtered = jnp.where(in_bounds, gathered_valid, True)
        else:
            nearest_idx = None
            valid_filtered = paths_valid

        mask_all = paths_on_route & valid_filtered & pose_valid
        longest_path_idx = jnp.argmax(jnp.sum(mask_all, axis=-1))

        # Gather ONLY the target points (e.g. 10 points) from the single winning path.
        sample_offsets = (
            jnp.arange(1, self._num_target_path_points + 1, dtype=jnp.int32) * int(self._points_gap)
        )
        best_x = sdc_paths.x[longest_path_idx]
        best_y = sdc_paths.y[longest_path_idx]
        best_valid = paths_valid[longest_path_idx]
        best_on_route = paths_on_route[longest_path_idx, 0]

        if nearest_idx is not None:
            pts_idx = nearest_idx[longest_path_idx] + 1 + sample_offsets
            pts_in_bounds = pts_idx < num_points_per_path
            pts_safe = jnp.minimum(pts_idx, num_points_per_path - 1)
            gx = jnp.where(pts_in_bounds, best_x[pts_safe], jnp.float32(-1.0))
            gy = jnp.where(pts_in_bounds, best_y[pts_safe], jnp.float32(-1.0))
            gv = (
                pts_in_bounds & best_valid[pts_safe]
                if _mode.is_math_exact()
                else jnp.where(pts_in_bounds, best_valid[pts_safe], True)
            )
        else:
            pts_in_bounds = sample_offsets < num_points_per_path
            pts_safe = jnp.minimum(sample_offsets, num_points_per_path - 1)
            gx = jnp.where(pts_in_bounds, best_x[pts_safe], jnp.float32(0.0))
            gy = jnp.where(pts_in_bounds, best_y[pts_safe], jnp.float32(0.0))
            gv = pts_in_bounds & best_valid[pts_safe]

        pts_xy = jnp.stack([gx, gy], axis=-1)
        local_xy = _wm_geometry.transform_points(pose_matrix=pose2d.matrix, pts=pts_xy)
        pts_mask = best_on_route & gv & pose_valid
        path_target = jnp.where(pts_mask[:, jnp.newaxis], local_xy, jnp.float32(0.0))
        path_target = extractor.normalize_path(path_target, self._max_meters)
        return features.PathTargetFeatures(xy=path_target)

    def _reduce_and_filter_roadgraph_points(self, roadgraph: datatypes.RoadgraphPoints) -> datatypes.RoadgraphPoints:
        """Reduce and filter roadgraph points.

        Args:
            roadgraph: The roadgraph points.

        Returns:
            A reduced and filtered roadgraph points.

        """
        # Apply custom filter
        valid_filter = self._filter_roadgraph_points(roadgraph)
        new_valid = roadgraph.valid & valid_filter
        roadgraph = roadgraph.replace(valid=new_valid)

        # Calculate squared distances (preserves exact top_k ordering without sqrt)
        sq_dist = roadgraph.x * roadgraph.x + roadgraph.y * roadgraph.y
        sq_dist = jnp.where(roadgraph.valid, sq_dist, jnp.inf)

        if self._roadgraph_interval > 1:
            idx_to_keep = jnp.arange(0, sq_dist.shape[0], self._roadgraph_interval)
            mask = jnp.zeros_like(sq_dist, dtype=bool).at[idx_to_keep].set(True)
            masked_dist = jnp.where(mask, sq_dist, jnp.inf)
        else:
            masked_dist = sq_dist

        # Get top-k indices - we're trying to find the k closest points
        _, idx = jax.lax.top_k(-masked_dist, min(self._roadgraph_top_k, masked_dist.size))

        return jax.tree.map(lambda x: x[idx], roadgraph)

    def _filter_roadgraph_points(self, roadgraph: datatypes.RoadgraphPoints) -> jax.Array:
        """Filter roadgraph points based on element types specified in configuration.

        Args:
            roadgraph: The roadgraph points.

        Returns:
            A boolean array indicating the valid points based on element types.

        """
        if self._roadgraph_element_types is None:
            # No filtering if no types specified
            return jnp.ones_like(roadgraph.valid, dtype=bool)

        # Initialize with zeros (all False)
        result = jnp.zeros_like(roadgraph.valid, dtype=bool)

        # Add each type with logical OR
        for element_type in self._roadgraph_element_types:
            result = result | (roadgraph.types == element_type)

        return result
