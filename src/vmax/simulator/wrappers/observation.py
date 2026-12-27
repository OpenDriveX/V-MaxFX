# Copyright 2025 Valeo.


"""Base observation wrapper for the agent."""

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from waymax import datatypes
from waymax import env as waymax_env

from vmax import _cuda_kernels as _ck
from vmax import mode as _mode
from vmax.simulator.features import extractor
from vmax.simulator.wrappers.base import Wrapper


_OBJ_FEAT_CODES = {
    "xy": (1, 2),
    "vel_xy": (2, 2),
    "yaw": (3, 1),
    "length": (4, 1),
    "width": (5, 1),
    "object_types": (6, 4),
    "valid": (7, 1),
}
_RG_FEAT_CODES = {"xy": (1, 2), "dir_xy": (2, 2), "types": (3, 8), "ids": (4, 1), "valid": (5, 1)}
_TL_FEAT_CODES = {"xy": (1, 2), "state": (2, 8), "ids": (3, 1), "valid": (4, 1)}


def _pack_feature_codes(keys: list[str], table: dict[str, tuple[int, int]]) -> tuple[int, int] | None:
    if len(keys) > 15:
        return None
    packed = 0
    total_dim = 0
    for i, key in enumerate(keys):
        entry = table.get(key)
        if entry is None:
            return None
        code, dim = entry
        packed |= code << (4 * i)
        total_dim += dim
    return packed, total_dim


def pack_vec_obs_cuda_attrs(
    obs_wrapper: "ObservationWrapper",
    *,
    n_obj: int,
    max_past_steps: int,
    p_rg: int,
    l_pts: int,
    n_tl: int,
) -> dict[str, Any] | None:
    """Return packed CUDA FFI attributes for ``VecFeaturesExtractor``, or ``None`` if unsupported."""
    from vmax.simulator.features.extractor.vec_extractor import VecFeaturesExtractor

    if not obs_wrapper._flatten_observation:
        return None
    fe = obs_wrapper.features_extractor
    if (
        type(fe) is not VecFeaturesExtractor
        or fe._meters_box is not None
        or fe._roadgraph_interval != 1
        or fe._roadgraph_element_types is not None
    ):
        return None
    max_meters = float(fe._max_meters)
    if (
        n_obj > 256
        or n_tl > 256
        or not (math.isfinite(max_meters) and max_meters > 0.0)
        or not (1 <= fe._obs_past_num_steps <= max_past_steps)
        or fe._num_closest_objects < 0
        or (fe._num_closest_objects + 1) > n_obj
        or not (0 <= fe._roadgraph_top_k <= min(256, p_rg))
        or fe._num_closest_traffic_lights < 0
        or fe._num_closest_traffic_lights > n_tl
        or fe._num_target_path_points < 0
        or fe._points_gap < 0
        or (fe._path_target_features_key and l_pts < 299)
        or (
            fe._path_target_features_key
            and fe._num_target_path_points > 0
            and (fe._points_gap < 1 or fe._points_gap * fe._num_target_path_points >= 299)
        )
    ):
        return None
    obj_pack = _pack_feature_codes(fe._object_features_key, _OBJ_FEAT_CODES)
    rg_pack = _pack_feature_codes(fe._roadgraph_features_key, _RG_FEAT_CODES)
    tl_pack = _pack_feature_codes(fe._traffic_lights_features_key, _TL_FEAT_CODES)
    if obj_pack is None or rg_pack is None or tl_pack is None:
        return None
    has_pt = 0
    if fe._path_target_features_key:
        if fe._path_target_features_key != ["xy"]:
            return None
        has_pt = 1
    obs_dim = int(obs_wrapper.observation_spec())
    calc_dim = (
        (fe._num_closest_objects + 1) * fe._obs_past_num_steps * obj_pack[1]
        + fe._roadgraph_top_k * rg_pack[1]
        + fe._num_closest_traffic_lights * fe._obs_past_num_steps * tl_pack[1]
        + (fe._num_target_path_points * 2 if has_pt else 0)
    )
    if calc_dim != obs_dim or obs_dim <= 0:
        return None
    return {
        "past_steps": np.int32(fe._obs_past_num_steps),
        "num_closest_obj": np.int32(fe._num_closest_objects),
        "rg_top_k": np.int32(fe._roadgraph_top_k),
        "num_closest_tl": np.int32(fe._num_closest_traffic_lights),
        "num_target_pts": np.int32(fe._num_target_path_points),
        "points_gap": np.int32(fe._points_gap),
        "max_meters": np.float32(fe._max_meters),
        "obj_feat_packed": np.int64(obj_pack[0]),
        "rg_feat_packed": np.int32(rg_pack[0]),
        "tl_feat_packed": np.int32(tl_pack[0]),
        "has_path_target": np.int32(has_pt),
        "obj_feat_dim": np.int32(obj_pack[1]),
        "rg_feat_dim": np.int32(rg_pack[1]),
        "tl_feat_dim": np.int32(tl_pack[1]),
        "obs_dim": np.int32(obs_dim),
    }


class ObservationWrapper(Wrapper):
    """Observation wrapper that applies a feature extractor to the simulator state."""

    def __init__(
        self,
        env: waymax_env.PlanningAgentEnvironment,
        obs_type: str,
        obs_past_num_steps: int = 1,
        objects: dict | None = None,
        roadgraphs: dict | None = None,
        traffic_lights: dict | None = None,
        path_target: dict | None = None,
    ) -> None:
        """Initialize the base observation wrapper.

        Args:
            env: Environment to wrap.
            obs_type: Type of observation to extract.
            obs_past_num_steps: Number of past steps to consider.
            objects_config: Configuration for objects.
            roadgraphs_config: Configuration for roadgraphs.
            traffic_lights_config: Configuration for traffic lights.
            path_target_config: Configuration for the path target.

        """
        super().__init__(env)
        self._precision_mode = _mode.resolve_env_precision_mode(env)
        self._features_extractor = extractor.get_extractor(obs_type)(
            obs_past_num_steps=obs_past_num_steps,
            objects_config=objects,
            roadgraphs_config=roadgraphs,
            traffic_lights_config=traffic_lights,
            path_target_config=path_target,
        )

        if obs_type in ["idm", "pdm"]:
            self._flatten_observation = False
        else:
            self._flatten_observation = True

    @property
    def features_extractor(self) -> extractor.AbstractFeaturesExtractor:
        """Return the features extractor."""
        return self._features_extractor

    def observation_spec(self) -> int:
        """Return the observation space size.

        This method calculates the size of the flattened observation vector
        that will be returned for a given scenario state.

        Args:
            scenario: The current simulator state.

        Returns:
            The observation space size (integer dimension of the observation vector).
        """
        # Calculate the size analytically instead of empirically if possible
        extractor = self.features_extractor
        if hasattr(extractor, "observation_spec"):
            return int(extractor.observation_spec())

        # Get sizes from the extractor
        object_features_size = extractor.get_features_size(extractor._object_features_key)
        roadgraph_features_size = extractor.get_features_size(extractor._roadgraph_features_key)
        traffic_lights_features_size = extractor.get_features_size(extractor._traffic_lights_features_key)
        path_target_feature_size = extractor.get_features_size(extractor._path_target_features_key)

        # Calculate total size
        sdc_size = 1 * extractor._obs_past_num_steps * object_features_size
        other_objects_size = extractor._num_closest_objects * extractor._obs_past_num_steps * object_features_size
        roadgraph_size = extractor._roadgraph_top_k * roadgraph_features_size
        traffic_lights_size = (
            extractor._num_closest_traffic_lights * extractor._obs_past_num_steps * traffic_lights_features_size
        )
        path_target_size = extractor._num_target_path_points * path_target_feature_size

        # Return total size
        return sdc_size + other_objects_size + roadgraph_size + traffic_lights_size + path_target_size

    def observe(self, simulator_state: datatypes.SimulatorState, key: jax.Array = None) -> jax.Array:
        """Generate observation vector from simulator state.

        This method extracts features from the simulator state and concatenates them
        into a single flat vector for use by agents. The features include:
        - SDC trajectory features
        - Other agents' trajectory features
        - Roadgraph features
        - Traffic light features
        - GPS path features

        Args:
            simulator_state: Current simulator state.
            key: Random key for observation noise. If None, no noise will be added.

        Returns:
            A flattened array containing all observation features concatenated.

        """
        with _mode.precision_mode(_mode.get_precision_mode(self._precision_mode)):
            features = self._features_extractor.extract_features(simulator_state, key)

        if not self._flatten_observation:
            return features

        sdc_traj_matrix, other_traj_matrix, rg_matrix, tl_matrix, gps_path_matrix = features

        # Features reshape by batch dimension - and flatten
        sdc_traj_matrix = jnp.reshape(sdc_traj_matrix, (*simulator_state.batch_dims, -1))
        other_traj_matrix = jnp.reshape(other_traj_matrix, (*simulator_state.batch_dims, -1))
        rg_matrix = jnp.reshape(rg_matrix, (*simulator_state.batch_dims, -1))
        tl_matrix = jnp.reshape(tl_matrix, (*simulator_state.batch_dims, -1))
        gps_path_matrix = jnp.reshape(gps_path_matrix, (*simulator_state.batch_dims, -1))

        # Flatten all the matrices
        return jnp.concatenate(
            [sdc_traj_matrix, other_traj_matrix, rg_matrix, tl_matrix, gps_path_matrix],
            axis=len(simulator_state.batch_dims),
        )

    def _observe_with_max_rg_sq(
        self,
        simulator_state: datatypes.SimulatorState,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute observation alongside the max squared roadgraph distance used for certification."""
        from vmax.simulator.features.extractor.vec_extractor import VecFeaturesExtractor

        if type(self._features_extractor) is not VecFeaturesExtractor or simulator_state.shape != ():
            return self.observe(simulator_state), jnp.float32(jnp.inf)

        with _mode.precision_mode(_mode.get_precision_mode(self._precision_mode)):
            features, max_rg_sq = self._features_extractor._extract_features_direct(
                simulator_state,
                return_max_rg_sq=True,
            )

        if not self._flatten_observation:
            return features, max_rg_sq

        sdc_traj_matrix, other_traj_matrix, rg_matrix, tl_matrix, gps_path_matrix = features
        sdc_traj_matrix = jnp.reshape(sdc_traj_matrix, (*simulator_state.batch_dims, -1))
        other_traj_matrix = jnp.reshape(other_traj_matrix, (*simulator_state.batch_dims, -1))
        rg_matrix = jnp.reshape(rg_matrix, (*simulator_state.batch_dims, -1))
        tl_matrix = jnp.reshape(tl_matrix, (*simulator_state.batch_dims, -1))
        gps_path_matrix = jnp.reshape(gps_path_matrix, (*simulator_state.batch_dims, -1))
        obs = jnp.concatenate(
            [sdc_traj_matrix, other_traj_matrix, rg_matrix, tl_matrix, gps_path_matrix],
            axis=len(simulator_state.batch_dims),
        )
        return obs, max_rg_sq

    def _observe_with_grid_cache(
        self,
        simulator_state: datatypes.SimulatorState,
        grid_cache: tuple[jax.Array, ...] | None,
    ) -> jax.Array:
        """Compute observation using a prebuilt 2D spatial grid on CUDA GPU when eligible."""
        if (
            grid_cache is None
            or not isinstance(grid_cache, tuple)
            or len(grid_cache) != 13
            or type(self).observe is not ObservationWrapper.observe
            or simulator_state.shape != ()
            or simulator_state.sdc_paths is None
            or simulator_state.log_traffic_light is None
            or simulator_state.roadgraph_points is None
        ):
            return self.observe(simulator_state)

        with _mode.precision_mode(_mode.get_precision_mode(self._precision_mode)):
            if _mode.is_math_exact():
                return self.observe(simulator_state)
            st = simulator_state.sim_trajectory
            rg = simulator_state.roadgraph_points
            sp = simulator_state.sdc_paths
            tl = simulator_state.log_traffic_light
            if (
                st.x.ndim != 2
                or st.x.shape[0] < 1
                or not (1 <= st.x.shape[1] <= 128)
                or rg.x.ndim != 1
                or rg.x.shape[0] < 1
                or sp.x.ndim != 2
                or not (1 <= sp.x.shape[0] <= 128)
                or sp.x.shape[1] < 1
                or tl.state.ndim != 2
                or tl.state.shape[0] < 1
                or tl.state.shape[1] != st.x.shape[1]
            ):
                return self.observe(simulator_state)
            obs_attrs = pack_vec_obs_cuda_attrs(
                self,
                n_obj=int(st.x.shape[0]),
                max_past_steps=int(st.x.shape[1]),
                p_rg=int(rg.x.shape[0]),
                l_pts=int(sp.x.shape[1]),
                n_tl=int(tl.state.shape[0]),
            )
            if obs_attrs is None:
                return self.observe(simulator_state)
            sp_onr = sp.on_route[:, 0] if sp.on_route.ndim == 2 else sp.on_route
            g_xyzi, _, cell_offs, _, occ_bits, grid_origin, sdc_info, _, _, _, _, _, sp_chunk_bbox = grid_cache
            p_dim = rg.x.shape[0]
            m_paths, l_pts = sp.x.shape[0], sp.x.shape[1]
            c_ch = (l_pts + 31) // 32
            if (
                g_xyzi.shape != (p_dim, 4)
                or cell_offs.shape != (3, 1027)
                or occ_bits.shape != (3, 32)
                or grid_origin.shape != (2,)
                or sdc_info.shape != (4,)
                or sp_chunk_bbox.shape != (2, m_paths, c_ch, 4)
            ):
                return self.observe(simulator_state)
            f32_arrs = (
                st.x, st.y, st.vel_x, st.vel_y, st.yaw, st.length, st.width,
                rg.x, rg.y, rg.dir_x, rg.dir_y,
                sp.x, sp.y, tl.x, tl.y, g_xyzi, grid_origin, sp_chunk_bbox,
            )
            i32_arrs = (
                simulator_state.object_metadata.object_types,
                simulator_state.timestep,
                rg.ids, rg.types, tl.state, tl.lane_ids, cell_offs, sdc_info,
            )
            b8_arrs = (st.valid, rg.valid, sp.valid, sp_onr, tl.valid)
            if (
                any(a.dtype != jnp.float32 for a in f32_arrs)
                or any(a.dtype != jnp.int32 for a in i32_arrs)
                or any(a.dtype != jnp.bool_ for a in b8_arrs)
                or occ_bits.dtype != jnp.uint32
                or not _ck.can_use_cuda_ffi(*f32_arrs)
            ):
                return self.observe(simulator_state)

            @jax.custom_jvp
            def _cuda_obs(s: datatypes.SimulatorState, gc: tuple[jax.Array, ...]) -> jax.Array:
                s_st = s.sim_trajectory
                s_rg = s.roadgraph_points
                s_sp = s.sdc_paths
                s_tl = s.log_traffic_light
                s_onr = s_sp.on_route[:, 0] if s_sp.on_route.ndim == 2 else s_sp.on_route
                return _ck.vec_obs_grid_cuda(
                    s_st.x, s_st.y, s_st.vel_x, s_st.vel_y, s_st.yaw, s_st.length, s_st.width, s_st.valid,
                    s.object_metadata.object_types, s.timestep,
                    s_rg.x, s_rg.y, s_rg.dir_x, s_rg.dir_y, s_rg.ids, s_rg.types, s_rg.valid,
                    s_sp.x, s_sp.y, s_sp.valid, s_onr,
                    s_tl.x, s_tl.y, s_tl.state, s_tl.lane_ids, s_tl.valid,
                    gc[0], gc[2], gc[4], gc[5], gc[6], gc[12],
                    obs_attrs=obs_attrs,
                )

            @_cuda_obs.defjvp
            def _cuda_obs_jvp(primals, tangents):
                return jax.jvp(lambda s, _gc: self.observe(s), primals, tangents)

            return _cuda_obs(simulator_state, grid_cache)
