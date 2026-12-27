# Copyright 2025 Valeo.


"""Module for added metrics in the simulator."""

import functools
import inspect
from typing import Any

import jax
import jax.numpy as jnp
from waymax import datatypes
from waymax import env as waymax_env
from waymax.metrics import abstract_metric
from waymax.metrics import imitation as _wm_imitation_metrics
from waymax.metrics import metric_factory as _wm_metric_factory
from waymax.metrics import overlap as _wm_overlap_metrics
from waymax.metrics import roadgraph as _wm_rg_metrics
from waymax.metrics import route as _wm_route_metrics
from waymax.utils import geometry

from vmax import _cuda_kernels as _ck
from vmax import mode as _mode
from vmax.simulator import constants, operations
from vmax.simulator.metrics import comfort as _comfort_mod
from vmax.simulator.metrics import driving_direction_compliance as _ddc_mod
from vmax.simulator.metrics import on_multiple_lanes as _oml_mod
from vmax.simulator.metrics import utils as _metric_utils

from .at_fault_collision import AtFaultCollisionMetric
from .collector import collect
from .comfort import ComfortMetric
from .driving_direction_compliance import DrivingDirectionComplianceMetric
from .on_multiple_lanes import OnMultipleLanesMetric
from .progress_ratio import ProgressRatioMetric
from .red_light import RunRedLightMetric, get_id_red_for_sdc
from .route import OffRouteMetric
from .speed_limit import SpeedLimitViolationMetric, infer_speed_limit_from_simulator_state
from .ttc import TimeToCollisionMetric


__all__ = [
    "AtFaultCollisionMetric",
    "ComfortMetric",
    "DesiredSpeedMetric",
    "DrivingDirectionComplianceMetric",
    "FollowLaneMetric",
    "OffRouteMetric",
    "OnMultipleLanesMetric",
    "ProgressRatioMetric",
    "RunRedLightMetric",
    "SpeedLimitViolationMetric",
    "TimeToCollisionMetric",
    "collect",
    "compute_distance_lane_to_follow",
    "desired_speed_constant_ttc",
    "get_id_red_for_sdc",
    "infer_speed_limit_from_simulator_state",
]

_VMAX_METRICS_REGISTRY: dict[str, abstract_metric.AbstractMetric] = {
    "run_red_light": RunRedLightMetric(),
    "ttc": TimeToCollisionMetric(),
    "at_fault_collision": AtFaultCollisionMetric(),
    "comfort": ComfortMetric(),
    "speed_limit": SpeedLimitViolationMetric(),
    "on_multiple_lanes": OnMultipleLanesMetric(),
    "driving_direction_compliance": DrivingDirectionComplianceMetric(),
    "progress_ratio_nuplan": ProgressRatioMetric(),
}

_SHARED_VMAX_CLASSES = {
    "speed_limit": SpeedLimitViolationMetric,
    "on_multiple_lanes": OnMultipleLanesMetric,
    "at_fault_collision": AtFaultCollisionMetric,
    "driving_direction_compliance": DrivingDirectionComplianceMetric,
    "comfort": ComfortMetric,
    "ttc": TimeToCollisionMetric,
}


def _unwrap_planning_env(env: Any) -> waymax_env.PlanningAgentEnvironment | None:
    from vmax.simulator.wrappers.base import Wrapper

    cur = env
    while hasattr(cur, "env"):
        if not (isinstance(cur, Wrapper) and type(cur).metrics is Wrapper.metrics):
            return None
        cur = cur.env
    if (
        isinstance(cur, waymax_env.PlanningAgentEnvironment)
        and type(cur).metrics is waymax_env.PlanningAgentEnvironment.metrics
        and hasattr(cur, "config")
        and hasattr(cur, "_compute_metrics_impl")
    ):
        return cur
    return None


def _partition_shared_metrics(
    metrics_to_run: tuple[str, ...],
) -> tuple[dict[str, abstract_metric.AbstractMetric], list[str]]:
    shared_objs: dict[str, abstract_metric.AbstractMetric] = {}
    other_names: list[str] = []
    for name in metrics_to_run:
        expected_cls = _SHARED_VMAX_CLASSES.get(name)
        if expected_cls is not None:
            reg_obj = _wm_metric_factory._METRICS_REGISTRY.get(name)
            if isinstance(reg_obj, expected_cls):
                shared_objs[name] = reg_obj
                continue
        other_names.append(name)
    return shared_objs, other_names


def _eval_shared_kinematic_metrics(
    state: datatypes.SimulatorState,
    shared_objs: dict[str, abstract_metric.AbstractMetric],
    sdc_index: jax.Array,
    *,
    fuse_overlap: bool,
    ego_on_ml: jax.Array | None,
) -> dict[str, abstract_metric.MetricResult]:
    """Compute overlap, at_fault_collision, and ttc sharing current-step slice, trig, and SAT."""
    out: dict[str, abstract_metric.MetricResult] = {}
    need_afc = "at_fault_collision" in shared_objs
    need_ttc = "ttc" in shared_objs
    if not (fuse_overlap or need_afc or need_ttc):
        return out

    sim_t = state.sim_trajectory
    cur_x, cur_y, cur_vx, cur_vy, cur_l, cur_w, cur_yaw, cur_v = datatypes.dynamic_slice(
        (sim_t.x, sim_t.y, sim_t.vel_x, sim_t.vel_y, sim_t.length, sim_t.width, sim_t.yaw, sim_t.valid),
        state.timestep,
        1,
        axis=-1,
    )
    x = cur_x[..., 0]
    y = cur_y[..., 0]
    vx = cur_vx[..., 0]
    vy = cur_vy[..., 0]
    length = cur_l[..., 0]
    width = cur_w[..., 0]
    yaw = cur_yaw[..., 0]
    valid = cur_v[..., 0]
    hl = 0.5 * jnp.abs(length)
    hw = 0.5 * jnp.abs(width)
    cb = jnp.cos(yaw)
    sb = jnp.sin(yaw)

    precomputed_overlaps = None
    if fuse_overlap or need_afc:
        is_sdc = state.object_metadata.is_sdc
        has_sdc = jnp.any(is_sdc)
        # Matches select_by_onehot identically even when no SDC is flagged.
        sdc_x = jnp.where(has_sdc, x[sdc_index], jnp.zeros_like(x[sdc_index]))
        sdc_y = jnp.where(has_sdc, y[sdc_index], jnp.zeros_like(y[sdc_index]))
        sdc_hl = jnp.where(has_sdc, hl[sdc_index], jnp.zeros_like(hl[sdc_index]))
        sdc_hw = jnp.where(has_sdc, hw[sdc_index], jnp.zeros_like(hw[sdc_index]))
        sdc_ca = jnp.where(has_sdc, cb[sdc_index], jnp.ones_like(cb[sdc_index]))
        sdc_sa = jnp.where(has_sdc, sb[sdc_index], jnp.zeros_like(sb[sdc_index]))
        precomputed_overlaps = geometry._sat_overlap_from_precomputed(
            sdc_x[jnp.newaxis],
            sdc_y[jnp.newaxis],
            sdc_hl[jnp.newaxis],
            sdc_hw[jnp.newaxis],
            sdc_ca[jnp.newaxis],
            sdc_sa[jnp.newaxis],
            x,
            y,
            hl,
            hw,
            cb,
            sb,
        )
        if fuse_overlap:
            sdc_valid = jnp.where(has_sdc, valid[sdc_index], jnp.bool_(False))
            ov_ind = jnp.any(precomputed_overlaps & (~is_sdc) & valid, axis=-1).astype(jnp.float32)
            out["overlap"] = abstract_metric.MetricResult.create_and_validate(ov_ind, sdc_valid)

    if need_afc:
        out["at_fault_collision"] = shared_objs["at_fault_collision"]._compute_with_shared(
            state,
            ego_on_multiple_lanes=ego_on_ml,
            precomputed_overlaps=precomputed_overlaps,
            cur_fields=(x, y, vx, vy, length, width, yaw, valid),
        )
    if need_ttc:
        ttc_res = shared_objs["ttc"]._compute_from_arrays(
            x, y, vx, vy, yaw, length, hl, hw, cb, sb, valid, sdc_index,
        )
        if _mode.is_math_exact():
            has_sdc = jnp.any(state.object_metadata.is_sdc)
            ttc_res = abstract_metric.MetricResult.create_and_validate(
                jnp.where(has_sdc, ttc_res.value, jnp.float32(5.0)),
                ttc_res.valid,
            )
        out["ttc"] = ttc_res
    return out


def _run_shared_rg_metrics(
    state: datatypes.SimulatorState,
    ego_x: jax.Array,
    ego_y: jax.Array,
    ego_z: jax.Array,
    ego_yaw: jax.Array,
    ego_corners_xy: jax.Array | None,
    *,
    need_lane_idx: bool,
    need_ddc: bool,
    fuse_offroad: bool,
    rg_prior: tuple[jax.Array, jax.Array, jax.Array] | None,
    return_max_rg_sq: bool,
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None]:
    num_rg_scans = int(need_lane_idx) + int(need_ddc) + int(fuse_offroad)
    if num_rg_scans >= 2 and state.shape == ():
        scan_out = _ddc_mod._fused_roadgraph_scan_1d(
            ego_x,
            ego_y,
            ego_z,
            ego_yaw,
            ego_corners_xy,
            state.roadgraph_points,
            need_lane_idx=need_lane_idx,
            need_ddc=need_ddc,
            need_offroad=fuse_offroad,
            rg_prior=rg_prior,
            return_max_sq=return_max_rg_sq,
        )
        if return_max_rg_sq:
            return scan_out
        return (*scan_out, None)

    max_rg_sq = jnp.float32(jnp.inf if num_rg_scans > 0 else 0.0) if return_max_rg_sq else None
    nearest_lane_idx = (
        _metric_utils.get_closest_lane_center_idx(jnp.array([ego_x, ego_y, ego_z]), state.roadgraph_points)
        if need_lane_idx
        else None
    )
    ego_wrongway = (
        _ddc_mod._is_ego_driving_into_oncoming_from_ego(ego_corners_xy, ego_z, ego_yaw, state.roadgraph_points)
        if need_ddc
        else None
    )
    return nearest_lane_idx, ego_wrongway, None, max_rg_sq


def _mask_no_sdc(val: jax.Array, has_sdc: jax.Array | None) -> jax.Array:
    return jnp.where(has_sdc, val, jnp.float32(0.0)) if has_sdc is not None else val


def _eval_shared_lane_and_comfort_metrics(
    state: datatypes.SimulatorState,
    shared_objs: dict[str, abstract_metric.AbstractMetric],
    *,
    need_comfort_reward: bool,
    fuse_offroad: bool = False,
    fuse_overlap: bool = False,
    rg_prior: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    return_max_rg_sq: bool = False,
) -> tuple[dict[str, abstract_metric.MetricResult], dict[str, jax.Array]]:
    metric_dict: dict[str, abstract_metric.MetricResult] = {}
    extras: dict[str, jax.Array] = {}

    sdc_index = operations.get_index(state.object_metadata.is_sdc)
    t = state.timestep
    sim_traj = state.sim_trajectory
    ego_x = sim_traj.x[sdc_index, t]
    ego_y = sim_traj.y[sdc_index, t]
    ego_z = sim_traj.z[sdc_index, t]
    ego_yaw = sim_traj.yaw[sdc_index, t]
    ego_speed = jnp.hypot(sim_traj.vel_x[sdc_index, t], sim_traj.vel_y[sdc_index, t])

    need_lane_idx = any(k in shared_objs for k in ("speed_limit", "on_multiple_lanes", "at_fault_collision"))
    need_ddc = "driving_direction_compliance" in shared_objs
    need_corners = fuse_offroad or need_ddc or "on_multiple_lanes" in shared_objs or "at_fault_collision" in shared_objs

    ego_corners_xy = None
    if need_corners:
        ego_5dof = jnp.array(
            [ego_x, ego_y, sim_traj.length[sdc_index, t], sim_traj.width[sdc_index, t], ego_yaw],
        )
        ego_corners_xy = geometry.corners_from_bbox(ego_5dof)

    nearest_lane_idx, ego_wrongway, offroad_val, max_rg_sq = _run_shared_rg_metrics(
        state,
        ego_x,
        ego_y,
        ego_z,
        ego_yaw,
        ego_corners_xy,
        need_lane_idx=need_lane_idx,
        need_ddc=need_ddc,
        fuse_offroad=fuse_offroad,
        rg_prior=rg_prior,
        return_max_rg_sq=return_max_rg_sq,
    )
    has_sdc = jnp.any(state.object_metadata.is_sdc) if _mode.is_math_exact() else None

    if max_rg_sq is not None:
        extras["max_rg_sq"] = max_rg_sq
    if offroad_val is not None:
        offroad_val = _mask_no_sdc(offroad_val, has_sdc)
        metric_dict["offroad"] = abstract_metric.MetricResult.create_and_validate(
            offroad_val,
            jnp.ones_like(offroad_val, dtype=jnp.bool_),
        )

    ego_on_ml = None
    if "on_multiple_lanes" in shared_objs or "at_fault_collision" in shared_objs:
        ego_on_ml = _oml_mod._is_ego_on_multiple_lanes_from_lane_idx(
            ego_corners_xy,
            state.roadgraph_points,
            nearest_lane_idx,
        )

    if "speed_limit" in shared_objs:
        metric_dict["speed_limit"] = shared_objs["speed_limit"]._compute_with_lane_idx(
            state,
            ego_speed,
            nearest_lane_idx,
        )
    if "on_multiple_lanes" in shared_objs:
        oml_res = shared_objs["on_multiple_lanes"]._from_ego_flag(ego_speed, ego_on_ml)
        metric_dict["on_multiple_lanes"] = abstract_metric.MetricResult.create_and_validate(
            _mask_no_sdc(oml_res.value, has_sdc),
            oml_res.valid,
        )
    if need_ddc:
        ddc_res = shared_objs["driving_direction_compliance"]._from_ego_wrongway(
            ego_speed,
            ego_wrongway,
        )
        metric_dict["driving_direction_compliance"] = abstract_metric.MetricResult(
            value=_mask_no_sdc(ddc_res.value, has_sdc),
            valid=ddc_res.valid,
        )

    metric_dict.update(
        _eval_shared_kinematic_metrics(
            state,
            shared_objs,
            sdc_index,
            fuse_overlap=fuse_overlap,
            ego_on_ml=ego_on_ml,
        ),
    )

    if "comfort" in shared_objs:
        sdc_past = _comfort_mod._extract_sdc_past_traj(state)
        kin = _comfort_mod._compute_comfort_kinematics(sdc_past, constants.TIME_DELTA)
        comfort_valid = jnp.all(sdc_past.valid)
        comfort_obj = shared_objs["comfort"]
        cmf_res = comfort_obj._metric_from_kinematics(kin, comfort_valid)
        cmf_valid = cmf_res.valid & has_sdc if has_sdc is not None else cmf_res.valid
        metric_dict["comfort"] = abstract_metric.MetricResult.create_and_validate(
            _mask_no_sdc(cmf_res.value, has_sdc),
            cmf_valid,
        )
        if need_comfort_reward:
            cmf_rew = comfort_obj._reward_from_kinematics(kin, comfort_valid).value
            extras["comfort_reward"] = _mask_no_sdc(cmf_rew, has_sdc)

    return metric_dict, extras


@functools.lru_cache(maxsize=8)
def _supports_curr_pidx(cls: type) -> bool:
    """Return True if ``ProgressionMetric._compute_from_min_sq`` accepts ``curr_pidx_per_path``."""
    fn = getattr(cls, "_compute_from_min_sq", None)
    if fn is None:
        return False
    try:
        return "curr_pidx_per_path" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _eval_shared_route_metrics_with_prev(
    state: datatypes.SimulatorState,
    route_names: list[str],
    *,
    need_prev_progression: bool = True,
) -> tuple[dict[str, abstract_metric.MetricResult], jax.Array | None]:
    """Computes active default Waymax route metrics (+ optional prev_progression) in ONE AD-safe sdc_paths scan."""
    sdc_paths = state.sdc_paths
    is_sdc = state.object_metadata.is_sdc
    sdc_idx = jnp.argmax(is_sdc, axis=-1)
    has_sdc = jnp.any(is_sdc, axis=-1)

    def _gather_row(arr: jax.Array) -> jax.Array:
        return jnp.where(has_sdc, arr[sdc_idx], jnp.zeros(arr.shape[-1], dtype=arr.dtype))

    sim_t = state.sim_trajectory
    sdc_x_row = _gather_row(sim_t.x)
    sdc_y_row = _gather_row(sim_t.y)
    sdc_v_row = _gather_row(sim_t.valid)
    cur_x, cur_y, cur_v = datatypes.dynamic_slice((sdc_x_row, sdc_y_row, sdc_v_row), state.timestep, 1, axis=-1)
    cur_x, cur_y, cur_v = cur_x[..., 0], cur_y[..., 0], cur_v[..., 0]
    if need_prev_progression:
        prev_x, prev_y, prev_v = datatypes.dynamic_slice(
            (sdc_x_row, sdc_y_row, sdc_v_row), state.timestep - 1, 1, axis=-1,
        )
        prev_x, prev_y, prev_v = prev_x[..., 0], prev_y[..., 0], prev_v[..., 0]
        qx = jnp.stack((cur_x, prev_x), axis=0)
        qy = jnp.stack((cur_y, prev_y), axis=0)
    else:
        qx = cur_x[jnp.newaxis]
        qy = cur_y[jnp.newaxis]

    prog_obj = _wm_metric_factory._METRICS_REGISTRY["sdc_progression"]
    pass_curr_pidx = _supports_curr_pidx(type(prog_obj))

    cur_pidx = None
    prev_pidx = None
    if _mode.is_math_exact():
        num_paths = sdc_paths.num_paths
        qx_b = jnp.broadcast_to(qx[:, jnp.newaxis], (qx.shape[0], num_paths))
        qy_b = jnp.broadcast_to(qy[:, jnp.newaxis], (qy.shape[0], num_paths))
        min_sq = geometry._polyline_min_sq_xy(
            qx_b,
            qy_b,
            sdc_paths.x[jnp.newaxis, :, :],
            sdc_paths.y[jnp.newaxis, :, :],
            sdc_paths.valid[jnp.newaxis, :, :],
            sdc_paths.ids[jnp.newaxis, :, :],
        )
    else:
        dx = sdc_paths.x[jnp.newaxis, :, :] - qx[:, jnp.newaxis, jnp.newaxis]
        dy = sdc_paths.y[jnp.newaxis, :, :] - qy[:, jnp.newaxis, jnp.newaxis]
        sq = jnp.where(sdc_paths.valid[jnp.newaxis, :, :], dx * dx + dy * dy, jnp.inf)
        if pass_curr_pidx:
            pidx = jnp.argmin(sq, axis=-1)
            min_sq = jnp.take_along_axis(sq, pidx[..., jnp.newaxis], axis=-1)[..., 0]
            cur_pidx = pidx[0]
            prev_pidx = pidx[1] if need_prev_progression else None
        else:
            min_sq = jnp.min(sq, axis=-1)

    cur_min_sq = min_sq[0]
    log_t = state.log_trajectory
    log_x_row = _gather_row(log_t.x)
    log_y_row = _gather_row(log_t.y)
    start_end_xy = (log_x_row[..., 0], log_y_row[..., 0], log_x_row[..., -1], log_y_row[..., -1])

    def _call_prog(px: jax.Array, py: jax.Array, pv: jax.Array, msq: jax.Array, pidx_i: jax.Array | None):
        if pass_curr_pidx:
            return prog_obj._compute_from_min_sq(
                state, px, py, pv, msq, sdc_start_end_xy=start_end_xy, curr_pidx_per_path=pidx_i,
            )
        return prog_obj._compute_from_min_sq(state, px, py, pv, msq, sdc_start_end_xy=start_end_xy)

    out: dict[str, abstract_metric.MetricResult] = {}
    for name in route_names:
        if name == "sdc_wrongway":
            out[name] = _wm_metric_factory._METRICS_REGISTRY[name]._compute_from_min_sq(cur_min_sq)
        elif name == "sdc_progression":
            out[name] = _call_prog(cur_x, cur_y, cur_v, cur_min_sq, cur_pidx)
        elif name == "sdc_off_route":
            out[name] = _wm_metric_factory._METRICS_REGISTRY[name]._compute_from_min_sq(
                sdc_paths, cur_v, cur_min_sq,
            )
    prev_prog = _call_prog(prev_x, prev_y, prev_v, min_sq[1], prev_pidx).value if need_prev_progression else None
    return out, prev_prog


_ALL14_METRIC_CLASSES = {
    "log_divergence": _wm_imitation_metrics.LogDivergenceMetric,
    "overlap": _wm_overlap_metrics.OverlapMetric,
    "offroad": _wm_rg_metrics.OffroadMetric,
    "sdc_wrongway": _wm_rg_metrics.WrongWayMetric,
    "sdc_progression": _wm_route_metrics.ProgressionMetric,
    "sdc_off_route": _wm_route_metrics.OffRouteMetric,
    "run_red_light": RunRedLightMetric,
    "ttc": TimeToCollisionMetric,
    "at_fault_collision": AtFaultCollisionMetric,
    "comfort": ComfortMetric,
    "speed_limit": SpeedLimitViolationMetric,
    "on_multiple_lanes": OnMultipleLanesMetric,
    "driving_direction_compliance": DrivingDirectionComplianceMetric,
    "progress_ratio_nuplan": ProgressRatioMetric,
}


def _can_use_all14_metrics_cuda(
    state: datatypes.SimulatorState,
    metrics_to_run: tuple[str, ...],
    rg_prior: tuple[jax.Array, jax.Array, jax.Array] | None,
) -> tuple[bool, list[str]]:
    """Return ``(ok, extra_metric_names)`` if the single-CTA all-14 CUDA kernel applies."""
    if _mode.is_math_exact() or state.shape != () or state.sdc_paths is None or state.log_traffic_light is None:
        return False, []
    std_hits = 0
    extra_names: list[str] = []
    for name in metrics_to_run:
        exp_cls = _ALL14_METRIC_CLASSES.get(name)
        if exp_cls is not None and type(_wm_metric_factory._METRICS_REGISTRY.get(name)) is exp_cls:
            std_hits += 1
        else:
            extra_names.append(name)
    if std_hits < 6:
        return False, []

    st, lt, rg, sp, tl = (
        state.sim_trajectory,
        state.log_trajectory,
        state.roadgraph_points,
        state.sdc_paths,
        state.log_traffic_light,
    )
    if (
        st.x.ndim != 2
        or st.x.shape[0] < 1
        or not (11 <= st.x.shape[1] <= 128)
        or lt.x.shape != st.x.shape
        or rg.x.ndim != 1
        or rg.x.shape[0] < 1
        or sp.x.ndim != 2
        or not (1 <= sp.x.shape[0] <= 128)
        or sp.x.shape[1] < 1
        or tl.state.ndim != 2
        or tl.state.shape[0] < 1
        or tl.state.shape[1] != st.x.shape[1]
        or tl.lane_ids.shape != tl.state.shape
    ):
        return False, []

    f32_arrays = (
        st.x, st.y, st.z, st.vel_x, st.vel_y, st.yaw, st.length, st.width,
        lt.x, lt.y, lt.vel_x, lt.vel_y,
        rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y,
        sp.x, sp.y, sp.arc_length,
    )
    if rg_prior is not None:
        f32_arrays = (*f32_arrays, rg_prior[0], rg_prior[1])
        if rg_prior[2].dtype != jnp.bool_:
            return False, []
    if any(a.dtype != jnp.float32 for a in f32_arrays):
        return False, []
    i32_arrays = (
        state.object_metadata.object_types, state.timestep,
        rg.ids, rg.types, sp.ids, tl.state, tl.lane_ids,
    )
    if any(a.dtype != jnp.int32 for a in i32_arrays):
        return False, []
    b8_arrays = (st.valid, lt.valid, state.object_metadata.is_sdc, rg.valid, sp.valid, sp.on_route)
    if any(a.dtype != jnp.bool_ for a in b8_arrays):
        return False, []
    if not _ck.can_use_cuda_ffi(*f32_arrays):
        return False, []
    return True, extra_names


def _grid_cache_valid_for_state(
    state: datatypes.SimulatorState,
    grid_cache: tuple[jax.Array, ...] | None,
) -> bool:
    if not isinstance(grid_cache, tuple) or len(grid_cache) != 13:
        return False
    (
        g_xyzi, g_dir, cell_offs, lc_qm, occ_bits, grid_origin, sdc_info,
        max_exp_spd, exp_cum, sp_start_d, sp_end_d, sp_last_valid, sp_chunk_bbox,
    ) = grid_cache
    t_dim = state.sim_trajectory.x.shape[1]
    p_dim = state.roadgraph_points.x.shape[0]
    m_paths, l_pts = state.sdc_paths.x.shape[0], state.sdc_paths.x.shape[1]
    c_ch = (l_pts + 31) // 32
    return (
        g_xyzi.shape == (p_dim, 4)
        and g_xyzi.dtype == jnp.float32
        and g_dir.shape == (p_dim, 2)
        and g_dir.dtype == jnp.float32
        and cell_offs.shape == (3, 1027)
        and cell_offs.dtype == jnp.int32
        and lc_qm.shape == (1026,)
        and lc_qm.dtype == jnp.uint8
        and occ_bits.shape == (3, 32)
        and occ_bits.dtype == jnp.uint32
        and grid_origin.shape == (2,)
        and grid_origin.dtype == jnp.float32
        and sdc_info.shape == (4,)
        and sdc_info.dtype == jnp.int32
        and max_exp_spd.shape == ()
        and max_exp_spd.dtype == jnp.float32
        and exp_cum.shape == (t_dim,)
        and exp_cum.dtype == jnp.float32
        and sp_start_d.shape == (m_paths,)
        and sp_start_d.dtype == jnp.float32
        and sp_end_d.shape == (m_paths,)
        and sp_end_d.dtype == jnp.float32
        and sp_last_valid.shape == (m_paths,)
        and sp_last_valid.dtype == jnp.int32
        and sp_chunk_bbox.shape == (2, m_paths, c_ch, 4)
        and sp_chunk_bbox.dtype == jnp.float32
        and _ck.can_use_cuda_ffi(g_xyzi, g_dir, max_exp_spd, exp_cum)
    )


def _compute_all14_metrics_cuda(
    state: datatypes.SimulatorState,
    metrics_to_run: tuple[str, ...],
    *,
    rg_prior: tuple[jax.Array, jax.Array, jax.Array] | None,
    need_comfort_reward: bool,
    need_prev_progression: bool,
    return_max_rg_sq: bool,
    grid_cache: tuple[jax.Array, ...] | None = None,
) -> tuple[dict[str, abstract_metric.MetricResult], dict[str, jax.Array]]:
    st, lt, rg, sp, tl = (
        state.sim_trajectory,
        state.log_trajectory,
        state.roadgraph_points,
        state.sdc_paths,
        state.log_traffic_light,
    )
    sp_on_route_1d = sp.on_route[:, 0] if sp.on_route.ndim == 2 else sp.on_route
    if (
        grid_cache is not None
        and rg_prior is None
        and not return_max_rg_sq
        and _grid_cache_valid_for_state(state, grid_cache)
    ):
        outs = _ck.all14_metrics_grid_cuda(
            st.x, st.y, st.z, st.vel_x, st.vel_y, st.yaw, st.length, st.width, st.valid,
            lt.x, lt.y, lt.valid,
            state.object_metadata.is_sdc, state.object_metadata.object_types, state.timestep,
            rg.x, rg.y, rg.dir_x, rg.dir_y, rg.ids, rg.types,
            sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_on_route_1d,
            tl.state, tl.lane_ids,
            grid_cache,
            need_comfort_reward=need_comfort_reward,
            need_prev_prog=need_prev_progression,
        )
    else:
        use_prior = rg_prior is not None
        p_dx, p_dy, p_same = rg_prior if use_prior else (rg.dir_x, rg.dir_y, rg.valid)
        outs = _ck.all14_metrics_algo_cuda(
            st.x, st.y, st.z, st.vel_x, st.vel_y, st.yaw, st.length, st.width, st.valid,
            lt.x, lt.y, lt.vel_x, lt.vel_y, lt.valid,
            state.object_metadata.is_sdc, state.object_metadata.object_types, state.timestep,
            rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
            p_dx, p_dy, p_same,
            sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp_on_route_1d,
            tl.state, tl.lane_ids,
            use_rg_prior=use_prior,
            need_comfort_reward=need_comfort_reward,
            need_prev_prog=need_prev_progression,
        )
    (
        ld_v, ld_m, ov_v, ov_m, off_v, ww_v, ww_m, pr_v, pr_m, or_v, or_m,
        rl_v, ttc_v, afc_v, cmf_v, cmf_m, sl_v, oml_v, ddc_v, prn_v,
        cmf_rew, prev_prog, max_rg_sq,
    ) = outs
    true_b = jnp.bool_(True)
    true_f = jnp.float32(1.0)
    all_res = {
        "log_divergence": abstract_metric.MetricResult.create_and_validate(ld_v, ld_m),
        "overlap": abstract_metric.MetricResult.create_and_validate(ov_v, ov_m),
        "offroad": abstract_metric.MetricResult.create_and_validate(off_v, true_b),
        "sdc_wrongway": abstract_metric.MetricResult.create_and_validate(ww_v, ww_m),
        "sdc_progression": abstract_metric.MetricResult.create_and_validate(pr_v, pr_m),
        "sdc_off_route": abstract_metric.MetricResult.create_and_validate(or_v, or_m),
        "run_red_light": abstract_metric.MetricResult.create_and_validate(rl_v, true_b),
        "ttc": abstract_metric.MetricResult.create_and_validate(ttc_v, true_b),
        "at_fault_collision": abstract_metric.MetricResult.create_and_validate(afc_v, true_b),
        "comfort": abstract_metric.MetricResult.create_and_validate(cmf_v, cmf_m),
        "speed_limit": abstract_metric.MetricResult.create_and_validate(sl_v, true_b),
        "on_multiple_lanes": abstract_metric.MetricResult.create_and_validate(oml_v, true_b),
        "driving_direction_compliance": abstract_metric.MetricResult(value=ddc_v, valid=true_f),
        "progress_ratio_nuplan": abstract_metric.MetricResult.create_and_validate(prn_v, true_b),
    }
    wanted = set(metrics_to_run)
    metric_dict = {k: v for k, v in all_res.items() if k in wanted}
    extras: dict[str, jax.Array] = {}
    if need_comfort_reward:
        extras["comfort_reward"] = cmf_rew
    if need_prev_progression:
        extras["prev_progression"] = prev_prog
    if return_max_rg_sq:
        extras["max_rg_sq"] = max_rg_sq
    return metric_dict, extras


def _try_all14_metrics_cuda(
    base_env: waymax_env.PlanningAgentEnvironment,
    state: datatypes.SimulatorState,
    metrics_tuple: tuple[str, ...],
    *,
    rg_prior: tuple[jax.Array, jax.Array, jax.Array] | None,
    need_comfort_reward: bool,
    need_prev_progression: bool,
    return_max_rg_sq: bool,
    grid_cache: tuple[jax.Array, ...] | None = None,
) -> tuple[dict[str, abstract_metric.MetricResult], dict[str, jax.Array]] | None:
    with _mode.precision_mode(_mode.get_precision_mode(base_env.config.precision_mode)):
        use_all14_cuda, extra_names = _can_use_all14_metrics_cuda(state, metrics_tuple, rg_prior)
        if not use_all14_cuda:
            return None
        std_keys = tuple(k for k in _ALL14_METRIC_CLASSES if k in set(metrics_tuple))

        def _pure_std(
            s: datatypes.SimulatorState,
            rp: tuple[jax.Array, jax.Array, jax.Array] | None,
            _gc: tuple[jax.Array, ...] | None,
        ):
            m_pure, e_pure = _compute_shared_metrics_pure(
                base_env,
                s,
                std_keys,
                need_comfort_reward=need_comfort_reward,
                need_prev_progression=need_prev_progression,
                rg_prior=rp,
                return_max_rg_sq=return_max_rg_sq,
            )
            ordered_m = {k: m_pure[k] for k in std_keys}
            ordered_e: dict[str, jax.Array] = {}
            if need_comfort_reward:
                ordered_e["comfort_reward"] = e_pure.get("comfort_reward", jnp.float32(0.0))
            if need_prev_progression:
                ordered_e["prev_progression"] = e_pure.get("prev_progression", jnp.float32(0.0))
            if return_max_rg_sq:
                ordered_e["max_rg_sq"] = e_pure.get("max_rg_sq", jnp.float32(0.0))
            return ordered_m, ordered_e

        @jax.custom_jvp
        def _cuda_std(
            s: datatypes.SimulatorState,
            rp: tuple[jax.Array, jax.Array, jax.Array] | None,
            gc: tuple[jax.Array, ...] | None,
        ):
            return _compute_all14_metrics_cuda(
                s,
                std_keys,
                rg_prior=rp,
                need_comfort_reward=need_comfort_reward,
                need_prev_progression=need_prev_progression,
                return_max_rg_sq=return_max_rg_sq,
                grid_cache=gc,
            )

        @_cuda_std.defjvp
        def _cuda_std_jvp(primals, tangents):
            return jax.jvp(_pure_std, primals, tangents)

        metric_dict, extras = _cuda_std(state, rg_prior, grid_cache)
        if extra_names:
            metric_dict = dict(metric_dict)
            metric_dict.update(base_env._compute_metrics_impl(state, metrics_to_run=extra_names))
        return metric_dict, extras


def _compute_shared_metrics_pure(
    base_env: waymax_env.PlanningAgentEnvironment,
    state: datatypes.SimulatorState,
    metrics_tuple: tuple[str, ...],
    *,
    need_comfort_reward: bool = False,
    need_prev_progression: bool = False,
    rg_prior: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    return_max_rg_sq: bool = False,
) -> tuple[dict[str, abstract_metric.MetricResult], dict[str, jax.Array]]:
    shared_objs, other_names = _partition_shared_metrics(metrics_tuple)
    route_names: list[str] = []
    if state.shape == () and state.sdc_paths is not None:
        route_classes = {
            "sdc_wrongway": _wm_rg_metrics.WrongWayMetric,
            "sdc_progression": _wm_route_metrics.ProgressionMetric,
            "sdc_off_route": _wm_route_metrics.OffRouteMetric,
        }
        remaining_other: list[str] = []
        for name in other_names:
            cls = route_classes.get(name)
            if cls is not None and isinstance(_wm_metric_factory._METRICS_REGISTRY.get(name), cls):
                route_names.append(name)
            else:
                remaining_other.append(name)
        other_names = remaining_other
    compute_prev_prog = need_prev_progression and ("sdc_progression" in route_names)
    if len(shared_objs) < 2 and not (need_comfort_reward and "comfort" in shared_objs) and not route_names:
        return base_env._compute_metrics_impl(state, metrics_to_run=list(metrics_tuple)), {}

    with _mode.precision_mode(_mode.get_precision_mode(base_env.config.precision_mode)):
        has_rg_shared = any(
            k in shared_objs
            for k in ("speed_limit", "on_multiple_lanes", "at_fault_collision", "driving_direction_compliance")
        )
        fuse_offroad = (
            not _mode.is_math_exact()
            and state.shape == ()
            and has_rg_shared
            and "offroad" in other_names
            and isinstance(_wm_metric_factory._METRICS_REGISTRY.get("offroad"), _wm_rg_metrics.OffroadMetric)
        )
        fuse_overlap = (
            state.shape == ()
            and ("at_fault_collision" in shared_objs or "ttc" in shared_objs)
            and "overlap" in other_names
            and isinstance(_wm_metric_factory._METRICS_REGISTRY.get("overlap"), _wm_overlap_metrics.OverlapMetric)
        )
        if fuse_offroad or fuse_overlap:
            other_names = [
                n
                for n in other_names
                if not ((fuse_offroad and n == "offroad") or (fuse_overlap and n == "overlap"))
            ]

        metric_dict: dict[str, abstract_metric.MetricResult] = {}
        extras: dict[str, jax.Array] = {}
        if other_names:
            metric_dict.update(base_env._compute_metrics_impl(state, metrics_to_run=other_names))
        if route_names:
            route_dict, prev_prog = _eval_shared_route_metrics_with_prev(
                state, route_names, need_prev_progression=compute_prev_prog,
            )
            metric_dict.update(route_dict)
            if prev_prog is not None:
                extras["prev_progression"] = prev_prog
        if shared_objs or fuse_offroad or fuse_overlap:
            shared_dict, shared_extras = _eval_shared_lane_and_comfort_metrics(
                state,
                shared_objs,
                need_comfort_reward=need_comfort_reward,
                fuse_offroad=fuse_offroad,
                fuse_overlap=fuse_overlap,
                rg_prior=rg_prior,
                return_max_rg_sq=return_max_rg_sq,
            )
            metric_dict.update(shared_dict)
            extras.update(shared_extras)
        if return_max_rg_sq and "max_rg_sq" not in extras:
            extras["max_rg_sq"] = jnp.float32(jnp.inf if ("offroad" in other_names) else 0.0)
        return metric_dict, extras


def compute_shared_metrics(
    env: Any,
    state: datatypes.SimulatorState,
    *,
    need_comfort_reward: bool = False,
    need_prev_progression: bool = False,
    rg_prior: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    return_max_rg_sq: bool = False,
    grid_cache: tuple[jax.Array, ...] | None = None,
) -> tuple[dict[str, abstract_metric.MetricResult], dict[str, jax.Array]]:
    """Compute environment metrics sharing ego state, lane-center lookup, route scans, and SavGol kinematics.

    Falls back transparently to ``env.metrics(state)`` if the environment is not
    backed by ``PlanningAgentEnvironment`` or custom metric classes override the
    default V-Max metrics.
    """
    base_env = _unwrap_planning_env(env)
    if base_env is None:
        return env.metrics(state), {}

    metrics_tuple = tuple(base_env.config.metrics.metrics_to_run)
    cuda_res = _try_all14_metrics_cuda(
        base_env,
        state,
        metrics_tuple,
        rg_prior=rg_prior,
        need_comfort_reward=need_comfort_reward,
        need_prev_progression=need_prev_progression,
        return_max_rg_sq=return_max_rg_sq,
        grid_cache=grid_cache,
    )
    if cuda_res is not None:
        return cuda_res

    return _compute_shared_metrics_pure(
        base_env,
        state,
        metrics_tuple,
        need_comfort_reward=need_comfort_reward,
        need_prev_progression=need_prev_progression,
        rg_prior=rg_prior,
        return_max_rg_sq=return_max_rg_sq,
    )


def get_metrics(metric_name: str) -> abstract_metric.AbstractMetric:
    if metric_name in _VMAX_METRICS_REGISTRY:
        return _VMAX_METRICS_REGISTRY[metric_name]
    else:
        raise ValueError(f"Metric {metric_name} not registered.")
