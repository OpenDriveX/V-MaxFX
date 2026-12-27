# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Module for driving direction compliance metric."""

import jax
import jax.numpy as jnp
from waymax import datatypes
from waymax.metrics import abstract_metric
from waymax.utils import geometry

from vmax import _cuda_kernels as _ck
from vmax import mode as _mode
from vmax.simulator import constants, operations
from vmax.simulator.metrics import utils


class DrivingDirectionComplianceMetric(abstract_metric.AbstractMetric):
    """Indicates if the ego vehicle is driving into oncoming traffic, and if so, what distance was parcoured."""

    def compute(self, simulator_state: datatypes.SimulatorState) -> abstract_metric.MetricResult:
        sdc_index = operations.get_index(simulator_state.object_metadata.is_sdc)
        t = simulator_state.timestep
        sim_traj = simulator_state.sim_trajectory
        vx = sim_traj.vel_x[sdc_index, t]
        vy = sim_traj.vel_y[sdc_index, t]
        ego_speed = jnp.hypot(vx, vy)
        ego_wrongway = is_ego_driving_into_oncoming_traffic(simulator_state)
        res = self._from_ego_wrongway(ego_speed, ego_wrongway)
        if _mode.is_math_exact():
            has_sdc = jnp.any(simulator_state.object_metadata.is_sdc)
            return abstract_metric.MetricResult(
                value=jnp.where(has_sdc, res.value, jnp.float32(0.0)),
                valid=res.valid,
            )
        return res

    def _from_ego_wrongway(self, ego_speed: jax.Array, ego_wrongway: jax.Array) -> abstract_metric.MetricResult:
        value = constants.TIME_DELTA * ego_speed * ego_wrongway
        valid = jnp.ones_like(value)
        return abstract_metric.MetricResult(value=value, valid=valid)


def _argmin_2way(a, b):
    da1, ia1, dm1, im1 = a
    da2, ia2, dm2, im2 = b
    a1_nan = jnp.isnan(da1)
    a2_nan = jnp.isnan(da2)
    take_a2 = (a2_nan & (~a1_nan)) | ((a1_nan & a2_nan) & (ia2 < ia1)) | (da2 < da1) | ((da2 == da1) & (ia2 < ia1))
    m1_nan = jnp.isnan(dm1)
    m2_nan = jnp.isnan(dm2)
    take_m2 = (m2_nan & (~m1_nan)) | ((m1_nan & m2_nan) & (im2 < im1)) | (dm2 < dm1) | ((dm2 == dm1) & (im2 < im1))
    return (
        jnp.where(take_a2, da2, da1),
        jnp.where(take_a2, ia2, ia1),
        jnp.where(take_m2, dm2, dm1),
        jnp.where(take_m2, im2, im1),
    )


def _argmin_2way_canon(a, b):
    """2-way (dist, idx) argmin reducer assuming NaNs were pre-mapped to -inf."""
    da1, ia1, dm1, im1 = a
    da2, ia2, dm2, im2 = b
    take_a2 = (da2 < da1) | ((da2 == da1) & (ia2 < ia1))
    take_m2 = (dm2 < dm1) | ((dm2 == dm1) & (im2 < im1))
    return (
        jnp.where(take_a2, da2, da1),
        jnp.where(take_a2, ia2, ia1),
        jnp.where(take_m2, dm2, dm1),
        jnp.where(take_m2, im2, im1),
    )


def _argmin_tuple_canon(a, b):
    """Generic multi-way (dist, idx, ...) argmin reducer assuming NaNs were pre-mapped to -inf."""
    out = []
    for k in range(0, len(a), 2):
        d1, i1 = a[k], a[k + 1]
        d2, i2 = b[k], b[k + 1]
        take2 = (d2 < d1) | ((d2 == d1) & (i2 < i1))
        out.append(jnp.where(take2, d2, d1))
        out.append(jnp.where(take2, i2, i1))
    return tuple(out)


def _ddc_wrongway_from_indices(
    ego_corners_xy: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
    idx_al: jax.Array,
    idx_mi: jax.Array,
) -> jax.Array:
    """Evaluate oncoming-lane flag from precomputed aligned/misaligned corner lane indices."""
    threshold = utils.LANE_WIDTH / 2 + utils.MARGIN

    def _max_lat(idx: jax.Array) -> jax.Array:
        cx = roadgraph_points.x[idx]
        cy = roadgraph_points.y[idx]
        tx = roadgraph_points.dir_x[idx]
        ty = roadgraph_points.dir_y[idx]
        return jnp.max(jnp.abs((ego_corners_xy[:, 0] - cx) * (-ty) + (ego_corners_xy[:, 1] - cy) * tx))

    return (_max_lat(idx_al) > threshold) & (_max_lat(idx_mi) <= threshold)


def _offroad_algo_exact_from_edge_indices(
    ego_corners_xy: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
    nearest_indices: jax.Array,
    *,
    rg_prior: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Exact replica of waymax algo_exact OffroadMetric signed-distance test from nearest edge indices."""
    nearest_x = roadgraph_points.x[nearest_indices]
    nearest_y = roadgraph_points.y[nearest_indices]
    nearest_vx = roadgraph_points.dir_x[nearest_indices]
    nearest_vy = roadgraph_points.dir_y[nearest_indices]
    if rg_prior is None:
        prior_indices = jnp.maximum(0, nearest_indices - 1)
        prior_vx = roadgraph_points.dir_x[prior_indices]
        prior_vy = roadgraph_points.dir_y[prior_indices]
        prior_same = roadgraph_points.ids[nearest_indices] == roadgraph_points.ids[prior_indices]
    else:
        prior_dir_x, prior_dir_y, prior_same_arr = rg_prior
        prior_vx = prior_dir_x[nearest_indices]
        prior_vy = prior_dir_y[nearest_indices]
        prior_same = prior_same_arr[nearest_indices]

    to_edge_x = ego_corners_xy[:, 0] - nearest_x
    to_edge_y = ego_corners_xy[:, 1] - nearest_y
    cross_product = to_edge_x * nearest_vy - to_edge_y * nearest_vx
    cross_product_prior = to_edge_x * prior_vy - to_edge_y * prior_vx
    offroad_sign = jnp.sign(
        jnp.where(
            prior_same & (cross_product_prior < cross_product),
            cross_product_prior,
            cross_product,
        ),
    )
    dist_x = nearest_x - ego_corners_xy[:, 0]
    dist_y = nearest_y - ego_corners_xy[:, 1]
    signed_dist = jnp.sqrt(dist_x * dist_x + dist_y * dist_y) * offroad_sign
    return jnp.any(signed_dist > 0.0).astype(jnp.float32)


def _can_use_fused_rg_scan_cuda(
    ego_x: jax.Array,
    ego_y: jax.Array,
    ego_z: jax.Array,
    ego_yaw: jax.Array,
    ego_corners_xy: jax.Array | None,
    roadgraph_points: datatypes.RoadgraphPoints,
) -> bool:
    """Return True if the fused CUDA roadgraph scan kernel can execute safely and bit-exactly."""
    rg_x = roadgraph_points.x
    if rg_x.ndim != 1 or rg_x.shape[0] <= 0 or ego_corners_xy is None:
        return False
    if (
        ego_x.dtype != jnp.float32
        or ego_y.dtype != jnp.float32
        or ego_z.dtype != jnp.float32
        or ego_yaw.dtype != jnp.float32
        or ego_corners_xy.dtype != jnp.float32
        or rg_x.dtype != jnp.float32
        or roadgraph_points.y.dtype != jnp.float32
        or roadgraph_points.z.dtype != jnp.float32
        or roadgraph_points.dir_x.dtype != jnp.float32
        or roadgraph_points.dir_y.dtype != jnp.float32
        or roadgraph_points.types.dtype != jnp.int32
        or roadgraph_points.valid.dtype != jnp.bool_
    ):
        return False
    return _ck.can_use_cuda_ffi(
        ego_x,
        ego_y,
        ego_z,
        ego_yaw,
        ego_corners_xy,
        rg_x,
        roadgraph_points.y,
        roadgraph_points.z,
        roadgraph_points.dir_x,
        roadgraph_points.dir_y,
    )


def _fused_roadgraph_scan_1d_cuda(
    ego_x: jax.Array,
    ego_y: jax.Array,
    ego_z: jax.Array,
    ego_yaw: jax.Array,
    ego_corners_xy: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
    *,
    need_lane_idx: bool,
    need_ddc: bool,
    need_offroad: bool,
    rg_prior: tuple[jax.Array, jax.Array, jax.Array] | None,
    return_max_sq: bool,
) -> tuple[jax.Array | None, ...]:
    c_lane_idx, c_idx_al, c_idx_mi, c_idx_ed, max_win_sq = _ck.fused_rg_scan_cuda(
        ego_x,
        ego_y,
        ego_z,
        jnp.cos(ego_yaw),
        jnp.sin(ego_yaw),
        ego_corners_xy,
        roadgraph_points.x,
        roadgraph_points.y,
        roadgraph_points.z,
        roadgraph_points.dir_x,
        roadgraph_points.dir_y,
        roadgraph_points.types,
        roadgraph_points.valid,
        need_lane_idx=need_lane_idx,
        need_ddc=need_ddc,
        need_offroad=need_offroad,
    )
    lane_idx = c_lane_idx if need_lane_idx else None
    ego_wrongway = (
        _ddc_wrongway_from_indices(ego_corners_xy, roadgraph_points, c_idx_al, c_idx_mi) if need_ddc else None
    )
    offroad_val = (
        _offroad_algo_exact_from_edge_indices(
            ego_corners_xy,
            roadgraph_points,
            c_idx_ed,
            rg_prior=rg_prior,
        )
        if need_offroad
        else None
    )
    if return_max_sq:
        return lane_idx, ego_wrongway, offroad_val, max_win_sq
    return lane_idx, ego_wrongway, offroad_val


def _reduce_argmin_slots_ad_safe(dists: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    reduced_list: list[jax.Array] = []
    for d_arr in dists:
        win_i = jnp.argmin(d_arr).astype(jnp.int32)
        reduced_list.extend((d_arr[win_i], win_i))
    return tuple(reduced_list)


def _reduce_argmin_slots(
    inputs: list[jax.Array],
    inits: list[jax.Array],
    use_ad_safe: bool,
) -> tuple[jax.Array, ...]:
    dists = tuple(inputs[k] for k in range(0, len(inputs), 2))
    if use_ad_safe:
        return _reduce_argmin_slots_ad_safe(dists)
    idx_arr = inputs[1]
    init_t = tuple(inits)

    @jax.custom_jvp
    def _reduce_fast(d_tuple: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        flat_in: list[jax.Array] = []
        for d_arr in d_tuple:
            flat_in.extend((d_arr, idx_arr))
        return jax.lax.reduce(tuple(flat_in), init_t, _argmin_tuple_canon, dimensions=(0,))

    @_reduce_fast.defjvp
    def _reduce_fast_jvp(primals, tangents):
        return jax.jvp(_reduce_argmin_slots_ad_safe, primals, tangents)

    return _reduce_fast(dists)


def _unpack_fused_scan_results(
    reduced: tuple[jax.Array, ...],
    ego_corners_xy: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
    *,
    lane_slot: int,
    ddc_slots: list[tuple[int, int]],
    offroad_slots: list[int],
    need_lane_idx: bool,
    need_ddc: bool,
    need_offroad: bool,
    rg_prior: tuple[jax.Array, jax.Array, jax.Array] | None,
    return_max_sq: bool,
    sq_dtype: jnp.dtype,
    max_idx: jax.Array,
) -> tuple[jax.Array | None, ...]:
    def _safe_idx(raw_i: jax.Array) -> jax.Array:
        return jnp.where(raw_i == max_idx, jnp.int32(0), raw_i)

    lane_idx = _safe_idx(reduced[lane_slot + 1]) if need_lane_idx else None
    if need_ddc:
        idx_al = _safe_idx(jnp.stack([reduced[s_al + 1] for s_al, _ in ddc_slots], axis=0))
        idx_mi = _safe_idx(jnp.stack([reduced[s_mi + 1] for _, s_mi in ddc_slots], axis=0))
        ego_wrongway = _ddc_wrongway_from_indices(ego_corners_xy, roadgraph_points, idx_al, idx_mi)
    else:
        ego_wrongway = None
    if need_offroad:
        idx_ed = _safe_idx(jnp.stack([reduced[s_ed + 1] for s_ed in offroad_slots], axis=0))
        offroad_val = _offroad_algo_exact_from_edge_indices(
            ego_corners_xy,
            roadgraph_points,
            idx_ed,
            rg_prior=rg_prior,
        )
    else:
        offroad_val = None
    if return_max_sq:
        win_sqs = [reduced[k] for k in range(0, len(reduced), 2)]
        max_win_sq = jnp.max(jnp.stack(win_sqs, axis=0)) if win_sqs else jnp.asarray(0.0, dtype=sq_dtype)
        return lane_idx, ego_wrongway, offroad_val, max_win_sq
    return lane_idx, ego_wrongway, offroad_val


def _fused_roadgraph_scan_1d(
    ego_x: jax.Array,
    ego_y: jax.Array,
    ego_z: jax.Array,
    ego_yaw: jax.Array,
    ego_corners_xy: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
    *,
    need_lane_idx: bool,
    need_ddc: bool,
    need_offroad: bool,
    rg_prior: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    return_max_sq: bool = False,
) -> tuple[jax.Array | None, ...]:
    """Single-pass 1D roadgraph scan fusing lane-center lookup, DDC, and algo_exact offroad.

    Reads ``roadgraph_points`` once across ``P`` points with 0-ULP bit-exact NaN
    and tie-breaking parity against the standalone metrics.
    """
    if _can_use_fused_rg_scan_cuda(ego_x, ego_y, ego_z, ego_yaw, ego_corners_xy, roadgraph_points):
        return _fused_roadgraph_scan_1d_cuda(
            ego_x,
            ego_y,
            ego_z,
            ego_yaw,
            ego_corners_xy,
            roadgraph_points,
            need_lane_idx=need_lane_idx,
            need_ddc=need_ddc,
            need_offroad=need_offroad,
            rg_prior=rg_prior,
            return_max_sq=return_max_sq,
        )

    rg_x = roadgraph_points.x
    rg_y = roadgraph_points.y
    rg_z = roadgraph_points.z
    rg_types = roadgraph_points.types
    rg_valid = roadgraph_points.valid

    dz = (rg_z - ego_z) * jnp.asarray(2.0, dtype=rg_z.dtype)
    dz2 = dz * dz
    inf_val = jnp.asarray(jnp.inf, dtype=dz2.dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dz2.dtype)
    idx = jnp.arange(rg_x.shape[0], dtype=jnp.int32)
    max_idx = jnp.int32(jnp.iinfo(jnp.int32).max)

    def _canon(sq_d: jax.Array, mask: jax.Array) -> jax.Array:
        raw = jnp.where(mask, sq_d, inf_val)
        return jnp.where(jnp.isnan(raw), neg_inf, raw)

    is_lc = ((rg_types == 1) | (rg_types == 2)) & rg_valid if (need_lane_idx or need_ddc) else None
    if need_ddc:
        ego_dir_x = jnp.cos(ego_yaw)
        ego_dir_y = jnp.sin(ego_yaw)
        dot_ge = (roadgraph_points.dir_x * ego_dir_x + roadgraph_points.dir_y * ego_dir_y) >= 0
        is_al = is_lc & dot_ge
        is_mi = is_lc & (~dot_ge)
    else:
        is_al = None
        is_mi = None
    is_edge = (datatypes.is_road_edge(rg_types) & rg_valid) if need_offroad else None

    inputs: list[jax.Array] = []
    inits: list[jax.Array] = []

    lane_slot = -1
    if need_lane_idx:
        lane_slot = len(inputs)
        dxc = rg_x - ego_x
        dyc = rg_y - ego_y
        inputs.extend((_canon(dxc * dxc + dyc * dyc + dz2, is_lc), idx))
        inits.extend((inf_val, max_idx))

    ddc_slots: list[tuple[int, int]] = []
    offroad_slots: list[int] = []
    if need_ddc or need_offroad:
        for c_i in range(4):
            dxi = rg_x - ego_corners_xy[c_i, 0]
            dyi = rg_y - ego_corners_xy[c_i, 1]
            sqi = dxi * dxi + dyi * dyi + dz2
            if need_ddc:
                s_al = len(inputs)
                inputs.extend((_canon(sqi, is_al), idx))
                inits.extend((inf_val, max_idx))
                s_mi = len(inputs)
                inputs.extend((_canon(sqi, is_mi), idx))
                inits.extend((inf_val, max_idx))
                ddc_slots.append((s_al, s_mi))
            if need_offroad:
                s_ed = len(inputs)
                inputs.extend((_canon(sqi, is_edge), idx))
                inits.extend((inf_val, max_idx))
                offroad_slots.append(s_ed)

    use_ad_safe = _ck._has_ad_tracer(
        (
            ego_x,
            ego_y,
            ego_z,
            ego_yaw,
            ego_corners_xy,
            rg_x,
            rg_y,
            rg_z,
            roadgraph_points.dir_x,
            roadgraph_points.dir_y,
        ),
    )
    reduced = _reduce_argmin_slots(inputs, inits, use_ad_safe)
    return _unpack_fused_scan_results(
        reduced,
        ego_corners_xy,
        roadgraph_points,
        lane_slot=lane_slot,
        ddc_slots=ddc_slots,
        offroad_slots=offroad_slots,
        need_lane_idx=need_lane_idx,
        need_ddc=need_ddc,
        need_offroad=need_offroad,
        rg_prior=rg_prior,
        return_max_sq=return_max_sq,
        sq_dtype=dz2.dtype,
        max_idx=max_idx,
    )


def _is_ego_driving_into_oncoming_from_ego(
    ego_corners_xy: jax.Array,
    ego_z: jax.Array,
    ego_yaw: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
) -> jax.Array:
    """Single-pass 2-way fused reduce avoiding (4, P) HBM materialization."""
    ego_dir_x = jnp.cos(ego_yaw)
    ego_dir_y = jnp.sin(ego_yaw)
    is_lane_center = ((roadgraph_points.types == 1) | (roadgraph_points.types == 2)) & roadgraph_points.valid
    dot_ge = (roadgraph_points.dir_x * ego_dir_x + roadgraph_points.dir_y * ego_dir_y) >= 0
    aligned = is_lane_center & dot_ge
    misaligned = is_lane_center & (~dot_ge)

    dx = roadgraph_points.x[None, :] - ego_corners_xy[:, 0:1]
    dy = roadgraph_points.y[None, :] - ego_corners_xy[:, 1:2]
    dz = (roadgraph_points.z[None, :] - ego_z) * 2.0
    sq = dx * dx + dy * dy + dz * dz
    # Pre-map NaN -> -inf so NaN wins identically to jnp.argmin without per-step isnan in reduce.
    neg_inf = jnp.asarray(-jnp.inf, dtype=sq.dtype)
    d_al_raw = jnp.where(aligned[None, :], sq, jnp.inf)
    d_mi_raw = jnp.where(misaligned[None, :], sq, jnp.inf)
    d_al = jnp.where(jnp.isnan(d_al_raw), neg_inf, d_al_raw)
    d_mi = jnp.where(jnp.isnan(d_mi_raw), neg_inf, d_mi_raw)
    idx_grid = jnp.broadcast_to(
        jnp.arange(roadgraph_points.x.shape[0], dtype=jnp.int32)[None, :],
        d_al.shape,
    )

    if _ck._has_ad_tracer(
        (
            ego_corners_xy,
            ego_z,
            ego_yaw,
            roadgraph_points.x,
            roadgraph_points.y,
            roadgraph_points.z,
            roadgraph_points.dir_x,
            roadgraph_points.dir_y,
        ),
    ):
        idx_al = jnp.argmin(d_al, axis=1).astype(jnp.int32)
        idx_mi = jnp.argmin(d_mi, axis=1).astype(jnp.int32)
    else:
        inf_val = jnp.asarray(jnp.inf, dtype=d_al.dtype)
        max_idx = jnp.int32(jnp.iinfo(jnp.int32).max)
        init = (inf_val, max_idx, inf_val, max_idx)

        @jax.custom_jvp
        def _reduce_2way(da: jax.Array, dm: jax.Array) -> tuple[jax.Array, jax.Array]:
            _, i_al, _, i_mi = jax.lax.reduce(
                (da, idx_grid, dm, idx_grid),
                init,
                _argmin_2way_canon,
                dimensions=(1,),
            )
            return jnp.where(i_al == max_idx, jnp.int32(0), i_al), jnp.where(i_mi == max_idx, jnp.int32(0), i_mi)

        @_reduce_2way.defjvp
        def _reduce_2way_jvp(primals, tangents):
            return jax.jvp(
                lambda da, dm: (jnp.argmin(da, axis=1).astype(jnp.int32), jnp.argmin(dm, axis=1).astype(jnp.int32)),
                primals,
                tangents,
            )

        idx_al, idx_mi = _reduce_2way(d_al, d_mi)

    return _ddc_wrongway_from_indices(ego_corners_xy, roadgraph_points, idx_al, idx_mi)


def is_ego_driving_into_oncoming_traffic(state: datatypes.SimulatorState):
    """Check whether the SDC is driving on an oncoming lane (SDC-only corners)."""
    sdc_index = operations.get_index(state.object_metadata.is_sdc)
    t = state.timestep
    sim_traj = state.sim_trajectory
    ego_yaw = sim_traj.yaw[sdc_index, t]
    ego_z = sim_traj.z[sdc_index, t]
    ego_5dof = jnp.array(
        [
            sim_traj.x[sdc_index, t],
            sim_traj.y[sdc_index, t],
            sim_traj.length[sdc_index, t],
            sim_traj.width[sdc_index, t],
            ego_yaw,
        ],
    )
    ego_corners_xy = geometry.corners_from_bbox(ego_5dof)  # (4, 2)
    return _is_ego_driving_into_oncoming_from_ego(ego_corners_xy, ego_z, ego_yaw, state.roadgraph_points)
