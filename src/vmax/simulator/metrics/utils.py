# Copyright 2025 Valeo.
# Modifications Copyright 2026 V-MaxFX Contributors.

"""Utility functions for computing metrics."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from waymax import datatypes

from vmax import mode as _mode


LANE_WIDTH = 3.7  # meters (12 ft)
MARGIN = 0.2  # meters


@functools.lru_cache(maxsize=64)
def _savgol_coeffs_np(
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    delta: float = 1.0,
    pos: float | None = None,
) -> np.ndarray:
    """Compute exact Savitzky-Golay filter coefficients once on host in float64."""
    if polyorder >= window_length:
        raise ValueError("polyorder must be less than window_length.")
    halflen, rem = divmod(window_length, 2)
    if pos is None:
        pos = float(halflen if rem == 1 else halflen - 0.5)
    if not (0 <= pos < window_length):
        raise ValueError("pos must be nonnegative and less than window_length.")

    x = np.arange(-pos, window_length - pos, dtype=np.float64)[::-1]
    order = np.arange(polyorder + 1, dtype=np.float64).reshape(-1, 1)
    a = x**order
    y = np.zeros(polyorder + 1, dtype=np.float64)
    y[deriv] = math.factorial(deriv) / (delta**deriv)
    coeffs, _, _, _ = np.linalg.lstsq(a, y, rcond=None)
    return coeffs.astype(np.float32)


@functools.lru_cache(maxsize=64)
def _savgol_interp_matrix_np(
    n: int,
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    delta: float = 1.0,
) -> np.ndarray:
    """Precompute exact ``scipy.signal.savgol_filter(..., mode='interp')`` operator matrix ``(n, n)``.

    For interior points, applies the centered Savitzky-Golay filter; for boundary
    points ``0..half-1`` and ``n-half..n-1``, evaluates the exact ``deriv``-th
    derivative of the degree-``polyorder`` polynomial fitted to the first/last
    ``window_length`` samples (matching SciPy ``mode='interp'`` to machine precision).
    """
    if n < window_length:
        raise ValueError(f"Signal length {n} must be >= window_length {window_length}.")
    half = window_length // 2
    mat = np.zeros((n, n), dtype=np.float64)
    # Interior rows: centered convolution kernel (note _savgol_coeffs_np is reversed for convolve).
    c_center = _savgol_coeffs_np(window_length, polyorder, deriv=deriv, delta=delta)[::-1]
    for i in range(half, n - half):
        mat[i, i - half : i + half + 1] = c_center

    # Left boundary: fit polynomial to samples 0..window_length-1, evaluate derivative at pos=i.
    t_edge = np.arange(window_length, dtype=np.float64)
    vander = np.vander(t_edge, N=polyorder + 1, increasing=True)  # (W, P+1)
    pinv = np.linalg.pinv(vander)  # (P+1, W), maps y -> poly coeffs [c0, c1, ..., cP]
    inv_delta_pow = 1.0 / (delta**deriv)
    for i in range(half):
        eval_vec = np.zeros(polyorder + 1, dtype=np.float64)
        for p in range(deriv, polyorder + 1):
            falling = math.factorial(p) / math.factorial(p - deriv)
            eval_vec[p] = falling * (float(i) ** (p - deriv)) * inv_delta_pow
        mat[i, :window_length] = eval_vec @ pinv

    # Right boundary: fit polynomial to samples n-W..n-1, evaluate at local pos = W - 1 - (n - 1 - i).
    for k in range(half):
        row = n - 1 - k
        pos_local = float(window_length - 1 - k)
        eval_vec = np.zeros(polyorder + 1, dtype=np.float64)
        for p in range(deriv, polyorder + 1):
            falling = math.factorial(p) / math.factorial(p - deriv)
            eval_vec[p] = falling * (pos_local ** (p - deriv)) * inv_delta_pow
        mat[row, n - window_length :] = eval_vec @ pinv

    return mat.astype(np.float32)


def savgol_coeffs_jax(window_length, polyorder, deriv=0, delta=1.0, pos=None):
    """Return cached Savitzky-Golay filter coefficients as a JAX float32 array (zero runtime SVD)."""
    coeffs = _savgol_coeffs_np(int(window_length), int(polyorder), int(deriv), float(delta), pos)
    return jnp.asarray(coeffs)


def savgol_filter_jax(x, window_length, polyorder, deriv=0, delta=1.0, mode="interp"):
    """Apply a Savitzky-Golay filter to the input array using JAX.

    In ``algo_exact`` mode, reproduces upstream reflect-pad + interior edge clamp
    with precomputed static filter coefficients (eliminating runtime SVD).
    In ``math_exact`` mode, applies exact ``scipy.signal.savgol_filter(..., mode='interp')``
    polynomial boundary derivatives via a precomputed ``(N, N)`` linear operator.
    """
    if mode != "interp":
        raise ValueError("Currently, only mode='interp' is supported in JAX implementation.")

    if _mode.is_math_exact():
        mat = jnp.asarray(
            _savgol_interp_matrix_np(int(x.shape[0]), int(window_length), int(polyorder), int(deriv), float(delta)),
        )
        return mat @ x

    coeffs = savgol_coeffs_jax(window_length, polyorder, deriv=deriv, delta=delta)
    w = int(window_length)
    pad_width = w // 2
    n = x.shape[0]
    if n >= w:
        # Unrolled interior FIR avoids cuDNN 1D conv launches on short 10-step
        # windows while reproducing reflect-pad + valid convolve + edge clamp.
        c_rev = coeffs[::-1]
        interior = c_rev[0] * x[0 : n - w + 1]
        for k in range(1, w):
            interior = interior + c_rev[k] * x[k : n - w + 1 + k]
        left = jnp.broadcast_to(interior[0:1], (pad_width,))
        right = jnp.broadcast_to(interior[-1:], (pad_width,))
        return jnp.concatenate([left, interior, right], axis=0)

    x_padded = jnp.pad(x, pad_width, mode="reflect")
    y = jnp.convolve(x_padded, coeffs, mode="valid")

    # Preserve exact upstream edge-clamping behavior in algo_exact
    idx = jnp.arange(n)
    y = jnp.where(idx < pad_width, y[pad_width], y)
    y = jnp.where(idx >= n - pad_width, y[n - pad_width - 1], y)
    return y


def get_agent_relative_angle(ego_xy, ego_yaw, agent_xy):
    """Compute the relative angle between an agent and the ego vehicle's heading."""
    ego_direction = jnp.stack([jnp.cos(ego_yaw), jnp.sin(ego_yaw)], axis=-1)

    agent_to_ego = agent_xy - ego_xy
    norms = jnp.linalg.vector_norm(agent_to_ego, axis=-1)
    dot_raw = jnp.sum(agent_to_ego * ego_direction, axis=-1)
    if _mode.is_math_exact():
        zero_mask = norms <= 1e-12
        safe_norms = jnp.where(zero_mask, 1.0, norms)
        dot_product = jnp.clip(dot_raw / safe_norms, -1.0, 1.0)
        return jnp.where(zero_mask, jnp.float32(0.0), jnp.arccos(dot_product))

    coincident = jnp.all(agent_to_ego == 0, axis=-1)
    safe_norms = jnp.where(coincident, 1.0, norms)
    dot_product = jnp.clip(dot_raw / safe_norms, -1.0, 1.0)
    agent_relative_angle = jnp.arccos(dot_product)
    agent_relative_angle = jnp.where(coincident, jnp.float32(0.0), agent_relative_angle)
    return agent_relative_angle


def is_agent_behind(ego_xy, ego_yaw, agent_xy, angle_tolerance=150):
    """Determine if an agent is behind the ego vehicle."""
    return get_agent_relative_angle(ego_xy, ego_yaw, agent_xy) > jnp.deg2rad(angle_tolerance)


def is_agent_ahead(ego_xy, ego_yaw, agent_xy, angle_tolerance=30):
    """Determine if an agent is ahead of the ego vehicle."""
    return get_agent_relative_angle(ego_xy, ego_yaw, agent_xy) < jnp.deg2rad(angle_tolerance)


def get_distance_to_lane_centers(
    ego_xyz: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
    z_stretch: float = 2.0,
):
    """Calculate squared z-stretched distances from the ego vehicle to lane centers."""
    dx = roadgraph_points.x - ego_xyz[0]
    dy = roadgraph_points.y - ego_xyz[1]
    dz = (roadgraph_points.z - ego_xyz[2]) * z_stretch
    squared_distances = dx * dx + dy * dy + dz * dz

    is_lane_center = (roadgraph_points.types == 1) | (roadgraph_points.types == 2)
    return jnp.where(is_lane_center & roadgraph_points.valid, squared_distances, jnp.inf)


def get_closest_lane_center_idx(
    ego_xyz: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
    z_stretch: float = 2.0,
):
    """Retrieve the index of the closest lane center to the ego vehicle."""
    squared_distances = get_distance_to_lane_centers(ego_xyz, roadgraph_points, z_stretch)
    return jnp.argmin(squared_distances)


def get_corners_distance_to_roadgraph_points(
    ego_corners: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
    z_stretch: float = 2.0,
):
    """Compute squared z-stretched distances from vehicle corners to roadgraph points."""
    dx = roadgraph_points.x[None, :] - ego_corners[:, 0:1]
    dy = roadgraph_points.y[None, :] - ego_corners[:, 1:2]
    dz = (roadgraph_points.z[None, :] - ego_corners[:, 2:3]) * z_stretch
    squared_distances = dx * dx + dy * dy + dz * dz
    return jnp.where(roadgraph_points.valid[None, :], squared_distances, jnp.inf)


def get_corners_distance_to_lane_centers(
    ego_corners: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
    z_stretch: float = 2.0,
):
    """Compute squared z-stretched distances from vehicle corners to lane centers."""
    squared_distances = get_corners_distance_to_roadgraph_points(ego_corners, roadgraph_points, z_stretch)
    is_lane_center = (roadgraph_points.types == 1) | (roadgraph_points.types == 2)
    return jnp.where(is_lane_center[None, :], squared_distances, jnp.inf)


def get_corners_distance_to_lane_center(
    ego_xyz: jax.Array,
    ego_corners: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
    lane_center_idx: int,
):
    """Compute lateral distances from vehicle corners to a specified lane center."""
    del ego_xyz
    lane_center = roadgraph_points.xy[lane_center_idx]
    lane_tangent_direction = roadgraph_points.dir_xy[lane_center_idx]
    lane_normal_direction = jnp.array([-lane_tangent_direction[1], lane_tangent_direction[0]])

    corners_to_lane = ego_corners - lane_center[None, :]
    corners_to_lane = jnp.sum(corners_to_lane * lane_normal_direction[None, :], axis=-1)

    return jnp.abs(corners_to_lane)


def get_corners_distance_to_closest_lane_center(
    ego_xyz: jax.Array,
    ego_corners: jax.Array,
    roadgraph_points: datatypes.RoadgraphPoints,
):
    """Compute lateral distances from vehicle corners to the closest lane center."""
    nearest_lane_center_idx = get_closest_lane_center_idx(ego_xyz, roadgraph_points)
    return get_corners_distance_to_lane_center(ego_xyz, ego_corners, roadgraph_points, nearest_lane_center_idx)
