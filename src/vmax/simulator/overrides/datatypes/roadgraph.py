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

"""Roadgraph based datastructures for Waymax based on WOMD."""

import jax
from jax import numpy as jnp
from waymax.datatypes import roadgraph as _wm_rg
from waymax.datatypes.roadgraph import RoadgraphPoints
from waymax.utils import checks as _wm_checks


def rotate_rectangle(rectangle: jnp.ndarray, yaw: jnp.ndarray) -> jnp.ndarray:
    """Rotate a rectangle by a specified yaw angle.

    Args:
        rectangle: Array representing rectangle coordinates.
        yaw: Angle of rotation.

    Returns:
        Array of rotated rectangle coordinates.

    """
    yaw_arr = jnp.asarray(yaw)
    c = jnp.cos(yaw_arr)
    s = jnp.sin(yaw_arr)
    # Row-vector CCW rotation matrix R^T = [[cos, sin], [-sin, cos]] with shape (*yaw.shape, 2, 2).
    row0 = jnp.stack([c, s], axis=-1)
    row1 = jnp.stack([-s, c], axis=-1)
    rot_t = jnp.stack([row0, row1], axis=-2)
    return jnp.matmul(rectangle, rot_t)


def points_in_rectangle(points: jnp.ndarray, rectangle: jnp.ndarray) -> jnp.ndarray:
    """Determine which points lie inside a rectangle.

    Args:
        points: Array of points with shape (N, 2).
        rectangle: Array of rectangle corners in counter-clockwise order (4, 2).

    Returns:
        Boolean array indicating whether each point is inside the rectangle.

    """
    # Get rectangle edges as vectors
    edge1 = rectangle[1] - rectangle[0]  # Top edge
    edge2 = rectangle[3] - rectangle[0]  # Right edge

    # Create basis vectors from edges
    norm1 = jnp.linalg.vector_norm(edge1)
    norm2 = jnp.linalg.vector_norm(edge2)
    edge1_normalized = edge1 / norm1
    edge2_normalized = edge2 / norm2

    # Convert points to local rectangle coordinates
    points_local = points - rectangle[0]  # Translate to origin

    # Project onto rectangle edges
    proj1 = jnp.dot(points_local, edge1_normalized)
    proj2 = jnp.dot(points_local, edge2_normalized)

    # Check if projections are within rectangle bounds
    in_bounds = jnp.logical_and(
        jnp.logical_and(proj1 >= 0, proj1 <= norm1),
        jnp.logical_and(proj2 >= 0, proj2 <= norm2),
    )

    return in_bounds


def _box_roadgraph_mask_and_sq_dist(
    roadgraph: RoadgraphPoints,
    reference_points: jax.Array,
    reference_yaw: jax.Array,
    meters_box: dict[str, int] | list[int],
) -> tuple[jax.Array, jax.Array]:
    """Compute exact box validity mask and squared distances for roadgraph points."""
    reference_box = jnp.array(
        [
            [-meters_box["back"], -meters_box["right"]],
            [meters_box["front"], -meters_box["right"]],
            [meters_box["front"], meters_box["left"]],
            [-meters_box["back"], meters_box["left"]],
        ],
    )

    rotated_box = rotate_rectangle(reference_box, reference_yaw).squeeze()
    translated_box = rotated_box + reference_points

    dx = reference_points[..., jnp.newaxis, 0] - roadgraph.x
    dy = reference_points[..., jnp.newaxis, 1] - roadgraph.y
    sq_distances = dx * dx + dy * dy

    # Scalar-fused rectangle containment avoids materializing (..., P, 2) xy/local
    # temporaries and recomputing edge norms while staying bit-exact with points_in_rectangle.
    r0 = translated_box[0]
    edge1 = translated_box[1] - r0
    edge2 = translated_box[3] - r0
    norm1 = jnp.linalg.vector_norm(edge1)
    norm2 = jnp.linalg.vector_norm(edge2)
    e1 = edge1 / norm1
    e2 = edge2 / norm2
    lx = roadgraph.x - r0[0]
    ly = roadgraph.y - r0[1]
    proj1 = lx * e1[0] + ly * e1[1]
    proj2 = lx * e2[0] + ly * e2[1]
    in_box = (proj1 >= 0) & (proj1 <= norm1) & (proj2 >= 0) & (proj2 <= norm2)

    from vmax import mode as _mode

    new_valid = (in_box & roadgraph.valid) if _mode.is_math_exact() else in_box
    return new_valid, sq_distances


def filter_box_roadgraph_points(
    roadgraph: RoadgraphPoints,
    reference_points: jax.Array,
    reference_yaw: jax.Array,
    meters_box: list[int],
    topk: int,
) -> RoadgraphPoints:
    """Filter roadgraph points within a given bounding box and return the top-k closest.

    The function rotates and translates a bounding box around a reference point,
    then selects and returns the closest roadgraph points inside the box.

    Args:
        roadgraph: RoadgraphPoints data structure.
        reference_points: Array with the reference coordinates.
        reference_yaw: Yaw angle for rotation.
        meters_box: Dictionary specifying box dimensions.
        topk: Number of top closest points to return.

    Returns:
        A filtered RoadgraphPoints structure.

    """
    _wm_checks.assert_equal_shape_prefix([roadgraph, reference_points], reference_points.ndim - 1)
    _wm_checks.assert_equal(len(roadgraph.shape), reference_points.ndim)
    _wm_checks.assert_equal(reference_points.shape[-1], 2)

    if topk > roadgraph.num_points:
        raise NotImplementedError("Not enough points in roadgraph.")

    new_valid, sq_distances = _box_roadgraph_mask_and_sq_dist(
        roadgraph,
        reference_points,
        reference_yaw,
        meters_box,
    )
    roadgraph = roadgraph.replace(valid=new_valid)
    valid_distances = jnp.where(roadgraph.valid, sq_distances, jnp.inf)
    top_idx = _wm_rg._topk_smallest_indices(valid_distances, topk)

    top_idx = jnp.sort(top_idx, axis=-1)

    return jax.tree.map(lambda field: jnp.take_along_axis(field, top_idx, axis=-1), roadgraph)


def filter_topk_roadgraph_points(roadgraph: RoadgraphPoints, reference_points: jax.Array, topk: int) -> RoadgraphPoints:
    """Return the top-k closest roadgraph points to a reference point.

    Args:
        roadgraph: RoadgraphPoints data structure.
        reference_points: Array with reference coordinates.
        topk: Number of points to return.

    Returns:
        A RoadgraphPoints structure containing the top-k closest points.

    """
    _wm_checks.assert_equal_shape_prefix([roadgraph, reference_points], reference_points.ndim - 1)
    _wm_checks.assert_equal(len(roadgraph.shape), reference_points.ndim)
    _wm_checks.assert_equal(reference_points.shape[-1], 2)

    if topk > roadgraph.num_points:
        raise NotImplementedError("Not enough points in roadgraph.")
    elif topk < roadgraph.num_points:
        dx = reference_points[..., jnp.newaxis, 0] - roadgraph.x
        dy = reference_points[..., jnp.newaxis, 1] - roadgraph.y
        sq_distances = dx * dx + dy * dy
        valid_distances = jnp.where(roadgraph.valid, sq_distances, jnp.inf)
        top_idx = _wm_rg._topk_smallest_indices(valid_distances, topk)

        top_idx = jnp.sort(top_idx, axis=-1)

        return jax.tree.map(lambda field: jnp.take_along_axis(field, top_idx, axis=-1), roadgraph)
    else:
        return roadgraph
