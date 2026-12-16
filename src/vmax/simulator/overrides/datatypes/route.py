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

"""Customized route paths data structure for Waymax datatypes."""

import jax
from jax import numpy as jnp
from waymax import datatypes
from waymax.utils import checks as _wm_checks


def filter_sdc_paths(sdc_paths: datatypes.Paths, reference_points: jax.Array, num_points: int) -> datatypes.Paths:
    """Returns the `num_points` ahead of the reference point in the SDC paths.

    Args:
        sdc_paths: Paths data structure.
        reference_points: A tensor of shape (..., 2) - the reference point used to
            measure distance.
        num_points: The number of points to return.

    Returns:
        A Paths data structure with the `num_points` ahead of the reference point.

    """
    _wm_checks.assert_equal_shape_prefix([sdc_paths, reference_points], reference_points.ndim - 1)
    _wm_checks.assert_equal(len(sdc_paths.shape), reference_points.ndim)
    _wm_checks.assert_equal(reference_points.shape[-1], 2)

    if num_points > sdc_paths.num_points_per_path:
        raise NotImplementedError("Not enough points in roadgraph.")
    elif num_points < sdc_paths.num_points_per_path:
        dx = reference_points[..., jnp.newaxis, 0] - sdc_paths.x
        dy = reference_points[..., jnp.newaxis, 1] - sdc_paths.y
        sdc_idx = jnp.argmin(dx * dx + dy * dy, axis=-1)
        indices = jnp.arange(num_points) + sdc_idx + 1

        from vmax import mode as _mode

        if _mode.is_math_exact():
            idx_e = indices[None, ...]
            return datatypes.Paths(
                x=jnp.take_along_axis(sdc_paths.x, idx_e, axis=-1, fill_value=-1.0),
                y=jnp.take_along_axis(sdc_paths.y, idx_e, axis=-1, fill_value=-1.0),
                z=jnp.take_along_axis(sdc_paths.z, idx_e, axis=-1, fill_value=-1.0),
                ids=jnp.take_along_axis(sdc_paths.ids, idx_e, axis=-1, fill_value=-1),
                valid=jnp.take_along_axis(sdc_paths.valid, idx_e, axis=-1, fill_value=False),
                arc_length=jnp.take_along_axis(sdc_paths.arc_length, idx_e, axis=-1, fill_value=-1.0),
                on_route=sdc_paths.on_route,
            )

        # Gather fields directly without materializing a (..., P, 6) float32 stack,
        # preserving exact algo_exact float32 dtypes and -1.0 out-of-bounds fill.
        idx_e = indices[None, ...]
        return datatypes.Paths(
            x=jnp.take_along_axis(sdc_paths.x, idx_e, axis=-1, fill_value=-1.0),
            y=jnp.take_along_axis(sdc_paths.y, idx_e, axis=-1, fill_value=-1.0),
            z=jnp.take_along_axis(sdc_paths.z, idx_e, axis=-1, fill_value=-1.0),
            ids=jnp.take_along_axis(sdc_paths.ids.astype(jnp.float32), idx_e, axis=-1, fill_value=-1.0),
            valid=jnp.take_along_axis(sdc_paths.valid.astype(jnp.float32), idx_e, axis=-1, fill_value=-1.0),
            arc_length=jnp.take_along_axis(sdc_paths.arc_length, idx_e, axis=-1, fill_value=-1.0),
            on_route=sdc_paths.on_route,
        )
    else:
        return sdc_paths
