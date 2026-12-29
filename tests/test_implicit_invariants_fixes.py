# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests covering implicit-invariant fixes INV-01..29 and NEW-01..20."""

from __future__ import annotations

import gc
import inspect
import math
import os
import subprocess
import sys
import weakref

import jax
import jax.numpy as jnp
import matplotlib as mpl
import numpy as np
import pytest
import yaml
from waymax import datatypes as wm_dt
from waymax import dynamics as wm_dyn


mpl.use("Agg")
import matplotlib.pyplot as plt

import vmax
from vmax import mode as _mode
from vmax.agents import datatypes as vmax_dt
from vmax.agents.learning.hybrid.bc_sac import bc_sac_trainer
from vmax.agents.learning.imitation.bc import bc_trainer
from vmax.agents.learning.replay_buffer import ReplayBuffer
from vmax.agents.networks import decoders, distributions, network_factory, network_utils
from vmax.agents.networks.encoders import attention_utils, lq
from vmax.agents.pipeline import pmap, sharding
from vmax.agents.rule_based import idm, pdm
from vmax.scripts.evaluate import reporting
from vmax.scripts.evaluate import utils as eval_utils
from vmax.scripts.training import train_utils
from vmax.simulator import make_env_for_evaluation, operations, wrappers
from vmax.simulator.features import extractor, masking
from vmax.simulator.features.extractor import gt_extractor, segment_extractor
from vmax.simulator.features.extractor import utils as ext_utils
from vmax.simulator.metrics import aggregators, collector, red_light, ttc
from vmax.simulator.metrics import utils as metric_utils
from vmax.simulator.overrides.datatypes import roadgraph as ov_rg
from vmax.simulator.overrides.datatypes import route as ov_route
from vmax.simulator.overrides.visualization import utils as ov_viz_utils
from vmax.simulator.overrides.visualization import viz as ov_viz
from vmax.simulator.wrappers.state import sdc_path as sdc_path_wrap


def _make_state(
    *,
    num_objects: int = 3,
    num_timesteps: int = 15,
    num_rg: int = 16,
    num_paths: int = 2,
    num_path_pts: int = 16,
    num_tl: int = 2,
    timestep: int = 10,
    is_sdc: np.ndarray | None = None,
) -> wm_dt.SimulatorState:
    t_arr = np.arange(num_timesteps, dtype=np.float32) * 0.1
    x = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    y = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    vx = np.zeros((num_objects, num_timesteps), dtype=np.float32)
    for i in range(num_objects):
        x[i] = 15.0 * i + 3.0 * t_arr
        vx[i] = 3.0
    traj = wm_dt.Trajectory(
        x=jnp.asarray(x),
        y=jnp.asarray(y),
        z=jnp.zeros((num_objects, num_timesteps), dtype=jnp.float32),
        vel_x=jnp.asarray(vx),
        vel_y=jnp.zeros((num_objects, num_timesteps), dtype=jnp.float32),
        yaw=jnp.zeros((num_objects, num_timesteps), dtype=jnp.float32),
        valid=jnp.ones((num_objects, num_timesteps), dtype=jnp.bool_),
        timestamp_micros=jnp.broadcast_to(
            (jnp.arange(num_timesteps, dtype=jnp.int32) * 100_000)[None, :],
            (num_objects, num_timesteps),
        ),
        length=jnp.full((num_objects, num_timesteps), 4.0, dtype=jnp.float32),
        width=jnp.full((num_objects, num_timesteps), 2.0, dtype=jnp.float32),
        height=jnp.full((num_objects, num_timesteps), 1.5, dtype=jnp.float32),
    )
    sdc_mask = (
        np.asarray(is_sdc, dtype=np.bool_)
        if is_sdc is not None
        else np.array([i == 0 for i in range(num_objects)], dtype=np.bool_)
    )
    meta = wm_dt.ObjectMetadata(
        ids=jnp.arange(num_objects, dtype=jnp.int32),
        object_types=jnp.ones((num_objects,), dtype=jnp.int32),
        is_sdc=jnp.asarray(sdc_mask),
        is_modeled=jnp.ones((num_objects,), dtype=jnp.bool_),
        is_valid=jnp.ones((num_objects,), dtype=jnp.bool_),
        objects_of_interest=jnp.zeros((num_objects,), dtype=jnp.bool_),
        is_controlled=jnp.asarray(sdc_mask),
    )
    rg = wm_dt.RoadgraphPoints(
        x=jnp.linspace(0.0, 30.0, num_rg, dtype=jnp.float32),
        y=jnp.zeros((num_rg,), dtype=jnp.float32),
        z=jnp.zeros((num_rg,), dtype=jnp.float32),
        dir_x=jnp.ones((num_rg,), dtype=jnp.float32),
        dir_y=jnp.zeros((num_rg,), dtype=jnp.float32),
        dir_z=jnp.zeros((num_rg,), dtype=jnp.float32),
        types=jnp.full((num_rg,), wm_dt.MapElementIds.LANE_SURFACE_STREET, dtype=jnp.int32),
        ids=jnp.full((num_rg,), 10, dtype=jnp.int32),
        valid=jnp.ones((num_rg,), dtype=jnp.bool_),
    )
    tl = wm_dt.TrafficLights(
        x=jnp.zeros((num_tl, num_timesteps), dtype=jnp.float32),
        y=jnp.zeros((num_tl, num_timesteps), dtype=jnp.float32),
        z=jnp.zeros((num_tl, num_timesteps), dtype=jnp.float32),
        state=jnp.full((num_tl, num_timesteps), 6, dtype=jnp.int32),
        lane_ids=jnp.full((num_tl, num_timesteps), 10, dtype=jnp.int32),
        valid=jnp.ones((num_tl, num_timesteps), dtype=jnp.bool_),
    )
    px = jnp.broadcast_to(jnp.linspace(0.0, 30.0, num_path_pts, dtype=jnp.float32)[None, :], (num_paths, num_path_pts))
    py = jnp.stack([jnp.full((num_path_pts,), 10.0 * p, dtype=jnp.float32) for p in range(num_paths)], axis=0)
    sp = wm_dt.Paths(
        x=px,
        y=py,
        z=jnp.zeros((num_paths, num_path_pts), dtype=jnp.float32),
        ids=jnp.full((num_paths, num_path_pts), 10, dtype=jnp.int32),
        valid=jnp.ones((num_paths, num_path_pts), dtype=jnp.bool_),
        arc_length=px,
        on_route=jnp.array([[p == 0] for p in range(num_paths)], dtype=jnp.bool_),
    )
    return wm_dt.SimulatorState(
        sim_trajectory=traj,
        log_trajectory=traj,
        log_traffic_light=tl,
        object_metadata=meta,
        timestep=jnp.int32(timestep),
        roadgraph_points=rg,
        sdc_paths=sp,
    )


# ---------------------------------------------------------------------------
# Metrics, geometry, zero-SDC, red-light, TTC, rotate_rectangle
# ---------------------------------------------------------------------------


def test_inv04_relative_angle_straight_ahead_and_batched():
    ego_xy = jnp.array([[0.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    ego_yaw = jnp.array([0.0, 0.0], dtype=jnp.float32)
    agent_xy = jnp.array([[10.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    ang = metric_utils.get_agent_relative_angle(ego_xy, ego_yaw, agent_xy)
    assert ang.shape == (2,)
    assert np.all(np.isfinite(np.asarray(ang)))
    assert float(ang[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(ang[1]) == pytest.approx(0.0, abs=1e-6)


def test_inv05_and_inv10_ttc_degenerate_box_and_zero_sdc():
    st = _make_state(num_objects=2, num_timesteps=15, timestep=10)
    # Zero-width other box right on top of ego.
    tr = st.sim_trajectory.replace(
        x=jnp.array([[0.0] * 15, [0.0] * 15], dtype=jnp.float32),
        y=jnp.zeros((2, 15), dtype=jnp.float32),
        width=jnp.array([[2.0] * 15, [0.0] * 15], dtype=jnp.float32),
    )
    st_deg = st.replace(sim_trajectory=tr, log_trajectory=tr)
    with vmax.precision_mode("math_exact"):
        res = ttc.TimeToCollisionMetric().compute(st_deg)
        assert float(res.value) == pytest.approx(5.0)

    # Zero SDC -> neutral TTC = 5.0 in math_exact.
    st_no_sdc = _make_state(num_objects=2, is_sdc=np.array([False, False]))
    with vmax.precision_mode("math_exact"):
        assert float(ttc.TimeToCollisionMetric().compute(st_no_sdc).value) == pytest.approx(5.0)


def test_inv06_and_new07_red_light_lane_minus_two_and_invalid_tl():
    st = _make_state(num_objects=2, num_timesteps=15, num_rg=4, num_path_pts=4, num_tl=1, timestep=11)
    # Green light (state=6) on lane 10; ego moves from lane 10 to lane -2.
    rg = st.roadgraph_points.replace(
        x=jnp.array([0.0, 1.0, 2.0, 3.0], dtype=jnp.float32),
        ids=jnp.array([10, 10, -2, -2], dtype=jnp.int32),
    )
    sp = st.sdc_paths.replace(
        x=jnp.broadcast_to(jnp.array([[0.0, 1.0, 2.0, 3.0]], dtype=jnp.float32), (2, 4)),
        ids=jnp.broadcast_to(jnp.array([[10, 10, -2, -2]], dtype=jnp.int32), (2, 4)),
    )
    tr = st.sim_trajectory.replace(
        x=st.sim_trajectory.x.at[0, 10].set(0.0).at[0, 11].set(3.0),
    )
    st2 = st.replace(sim_trajectory=tr, log_trajectory=tr, roadgraph_points=rg, sdc_paths=sp)
    for pm in ("algo_exact", "math_exact"):
        with vmax.precision_mode(pm):
            assert float(red_light.RunRedLightMetric().compute(st2).value) == 0.0

    # Invalid red light (valid=False, state=4) must not trigger violation in math_exact.
    tl_inv = st2.log_traffic_light.replace(
        state=jnp.full_like(st2.log_traffic_light.state, 4),
        lane_ids=jnp.full_like(st2.log_traffic_light.lane_ids, -2),
        valid=jnp.zeros_like(st2.log_traffic_light.valid),
    )
    with vmax.precision_mode("math_exact"):
        assert float(red_light.RunRedLightMetric().compute(st2.replace(log_traffic_light=tl_inv)).value) == 0.0


def test_new03_rotate_rectangle_scalar_and_batched():
    rect = jnp.array([[10.0, 0.0]], dtype=jnp.float32)
    r_scalar = ov_rg.rotate_rectangle(rect, jnp.float32(math.pi / 2.0))
    np.testing.assert_allclose(np.asarray(r_scalar), np.array([[0.0, 10.0]], dtype=np.float32), atol=1e-5)

    r_1 = ov_rg.rotate_rectangle(rect[None, :, :], jnp.array([math.pi / 2.0], dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(r_1), np.array([[[0.0, 10.0]]], dtype=np.float32), atol=1e-5)

    r_b = ov_rg.rotate_rectangle(
        jnp.broadcast_to(rect[None, :, :], (2, 1, 2)),
        jnp.array([math.pi / 2.0, -math.pi / 2.0], dtype=jnp.float32),
    )
    np.testing.assert_allclose(
        np.asarray(r_b),
        np.array([[[0.0, 10.0]], [[0.0, -10.0]]], dtype=np.float32),
        atol=1e-5,
    )


def test_inv12_rg_mapping_and_vel_xy_math_exact():
    with vmax.precision_mode("math_exact"):
        vel = ext_utils.normalize_by_feature(
            jnp.array([-15.0, 15.0], dtype=jnp.float32),
            "vel_xy",
            50.0,
            ext_utils.OBJECT_MAPPING,
        )
        assert float(vel[0]) < 0.0 < float(vel[1]) and float(vel[0]) == pytest.approx(-0.5, abs=1e-5)
        types = ext_utils.normalize_by_feature(
            jnp.array([15, 16, 17, 18, 19], dtype=jnp.int32),
            "types",
            50.0,
            {"types": ext_utils.RG_MAPPING},
        )
        # 15 & 16 are both road edges -> identical one-hot; 17/18/19 distinct and non-zero.
        np.testing.assert_array_equal(np.asarray(types[0]), np.asarray(types[1]))
        assert int(jnp.argmax(types[2])) != int(jnp.argmax(types[1]))
        assert int(jnp.argmax(types[4])) != 0


def test_inv13_inv14_inv15_inv16_inv17_inv18_extractors_and_wrappers():
    # INV-13: multi-path filter_sdc_paths no longer crashes with broadcast error.
    st = _make_state(num_paths=2, num_path_pts=10)
    out_p = ov_route.filter_sdc_paths(st.sdc_paths, jnp.zeros((2, 2), dtype=jnp.float32), 5)
    assert out_p.x.shape == (2, 5)

    # INV-14: apply_obstruction preserves SDC when sdc_idx != 0.
    st_o = _make_state(num_objects=3, is_sdc=np.array([False, True, False]))
    tr = st_o.sim_trajectory.replace(
        x=jnp.array([[10.0] * 15, [0.0] * 15, [20.0] * 15], dtype=jnp.float32),
        y=jnp.zeros((3, 15), dtype=jnp.float32),
    )
    st_o = st_o.replace(sim_trajectory=tr, log_trajectory=tr)
    sdc_obs = wm_dt.sdc_observation_from_state(st_o, roadgraph_top_k=8)
    sdc_obs = jax.tree.map(lambda a: a[0], sdc_obs)
    masked = masking.apply_obstruction(sdc_obs)
    assert bool(masked.trajectory.valid[1, -1]) is True

    # INV-15: GTFeaturesExtractor preserves genuine x == -1.0 coordinate.
    gt = gt_extractor.GTFeaturesExtractor(
        obs_past_num_steps=1,
        objects_config={"features": ["waypoints", "valid"], "num_closest_objects": 1},
        roadgraphs_config={"features": ["waypoints", "valid"], "roadgraph_top_k": 4},
        traffic_lights_config={"features": ["waypoints", "valid"], "num_closest_traffic_lights": 1},
        path_target_config={"features": ["waypoints"], "num_points": 3, "points_gap": 1},
    )
    st_gt = _make_state(num_objects=2, num_timesteps=15, num_rg=2048, num_path_pts=300, num_tl=1, timestep=10)
    x_gt = st_gt.log_trajectory.x.at[0, 10].set(0.0).at[0, 11].set(-1.0).at[0, 12].set(30.0)
    st_gt = st_gt.replace(
        sim_trajectory=st_gt.sim_trajectory.replace(x=x_gt),
        log_trajectory=st_gt.log_trajectory.replace(x=x_gt),
    )
    feats_gt = gt.extract_features(st_gt, jax.random.PRNGKey(0))
    # Step +1 local x == -1.0 -> normalized -1.0/50 = -0.02 (not replaced by last point 30/50=0.6).
    assert float(feats_gt[4][1, 0]) == pytest.approx(-0.02, abs=1e-4)

    # INV-16: SegmentFeaturesExtractor registered & returns TrafficLightFeatures when empty.
    assert extractor.get_extractor("segment") is segment_extractor.SegmentFeaturesExtractor
    seg = segment_extractor.SegmentFeaturesExtractor(
        obs_past_num_steps=1,
        objects_config={"features": ["waypoints", "valid"], "num_closest_objects": 1},
        roadgraphs_config={
            "features": ["waypoints", "valid"],
            "roadgraph_top_k": 4,
            "max_num_lanes": 2,
            "max_num_points_per_lane": 3,
        },
        traffic_lights_config={"features": [], "num_closest_traffic_lights": 0},
        path_target_config={"features": ["waypoints"], "num_points": 2, "points_gap": 1},
    )
    assert isinstance(seg.observation_spec(), int) and seg.observation_spec() > 0

    # INV-17: SDCPathWrapper wraparound yaw & -45 deg direction.
    rg_freeway = st.roadgraph_points.replace(
        types=jnp.full_like(st.roadgraph_points.types, wm_dt.MapElementIds.LANE_FREEWAY),
    )
    assert bool(jnp.all(sdc_path_wrap._is_lane_center(rg_freeway)))
    st_p = _make_state(num_objects=1, num_rg=2, timestep=10)
    rg_p = st_p.roadgraph_points.replace(
        x=jnp.array([0.0, 50.0], dtype=jnp.float32),
        y=jnp.array([0.0, 0.0], dtype=jnp.float32),
        dir_x=jnp.array([-1.0, -1.0], dtype=jnp.float32),
        dir_y=jnp.array([-0.01, 0.0], dtype=jnp.float32),
        ids=jnp.array([10, 99], dtype=jnp.int32),
    )
    lane_id, _, _ = sdc_path_wrap.get_sdc_lane(
        rg_p,
        jnp.array([0.0, 0.0], dtype=jnp.float32),
        jnp.float32(3.1316),
    )
    assert int(lane_id) == 10

    # INV-18: select_longest_sdc_path_id handles batch dimensions.
    st_b = jax.tree.map(lambda a: jnp.stack([a, a], axis=0), _make_state(num_paths=3, num_path_pts=5))
    v = jnp.zeros((2, 3, 5), dtype=jnp.bool_).at[0, 1, :4].set(True).at[1, 0, :5].set(True)
    on_r = jnp.ones((2, 3, 1), dtype=jnp.bool_)
    ids = operations.select_longest_sdc_path_id(st_b.sdc_paths.replace(valid=v, on_route=on_r))
    np.testing.assert_array_equal(np.asarray(ids), np.array([1, 0]))


# ---------------------------------------------------------------------------
# Aggregators, reporting, collector, visualization, mode_aware_jit
# ---------------------------------------------------------------------------


def test_inv19_inv20_inv21_new13_new14_new16(tmp_path):
    # INV-19: multiple_lanes_aggregator stays in [0, 1] in math_exact.
    ml_32 = np.ones(32, dtype=np.float32)
    with vmax.precision_mode("math_exact"):
        assert float(aggregators.multiple_lanes_aggregator(ml_32)) == pytest.approx(1.0)

    # INV-20: multi-vehicle at_fault_collision=2.0 clipped in math_exact (0.0),
    # while algo_exact preserves unmodified upstream behavior (-1.0).
    agg_in = {
        "ttc_within_bound": 1.0,
        "progress_ratio": 1.0,
        "nuplan_speed_compliance": 1.0,
        "comfort": 1.0,
        "multiple_lanes_score": 1.0,
        "at_fault_collision": 2.0,
        "offroad": 0.0,
        "run_red_light": 0.0,
        "making_progress": 1.0,
        "nuplan_driving_direction_compliance": 1.0,
    }
    with vmax.precision_mode("math_exact"):
        assert aggregators.nuplan_aggregate_score(agg_in) == 0.0
        assert aggregators.vmax_aggregate_score(agg_in) == 0.0
    with vmax.precision_mode("algo_exact"):
        assert aggregators.nuplan_aggregate_score(agg_in) == pytest.approx(-1.0)
        assert aggregators.vmax_aggregate_score(agg_in) == pytest.approx(-1.0)
    assert reporting._check_episode_success({"offroad": np.float32(np.nan)}, ("offroad",)) == 0

    metrics_dict = {
        "episode_length": [80],
        "accuracy": [0],
        "offroad": [1.0],
        "overlap": [1.0],
        "at_fault_collision": [0.0],
    }
    reporting.write_generator_result(str(tmp_path), 1, metrics_dict, termination_keys=("offroad", "overlap"))
    txt = (tmp_path / "evaluation_results.txt").read_text()
    assert "accuracy_only_at_fault" in txt
    for line in txt.splitlines():
        if line.startswith("accuracy_only_at_fault"):
            assert float(line.split()[-1]) == pytest.approx(0.0)

    # INV-21 & NEW-13: single episode does not crash; train/* not split by rollout boundaries.
    coll = collector.collect(
        {
            "ep_len_mean": np.array([1, 2, 3, 4]),
            "offroad": np.array([0.0, 0.0, 0.0, 1.0]),
            "train/policy_loss": np.array([1.0, 2.0, 3.0, 10.0]),
        },
        "ep_len_mean",
    )
    assert coll["offroad"] == pytest.approx(1.0)
    assert coll["train/policy_loss"] == pytest.approx(4.0)

    # NEW-14: plot_numpy_bounding_boxes draws 2 separate Polygon patches for 2 boxes.
    fig, ax = plt.subplots()
    bboxes = np.array([[0.0, 0.0, 4.0, 2.0, 0.0], [10.0, 0.0, 4.0, 2.0, 0.0]], dtype=np.float32)
    ov_viz_utils.plot_numpy_bounding_boxes(ax, bboxes, np.array([1.0, 0.0, 0.0]), overlap=False)
    assert len(ax.patches) == 2
    plt.close(fig)

    # NEW-14: plot_simulator_state with explicit center_agent_idx=1.
    img = ov_viz.plot_simulator_state(_make_state(num_objects=2), viz_config={"center_agent_idx": 1})
    assert img.ndim == 3 and img.shape[2] == 3

    # NEW-16: mode_aware_jit shifts positive & negative static_argnums and static_argnames on bound methods,
    # supports temporary/detached bound methods without ReferenceError, and does not leak instances.
    class _Runner:
        def __init__(self, bias: float = 0.0) -> None:
            self.bias = bias

        @_mode.mode_aware_jit(static_argnums=(1, -1))
        def scale(self, k: int, x: jax.Array, add_bias: bool) -> jax.Array:
            return x * k + (self.bias if add_bias else 0.0)

        @_mode.mode_aware_jit(static_argnames=("add_bias",))
        def scale_kw(self, x: jax.Array, add_bias: bool = False) -> jax.Array:
            return x + (self.bias if add_bias else 0.0)

    # Temporary chained instance must not raise ReferenceError.
    assert float(_Runner(1.5).scale(3, jnp.float32(2.0), True)) == pytest.approx(7.5)
    assert float(_Runner(1.5).scale_kw(jnp.float32(2.0), True)) == pytest.approx(3.5)

    # Detached bound method must keep instance alive until dropped, then free it.
    tmp = _Runner(2.5)
    tmp_ref = weakref.ref(tmp)
    fn = tmp.scale
    del tmp
    gc.collect()
    assert float(fn(2, jnp.float32(3.0), True)) == pytest.approx(8.5)
    del fn
    gc.collect()
    assert tmp_ref() is None

    refs = []
    for _ in range(3):
        r = _Runner()
        refs.append(weakref.ref(r))
        assert float(r.scale(3, jnp.float32(2.0), False)) == pytest.approx(6.0)
        del r
    gc.collect()
    assert all(ref() is None for ref in refs)


# ---------------------------------------------------------------------------
# ReplayBuffer, ValueNetwork, Attention, Distributions, YAML, Rule-Based, Distributed
# ---------------------------------------------------------------------------


def test_inv24_and_new15_replay_buffer_wraparound_and_single_sample():
    dummy = vmax_dt.RLPartialTransition(
        observation=jnp.zeros((2,), dtype=jnp.float32),
        action=jnp.zeros((1,), dtype=jnp.float32),
        reward=jnp.float32(0.0),
        flag=jnp.float32(1.0),
        done=jnp.float32(0.0),
    )
    # NEW-15: 1 sample inserted must NOT wrap to index -1 (zeros).
    rb1 = ReplayBuffer(buffer_size=8, batch_size=4, samples_size=1, dummy_data_sample=dummy)
    bs1 = rb1.init(jax.random.PRNGKey(0))
    one = vmax_dt.RLPartialTransition(
        observation=jnp.array([[7.0, 7.0]], dtype=jnp.float32),
        action=jnp.array([[1.0]], dtype=jnp.float32),
        reward=jnp.array([3.0], dtype=jnp.float32),
        flag=jnp.array([1.0], dtype=jnp.float32),
        done=jnp.array([0.0], dtype=jnp.float32),
    )
    bs1 = rb1.insert(bs1, one)
    _, tr1 = rb1.sample(bs1)
    np.testing.assert_allclose(np.asarray(tr1.observation), np.full((4, 2), 7.0, dtype=np.float32))
    np.testing.assert_allclose(np.asarray(tr1.reward), np.full((4,), 3.0, dtype=np.float32))

    # INV-24: buffer_size=10, samples_size=4, 3 batches with step delta +10.0.
    rb = ReplayBuffer(buffer_size=10, batch_size=64, samples_size=4, dummy_data_sample=dummy)
    bs = rb.init(jax.random.PRNGKey(1))
    for step in range(3):
        vals = jnp.arange(1, 5, dtype=jnp.float32) + 10.0 * step
        batch = vmax_dt.RLPartialTransition(
            observation=jnp.stack([vals, vals], axis=-1),
            action=jnp.zeros((4, 1), dtype=jnp.float32),
            reward=vals,
            flag=jnp.ones((4,), dtype=jnp.float32),
            done=jnp.zeros((4,), dtype=jnp.float32),
        )
        bs = rb.insert(bs, batch)
    _, tr = rb.sample(bs)
    diffs = np.asarray(tr.next_observation[:, 0] - tr.observation[:, 0])
    np.testing.assert_allclose(diffs, np.full_like(diffs, 10.0))


def test_inv25_new10_new11_new12_networks_and_configs():
    # NEW-11: gelu and selu supported in get_activation_fn.
    assert network_utils.get_activation_fn("gelu") is not None
    assert network_utils.get_activation_fn("selu") is not None

    # NEW-10: sac.yaml & bc_sac.yaml value.final_activation is null (no negative Q truncation).
    cfg_dir = os.path.join(os.path.dirname(vmax.__file__), "config", "algorithm")
    for fname in ("sac.yaml", "bc_sac.yaml"):
        with open(os.path.join(cfg_dir, fname)) as fh:
            cfg = yaml.safe_load(fh)
        assert cfg["network"]["value"]["final_activation"] is None

    # INV-25: ValueNetwork(num_networks=2, shared_encoder=False) creates independent FC & encoder params.
    vnet = network_factory.ValueNetwork(
        fully_connected_layer=decoders.MLP(layer_sizes=(8, 8)),
        num_networks=2,
        shared_encoder=False,
    )
    params = vnet.init(jax.random.PRNGKey(0), jnp.zeros((2, 4)), jnp.zeros((2, 2)))["params"]
    assert "fc_0" in params and "fc_1" in params
    assert "Dense_0" in params and "Dense_1" in params

    # NEW-12: AttentionLayer masked query does not leak invalid keys, and dropout without rng does not crash.
    attn = attention_utils.AttentionLayer(heads=2, head_features=4, dropout=0.1)
    q = jnp.ones((1, 2, 8), dtype=jnp.float32)
    k1 = jnp.array([[[1.0] * 8, [0.0] * 8]], dtype=jnp.float32)
    k2 = jnp.array([[[1.0] * 8, [999.0] * 8]], dtype=jnp.float32)
    mask_k = jnp.array([[True, False]])
    mask_q = jnp.array([[True, False]])
    with vmax.precision_mode("math_exact"):
        ap = attn.init(jax.random.PRNGKey(0), q, k1, mask_k=mask_k, mask_q=mask_q)
        y1 = attn.apply(ap, q, k1, mask_k=mask_k, mask_q=mask_q)
        y2 = attn.apply(ap, q, k2, mask_k=mask_k, mask_q=mask_q)
        np.testing.assert_allclose(np.asarray(y1), np.asarray(y2), atol=1e-6)

    lq_att = lq.LQAttention(
        depth=1,
        num_latents=2,
        latent_num_heads=1,
        latent_head_features=4,
        cross_num_heads=1,
        cross_head_features=4,
        ff_mult=1,
        attn_dropout=0.1,
        ff_dropout=0.1,
    )
    lp = lq_att.init(jax.random.PRNGKey(0), jnp.ones((1, 4, 4)))
    lo = lq_att.apply(lp, jnp.ones((1, 4, 4)))
    assert np.all(np.isfinite(np.asarray(lo)))


def test_inv26_and_new19_distributions():
    # NEW-19: NormalDistribution.log_prob large mean / small scale.
    lp = distributions.NormalDistribution(jnp.float32(1e36), jnp.float32(1e-3)).log_prob(jnp.float32(1e36))
    assert np.isfinite(float(lp))

    # TanhBijector at -inf must be -inf, not NaN.
    ldj = distributions.TanhBijector().forward_log_det_jacobian(jnp.float32(-jnp.inf))
    assert math.isinf(float(ldj)) and float(ldj) < 0.0

    # INV-26: BetaDistribution.mode & log_prob gradients finite at alpha=beta=1 / x=0.
    bd = distributions.BetaDistribution(event_size=2)
    g_mode = jax.grad(lambda p: jnp.sum(bd.mode(p)))(jnp.full((4,), -50.0, dtype=jnp.float32))
    assert np.all(np.isfinite(np.asarray(g_mode)))

    g_lp = jax.grad(lambda ab: distributions.Beta(ab[0], ab[1]).log_prob(jnp.float32(0.0)))(
        jnp.array([1.0, 2.0], dtype=jnp.float32),
    )
    assert np.all(np.isfinite(np.asarray(g_lp)))


def test_inv28_new17_pdm_and_idm_geometry():
    # PDM horizontal offset path has zero angular tilt.
    path = jnp.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]], dtype=jnp.float32)
    off = pdm.generate_offset_path(path, offset=1.0)
    expected = np.array([[0.0, 1.0], [5.0, 1.0], [10.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(np.asarray(off), expected, atol=1e-5)

    # IDM horizontal path & zero initial velocity produce finite non-zero trajectory.
    target = jnp.stack([jnp.linspace(0.0, 20.0, 10, dtype=jnp.float32), jnp.zeros(10, dtype=jnp.float32)], axis=-1)
    tr_moving = idm.generate_smooth_trajectory(target, jnp.float32(5.0), jnp.float32(0.0), jnp.float32(5.0))
    tr_rest = idm.generate_smooth_trajectory(target, jnp.float32(0.0), jnp.float32(0.0), jnp.float32(2.0))
    assert np.all(np.isfinite(np.asarray(tr_moving))) and float(jnp.max(jnp.abs(tr_moving))) > 1.0
    assert np.all(np.isfinite(np.asarray(tr_rest))) and float(jnp.max(jnp.abs(tr_rest))) > 1.0


def test_inv29_new20_pmap_sharding_xla_flags_and_fork():
    # INV-29: pmap._fingerprint distinguishes [1, -1] from [0, 0].
    fp1 = pmap._fingerprint({"a": jnp.array([1.0, -1.0])})
    fp2 = pmap._fingerprint({"a": jnp.array([0.0, 0.0])})
    assert not bool(jnp.all(fp1 == fp2))

    # INV-29: AsyncPrefetchIterator(prefetch_size=1).close() terminates worker cleanly.
    it = sharding.AsyncPrefetchIterator(iter(range(100)), prefetch_size=1)
    _ = next(it)
    it.close()
    assert not it._thread.is_alive()

    # NEW-20: apply_xla_flags preserves pre-existing XLA_FLAGS.
    old = os.environ.get("XLA_FLAGS")
    try:
        os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=true"
        train_utils.apply_xla_flags({"debug_flag": True, "perf_flag": False, "cache_flag": False})
        assert "--xla_cpu_multi_thread_eigen=true" in os.environ["XLA_FLAGS"]
        assert "--xla_gpu_autotune_level=0" in os.environ["XLA_FLAGS"]
    finally:
        if old is None:
            os.environ.pop("XLA_FLAGS", None)
        else:
            os.environ["XLA_FLAGS"] = old

    # NEW-08: V-MaxFX CpuThreadPool + slab pool fork safety under active parallel_for
    # (pure NumPy / C++ without JAX runtime threads so os.fork() tests _cpu_eval_c directly).
    code = (
        "import os, numpy as np\n"
        "from vmax import _cpu_eval_c\n"
        "_cpu_eval_c.set_num_threads(2)\n"
        "B, N, T, P, M, L, TL = 4, 2, 15, 16, 2, 16, 1\n"
        "zf = np.zeros((B, N, T), dtype=np.float32)\n"
        "of = np.ones((B, N, T), dtype=np.float32)\n"
        "lf = np.full((B, N, T), 4.0, dtype=np.float32)\n"
        "wf = np.full((B, N, T), 2.0, dtype=np.float32)\n"
        "vb = np.ones((B, N, T), dtype=np.bool_)\n"
        "log_seq = (zf, zf, zf, of, zf, zf, lf, wf, vb)\n"
        "is_sdc = np.zeros((B, N), dtype=np.bool_); is_sdc[:, 0] = True\n"
        "obj_types = np.ones((B, N), dtype=np.int32)\n"
        "rg_x = np.broadcast_to(np.linspace(0.0, 20.0, P, dtype=np.float32), (B, P)).copy()\n"
        "rg_z = np.zeros((B, P), dtype=np.float32)\n"
        "rg_o = np.ones((B, P), dtype=np.float32)\n"
        "rg_i = np.ones((B, P), dtype=np.int32)\n"
        "rg_t = np.full((B, P), 15, dtype=np.int32)\n"
        "rg_v = np.ones((B, P), dtype=np.bool_)\n"
        "rg_seq = (rg_x, rg_z, rg_z, rg_o, rg_z, rg_i, rg_t, rg_v)\n"
        "sp_x = np.broadcast_to(np.linspace(0.0, 20.0, L, dtype=np.float32), (B, M, L)).copy()\n"
        "sp_z = np.zeros((B, M, L), dtype=np.float32)\n"
        "sp_i = np.ones((B, M, L), dtype=np.int32)\n"
        "sp_v = np.ones((B, M, L), dtype=np.bool_)\n"
        "sp_on = np.ones((B, M), dtype=np.bool_)\n"
        "sp_seq = (sp_x, sp_z, sp_x, sp_i, sp_v, sp_on)\n"
        "tl_f = np.zeros((B, TL, T), dtype=np.float32)\n"
        "tl_i = np.zeros((B, TL, T), dtype=np.int32)\n"
        "tl_v = np.zeros((B, TL, T), dtype=np.bool_)\n"
        "tl_seq = (tl_f, tl_f, tl_i, tl_i, tl_v)\n"
        "def _run_sess():\n"
        "  slab = _cpu_eval_c.alloc_aligned_slab(4096)\n"
        "  del slab\n"
        "  sess = _cpu_eval_c.VmaxCpuSession()\n"
        "  views = (\n"
        "      np.zeros((B, 0), dtype=np.float32),\n"
        "      np.zeros((B, N, 1, 7), dtype=np.float32),\n"
        "      np.zeros((B, N, 1), dtype=np.bool_),\n"
        "      np.zeros((B,), dtype=np.int32),\n"
        "      np.zeros((B,), dtype=np.bool_),\n"
        "      np.zeros((B,), dtype=np.int32),\n"
        "      np.zeros((B, 14, 4), dtype=np.float32),\n"
        "  )\n"
        "  ok = sess.reset(\n"
        "      log_seq, is_sdc, obj_types, rg_seq, sp_seq, tl_seq,\n"
        "      B, N, T, P, M, L, TL, 11, 4, 0, 0, 1, 0, 1, 1, 0,\n"
        "      0.1, 6.0, 0.3, (), views,\n"
        "  )\n"
        "  assert ok\n"
        "_run_sess()\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "  _run_sess()\n"
        "  os._exit(0)\n"
        "_, status = os.waitpid(pid, 0)\n"
        "assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0\n"
    )
    res = subprocess.run([sys.executable, "-c", code], timeout=10.0, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_inv03_new02_new04_inv23_inv27_rg_ball_wrappers_and_trainers():
    # INV-03 & NEW-02: 2e19 distance-square overflow must return r_cert == -1.0 (never falsely certify +inf).
    st_big = _make_state(num_objects=2, num_timesteps=15, num_rg=32, num_path_pts=16, timestep=10)
    rg_ovf = st_big.roadgraph_points.replace(
        x=st_big.roadgraph_points.x.at[0].set(jnp.float32(2e19)),
        valid=jnp.ones((32,), dtype=jnp.bool_),
    )
    rg_b = jax.tree.map(lambda a: a[None, ...], rg_ovf)
    _, _, _, _, r_cert = eval_utils._build_rg_ball_batched(
        rg_b,
        jnp.array([0.0], dtype=jnp.float32),
        jnp.array([0.0], dtype=jnp.float32),
        k_ep=8,
    )
    assert float(r_cert[0]) == pytest.approx(-1.0)

    # NEW-04: NoisyInitWrapper resets steps/rewards to 0 and falls back cleanly on termination.
    base_env = make_env_for_evaluation(
        max_num_objects=3,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config={
            "obs_past_num_steps": 1,
            "objects": {"features": ["waypoints", "valid"], "num_closest_objects": 2},
            "roadgraphs": {"features": ["waypoints", "valid"], "roadgraph_top_k": 4},
            "traffic_lights": {"features": ["waypoints", "valid"], "num_closest_traffic_lights": 1},
            "path_target": {"features": ["waypoints"], "num_points": 2, "points_gap": 1},
        },
        reward_type="linear",
        reward_config={"offroad": -1.0},
        termination_keys=("offroad",),
    )
    noisy_env = wrappers.NoisyInitWrapper(base_env.env)
    st_n = _make_state(num_objects=3, num_timesteps=30, num_rg=16, num_path_pts=300, timestep=10)
    tr_n = noisy_env.reset(st_n, jax.random.PRNGKey(0))
    assert int(tr_n.info["steps"]) == 0
    assert float(tr_n.info["rewards"]) == pytest.approx(0.0)

    # NoisyInitWrapper must also work on 5D StateDynamics (action_spec().data.shape[-1] == 5).
    state_dyn_env = make_env_for_evaluation(
        max_num_objects=3,
        dynamics_model=wm_dyn.StateDynamics(),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config={
            "obs_past_num_steps": 1,
            "objects": {"features": ["waypoints", "valid"], "num_closest_objects": 2},
            "roadgraphs": {"features": ["waypoints", "valid"], "roadgraph_top_k": 4},
            "traffic_lights": {"features": ["waypoints", "valid"], "num_closest_traffic_lights": 1},
            "path_target": {"features": ["waypoints"], "num_points": 2, "points_gap": 1},
        },
        reward_type="linear",
        reward_config={"offroad": -1.0},
        termination_keys=("offroad",),
    )
    noisy_sd = wrappers.NoisyInitWrapper(state_dyn_env.env)
    tr_sd = noisy_sd.reset(st_n, jax.random.PRNGKey(1))
    assert int(tr_sd.info["steps"]) == 0

    # CPU math_exact offroad pruning must not overflow float32 at 2e19 coordinates.
    st_2e19 = _make_state(num_objects=3, num_timesteps=18, num_rg=32, num_path_pts=16, timestep=10)
    rg_2e19 = st_2e19.roadgraph_points.replace(
        x=jnp.full((32,), jnp.float32(2e19), dtype=jnp.float32)
        .at[0]
        .set(jnp.float32(0.0))
        .at[1]
        .set(jnp.float32(10.0)),
        y=jnp.full((32,), jnp.float32(0.0), dtype=jnp.float32)
        .at[0]
        .set(jnp.float32(-1.0))
        .at[1]
        .set(jnp.float32(-1.0)),
        dir_x=jnp.ones((32,), dtype=jnp.float32),
        dir_y=jnp.zeros((32,), dtype=jnp.float32),
        ids=jnp.ones((32,), dtype=jnp.int32),
        types=jnp.full((32,), 15, dtype=jnp.int32),
        valid=jnp.ones((32,), dtype=jnp.bool_),
    )
    tr_2e19 = st_2e19.log_trajectory.replace(
        x=jnp.full((3, 18), jnp.float32(2e19), dtype=jnp.float32),
        y=jnp.full((3, 18), jnp.float32(5.0), dtype=jnp.float32),
        vel_x=jnp.zeros((3, 18), dtype=jnp.float32),
        vel_y=jnp.zeros((3, 18), dtype=jnp.float32),
    )
    st_a = st_2e19.replace(log_trajectory=tr_2e19, sim_trajectory=tr_2e19, roadgraph_points=rg_2e19)
    rg_2e19_b = rg_2e19.replace(x=rg_2e19.x.at[2].set(jnp.float32(500.0)))
    st_b = st_a.replace(roadgraph_points=rg_2e19_b)
    ba = jax.tree.map(lambda a: a[None, None, ...], st_a)
    bb = jax.tree.map(lambda a: a[None, None, ...], st_b)
    rng1 = jax.random.split(jax.random.PRNGKey(0), 1)
    with vmax.precision_mode("math_exact"):
        sd_step = eval_utils.make_step_fn(state_dyn_env, "expert", None)
        ma, _ = eval_utils.run_scenarios_batched(ba, rng1, state_dyn_env, sd_step)
        mb, _ = eval_utils.run_scenarios_batched(bb, rng1, state_dyn_env, sd_step)
    np.testing.assert_array_equal(np.asarray(ma["offroad"]), np.asarray(mb["offroad"]))

    # INV-23: AutoResetWrapper clears bootstrap flag on done (truncation or termination).
    auto_env = wrappers.AutoResetWrapper(base_env.env)
    st_end = _make_state(num_objects=3, num_timesteps=12, num_rg=16, num_path_pts=300, timestep=10)
    buf = jax.tree.map(lambda a: jnp.stack([a, a], axis=0), st_end)
    tr0 = auto_env.init_and_reset(buf, jax.random.split(jax.random.PRNGKey(0), 2))
    act = wm_dt.Action(data=jnp.zeros((2,), dtype=jnp.float32), valid=jnp.ones((1,), dtype=jnp.bool_))
    tr1 = auto_env.step(tr0, act)
    assert bool(tr1.done) is True
    assert bool(tr1.flag) is False

    # INV-27: bc_trainer and bc_sac_trainer enforce batch_size % num_devices == 0 and correct eval/prefill wiring.
    assert "policy_step" in inspect.getsource(bc_trainer.train)
    assert "step_fn=imitation_step_fn" in inspect.getsource(bc_sac_trainer.train)
    assert "batch_size % num_devices" in inspect.getsource(bc_trainer.train)
    assert "batch_size % num_devices" in inspect.getsource(bc_sac_trainer.train)
