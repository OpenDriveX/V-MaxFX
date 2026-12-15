# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Dual-mode accuracy (algo_exact vs math_exact) and JIT/dtype cache isolation tests."""

import os

import jax.numpy as jnp
import numpy as np
from scipy.signal import savgol_filter
from waymax import datatypes as wm_dt

import vmax
from vmax.simulator.metrics import comfort as vmax_comfort
from vmax.simulator.metrics import ttc as vmax_ttc
from vmax.simulator.metrics import utils as vmax_mutils


def _make_two_agent_ttc_traj(x1, y1, vx1, vy1, length=4.0, width=2.0):
    return wm_dt.Trajectory(
        x=jnp.array([[0.0], [x1]], jnp.float32),
        y=jnp.array([[0.0], [y1]], jnp.float32),
        z=jnp.zeros((2, 1), jnp.float32),
        vel_x=jnp.array([[10.0], [vx1]], jnp.float32),
        vel_y=jnp.array([[0.0], [vy1]], jnp.float32),
        yaw=jnp.zeros((2, 1), jnp.float32),
        valid=jnp.ones((2, 1), jnp.bool_),
        timestamp_micros=jnp.zeros((2, 1), jnp.int32),
        length=jnp.full((2, 1), length, jnp.float32),
        width=jnp.full((2, 1), width, jnp.float32),
        height=jnp.ones((2, 1), jnp.float32),
    )


def test_continuous_swept_obb_ttc_exactness():
    metric = vmax_ttc.TimeToCollisionMetric()
    # Exact contact when (15.37 - 10*t) == 4.0 => t = 1.137 s
    traj_a = _make_two_agent_ttc_traj(15.37, 0.0, 0.0, 0.0)
    with vmax.precision_mode("algo_exact"):
        t_algo, _ = metric._compute_ttc(traj_a, 0)
    with vmax.precision_mode("math_exact"):
        t_math, _ = metric._compute_ttc(traj_a, 0)
    np.testing.assert_allclose(float(t_algo[1]), 1.2, atol=1e-5)
    np.testing.assert_allclose(float(t_math[1]), 1.137, atol=1e-5)

    # Sub-tick tunneling collision completely missed by 0.1s discrete grid
    traj_b = _make_two_agent_ttc_traj(5.5, 5.5, 0.0, -10.0, length=0.4, width=0.4)
    with vmax.precision_mode("algo_exact"):
        tb_algo, _ = metric._compute_ttc(traj_b, 0)
    with vmax.precision_mode("math_exact"):
        tb_math, _ = metric._compute_ttc(traj_b, 0)
    assert float(tb_algo[1]) == 5.0
    np.testing.assert_allclose(float(tb_math[1]), 0.51, atol=1e-5)


def test_comfort_centripetal_and_savgol_interp_exactness():
    dt = 0.1
    ts = np.arange(10, dtype=np.float64) * dt
    radius, v = 20.0, 10.0
    omega = v / radius
    theta = omega * ts
    circ_traj = wm_dt.Trajectory(
        x=jnp.asarray(radius * np.sin(theta), jnp.float32),
        y=jnp.asarray(-radius * np.cos(theta), jnp.float32),
        z=jnp.zeros(10, jnp.float32),
        vel_x=jnp.asarray(v * np.cos(theta), jnp.float32),
        vel_y=jnp.asarray(v * np.sin(theta), jnp.float32),
        yaw=jnp.asarray(theta, jnp.float32),
        valid=jnp.ones(10, jnp.bool_),
        timestamp_micros=jnp.zeros(10, jnp.int32),
        length=jnp.full(10, 4.5, jnp.float32),
        width=jnp.full(10, 2.0, jnp.float32),
        height=jnp.full(10, 1.5, jnp.float32),
    )
    with vmax.precision_mode("algo_exact"):
        alat_a, _, _, _, _ = vmax_comfort._compute_comfort_kinematics(circ_traj, dt)
    with vmax.precision_mode("math_exact"):
        alat_m, alon_m, _, yr_m, _ = vmax_comfort._compute_comfort_kinematics(circ_traj, dt)
    assert float(jnp.max(jnp.abs(alat_a))) < 1e-4
    np.testing.assert_allclose(np.asarray(alat_m), 5.0, atol=1e-3)
    np.testing.assert_allclose(np.asarray(alon_m), 0.0, atol=1e-3)
    np.testing.assert_allclose(np.asarray(yr_m), omega, atol=1e-4)

    poly = 2.0 + 3.0 * ts - 1.5 * ts**2 + 0.4 * ts**3
    with vmax.precision_mode("math_exact"):
        d1 = np.asarray(vmax_mutils.savgol_filter_jax(jnp.asarray(poly, jnp.float32), 5, 3, deriv=1, delta=dt))
        d2 = np.asarray(vmax_mutils.savgol_filter_jax(jnp.asarray(poly, jnp.float32), 5, 3, deriv=2, delta=dt))
    np.testing.assert_allclose(d1, savgol_filter(poly, 5, 3, deriv=1, delta=dt, mode="interp"), atol=1e-4)
    np.testing.assert_allclose(d2, savgol_filter(poly, 5, 3, deriv=2, delta=dt, mode="interp"), atol=5e-4)


def test_cross_mode_jit_and_compute_dtype_isolation():
    metric = vmax_ttc.TimeToCollisionMetric()
    traj = _make_two_agent_ttc_traj(15.37, 0.0, 0.0, 0.0)

    @vmax.jit
    def jitted_ttc(tr):
        val, _ = metric._compute_ttc(tr, 0)
        return val[1]

    with vmax.precision_mode("algo_exact"):
        a1 = float(jitted_ttc(traj))
    with vmax.precision_mode("math_exact"):
        m1 = float(jitted_ttc(traj))
    with vmax.precision_mode("algo_exact"):
        a2 = float(jitted_ttc(traj))

    assert abs(a1 - m1) > 0.05
    assert a1 == a2
    assert len(jitted_ttc._compiled_by_key) == 2

    prev_pm = os.environ.get("VMAX_PRECISION_MODE")
    try:
        os.environ["VMAX_PRECISION_MODE"] = "math_exact"
        vmax.set_precision_mode(None)
        assert float(jitted_ttc(traj)) == m1
        os.environ["VMAX_PRECISION_MODE"] = "algo_exact"
        vmax.set_precision_mode(None)
        assert float(jitted_ttc(traj)) == a1
    finally:
        if prev_pm is None:
            os.environ.pop("VMAX_PRECISION_MODE", None)
        else:
            os.environ["VMAX_PRECISION_MODE"] = prev_pm
        vmax.set_precision_mode(None)

    @vmax.jit
    def cast_fn(x):
        return x.astype(vmax.get_compute_dtype())

    with vmax.compute_dtype("float32"):
        assert cast_fn(jnp.ones((4,), jnp.float32)).dtype == jnp.float32
    with vmax.compute_dtype("bfloat16"):
        assert cast_fn(jnp.ones((4,), jnp.float32)).dtype == jnp.bfloat16
    with vmax.compute_dtype("float32"):
        assert cast_fn(jnp.ones((4,), jnp.float32)).dtype == jnp.float32
    assert len(cast_fn._compiled_by_key) == 2
