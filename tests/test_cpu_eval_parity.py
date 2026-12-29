# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Differential parity, edge-case, and FP64 accuracy tests for V-MaxFX CPU engine."""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from waymax import dynamics

from vmax import _cpu_kernels as _cpuk
from vmax import mode as vmax_mode
from vmax.scripts.evaluate import evaluate as eval_mod
from vmax.scripts.evaluate import utils as eval_utils
from vmax.scripts.evaluate.external import BatchedEvalSession
from vmax.scripts.evaluate.reporting import _reduce_vectorized_metric
from vmax.simulator import make_env_for_evaluation


def _load_ext_helpers():
    p = Path(__file__).with_name("test_external_eval.py")
    spec = importlib.util.spec_from_file_location("_vmax_test_external_eval_helpers", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._OBS_CFG, mod._make_synthetic_scenario, mod._stack_scenarios


_OBS_CFG, _make_synthetic_scenario, _stack_scenarios = _load_ext_helpers()


@contextlib.contextmanager
def _disable_cpu_kernels():
    old = os.environ.get("VMAX_DISABLE_CPU_KERNELS")
    os.environ["VMAX_DISABLE_CPU_KERNELS"] = "1"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("VMAX_DISABLE_CPU_KERNELS", None)
        else:
            os.environ["VMAX_DISABLE_CPU_KERNELS"] = old


def test_zero_jax_import_gate_for_cpu_kernels():
    code = (
        "import sys, vmax, vmax.hardware, vmax.mode; "
        "assert 'jax' not in sys.modules, 'jax imported eagerly!'; "
        "assert 'vmax._cpu_eval_c' not in sys.modules, '_cpu_eval_c imported eagerly!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
@pytest.mark.parametrize("pmode", ["algo_exact", "math_exact"])
@pytest.mark.parametrize(
    ("dyn_kind", "obs_mode", "framework"),
    [
        ("bicycle", "vec", "jax"),
        ("bicycle", "state_window", "numpy"),
        ("bicycle", "none", "jax"),
        ("state", "vec", "numpy"),
    ],
)
def test_batched_eval_session_cpu_ext_algo_and_math_exact_parity(pmode, dyn_kind, obs_mode, framework):
    dyn = dynamics.InvertibleBicycleModel(normalize_actions=True) if dyn_kind == "bicycle" else dynamics.StateDynamics()
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dyn,
        sdc_paths_from_data=True,
        observation_type="vec" if obs_mode == "vec" else None,
        observation_config=_OBS_CFG if obs_mode == "vec" else None,
        termination_keys=("offroad", "overlap"),
        precision_mode=pmode,
    )
    # Mix a normal scenario with an early-terminating offroad scenario
    s0 = _make_synthetic_scenario(seed=0, num_timesteps=25)
    s1 = _make_synthetic_scenario(seed=1, num_timesteps=25)
    s1 = s1.replace(roadgraph_points=s1.roadgraph_points.replace(y=s1.roadgraph_points.y + 20.0))
    s2 = _make_synthetic_scenario(seed=2, num_timesteps=25, overflow_rg=True)
    sc_batch = _stack_scenarios([s0, s1, s2])
    sc_sq = jax.tree.map(lambda x: x[:, 0], sc_batch)

    sess_cpu = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=7, framework=framework)
    sess_ref = BatchedEvalSession(env, obs_mode=obs_mode, window_steps=7, framework="jax")

    with vmax_mode.precision_mode(pmode):
        b_cpu = sess_cpu.reset(sc_batch, rng_key=jax.random.PRNGKey(0))
        assert sess_cpu.using_native_cpu is True
        assert sess_cpu.execution_backend == "cpu_ext"
        with _disable_cpu_kernels():
            b_ref = sess_ref.reset(sc_batch, rng_key=jax.random.PRNGKey(0))
            assert sess_ref.using_native_cpu is False

        rng = np.random.default_rng(77)
        obs_atol = 2e-4 if pmode == "math_exact" else 2e-5
        met_atol = 2e-4 if pmode == "math_exact" else 0.0
        traj_atol = 2e-4 if pmode == "math_exact" else 2e-6
        for step_i in range(sess_cpu.num_steps):
            if obs_mode == "vec":
                np.testing.assert_allclose(np.asarray(b_cpu.obs), np.asarray(b_ref.obs), rtol=0, atol=obs_atol)
            elif obs_mode == "state_window":
                np.testing.assert_allclose(
                    np.asarray(b_cpu.state_window.hist_vals),
                    np.asarray(b_ref.state_window.hist_vals),
                    rtol=0,
                    atol=traj_atol,
                )
                np.testing.assert_array_equal(
                    np.asarray(b_cpu.state_window.hist_valid),
                    np.asarray(b_ref.state_window.hist_valid),
                )
                np.testing.assert_array_equal(
                    np.asarray(b_cpu.state_window.win_start),
                    np.asarray(b_ref.state_window.win_start),
                )
            np.testing.assert_array_equal(np.asarray(b_cpu.done), np.asarray(b_ref.done))
            np.testing.assert_array_equal(np.asarray(b_cpu.steps), np.asarray(b_ref.steps))
            np.testing.assert_array_equal(np.asarray(b_cpu.timestep), np.asarray(b_ref.timestep))

            if dyn_kind == "bicycle":
                acts_np = rng.uniform(-0.12, 0.12, size=(3, 2)).astype(np.float32)
            else:
                t_next = 11 + step_i
                lt = sc_sq.log_trajectory
                acts_np = np.stack(
                    [
                        np.asarray(lt.x[:, 0, t_next]),
                        np.asarray(lt.y[:, 0, t_next]),
                        np.asarray(lt.yaw[:, 0, t_next]),
                        np.asarray(lt.vel_x[:, 0, t_next]),
                        np.asarray(lt.vel_y[:, 0, t_next]),
                    ],
                    axis=-1,
                )
            b_cpu = sess_cpu.step(acts_np if framework == "numpy" else jnp.asarray(acts_np))
            with _disable_cpu_kernels():
                b_ref = sess_ref.step(jnp.asarray(acts_np))

        ep_c, st_c = sess_cpu.finalize()
        with _disable_cpu_kernels():
            ep_r, st_r = sess_ref.finalize()
        np.testing.assert_array_equal(np.asarray(st_c), np.asarray(st_r))
        for k in ep_r:
            np.testing.assert_allclose(
                np.asarray(ep_c[k]), np.asarray(ep_r[k]), rtol=0, atol=met_atol, err_msg=f"{pmode}.{k}",
            )
        np.testing.assert_allclose(
            np.asarray(sess_cpu.sdc_trajectory), np.asarray(sess_ref.sdc_trajectory), rtol=0, atol=traj_atol,
        )
    sess_cpu.close()


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
@pytest.mark.parametrize("pmode", ["algo_exact", "math_exact"])
@pytest.mark.parametrize("actor_kind", ["expert", "constant"])
def test_expert_and_constant_cpu_ffi_parity_algo_and_math_exact(pmode, actor_kind):
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap", "run_red_light"),
        precision_mode=pmode,
    )
    step_fn = eval_utils.make_step_fn(env, actor_kind)
    s0 = _make_synthetic_scenario(seed=10, num_timesteps=91)
    s1 = _make_synthetic_scenario(seed=11, num_timesteps=91)
    s1 = s1.replace(roadgraph_points=s1.roadgraph_points.replace(y=s1.roadgraph_points.y + 25.0))
    sc_batch = _stack_scenarios([s0, s1])
    rng_keys = jax.random.split(jax.random.PRNGKey(0), 2)

    with vmax_mode.precision_mode(pmode):
        run_jit = jax.jit(lambda sc, rk: eval_utils.run_scenarios_batched(sc, rk, env, step_fn))
        ep_cpu, st_cpu = run_jit(sc_batch, rng_keys)
        with _disable_cpu_kernels():
            run_ref = jax.jit(lambda sc, rk: eval_utils.run_scenarios_batched(sc, rk, env, step_fn))
            ep_ref, st_ref = run_ref(sc_batch, rng_keys)

    np.testing.assert_array_equal(np.asarray(st_cpu), np.asarray(st_ref))
    atol = 2e-4 if pmode == "math_exact" else 0.0
    for k in ep_ref:
        np.testing.assert_allclose(
            np.asarray(ep_cpu[k]), np.asarray(ep_ref[k]), rtol=0, atol=atol, err_msg=f"{pmode}.{actor_kind}.{k}",
        )


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
@pytest.mark.parametrize(
    "kwargs",
    [
        {"no_sdc": True},
        {"empty_rg": True},
        {"inject_nan_rg": True},
        {"overflow_rg": True},
    ],
)
def test_cpu_session_hostile_edge_cases(kwargs):
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=_OBS_CFG,
        termination_keys=("offroad", "overlap"),
    )
    sc = _stack_scenarios([_make_synthetic_scenario(seed=21, num_timesteps=20, **kwargs)])
    s_cpu = BatchedEvalSession(env, obs_mode="vec", framework="jax")
    s_ref = BatchedEvalSession(env, obs_mode="vec", framework="jax")

    b_c = s_cpu.reset(sc)
    assert s_cpu.using_native_cpu is True
    with _disable_cpu_kernels():
        b_r = s_ref.reset(sc)
    np.testing.assert_allclose(np.asarray(b_c.obs), np.asarray(b_r.obs), rtol=0, atol=1e-4, equal_nan=True)

    act = jnp.zeros((1, 2), dtype=jnp.float32)
    for _ in range(4):
        b_c = s_cpu.step(act)
        with _disable_cpu_kernels():
            b_r = s_ref.step(act)
    ep_c, st_c = s_cpu.finalize()
    with _disable_cpu_kernels():
        ep_r, st_r = s_ref.finalize()
    np.testing.assert_array_equal(np.asarray(st_c), np.asarray(st_r))
    for k in ep_r:
        np.testing.assert_allclose(np.asarray(ep_c[k]), np.asarray(ep_r[k]), rtol=0, atol=1e-4, equal_nan=True)
    s_cpu.close()


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
def test_multi_sdc_falls_back_gracefully():
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    sc = _make_synthetic_scenario(seed=3, num_timesteps=20)
    is_sdc_m = np.asarray(sc.object_metadata.is_sdc).copy()
    is_sdc_m[0] = True
    is_sdc_m[1] = True
    sc = sc.replace(object_metadata=sc.object_metadata.replace(is_sdc=jnp.asarray(is_sdc_m)))
    sc_b = _stack_scenarios([sc])

    sess = BatchedEvalSession(env, obs_mode="state_window", window_steps=5, framework="jax")
    sess.reset(sc_b)
    assert sess.using_native_cpu is False
    sess.step(jnp.zeros((1, 2), dtype=jnp.float32))
    ep, st = sess.finalize()
    assert int(np.asarray(st)[0, 0]) == 1 and len(ep) >= 14


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
def test_cpu_ffi_autodiff_guard_falls_back():
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    step_fn = eval_utils.make_step_fn(env, "constant")
    sc_b = _stack_scenarios([_make_synthetic_scenario(seed=5, num_timesteps=91)])
    rk = jax.random.split(jax.random.PRNGKey(0), 1)

    def _loss(dx):
        sc_p = sc_b.replace(
            log_trajectory=sc_b.log_trajectory.replace(x=sc_b.log_trajectory.x + dx),
        )
        ep, _ = eval_utils.run_scenarios_batched(sc_p, rk, env, step_fn)
        return jnp.mean(ep["log_divergence"])

    val, g = jax.jvp(_loss, (jnp.float32(0.01),), (jnp.float32(1.0),))
    assert jnp.isfinite(val) and jnp.isfinite(g)


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
def test_math_exact_fp64_ode_and_reporting_lower_error_than_fp32():
    # 1. Persistent FP64 ODE in VmaxCpuSession vs FP32 JAX over 80 constant-curvature steps
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=False),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=(),
        precision_mode="math_exact",
    )
    sc = _make_synthetic_scenario(seed=0, num_timesteps=91)
    # Give clean straight initial state at t=10: x=0, y=0, vx=10, vy=0, yaw=0
    lt = sc.log_trajectory
    lt = lt.replace(
        x=lt.x.at[0, :11].set(0.0),
        y=lt.y.at[0, :11].set(0.0),
        vel_x=lt.vel_x.at[0, :11].set(10.0),
        vel_y=lt.vel_y.at[0, :11].set(0.0),
        yaw=lt.yaw.at[0, :11].set(0.0),
    )
    sc = sc.replace(log_trajectory=lt, sim_trajectory=lt)
    sc_b = _stack_scenarios([sc])

    acc, steer, dt = 0.37, 0.043, 0.1
    act = np.array([[acc, steer]], dtype=np.float32)

    # Exact continuous analytical FP64 ground truth at t = 8.0s:
    # v(t) = v0 + a*t, s(t) = v0*t + 0.5*a*t^2, theta(t) = kappa * s(t),
    # exact integral: x(T) = sin(kappa*S)/kappa, y(T) = (1 - cos(kappa*S))/kappa
    s_tot = 10.0 * (80 * dt) + 0.5 * float(np.float32(acc)) * (80 * dt) ** 2
    kappa = float(np.float32(steer))
    x_exact = math.sin(kappa * s_tot) / kappa
    y_exact = (1.0 - math.cos(kappa * s_tot)) / kappa

    with vmax_mode.precision_mode("math_exact"):
        s_cpu = BatchedEvalSession(env, obs_mode="none", framework="numpy")
        s_cpu.reset(sc_b)
        assert s_cpu.using_native_cpu is True
        for _ in range(80):
            s_cpu.step(act)
        traj_cpu = s_cpu.sdc_trajectory
        s_cpu.close()

        with _disable_cpu_kernels():
            s_jax = BatchedEvalSession(env, obs_mode="none", framework="numpy")
            s_jax.reset(sc_b)
            for _ in range(80):
                s_jax.step(act)
            traj_jax = s_jax.sdc_trajectory

    err_cpu = math.hypot(float(traj_cpu[0, 0, 90]) - x_exact, float(traj_cpu[0, 1, 90]) - y_exact)
    err_jax = math.hypot(float(traj_jax[0, 0, 90]) - x_exact, float(traj_jax[0, 1, 90]) - y_exact)
    assert err_cpu < err_jax, f"Expected FP64 CPU error ({err_cpu}) < FP32 JAX error ({err_jax})"

    # 2. FP64 accumulation in reporting._reduce_vectorized_metric avoids FP32 summation drift
    vals = np.full((1, 80), np.float32(1e-4), dtype=np.float32)
    vals[0, 0] = np.float32(1000.0)
    mask = np.ones((1, 80), dtype=np.bool_)
    cols: dict[str, np.ndarray] = {}
    _reduce_vectorized_metric("log_divergence", vals, mask, np.array([0]), np.array([79]), np.array([80]), cols)
    exact_mean = (1000.0 + 79 * float(np.float32(1e-4))) / 80.0
    fp32_mean = float(vals.sum(axis=1, dtype=np.float32)[0] / np.float32(80))
    err_fp64 = abs(float(cols["log_divergence"][0]) - exact_mean)
    err_fp32 = abs(fp32_mean - exact_mean)
    assert err_fp64 < err_fp32


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
def test_run_evaluation_cpu_ai_policy_parity(tmp_path):
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=_OBS_CFG,
        termination_keys=("offroad", "overlap"),
    )
    sc_b = _stack_scenarios([_make_synthetic_scenario(seed=i, num_timesteps=25) for i in range(2)])

    def _det_policy(obs, rng_key):
        del rng_key
        a0 = jnp.clip(0.05 * jnp.mean(obs, axis=-1, keepdims=True), -0.2, 0.2)
        a1 = jnp.zeros_like(a0)
        return jnp.concatenate([a0, a1], axis=-1), {}

    step_fn = eval_utils.make_step_fn(env, "ai", policy_fn=_det_policy)
    cpu_dir = tmp_path / "cpu"
    ref_dir = tmp_path / "ref"
    cpu_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    m_cpu = eval_mod.run_evaluation(
        env, [(sc_b, 2)], step_fn, run_path=str(cpu_dir),
        termination_keys=["offroad", "overlap"], batch_size=2,
    )
    with _disable_cpu_kernels():
        m_ref = eval_mod.run_evaluation(
            env, [(sc_b, 2)], step_fn, run_path=str(ref_dir),
            termination_keys=["offroad", "overlap"], batch_size=2,
        )
    assert set(m_cpu.keys()) == set(m_ref.keys())
    for k in m_ref:
        np.testing.assert_allclose(np.asarray(m_cpu[k]), np.asarray(m_ref[k]), rtol=0, atol=1e-4, err_msg=k)


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
@pytest.mark.parametrize("batch_size", [2, 16])
def test_expert_cpu_ffi_multi_sdc_no_segfault_and_parity(batch_size):
    """Multi-SDC scenarios must never segfault in vmax_expert_episode_cpu (B<16 and B>=16)."""
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap", "run_red_light"),
    )
    step_fn = eval_utils.make_step_fn(env, "expert")
    scs = [_make_synthetic_scenario(seed=30 + i, num_timesteps=91) for i in range(batch_size)]
    is_sdc_m = np.asarray(scs[1].object_metadata.is_sdc).copy()
    is_sdc_m[0] = True
    is_sdc_m[1] = True
    scs[1] = scs[1].replace(object_metadata=scs[1].object_metadata.replace(is_sdc=jnp.asarray(is_sdc_m)))
    sc_b = _stack_scenarios(scs)
    rk = jax.random.split(jax.random.PRNGKey(0), batch_size)

    ep_cpu, st_cpu = jax.jit(lambda s, k: eval_utils.run_scenarios_batched(s, k, env, step_fn))(sc_b, rk)
    with _disable_cpu_kernels():
        ep_ref, st_ref = jax.jit(lambda s, k: eval_utils.run_scenarios_batched(s, k, env, step_fn))(sc_b, rk)
    np.testing.assert_array_equal(np.asarray(st_cpu), np.asarray(st_ref))
    for k in ep_ref:
        np.testing.assert_allclose(np.asarray(ep_cpu[k]), np.asarray(ep_ref[k]), rtol=0, atol=1e-5, err_msg=k)


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
def test_utm_scale_grazing_overlap_and_ttc_zero_ulp():
    """Large UTM coordinates (~10 km) must use relative SAT with 0-ULP overlap & TTC parity."""
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
    )
    sc = _make_synthetic_scenario(seed=42, num_timesteps=25)
    # Shift entire scene by (-9206.76, +8006.43) UTM and place object 1 grazing ego at t=11..13
    ox, oy = np.float32(-9206.76), np.float32(8006.43)
    lt = sc.log_trajectory
    x = np.asarray(lt.x).copy() + ox
    y = np.asarray(lt.y).copy() + oy
    vx = np.asarray(lt.vel_x).copy()
    vy = np.asarray(lt.vel_y).copy()
    yaw = np.asarray(lt.yaw).copy()
    valid = np.asarray(lt.valid).copy()
    length = np.asarray(lt.length).copy()
    width = np.asarray(lt.width).copy()

    # Ego at (ox, oy) heading 0, length 4.5, width 2.0, vx=5.0, vy=0.0
    x[0, :] = ox + np.arange(25, dtype=np.float32) * 0.5
    y[0, :] = oy
    vx[0, :] = 5.0
    vy[0, :] = 0.0
    yaw[0, :] = 0.0
    valid[0, :] = True
    # Object 1 ahead and grazing ego side by 0.0008m at t=12 (would cancel in global-corner SAT!)
    x[1, :] = ox + 10.0
    y[1, :] = oy + 1.9992  # half_w_a(1.0) + half_w_b(1.0) = 2.0 -> 0.8 mm overlap!
    vx[1, :] = 0.0
    vy[1, :] = 0.0
    yaw[1, :] = 0.0
    valid[1, :] = True
    # Move object 1 directly into ego at t=13
    x[1, 13:] = x[0, 13:] + 4.4992
    lt_new = lt.replace(
        x=jnp.asarray(x), y=jnp.asarray(y), vel_x=jnp.asarray(vx), vel_y=jnp.asarray(vy),
        yaw=jnp.asarray(yaw), valid=jnp.asarray(valid), length=jnp.asarray(length), width=jnp.asarray(width),
    )
    rg = sc.roadgraph_points.replace(x=sc.roadgraph_points.x + ox, y=sc.roadgraph_points.y + oy)
    sp = sc.sdc_paths.replace(x=sc.sdc_paths.x + ox, y=sc.sdc_paths.y + oy)
    sc_utm = sc.replace(log_trajectory=lt_new, sim_trajectory=lt_new, roadgraph_points=rg, sdc_paths=sp)
    sc_b = _stack_scenarios([sc_utm])

    s_cpu = BatchedEvalSession(env, obs_mode="none", framework="numpy")
    s_ref = BatchedEvalSession(env, obs_mode="none", framework="jax")
    s_cpu.reset(sc_b)
    with _disable_cpu_kernels():
        s_ref.reset(sc_b)
    act = np.zeros((1, 2), dtype=np.float32)
    for _ in range(14):
        s_cpu.step(act)
        with _disable_cpu_kernels():
            s_ref.step(jnp.asarray(act))
    ep_c, st_c = s_cpu.finalize()
    with _disable_cpu_kernels():
        ep_r, st_r = s_ref.finalize()
    s_cpu.close()

    np.testing.assert_array_equal(np.asarray(st_c), np.asarray(st_r))
    np.testing.assert_array_equal(np.asarray(ep_c["overlap"]), np.asarray(ep_r["overlap"]))
    np.testing.assert_array_equal(np.asarray(ep_c["ttc"]), np.asarray(ep_r["ttc"]))
    np.testing.assert_array_equal(np.asarray(ep_c["at_fault_collision"]), np.asarray(ep_r["at_fault_collision"]))


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
def test_disable_cuda_kernels_does_not_disable_cpu_and_odd_finalize_and_resize(monkeypatch):
    """VMAX_DISABLE_CUDA_KERNELS=1 must not disable CPU; odd (B=1,S=15) finalize & thread resize must work."""
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=_OBS_CFG,
        termination_keys=("offroad", "overlap"),
    )
    sc_b = _stack_scenarios([_make_synthetic_scenario(seed=71, num_timesteps=26)])  # S = 15 (odd!)
    monkeypatch.setenv("VMAX_DISABLE_CUDA_KERNELS", "1")
    sess = BatchedEvalSession(env, obs_mode="vec", framework="jax")
    sess.reset(sc_b)
    assert sess.using_native_cpu is True
    for _ in range(15):
        sess.step(jnp.zeros((1, 2), dtype=jnp.float32))
    ep, st = sess.finalize()
    sess.close()
    assert ep["offroad"].shape == (1, 15) and int(np.asarray(st)[0, 0]) <= 15

    # Runtime VMAX_CPU_THREADS resize + AlignedSlab LRU eviction
    ext = _cpuk.get_ext()
    assert ext is not None
    for nt in (1, 8, 2, 12, 1):
        monkeypatch.setenv("VMAX_CPU_THREADS", str(nt))
        assert _cpuk.is_available() and ext.get_num_threads() == nt
        sess2 = BatchedEvalSession(env, obs_mode="none", framework="numpy")
        sess2.reset(sc_b)
        sess2.step(np.zeros((1, 2), dtype=np.float32))
        sess2.close()

    ext.clear_aligned_slab_pool()
    ext.set_aligned_slab_pool_limit(32 * 1024 * 1024)
    try:
        for sz_mb in (20, 4, 5, 6, 7, 8, 20, 4):
            slab = ext.alloc_aligned_slab(sz_mb * 1024 * 1024)
            mv = memoryview(slab)
            assert len(mv) == sz_mb * 1024 * 1024
            mv.release()
            del slab
    finally:
        ext.clear_aligned_slab_pool()
        ext.set_aligned_slab_pool_limit(_cpuk._resolve_slab_pool_bytes())


@pytest.mark.skipif(not _cpuk.is_available(), reason="Native CPU engine not active")
def test_run_evaluation_stochastic_ai_policy_parity(tmp_path):
    """Stochastic AI policy in run_evaluation() must match JAX reference."""
    env = make_env_for_evaluation(
        max_num_objects=8,
        dynamics_model=dynamics.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=_OBS_CFG,
        termination_keys=("offroad", "overlap"),
    )
    sc_b = _stack_scenarios([_make_synthetic_scenario(seed=i + 90, num_timesteps=25) for i in range(2)])

    def _stoch_policy(obs, rng_key):
        noise = jax.random.uniform(rng_key, shape=(obs.shape[0], 2), minval=-0.1, maxval=0.1)
        return noise, {}

    step_fn = eval_utils.make_step_fn(env, "ai", policy_fn=_stoch_policy)
    cpu_dir = tmp_path / "cpu_s"
    ref_dir = tmp_path / "ref_s"
    cpu_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    m_cpu = eval_mod.run_evaluation(
        env, [(sc_b, 2)], step_fn, run_path=str(cpu_dir),
        termination_keys=["offroad", "overlap"], batch_size=2,
    )
    with _disable_cpu_kernels():
        m_ref = eval_mod.run_evaluation(
            env, [(sc_b, 2)], step_fn, run_path=str(ref_dir),
            termination_keys=["offroad", "overlap"], batch_size=2,
        )
    for k in m_ref:
        np.testing.assert_allclose(np.asarray(m_cpu[k]), np.asarray(m_ref[k]), rtol=0, atol=1e-4, err_msg=k)
