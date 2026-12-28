# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Reproducible external/custom model closed-loop benchmark & profiler for V-MaxFX.

Benchmarks PyTorch, JAX, and NumPy external neural policies (plus pure simulator
and bridge overhead) via ``BatchedEvalSession`` and ``evaluate_policy`` on real
WOMD v1.3.1 Scenario TFRecords or bundled testdata, reporting per-phase timings
and numerical parity against the pure-JAX fallback path.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from waymax import config as wm_config
from waymax import dataloader as wm_dl
from waymax import dynamics as wm_dyn
from waymax.utils import test_utils

import vmax
from vmax.scripts.evaluate.external import BatchedEvalSession, StepBatch, evaluate_policy
from vmax.scripts.evaluate.reporting import append_episode_metrics
from vmax.simulator import make_env_for_evaluation, make_eval_batch_generator


OBS_CFG = {
    "obs_past_num_steps": 5,
    "objects": {"features": ["waypoints", "velocity", "yaw", "size", "valid"], "num_closest_objects": 8},
    "roadgraphs": {
        "features": ["waypoints", "direction", "types", "valid"],
        "roadgraph_top_k": 200,
        "interval": 1,
        "max_meters": 50,
    },
    "traffic_lights": {"features": ["waypoints", "state", "valid"], "num_closest_traffic_lights": 5},
    "path_target": {"features": ["waypoints"], "num_points": 10, "points_gap": 5},
}


def _sync_torch(torch_mod: Any) -> None:
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()


def _make_mlp_weights(in_dim: int, hidden: int = 128, out_dim: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    w1 = (rng.standard_normal((in_dim, hidden)) * (1.0 / np.sqrt(max(1, in_dim)))).astype(np.float32)
    b1 = np.zeros((hidden,), dtype=np.float32)
    w2 = (rng.standard_normal((hidden, out_dim)) * (0.2 / np.sqrt(hidden))).astype(np.float32)
    b2 = np.zeros((out_dim,), dtype=np.float32)
    return w1, b1, w2, b2


def _load_batches(data_path: str, batch_size: int, num_batches: int) -> tuple[list[tuple[Any, int]], float]:
    t0 = time.perf_counter()
    batches: list[tuple[Any, int]] = []
    if os.path.isdir(data_path) or "validation.tfrecord" in data_path or "training.tfrecord" in data_path:
        for st, vc, _ in make_eval_batch_generator(
            path=data_path,
            max_num_objects=128,
            include_sdc_paths=True,
            batch_dims=(batch_size, 1),
            max_scenarios=batch_size * num_batches,
            pad_last_batch=True,
        ):
            jax.block_until_ready(st)
            batches.append((st, int(vc)))
            if len(batches) >= num_batches:
                break
    else:
        ds_cfg = wm_config.DatasetConfig(
            path=data_path,
            max_num_objects=128,
            max_num_rg_points=30000,
            include_sdc_paths=True,
            num_paths=test_utils.ROUTE_NUM_PATHS,
            num_points_per_path=test_utils.ROUTE_NUM_POINTS_PER_PATH,
            batch_dims=(batch_size, 1),
            repeat=None,
        )
        gen = wm_dl.simulator_state_generator(ds_cfg)
        for _ in range(num_batches):
            st = next(gen)
            jax.block_until_ready(st)
            batches.append((st, batch_size))
    return batches, (time.perf_counter() - t0) * 1000.0


def _bench_torch(
    eval_env: Any,
    batches: list[tuple[Any, int]],
    *,
    obs_mode: str,
    window_steps: int,
    neural: bool,
    mode: str,
) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    is_gpu = jax.default_backend() == "gpu" and torch.cuda.is_available()
    dev = torch.device("cuda:0" if is_gpu else "cpu")

    with vmax.precision_mode(mode):
        sess = BatchedEvalSession(
            eval_env,
            obs_mode=obs_mode,  # type: ignore[arg-type]
            window_steps=window_steps,
            framework="torch",
            torch_device=dev,
        )
        b0 = sess.reset(batches[0][0])
        in_dim = int(b0.obs.shape[-1]) if obs_mode == "vec" else (7 * window_steps)
        w1_np, b1_np, w2_np, b2_np = _make_mlp_weights(in_dim, 128, 2, seed=7)
        w1, b1 = torch.from_numpy(w1_np).to(dev), torch.from_numpy(b1_np).to(dev)
        w2, b2 = torch.from_numpy(w2_np).to(dev), torch.from_numpy(b2_np).to(dev)

        @torch.no_grad()
        def _pol(sb: StepBatch) -> torch.Tensor:
            if not neural:
                return torch.zeros((sb.batch_size, 2), dtype=torch.float32, device=dev)
            if obs_mode == "vec":
                x = torch.nan_to_num(sb.obs, nan=0.0)
            else:
                assert sb.state_window is not None
                hv = torch.nan_to_num(sb.state_window.hist_vals, nan=0.0)
                hm = sb.state_window.hist_valid.to(torch.float32).unsqueeze(1)
                x = ((hv * hm).sum(dim=2) / hm.sum(dim=2).clamp_min(1.0)).reshape(sb.batch_size, -1)
            return torch.tanh(torch.tanh(x @ w1 + b1) @ w2 + b2) * 0.25

        # Warmup
        for _ in range(3):
            b0 = sess.step(_pol(b0))
        ep_w, st_w = sess.finalize()
        jax.block_until_ready((ep_w, st_w))
        _sync_torch(torch)

        # Phase-synced breakdown
        t_reset = t_pol = t_step = t_fin = t_rep = 0.0
        total_sc = 0
        eval_metrics: dict[str, list[Any]] = {"episode_length": [], "accuracy": []}
        term_keys = list(sess.termination_keys)
        for sc, vc in batches:
            total_sc += vc
            t0 = time.perf_counter()
            sb = sess.reset(sc)
            _sync_torch(torch)
            t_reset += time.perf_counter() - t0

            for _ in range(sess.num_steps):
                t0 = time.perf_counter()
                act = _pol(sb)
                _sync_torch(torch)
                t_pol += time.perf_counter() - t0

                t0 = time.perf_counter()
                sb = sess.step(act)
                _sync_torch(torch)
                t_step += time.perf_counter() - t0

            t0 = time.perf_counter()
            ep, st_d = sess.finalize()
            jax.block_until_ready((ep, st_d))
            _sync_torch(torch)
            t_fin += time.perf_counter() - t0

            t0 = time.perf_counter()
            eval_metrics = append_episode_metrics(st_d, eval_metrics, ep, term_keys, vc)
            t_rep += time.perf_counter() - t0

        # Pipelined end-to-end via evaluate_policy
        t_pipe0 = time.perf_counter()
        res = evaluate_policy(
            _pol,
            eval_env,
            batches,
            obs_mode=obs_mode,  # type: ignore[arg-type]
            window_steps=window_steps,
            framework="torch",
            torch_device=dev,
        )
        _sync_torch(torch)
        t_pipe = time.perf_counter() - t_pipe0
        backend = sess.execution_backend
        using_direct = sess.using_direct_cuda
        horizon = sess.num_steps
        sess.close()

        return {
            "framework": "torch",
            "obs_mode": obs_mode,
            "neural": neural,
            "execution_backend": backend,
            "using_direct_cuda": using_direct,
            "scenarios": total_sc,
            "horizon": horizon,
            "pipelined_total_ms": t_pipe * 1000.0,
            "scenarios_per_s": total_sc / t_pipe,
            "env_steps_per_s": (total_sc * horizon) / t_pipe,
            "mean_vmax_score": float(np.mean(res["vmax_aggregate_score"])),
            "breakdown_ms": {
                "reset": t_reset * 1000.0,
                "policy": t_pol * 1000.0,
                "step": t_step * 1000.0,
                "finalize": t_fin * 1000.0,
                "reporting": t_rep * 1000.0,
            },
        }


def _bench_jax(
    eval_env: Any,
    batches: list[tuple[Any, int]],
    *,
    obs_mode: str,
    window_steps: int,
    mode: str,
    use_jit_scan: bool = False,
) -> dict[str, Any]:
    with vmax.precision_mode(mode):
        sess = BatchedEvalSession(
            eval_env,
            obs_mode=obs_mode,  # type: ignore[arg-type]
            window_steps=window_steps,
            framework="jax",
        )
        b0 = sess.reset(batches[0][0])
        in_dim = int(b0.obs.shape[-1]) if obs_mode == "vec" else (7 * window_steps)
        w1_np, b1_np, w2_np, b2_np = _make_mlp_weights(in_dim, 128, 2, seed=7)
        w1, b1 = jnp.asarray(w1_np), jnp.asarray(b1_np)
        w2, b2 = jnp.asarray(w2_np), jnp.asarray(b2_np)

        if use_jit_scan:
            @jax.jit
            def _pol(sb: StepBatch):
                if obs_mode == "vec":
                    x = jnp.nan_to_num(sb.obs, nan=0.0)
                else:
                    assert sb.state_window is not None
                    hv_c = jnp.nan_to_num(sb.state_window.hist_vals, nan=0.0)
                    m = sb.state_window.hist_valid.astype(jnp.float32)[:, None, :, :]
                    x = (jnp.sum(hv_c * m, axis=2) / jnp.maximum(jnp.sum(m, axis=2), 1.0)).reshape(
                        (hv_c.shape[0], -1),
                    )
                return jnp.tanh(jnp.tanh(x @ w1 + b1) @ w2 + b2) * 0.25
        else:
            @jax.jit
            def _pol_vec(obs):
                x = jnp.nan_to_num(obs, nan=0.0)
                return jnp.tanh(jnp.tanh(x @ w1 + b1) @ w2 + b2) * 0.25

            @jax.jit
            def _pol_win(hv, hm):
                hv_c = jnp.nan_to_num(hv, nan=0.0)
                m = hm.astype(jnp.float32)[:, None, :, :]
                x = (jnp.sum(hv_c * m, axis=2) / jnp.maximum(jnp.sum(m, axis=2), 1.0)).reshape((hv.shape[0], -1))
                return jnp.tanh(jnp.tanh(x @ w1 + b1) @ w2 + b2) * 0.25

            def _pol(sb: StepBatch):
                if obs_mode == "vec":
                    return _pol_vec(sb.obs)
                assert sb.state_window is not None
                return _pol_win(sb.state_window.hist_vals, sb.state_window.hist_valid)

        jit_scan_arg: bool | str = "auto" if use_jit_scan else False
        # Warmup
        evaluate_policy(
            _pol, eval_env, [batches[0]], obs_mode=obs_mode,  # type: ignore[arg-type]
            window_steps=window_steps, framework="jax", jit_scan=jit_scan_arg,  # type: ignore[arg-type]
        )

        t0 = time.perf_counter()
        res = evaluate_policy(
            _pol, eval_env, batches, obs_mode=obs_mode,  # type: ignore[arg-type]
            window_steps=window_steps, framework="jax", jit_scan=jit_scan_arg,  # type: ignore[arg-type]
        )
        dt = time.perf_counter() - t0
        total_sc = sum(vc for _, vc in batches)
        horizon = sess.num_steps
        backend = sess.execution_backend
        sess.close()
        return {
            "framework": "jax",
            "obs_mode": obs_mode,
            "jit_scan": use_jit_scan,
            "execution_backend": backend,
            "scenarios": total_sc,
            "horizon": horizon,
            "pipelined_total_ms": dt * 1000.0,
            "scenarios_per_s": total_sc / dt,
            "env_steps_per_s": (total_sc * horizon) / dt,
            "mean_vmax_score": float(np.mean(res["vmax_aggregate_score"])),
        }


def _bench_numpy(
    eval_env: Any,
    batches: list[tuple[Any, int]],
    *,
    obs_mode: str,
    window_steps: int,
    mode: str,
) -> dict[str, Any]:
    with vmax.precision_mode(mode):
        sess = BatchedEvalSession(
            eval_env,
            obs_mode=obs_mode,  # type: ignore[arg-type]
            window_steps=window_steps,
            framework="numpy",
        )
        b0 = sess.reset(batches[0][0])
        in_dim = int(b0.obs.shape[-1]) if obs_mode == "vec" else (7 * window_steps)
        w1, b1, w2, b2 = _make_mlp_weights(in_dim, 128, 2, seed=7)

        def _pol(sb: StepBatch) -> np.ndarray:
            if obs_mode == "vec":
                x = np.nan_to_num(sb.obs, nan=0.0)
            else:
                assert sb.state_window is not None
                hv = np.nan_to_num(sb.state_window.hist_vals, nan=0.0)
                m = sb.state_window.hist_valid.astype(np.float32)[:, None, :, :]
                x = ((hv * m).sum(axis=2) / np.maximum(m.sum(axis=2), 1.0)).reshape((sb.batch_size, -1))
            return (np.tanh(np.tanh(x @ w1 + b1) @ w2 + b2) * 0.25).astype(np.float32)

        evaluate_policy(_pol, eval_env, [batches[0]], obs_mode=obs_mode, window_steps=window_steps, framework="numpy")  # type: ignore[arg-type]

        t0 = time.perf_counter()
        res = evaluate_policy(_pol, eval_env, batches, obs_mode=obs_mode, window_steps=window_steps, framework="numpy")  # type: ignore[arg-type]
        dt = time.perf_counter() - t0
        total_sc = sum(vc for _, vc in batches)
        horizon = sess.num_steps
        backend = sess.execution_backend
        using_direct = sess.using_direct_cuda
        sess.close()
        return {
            "framework": "numpy",
            "obs_mode": obs_mode,
            "execution_backend": backend,
            "using_direct_cuda": using_direct,
            "scenarios": total_sc,
            "horizon": horizon,
            "pipelined_total_ms": dt * 1000.0,
            "scenarios_per_s": total_sc / dt,
            "env_steps_per_s": (total_sc * horizon) / dt,
            "mean_vmax_score": float(np.mean(res["vmax_aggregate_score"])),
        }


def _check_parity(eval_env: Any, batch_sc: Any, *, mode: str) -> dict[str, Any]:
    sub = jax.tree.map(lambda x: x[: min(4, int(x.shape[0]))], batch_sc)
    rng = np.random.default_rng(99)
    acts = rng.uniform(-0.2, 0.2, size=(20, int(sub.shape[0]), 2)).astype(np.float32)
    with vmax.precision_mode(mode):
        sess_fast = BatchedEvalSession(eval_env, obs_mode="vec", framework="jax")
        sess_fast.reset(sub)
        for t in range(20):
            sess_fast.step(jnp.asarray(acts[t]))
        ep_fast, st_fast = sess_fast.finalize()
        sess_fast.close()

        prev_c = os.environ.get("VMAX_DISABLE_CUDA_KERNELS")
        prev_cpu = os.environ.get("VMAX_DISABLE_CPU_KERNELS")
        os.environ["VMAX_DISABLE_CUDA_KERNELS"] = "1"
        os.environ["VMAX_DISABLE_CPU_KERNELS"] = "1"
        try:
            sess_ref = BatchedEvalSession(eval_env, obs_mode="vec", framework="jax")
            sess_ref.reset(sub)
            for t in range(20):
                sess_ref.step(jnp.asarray(acts[t]))
            ep_ref, st_ref = sess_ref.finalize()
            sess_ref.close()
        finally:
            if prev_c is None:
                os.environ.pop("VMAX_DISABLE_CUDA_KERNELS", None)
            else:
                os.environ["VMAX_DISABLE_CUDA_KERNELS"] = prev_c
            if prev_cpu is None:
                os.environ.pop("VMAX_DISABLE_CPU_KERNELS", None)
            else:
                os.environ["VMAX_DISABLE_CPU_KERNELS"] = prev_cpu

        max_abs = 0.0
        for k in ep_ref:
            a, b = np.asarray(ep_fast[k]), np.asarray(ep_ref[k])
            if a.size:
                max_abs = max(max_abs, float(np.nanmax(np.abs(a - b))))
        st_diff = int(np.sum(np.asarray(st_fast) != np.asarray(st_ref)))

        # Also check jit_scan & direct-host numpy + direct GPU metric reducer parity via evaluate_policy.
        @jax.jit
        def _zero_jax(sb: StepBatch):
            return jnp.zeros((sb.batch_size, 2), dtype=jnp.float32)

        def _zero_np(sb: StepBatch):
            return np.zeros((sb.batch_size, 2), dtype=np.float32)

        m_noscan = evaluate_policy(
            _zero_jax, eval_env, [sub], obs_mode="vec", framework="jax", max_steps=20, jit_scan=False,
        )
        m_scan = evaluate_policy(
            _zero_jax, eval_env, [sub], obs_mode="vec", framework="jax", max_steps=20, jit_scan="auto",
        )
        m_np = evaluate_policy(_zero_np, eval_env, [sub], obs_mode="vec", framework="numpy", max_steps=20)
        scan_diff = 0.0
        np_diff = 0.0
        for k in m_noscan:
            a = np.asarray(m_noscan[k], dtype=np.float64)
            b = np.asarray(m_scan[k], dtype=np.float64)
            c = np.asarray(m_np[k], dtype=np.float64)
            if a.size:
                scan_diff = max(scan_diff, float(np.nanmax(np.abs(a - b))))
                np_diff = max(np_diff, float(np.nanmax(np.abs(a - c))))
        return {
            "max_abs_metric_diff_vs_pure_jax": max_abs,
            "steps_done_diff": st_diff,
            "jit_scan_max_abs_diff": scan_diff,
            "numpy_direct_and_reducer_max_abs_diff": np_diff,
        }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=test_utils.ROUTE_DATA_PATH)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-batches", type=int, default=2)
    parser.add_argument("--window-steps", type=int, default=11)
    parser.add_argument("--mode", default="algo_exact", choices=["algo_exact", "math_exact"])
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args(argv)

    batches, dl_ms = _load_batches(args.data, args.batch_size, args.num_batches)
    total_sc = sum(vc for _, vc in batches)

    eval_env_vec = make_env_for_evaluation(
        max_num_objects=128,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type="vec",
        observation_config=OBS_CFG,
        termination_keys=("offroad", "overlap"),
        precision_mode=args.mode,
    )
    eval_env_raw = make_env_for_evaluation(
        max_num_objects=128,
        dynamics_model=wm_dyn.InvertibleBicycleModel(normalize_actions=True),
        sdc_paths_from_data=True,
        observation_type=None,
        termination_keys=("offroad", "overlap"),
        precision_mode=args.mode,
    )

    out: dict[str, Any] = {
        "backend": jax.default_backend(),
        "mode": args.mode,
        "batch_size": args.batch_size,
        "num_batches": len(batches),
        "dataloader_total_ms": dl_ms,
        "dataloader_scenarios_per_s": total_sc / max(dl_ms / 1000.0, 1e-9),
    }

    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False

    if has_torch:
        out["torch_vec_sim_overhead"] = _bench_torch(
            eval_env_vec, batches, obs_mode="vec", window_steps=args.window_steps, neural=False, mode=args.mode,
        )
        out["torch_vec_neural"] = _bench_torch(
            eval_env_vec, batches, obs_mode="vec", window_steps=args.window_steps, neural=True, mode=args.mode,
        )
        out["torch_window_neural"] = _bench_torch(
            eval_env_raw, batches, obs_mode="state_window", window_steps=args.window_steps, neural=True, mode=args.mode,
        )
    out["jax_vec_neural"] = _bench_jax(
        eval_env_vec, batches, obs_mode="vec", window_steps=args.window_steps, mode=args.mode, use_jit_scan=False,
    )
    out["jax_vec_neural_jit_scan"] = _bench_jax(
        eval_env_vec, batches, obs_mode="vec", window_steps=args.window_steps, mode=args.mode, use_jit_scan=True,
    )
    out["jax_window_neural"] = _bench_jax(
        eval_env_raw,
        batches,
        obs_mode="state_window",
        window_steps=args.window_steps,
        mode=args.mode,
        use_jit_scan=False,
    )
    out["jax_window_neural_jit_scan"] = _bench_jax(
        eval_env_raw,
        batches,
        obs_mode="state_window",
        window_steps=args.window_steps,
        mode=args.mode,
        use_jit_scan=True,
    )
    out["numpy_vec_neural"] = _bench_numpy(
        eval_env_vec, batches, obs_mode="vec", window_steps=args.window_steps, mode=args.mode,
    )
    out["numpy_window_neural"] = _bench_numpy(
        eval_env_raw, batches, obs_mode="state_window", window_steps=args.window_steps, mode=args.mode,
    )
    if not args.skip_parity:
        out["parity"] = _check_parity(eval_env_vec, batches[0][0], mode=args.mode)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
