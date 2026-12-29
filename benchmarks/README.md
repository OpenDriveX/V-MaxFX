# Benchmarks

Full-validation speed, time breakdown, training throughput, and 27-metric parity comparison between unmodified upstream [`valeoai/V-Max`](https://github.com/valeoai/V-Max) (on unmodified `waymax`) and `V-MaxFX` (on `waymaxFX`) across `algo_exact`, `math_exact`, and opt-in BF16 training.

## 1. Environment & Methodology

- **Hardware**: single 100% exclusive NVIDIA GeForce RTX 4090 (24 GiB) + 16 pinned CPU cores, continuously verified by a GPU process watchdog (`foreign_poll_hits == 0`, `CLEAN_PASS`).
- **Software & commits**: Python 3.13, JAX 0.12.2, CUDA 13.2, PyTorch 2.16.0+cu132; `V-MaxFX` (`1603156`) + `waymaxFX` (`59ed512`) vs. unmodified `valeoai/V-Max` + `waymo-research/waymax`.
- **Dataset & protocol**: full **WOMD v1.3.1** validation split (150 shards, 44,097 scenarios, 3,527,760 frames), evaluating all 27 V-Max / nuPlan safety, progress, and comfort metrics. All `V-MaxFX` evaluation numbers are medians of 3 steady-state full-44,097 passes with JIT compile time listed separately.

## 2. Full 44,097-Scenario Evaluation Speed & 3-Stage Breakdown (27 Metrics)

### Official `Wayformer` (1.35M Params, Unmodified Official Policy & Weights) & Built-in `Expert`

| Workload / Implementation | Batch | Compile | Data Load / H2D + Agg | GPU Sim & Policy | Total Wall Time | Wall Speedup (vs. Default / Tuned) | GPU Speedup (vs. Default / Tuned) | `offroad` Diff | `vmax_score` Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Upstream `V-Max` `Wayformer` (Default) | 1 | 23.31 s | 1,420.21 s (`agg` 750.55 s) | 3,515.05 s | 4,935.25 s (82.3 m) | 1.00× / — | 1.00× / — | ref | ref |
| Upstream `V-Max` `Wayformer` (Tuned) | 16 | 31.84 s | 1,197.49 s (`agg` 1,024.90 s) | 663.06 s | 1,860.56 s (31.0 m) | 2.65× / 1.00× | 5.30× / 1.00× | ref | ref |
| **`V-MaxFX` `Wayformer` (`algo_exact`, `auto`)** | **384** | **14.57 s** | **0.69 s** | **31.08 s** | **31.76 s** | **155.38×** / **58.58×** | **113.11×** / **21.34×** | **`0.00000000`** | **`5.53e-05`** |
| Upstream `V-Max` `Expert` (Tuned) | 16 | 18.29 s | 1,236.68 s (`agg` 1,058.85 s) | 542.73 s | 1,779.41 s (29.7 m) | — / 1.00× | — / 1.00× | ref | ref |
| **`V-MaxFX` `Expert` (`algo_exact`, `auto`)** | **512** | **0.27 s** | **2.31 s** (`agg` 0.21 s) | **0.300 s** | **2.605 s** | — / **683.08×** | — / **1,809.1×** | **`0.00000000`** | **`2.27e-05`** |
| `V-MaxFX` `Expert` (`math_exact`, `auto`) | 512 | 5.90 s | 0.57 s | 13.31 s | 13.88 s | — / 128.21× | — / 40.78× | — | — |

- **Non-model engine isolation (`ai` pipeline without neural weights)**: running the full `V-MaxFX` AI observation + step + 27-metric loop with zero neural parameters takes **`5.905 s` wall** (`5.313 s` GPU, `compile 1.03 s`), proving that `~83%` of the `31.76 s` `Wayformer` wall time is the unmodified 1.35M Wayformer forward pass itself.

## 3. External PyTorch Model Closed-Loop Evaluation (Full 44,097 Scenarios, 27 Metrics)

Both upstream and `V-MaxFX` execute the exact same unmodified PyTorch MLP policy (`FP32`, `num_points_per_path=400`) across all 44,097 WOMD validation scenarios:

| Implementation | Batch | Compile | Total Wall | GPU Total | Metric Agg | Est. Policy GPU | Est. Non-Model Engine GPU | Wall Speedup | GPU+Agg Speedup | Non-Model Engine Speedup | `nuplan_score` / `vmax_score` Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Upstream `V-Max` (Tuned) | 64 | 57.62 s | 2,099.29 s | 469.01 s | 1,424.51 s | 46.56 s | 422.45 s | 1.00× | 1.00× | 1.00× | ref |
| **`V-MaxFX` (`Direct-Torch`, `auto`)** | **384** | **0.39 s** | **3.858 s** | **3.464 s** | **0.367 s** | **1.399 s** | **2.065 s** | **544.14×** | **494.26×** | **204.57×** | **`4.72e-05` / `9.46e-05`** |

## 4. Key Metric Parity Across Full 44,097 Scenarios

| Workload | Metric | Upstream (Tuned) | `V-MaxFX` (`algo_exact`) | Abs Diff | `V-MaxFX` (`math_exact`) |
|---|---|---:|---:|---:|---:|
| `Expert` | `offroad` | 0.00673515 | 0.00673515 | **`0.00000000`** | 0.00707531 |
| `Expert` | `overlap` | 0.00628161 | 0.00630428 | `2.27e-05` | 0.00621357 |
| `Expert` | `comfort` | 0.79880720 | 0.79880718 | `2.00e-08` | 0.50905957 |
| `Expert` | `distance_on_multiple_lanes` | 4.31011200 | 4.31011217 | `1.70e-07` | 4.36120136 |
| `Expert` | `nuplan_aggregate_score` | 0.94193214 | 0.94190942 | **`2.27e-05`** | 0.90476636 |
| `Expert` | `vmax_aggregate_score` | 0.93293440 | 0.93291175 | **`2.27e-05`** | 0.90058963 |
| `Wayformer` | `offroad` | 0.11225253 | 0.11225253 | **`0.00000000`** | — |
| `Wayformer` | `overlap` | 0.29403362 | 0.29405629 | `2.27e-05` | — |
| `Wayformer` | `comfort` | 0.94217294 | 0.94217294 | **`0.00000000`** | — |
| `Wayformer` | `nuplan_aggregate_score` | 0.55662203 | 0.55656913 | **`5.29e-05`** | — |
| `Wayformer` | `vmax_aggregate_score` | 0.55458242 | 0.55452717 | **`5.53e-05`** | — |

## 5. Training Step Throughput & `math_exact` Comfort Precision

### Eval Rollout & SAC + Wayformer Training Steps (3 Repeats, RTX 4090)

| Workload | Upstream (FP32) | `V-MaxFX` (FP32) | `V-MaxFX` (opt-in BF16) |
|---|---:|---:|---:|
| Eval rollout (80 steps, `B=16`, `algo_exact`) | 180.17 ms | 22.09 ms (**8.15×**) | FP32 enforced |
| Eval rollout (80 steps, `B=16`, `math_exact`) | 180.17 ms | 24.93 ms (**7.23×**) | FP32 enforced |
| SAC + Wayformer SGD (`B=64`) | 158.44 ms | 13.00 ms (**12.18×**) | 13.67 ms (**11.59×**) |
| SAC + Wayformer SGD (`B=256`, official config) | 160.18 ms | 15.39 ms (**10.41×**) | 13.56 ms (**11.82×**) |

Opt-in BF16 keeps master parameters in FP32 and leaves evaluation rollouts strictly in FP32.

### `math_exact` Comfort Kinematics vs. FP64 SciPy Reference (50 Scenarios)

| Quantity | Mean Max Abs Error | Max Abs Error |
|---|---:|---:|
| Lateral acceleration | `6.55e-07` | `7.05e-06` |
| Longitudinal acceleration | `8.17e-06` | `4.10e-05` |
| Longitudinal jerk | `1.26e-04` | `5.72e-04` |
| Yaw rate | `2.36e-06` | `6.24e-06` |
| Yaw acceleration | `3.27e-05` | `1.22e-04` |

`math_exact` includes centripetal body-frame acceleration and polynomial-boundary Savitzky-Golay derivatives; report `math_exact` scores separately from upstream baselines.

## 6. Reproducing Locally

```bash
python benchmarks/bench_vmax.py
```
