# Benchmarks

Full-scale validation speed, training step throughput, and 27-metric parity comparison between unmodified upstream [`valeoai/V-Max`](https://github.com/valeoai/V-Max) and `V-MaxFX` (`algo_exact`, `math_exact`, and opt-in BF16 training).

## Setup

- Hardware: single exclusive NVIDIA GeForce RTX 4090 (24 GiB, zero co-resident GPU processes)
- Dataset: full **Waymo Open Motion Dataset (WOMD) v1.3.1** validation split — 150 shards, 44,097 scenarios (3,527,760 frames), all 27 V-Max / nuPlan metrics
- Protocol: full 44,097-scenario closed-loop evaluation (hardware-adaptive `--batch_size auto` vs. unmodified upstream defaults and `batch_size=16`) plus 3-repeat rollout and SAC + Wayformer SGD step microbenchmarks

## Full Validation Speed (44,097 Scenarios, Exclusive RTX 4090)

| Implementation / Actor | Batch | Workers | Compile (s) | Wall Time (s) | Wall Speedup vs. Default (vs. bs=16) | GPU Compute (s) | GPU Speedup vs. Default (vs. bs=16) | GPU Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Upstream `V-Max` (`expert`, 100% default) | 1 | 4 shards | 36.97 | 3,571.69 | 1.00× | 2,391.58 | 1.00× | 18.4 sc/s |
| Upstream `V-Max` (`expert`, tuned `bs=16`) | 16 | 8 | — | 645.69 | 5.53× (1.00×) | 519.68 | 4.60× (1.00×) | 84.9 sc/s |
| **`V-MaxFX` (`expert`, `algo_exact`, `auto`)** | **512** | **6** | **10.49** | **74.69** | **47.82× (8.65×)** | **12.67** | **188.71× (41.01×)** | **3,479.5 sc/s** |
| **`V-MaxFX` (`ai` Wayformer SAC, `auto`)** | **384** | **6** | **29.82** | **84.83** | — | **21.05** | — | **2,094.6 sc/s** |

- Full-44,097 `expert` parity (`V-MaxFX` `auto` `bs=512` vs. upstream default `bs=1`, `max_num_rg_points=30,000`): `nuplan_aggregate_score` abs diff `2.26e-05` (`0.94191` vs. `0.94193`), `vmax_aggregate_score` abs diff `2.45e-05`, `log_divergence` abs diff `1.81e-07`, `offroad` abs diff `4.81e-11`, `overlap` abs diff `2.27e-05`; all 25 trajectory/score metrics match `bs=64` to `0.0` bit-exact.
- `V-MaxFX` `ai` Wayformer SAC policy (`1.35M` params, FP32, `auto` `bs=384`) delivers **1.96×** wall and **2.96×** GPU compute speedup over the earlier `bs=32` auto configuration.

### Earlier Dual-Mode Sweep (`batch=64` vs. `batch=16`, 44,097 Scenarios)

| Implementation / Mode | Batch | Compile (s) | Wall Time (s) | Wall Speedup | GPU Compute (s) | GPU Speedup | GPU Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upstream `V-Max` | 16 | 24.82 | 764.11 | 1.00× | 671.81 | 1.00× | 65.6 sc/s |
| `V-MaxFX` (`algo_exact`) | 64 | 7.26 | 182.22 | **4.19×** | 90.28 | **7.44×** | 488.4 sc/s |
| `V-MaxFX` (`math_exact`) | 64 | 9.03 | 159.23 | **4.80×** | 94.01 | **7.15×** | 469.1 sc/s |

## Eval Rollout and SAC + Wayformer Training Steps (3 Repeats)

| Workload | Upstream (FP32) | `V-MaxFX` (FP32) | `V-MaxFX` (opt-in BF16) |
|---|---:|---:|---:|
| Eval rollout (80 steps, `B=16`, `algo_exact`) | 180.17 ms | 22.09 ms (**8.15×**) | FP32 enforced |
| Eval rollout (80 steps, `B=16`, `math_exact`) | 180.17 ms | 24.93 ms (**7.23×**) | FP32 enforced |
| Eval rollout (80 steps, `B=64`, `algo` / `math`) | — | 29.88 ms / 37.56 ms | FP32 enforced |
| SAC + Wayformer SGD (`B=64`) | 158.44 ms | 13.00 ms (**12.18×**) | 13.67 ms (**11.59×**) |
| SAC + Wayformer SGD (`B=256`, official config) | 160.18 ms | 15.39 ms (**10.41×**) | 13.56 ms (**11.82×**) |

Opt-in BF16 keeps all master parameters in FP32 and leaves evaluation rollouts strictly in FP32.

## All 27 Metrics Parity and Discrete Agreement (44,097 Scenarios)

| Metric | Upstream Mean | `algo_exact` Mean | `algo` MAE | `algo` Max Diff | Discrete Agreement (`algo`) | `math_exact` Mean |
|---|---:|---:|---:|---:|---:|---:|
| `ep_len` | 78.387192 | 78.387825 | `7.257e-04` | `2.900e+01` | — | 78.494186 |
| `ep_rew` | 22.949970 | 22.950432 | `1.039e-03` | `2.080e+01` | — | 25.357119 |
| `log_divergence` | 0.170177 | 0.170178 | `1.281e-06` | `3.477e-02` | — | 0.152122 |
| `offroad` | 0.021929 | 0.021906 | `2.268e-05` | `1.000e+00` | 99.99773% (1 / 44,097) | 0.019185 |
| `overlap` | 0.013493 | 0.013493 | `0.000e+00` | `0.000e+00` | 100.00000% (0 / 44,097) | 0.011996 |
| `sdc_off_route` | 7.801504 | 7.801504 | `2.469e-07` | `1.086e-02` | — | 7.806610 |
| `sdc_progression` | 0.982629 | 0.982639 | `9.817e-06` | `4.131e-01` | — | 0.750694 |
| `sdc_wrongway` | 7.886123 | 7.886123 | `5.859e-07` | `2.581e-02` | — | 7.890287 |
| `progress_ratio` | 0.977743 | 0.977754 | `1.065e-05` | `4.427e-01` | — | 0.979579 |
| `making_progress` | 0.993015 | 0.993015 | `0.000e+00` | `0.000e+00` | 100.00000% (0 / 44,097) | 0.993265 |
| `run_red_light` | 0.006939 | 0.006939 | `0.000e+00` | `0.000e+00` | 100.00000% (0 / 44,097) | 0.007143 |
| `min_ttc` | 4.373051 | 4.373044 | `4.309e-05` | `1.000e-01` | — | 4.357564 |
| `average_ttc` | 4.881756 | 4.881753 | `1.513e-05` | `9.915e-02` | — | 4.879698 |
| `ttc_within_bound` | 0.982062 | 0.982085 | `2.268e-05` | `1.000e+00` | 99.99773% (1 / 44,097) | 0.982176 |
| `at_fault_collision` | 0.011293 | 0.011293 | `0.000e+00` | `0.000e+00` | 100.00000% (0 / 44,097) | 0.010840 |
| `comfort` | 0.806200 | 0.806200 | `0.000e+00` | `0.000e+00` | 100.00000% (0 / 44,097) | 0.555162 |
| `max_overspeed_mps` | 0.013255 | 0.013255 | `0.000e+00` | `0.000e+00` | — | 0.013258 |
| `nuplan_speed_compliance` | 0.998205 | 0.998205 | `2.246e-11` | `5.960e-08` | — | 0.998205 |
| `distance_on_multiple_lanes` | 9.001601 | 9.001845 | `5.699e-04` | `1.569e+00` | — | 8.860861 |
| `time_on_multiple_lanes` | 1.427959 | 1.427963 | `1.043e-04` | `4.000e-01` | — | 1.414368 |
| `multiple_lanes_score` | 0.857349 | 0.857337 | `1.134e-05` | `5.000e-01` | 99.99773% (1 / 44,097) | 0.859582 |
| `distance_into_oncoming_traffic` | 0.198555 | 0.198558 | `3.396e-05` | `6.757e-01` | — | 0.207804 |
| `nuplan_driving_direction_compliance` | 0.981291 | 0.981291 | `0.000e+00` | `0.000e+00` | 100.00000% (0 / 44,097) | 0.980452 |
| `nuplan_aggregate_score` | 0.920808 | 0.920837 | `2.976e-05` | `1.000e+00` | — | 0.892370 |
| `vmax_aggregate_score` | 0.900900 | 0.900927 | `3.044e-05` | `1.000e+00` | — | 0.877463 |
| `obs0_l2` | 30.181181 | 30.181192 | `1.780e-05` | `4.207e-01` | — | 30.180590 |
| `obs_last_l2` | 30.261311 | 30.261353 | `4.982e-05` | `1.432e+00` | — | 30.244240 |

### `math_exact` Comfort Kinematics vs. FP64 SciPy Reference (50 Scenarios)

| Quantity | Mean Max Abs Error | Max Abs Error |
|---|---:|---:|
| Lateral acceleration | `6.55e-07` | `7.05e-06` |
| Longitudinal acceleration | `8.17e-06` | `4.10e-05` |
| Longitudinal jerk | `1.26e-04` | `5.72e-04` |
| Yaw rate | `2.36e-06` | `6.24e-06` |
| Yaw acceleration | `3.27e-05` | `1.22e-04` |

`math_exact` includes centripetal body-frame acceleration and polynomial-boundary Savitzky-Golay derivatives, changing `comfort` and aggregate scores relative to upstream; report `math_exact` scores separately from upstream baselines.

## Reproducing Locally

Run local rollout and training benchmarks with [bench_vmax.py](bench_vmax.py):

```bash
python benchmarks/bench_vmax.py
```
