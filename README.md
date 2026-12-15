<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.png">
    <img alt="V-MaxFX" src="docs/assets/logo-light.png" width="380">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/V-MaxFX/"><img src="https://img.shields.io/pypi/v/V-MaxFX" alt="PyPI" /></a>
  <img src="https://img.shields.io/badge/python-3.12+-important" alt="Python version" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="MIT License" /></a>
  <a href="https://arxiv.org/abs/2503.08388"><img src="https://img.shields.io/badge/arXiv-2503.08388-b31b1b.svg" alt="V-Max Paper" /></a>
</p>

<p align="center">
  <img alt="V-MaxFX WOMD validation speed comparison" src="docs/assets/benchmark.png" width="680">
</p>

## V-MaxFX: Accelerated RL and IL Framework for Autonomous Driving

`V-MaxFX` is a drop-in fork of [`valeoai/V-Max`](https://github.com/valeoai/V-Max) built on `waymaxFX` and JAX. Train and evaluate driving policies with existing `vmax` Hydra configs, algorithms (`sac`, `ppo`, `bc`, `bc_sac`), and encoders (`wayformer`, `mtr`, `lq`, `lqh`, `mlp`). Key features are:

- **Fast**: [4.2-4.8x faster end-to-end evaluation](benchmarks/README.md) across all 44,097 WOMD validation scenarios (7.4x faster GPU compute) and 10.4-11.8x faster SAC + Wayformer training steps
- **Drop-in compatible**: preserves `import vmax`, Hydra configurations, observation extractors, rewards, and evaluation scripts
- **Dual numerical modes**: matches upstream across all 27 metrics in `algo_exact` (`V-Max` score `0.90093` vs. `0.90090`), or enables exact body-frame comfort kinematics in `math_exact`
- **Opt-in BF16 training**: accelerates neural updates while keeping master weights and evaluation rollouts in FP32

See [configuration](docs/1_config.md), the [training pipeline](docs/2_training_pipeline.md), and [evaluation](docs/6_evaluation.md) for usage details.

## Execution modes

`V-MaxFX` keeps precision modes synchronized with `waymaxFX` and isolates compiled caches per `(precision_mode, compute_dtype)` under `@vmax.jit` and `@vmax.pmap`:

- `algo_exact` (default): matches upstream `valeoai/V-Max` observations, rewards, and evaluation scores.
- `math_exact`: enables exact body-frame comfort kinematics, polynomial-boundary Savitzky-Golay derivatives, and analytical bicycle dynamics.

Switch modes via environment variables (`VMAX_PRECISION_MODE`, `VMAX_COMPUTE_DTYPE`) or Python context managers:

```python
import vmax

with vmax.precision_mode("math_exact"):
    transition = reset_fn(scenarios, rng_keys)

with vmax.compute_dtype("bfloat16"):
    ...
```

## Installation

```bash
# With uv (NVIDIA GPU)
uv pip install "v-maxfx[cuda13]"

# Or pip (CPU only)
pip install v-maxfx
```

Preprocessed datasets with SDC paths are available on Hugging Face ([Mini](https://huggingface.co/datasets/vcharraut/V-Max_Mini_Datasets), [Full](https://huggingface.co/datasets/vcharraut/V-Max_Datasets)); pass `waymo_dataset=true` or `--waymo_dataset true` to load raw WOMD TFRecords directly.

## Usage

Train policies and run batched evaluation through the standard Hydra CLI scripts, then inspect local logs with Trackio:

```bash
# Train SAC with Wayformer encoder
python -m vmax.scripts.training.train algorithm=sac network/encoder=wayformer path_dataset=/path/to/dataset

# Evaluate a trained policy in parallel batches
python -m vmax.scripts.evaluate.evaluate --sdc_actor ai --path_model <run_dir> --path_dataset /path/to/dataset --batch_size 64

# Inspect local Trackio metrics
TRACKIO_DIR=<run_dir>/trackio trackio show
```

<div align="center">
<table>
  <tr><th>Expert</th><th>RL Policy</th></tr>
  <tr>
    <td><img src="docs/assets/trajectories/expert/scene1.gif" alt="Expert rollout" width="300"></td>
    <td><img src="docs/assets/trajectories/agent/scene1.gif" alt="RL policy rollout" width="300"></td>
  </tr>
</table>
</div>

## Documentation

Guides cover [configuration](docs/1_config.md), the [training pipeline](docs/2_training_pipeline.md), [observations](docs/3_observation.md), [rewards](docs/4_reward.md), [metrics](docs/5_metrics.md), the [evaluation script](docs/6_evaluation.md), and [full benchmarks](benchmarks/README.md).

## Acknowledgments

- [V-Max](https://github.com/valeoai/V-Max)
- [waymaxFX](https://github.com/OpenDriveX/waymaxFX)
- [Waymax](https://github.com/waymo-research/waymax)
- [ScenarioMax](https://github.com/valeoai/ScenarioMax)

## License

Upstream [`valeoai/V-Max`](https://github.com/valeoai/V-Max) and this fork are licensed under the [MIT License](LICENSE) (see [NOTICE](NOTICE) for third-party attributions).

> This software (`V-MaxFX`) was made using the Waymax Licensed Materials, provided by Waymo LLC under the [Waymax License Agreement for Non-Commercial Use](https://github.com/waymo-research/waymax/blob/main/LICENSE), and your access and use of the Waymax Licensed Materials are governed by the terms and conditions contained therein.

```bibtex
@article{charraut2025vmax,
  title   = {V-Max: A Reinforcement Learning Framework for Autonomous Driving},
  author  = {Charraut, Valentin and Doulazmi, Wa{\"e}l and Tournaire, Thomas and Buhet, Thibault},
  journal = {arXiv preprint arXiv:2503.08388},
  year    = {2025},
}

@inproceedings{waymax,
  title     = {Waymax: An Accelerated, Data-Driven Simulator for Large-Scale Autonomous Driving Research},
  author    = {Gulino, Cole and Fu, Justin and Luo, Wenjie and Tucker, George and Bronstein, Eli and Lu, Yiren and Harb, Jean and Pan, Xinlei and Wang, Yan and Chen, Xiangyu and Co-Reyes, John D. and Agarwal, Rishabh and Roelofs, Rebecca and Lu, Yao and Montali, Nico and Mougin, Paul and Yang, Zoey and White, Brandyn and Faust, Aleksandra and McAllister, Rowan and Anguelov, Dragomir and Sapp, Benjamin},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  year      = {2023},
}
```
