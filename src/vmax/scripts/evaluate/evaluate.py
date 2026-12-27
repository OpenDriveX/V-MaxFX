import os


os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


import argparse
import time
from functools import partial

import jax
import numpy as np
from tqdm import tqdm

from vmax import _cpu_kernels as _cpuk
from vmax import hardware as _hardware
from vmax import mode as _mode
from vmax.agents.pipeline import inference as _inference
from vmax.scripts.evaluate import utils
from vmax.scripts.evaluate.external import BatchedEvalSession
from vmax.scripts.training.train_utils import str2bool
from vmax.simulator import datasets, make_data_generator, make_eval_batch_generator


def _argparse_auto_or_positive_int(raw: str) -> int | str:
    try:
        return _hardware.parse_auto_or_positive_int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_eval_args(
    argv: list[str] | None = None,
    *,
    hardware: _hardware.HardwareProfile | None = None,
):
    """Parse command-line arguments for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluation script arguments")
    parser.add_argument(
        "--sdc_actor",
        "-sdc",
        type=str,
        default="expert",
        help="Actor type: 'ai' for learned policy, otherwise rule-based (default: expert)",
    )
    parser.add_argument(
        "--max_num_objects",
        "-o",
        type=int,
        default=64,
        help="Maximum number of objects in the scene (default: 64)",
    )
    parser.add_argument(
        "--scenario_indexes",
        "-si",
        nargs="*",
        type=int,
        default=None,
        help="Optional list of scenario indexes to evaluate",
    )
    parser.add_argument(
        "--render",
        "-r",
        type=str2bool,
        default=False,
        help="Render the evaluation (default: False)",
    )
    parser.add_argument(
        "--sdc_pov",
        "-pov",
        type=str2bool,
        default=False,
        help="Render from self-driving car's point of view (default: False)",
    )
    parser.add_argument(
        "--path_dataset",
        "-pd",
        type=str,
        default="local_womd_valid",
        help="Path to the dataset (default: local_womd_valid)",
    )
    parser.add_argument(
        "--path_model",
        "-pm",
        type=str,
        default="",
        help="Identifier of the model to evaluate",
    )
    parser.add_argument(
        "--eval_name",
        "-en",
        type=str,
        default="benchmark",
        help="Base evaluation directory name or identifier",
    )
    parser.add_argument(
        "--noisy_init",
        "-ni",
        type=str2bool,
        default=False,
        help="Flag to enable noisy initialization (default: False)",
    )
    parser.add_argument(
        "--src_dir",
        "-sd",
        type=str,
        default="runs",
        help="Source directory for evaluation results (default: runs)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility (default: 0)",
    )
    parser.add_argument(
        "--batch_size",
        "-bs",
        type=_argparse_auto_or_positive_int,
        default="auto",
        help="Number of scenarios to process in parallel, or 'auto' for hardware-adaptive ceiling (default: auto)",
    )
    parser.add_argument(
        "--num_workers",
        type=_argparse_auto_or_positive_int,
        default="auto",
        help="TFRecord decode worker threads, or 'auto' for hardware-adaptive default (default: auto)",
    )
    parser.add_argument(
        "--prefetch_size",
        type=_argparse_auto_or_positive_int,
        default="auto",
        help="Dataloader batch prefetch queue depth, or 'auto' for RAM-bounded default (default: auto)",
    )
    parser.add_argument(
        "--waymo_dataset",
        "-wd",
        type=str2bool,
        default=False,
        help="Use Waymo dataset (default: False)",
    )
    parser.add_argument(
        "--plot-failures",
        "-pf",
        action="store_true",
        help="Plot failed scenarios (accuracy=0) from previously run evaluation",
    )
    parser.add_argument(
        "--compute_dtype",
        type=str,
        choices=["float32", "float16", "bfloat16"],
        default="float32",
        help="Neural-network compute dtype for standalone evaluation (default: float32; opt-in: float16, bfloat16)",
    )
    parser.add_argument(
        "--trackio",
        action="store_true",
        default=False,
        help="Opt-in local-only Trackio evaluation summary logging (default: False)",
    )
    parser.add_argument(
        "--trackio-dir",
        "--trackio_dir",
        dest="trackio_dir",
        type=str,
        default=None,
        help="Local directory for Trackio SQLite storage",
    )
    parser.add_argument(
        "--trackio-project",
        "--trackio_project",
        dest="trackio_project",
        type=str,
        default="vmaxfx-eval",
        help="Local Trackio project name for evaluation summary (default: vmaxfx-eval)",
    )
    parser.add_argument(
        "--trackio-run-name",
        "--trackio_run_name",
        dest="trackio_run_name",
        type=str,
        default=None,
        help="Optional local Trackio run name for evaluation summary",
    )

    args = parser.parse_args(argv)

    rendering_mode = bool(args.render or args.sdc_pov or args.plot_failures)
    force_single_auto = rendering_mode or (args.scenario_indexes is not None)
    runtime_cfg = _hardware.recommend_vmax_runtime_config(
        hardware=hardware,
        workload="eval",
        policy_type=args.sdc_actor,
        max_num_objects=args.max_num_objects,
        include_sdc_paths=not args.waymo_dataset,
        render=force_single_auto,
        eval_batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_size=args.prefetch_size,
    )
    args.batch_size = runtime_cfg.eval_batch_size
    args.num_workers = runtime_cfg.num_workers
    args.prefetch_size = runtime_cfg.prefetch_size

    # Validate the provided arguments
    if (args.render or args.sdc_pov or args.plot_failures) and args.batch_size > 1:
        raise ValueError("Batch size must be 1 when rendering, using SDC POV, or plotting failures.")
    if args.sdc_actor == "ai" and args.path_model == "":
        raise ValueError("Model path must be provided for AI actor.")

    return args


def _try_build_cpu_ai_runner(env, step_fn, jit_runner):
    if not (step_fn.func is _inference.policy_step and _cpuk.is_available()):
        return None
    bound_args = utils._bind_step_partial(step_fn)
    pfn = bound_args.get("policy_fn") if bound_args is not None else None
    if pfn is None:
        return None
    try:
        session = BatchedEvalSession(env, obs_mode="vec", framework="jax")
    except ValueError:
        return None
    is_det = utils._is_policy_deterministic(pfn)
    env_pm = _mode.resolve_env_precision_mode(env)

    @_mode.mode_aware_jit
    def _eval_det(obs):
        act_data, _ = pfn(obs, None)
        return jax.numpy.asarray(act_data, dtype=jax.numpy.float32)

    @_mode.mode_aware_jit
    def _eval_stoch(obs, c_rng):
        splits = jax.vmap(lambda k: jax.random.split(k, 2))(c_rng)
        next_rng, step_keys = splits[:, 0], splits[:, 1]
        act_data = jax.vmap(lambda o, k: pfn(o[jax.numpy.newaxis], k)[0][0])(obs, step_keys)
        return jax.numpy.asarray(act_data, dtype=jax.numpy.float32), next_rng

    def _run_cpu_ai_batch(scenarios, rng_keys):
        try:
            batch = session.reset(scenarios)
            if not session.using_native_cpu:
                session.close()
                return jit_runner(scenarios, rng_keys)
            rng_carry = None if is_det else jax.vmap(lambda k: jax.random.split(k, 2))(rng_keys)[:, 0]
            with _mode.precision_mode(_mode.get_precision_mode(env_pm)):
                for _ in range(session.num_steps):
                    if is_det:
                        act_data = _eval_det(batch.obs)
                    else:
                        act_data, rng_carry = _eval_stoch(batch.obs, rng_carry)
                    batch = session.step(act_data)
                    if session.all_done():
                        break
            return session.finalize()
        finally:
            session.close()

    return _run_cpu_ai_batch


def _build_eval_runner(env, step_fn, rendering: bool, render_pov: bool):
    if rendering:
        jitted_step_fn = _mode.mode_aware_jit(step_fn)
        jitted_reset = _mode.mode_aware_jit(env.reset)
        return partial(
            utils.run_scenario_render,
            env=env,
            step_fn=jitted_step_fn,
            reset_fn=jitted_reset,
            render_pov=render_pov,
        )
    if utils.can_run_scenarios_batched(env, step_fn):
        jit_runner = _mode.mode_aware_jit(partial(utils.run_scenarios_batched, env=env, step_fn=step_fn))
        cpu_runner = _try_build_cpu_ai_runner(env, step_fn, jit_runner)
        return cpu_runner if cpu_runner is not None else jit_runner
    run_fn = jax.vmap(partial(utils.run_scenario_jit, step_fn=step_fn, reset_fn=env.reset))
    return _mode.mode_aware_jit(run_fn)


def _unpack_eval_batch(raw_item, default_batch_size: int):
    if isinstance(raw_item, tuple):
        sc = raw_item[0]
        return sc, int(raw_item[1])
    cur_bs = int(raw_item.shape[0]) if getattr(raw_item, "shape", ()) else default_batch_size
    return raw_item, cur_bs


def _select_keep_positions(
    ep_metrics: dict,
    steps_done,
    keep_positions: list[int] | None,
    valid_count: int,
):
    if keep_positions is None or len(keep_positions) >= valid_count:
        return ep_metrics, steps_done, valid_count
    sel = np.asarray(keep_positions, dtype=np.int32)
    return {k: v[sel] for k, v in ep_metrics.items()}, steps_done[sel], len(keep_positions)


def run_evaluation(
    env,
    data_generator,
    step_fn,
    run_path: str = "",
    scenario_indexes: list | None = None,
    termination_keys: list | None = None,
    render: bool = False,
    render_pov: bool = False,
    seed: int = 0,
    batch_size: int = 1,
    plot_failures: bool = False,
    compute_dtype: str = "float32",
    *,
    trackio: bool = False,
    trackio_dir: str | None = None,
    trackio_project: str = "vmaxfx-eval",
    trackio_run_name: str | None = None,
    trackio_config: dict | None = None,
):
    """Evaluate the model over multiple episodes and store the results.

    Args:
        env: The simulation environment.
        data_generator: Generator providing evaluation scenarios.
        step_fn: Step function for simulation steps.
        run_path: Directory for saving evaluation outputs.
        scenario_indexes: Optional list of specific scenario indexes to evaluate.
        termination_keys: List of keys that determine episode termination.
        render: Whether to render the evaluation visually.
        render_pov: Whether to render from the SDC's point of view.
        seed: Random seed for reproducibility.
        batch_size: Number of scenarios to process in parallel.
        plot_failures: Whether to plot failed scenarios from previous evaluation.

    Returns:
        dict: Dictionary containing aggregated evaluation metrics.
    """
    if plot_failures and run_path:
        # Read CSV file to get failed scenarios
        csv_path = os.path.join(os.path.dirname(run_path), "evaluation_episodes.csv")
        if not os.path.exists(csv_path):
            raise ValueError(f"No evaluation CSV file found at {csv_path}")

        import pandas as pd

        df = pd.read_csv(csv_path)
        failed_scenarios = df[df["accuracy"] == 0]["scenario_index"].tolist()

        if not failed_scenarios:
            print("No failed scenarios found in previous evaluation")
            return {}

        print(f"Found {len(failed_scenarios)} failed scenarios, rendering...")
        scenario_indexes = failed_scenarios

    rng_key = jax.random.PRNGKey(seed)
    eval_metrics = {"episode_length": [], "accuracy": []}
    start_time_total = time.time()

    # Setup progress bar
    progress_bar = tqdm(desc="Evaluating scenarios", unit=" scenario")

    rendering = render or render_pov
    _run_scenario = _build_eval_runner(env, step_fn, rendering, render_pov)

    stream_index = 0
    evaluated_scenarios = 0
    scenario_index_set = {int(i) for i in scenario_indexes} if scenario_indexes is not None else None
    pending_batch: tuple[dict, jax.Array, int] | None = None

    with _mode.compute_dtype(compute_dtype):
        for raw_item in data_generator:
            scenario, valid_count = _unpack_eval_batch(raw_item, batch_size)
            if valid_count <= 0:
                continue

            # Filter scenarios accurately even when batch_size > 1.
            keep_positions: list[int] | None = None
            if scenario_index_set is not None:
                keep_positions = [i for i in range(valid_count) if (stream_index + i) in scenario_index_set]
                if not keep_positions:
                    stream_index += valid_count
                    continue

            rng_key, scenario_key = jax.random.split(rng_key)

            if rendering:
                images, _steps_done = _run_scenario(scenario, scenario_key)
                utils.write_video(run_path, images, stream_index)
                images.clear()
                progress_bar.update(valid_count)
                evaluated_scenarios += valid_count
                stream_index += valid_count
            else:
                cur_bs = int(scenario.shape[0]) if getattr(scenario, "shape", ()) else batch_size
                scenario_key = jax.random.split(scenario_key, cur_bs)
                # Double-buffer: dispatch current batch asynchronously on GPU while
                # draining D2H transfer + metric reduction of the previous batch.
                next_ep_metrics, next_steps_done = _run_scenario(scenario, scenario_key)
                next_ep_metrics, next_steps_done, kept_count = _select_keep_positions(
                    next_ep_metrics,
                    next_steps_done,
                    keep_positions,
                    valid_count,
                )
                if pending_batch is not None:
                    prev_ep_metrics, prev_steps_done, prev_valid = pending_batch
                    eval_metrics = utils.append_episode_metrics(
                        prev_steps_done,
                        eval_metrics,
                        prev_ep_metrics,
                        termination_keys,
                        prev_valid,
                    )
                    progress_bar.update(prev_valid)
                pending_batch = (next_ep_metrics, next_steps_done, kept_count)
                evaluated_scenarios += kept_count
                stream_index += valid_count

    if pending_batch is not None:
        prev_ep_metrics, prev_steps_done, prev_valid = pending_batch
        eval_metrics = utils.append_episode_metrics(
            prev_steps_done,
            eval_metrics,
            prev_ep_metrics,
            termination_keys,
            prev_valid,
        )
        progress_bar.update(prev_valid)

    progress_bar.close()

    total_time = time.time() - start_time_total

    # Write aggregated evaluation results.
    if not rendering:
        utils.write_generator_result(
            run_path,
            evaluated_scenarios,
            eval_metrics,
            termination_keys=termination_keys,
            trackio=trackio,
            trackio_dir=trackio_dir,
            trackio_project=trackio_project,
            trackio_run_name=trackio_run_name,
            trackio_config=trackio_config,
        )

    print(
        f"-> Evaluation completed: {evaluated_scenarios} episodes in {total_time:.2f}s "
        f"(avg {total_time / max(evaluated_scenarios, 1):.2f}s per episode)",
    )

    return None if rendering else eval_metrics


def main():
    """Main evaluation function that sets up and runs the evaluation process."""
    eval_args = parse_eval_args()

    print(f"-> Setting up evaluation for {eval_args.sdc_actor} policy on {eval_args.path_dataset} dataset...")

    if eval_args.plot_failures:
        print("-> Plotting failed scenarios from previous evaluation...")
        eval_args.render = True
        eval_args.sdc_pov = True

    batch_dims = (1,) if eval_args.render or eval_args.sdc_pov else (eval_args.batch_size, 1)
    include_sdc_paths = not eval_args.waymo_dataset

    # Create data generator for providing scenarios
    dataset_path = datasets.get_dataset(eval_args.path_dataset)
    if eval_args.render or eval_args.sdc_pov or eval_args.scenario_indexes is not None:
        data_generator = make_data_generator(
            path=dataset_path,
            max_num_objects=eval_args.max_num_objects,
            include_sdc_paths=include_sdc_paths,
            batch_dims=batch_dims,
            seed=eval_args.seed,
            repeat=1,
            num_workers=eval_args.num_workers,
            prefetch_size=eval_args.prefetch_size,
        )
    else:
        data_generator = make_eval_batch_generator(
            path=dataset_path,
            max_num_objects=eval_args.max_num_objects,
            include_sdc_paths=include_sdc_paths,
            batch_dims=batch_dims,
            repeat=1,
            num_workers=eval_args.num_workers,
            prefetch_size=eval_args.prefetch_size,
            pad_last_batch=True,
            drop_remainder=False,
        )

    # Setup environment, policy, and evaluation paths
    env, step_fn, eval_path, termination_keys = utils.setup_evaluation(
        eval_args.sdc_actor,
        eval_args.path_model,
        eval_args.src_dir,
        eval_args.path_dataset,
        eval_args.eval_name,
        eval_args.max_num_objects,
        eval_args.noisy_init,
        include_sdc_paths,
    )

    print(f"-> Starting evaluation with output path: {eval_path}")

    # Run the evaluation
    eval_metrics = run_evaluation(
        env,
        data_generator,
        step_fn,
        eval_path,
        eval_args.scenario_indexes,
        termination_keys,
        eval_args.render,
        eval_args.sdc_pov,
        eval_args.seed,
        eval_args.batch_size,
        eval_args.plot_failures,
        compute_dtype=eval_args.compute_dtype,
        trackio=eval_args.trackio,
        trackio_dir=eval_args.trackio_dir,
        trackio_project=eval_args.trackio_project,
        trackio_run_name=eval_args.trackio_run_name,
        trackio_config={
            "sdc_actor": eval_args.sdc_actor,
            "path_dataset": eval_args.path_dataset,
            "eval_name": eval_args.eval_name,
            "max_num_objects": eval_args.max_num_objects,
            "seed": eval_args.seed,
            "batch_size": eval_args.batch_size,
            "compute_dtype": eval_args.compute_dtype,
        },
    )

    if eval_metrics is not None:
        # Print a summary of key metrics
        print("\n-> Evaluation Summary:")
        print(f"Accuracy: {np.mean(eval_metrics['accuracy']):.4f}")
        if "vmax_aggregate_score" in eval_metrics:
            print(f"V-Max Score: {np.mean(eval_metrics['vmax_aggregate_score']):.4f}")


if __name__ == "__main__":
    main()
