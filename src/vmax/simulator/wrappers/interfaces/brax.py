# Copyright 2025 Valeo.

"""Wrappers for Brax-like interface for the Waymax environment."""

import dataclasses
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
from waymax import datatypes
from waymax import env as waymax_env
from waymax.datatypes import operations
from waymax.env import typedefs as types
from waymax.utils import checks as _wm_checks

from vmax import _cuda_kernels as _ck
from vmax import mode as _mode
from vmax.simulator import metrics as _vmax_metrics
from vmax.simulator.wrappers.base import Wrapper


_PUBLIC_TRANSITION_FIELDS = ("state", "observation", "reward", "done", "flag", "metrics", "info")
_GRID_CACHE_MIN_RG_POINTS = 256


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class EnvTransition(Mapping[str, Any]):
    """Container class for Waymax transitions.

    Deduplicates ``observation`` in the JAX PyTree when ``observation is state``
    (e.g., when no observation wrapper is attached), avoiding redundant copies of
    ``SimulatorState`` across JIT/vmap boundaries.

    Attributes:
      state: The current simulation state of shape (...).
      observation: The current observation of shape (..,).
      reward: The reward obtained in the current transition of shape (...,
        num_objects).
      done: A boolean array denoting the end of an episode of shape (...).
      flag: An array of discount values of shape (...).
      metrics: Optional dictionary of metrics.
      info: Optional dictionary of arbitrary logging information.

    """

    state: datatypes.SimulatorState
    observation: types.Observation
    reward: jax.Array
    done: jax.Array
    flag: jax.Array
    metrics: dict[str, Any] = dataclasses.field(default_factory=dict)
    info: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of EnvTransition."""
        return self.state.shape

    def replace(self, **changes: Any) -> "EnvTransition":
        """Return a copy with fields replaced."""
        return dataclasses.replace(self, **changes)

    def __getitem__(self, key: str) -> Any:
        if key in _PUBLIC_TRANSITION_FIELDS:
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(_PUBLIC_TRANSITION_FIELDS)

    def __len__(self) -> int:
        return len(_PUBLIC_TRANSITION_FIELDS)

    def to_tuple(self) -> tuple[Any, ...]:
        return tuple(getattr(self, k) for k in _PUBLIC_TRANSITION_FIELDS)

    @classmethod
    def from_tuple(cls, args: Sequence[Any]) -> "EnvTransition":
        return cls(*args)

    def __getstate__(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        for k, v in state.items():
            object.__setattr__(self, k, v)

    def tree_flatten(self) -> tuple[tuple[Any, ...], bool]:
        obs_is_state = self.observation is self.state
        obs_child = None if obs_is_state else self.observation
        return (
            (
                self.state,
                obs_child,
                self.reward,
                self.done,
                self.flag,
                self.metrics,
                self.info,
            ),
            obs_is_state,
        )

    @classmethod
    def tree_unflatten(cls, aux_data: bool, children: tuple[Any, ...]) -> "EnvTransition":
        state, obs_child, reward, done, flag, metrics, info = children
        obs = state if aux_data else obs_child
        return cls(
            state=state,
            observation=obs,
            reward=reward,
            done=done,
            flag=flag,
            metrics=metrics,
            info=info,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EnvTransition):
            return False
        return datatypes.compare_all_leaf_nodes(self.to_tuple(), other.to_tuple())


def _find_reward_config(env: Any) -> Any:
    """Walk wrapper chain to locate ``_reward_config`` (supports arbitrary wrapper stacking order)."""
    cur = env
    while cur is not None:
        cfg = getattr(cur, "_reward_config", None)
        if cfg is not None:
            return cfg
        if isinstance(cur, Wrapper) and type(cur).reward is Wrapper.reward:
            cur = cur.env
        else:
            return None
    return None


def _has_vec_obs_wrapper(env: Any) -> bool:
    """Return True if ``env`` wraps a standard ``ObservationWrapper(VecFeaturesExtractor)``."""
    from vmax.simulator.features.extractor.vec_extractor import VecFeaturesExtractor
    from vmax.simulator.wrappers.observation import ObservationWrapper

    cur = env
    while cur is not None:
        if isinstance(cur, ObservationWrapper):
            return (
                type(cur).observe is ObservationWrapper.observe
                and type(cur.features_extractor) is VecFeaturesExtractor
                and cur._flatten_observation
            )
        if isinstance(cur, Wrapper) and type(cur).observe is Wrapper.observe:
            cur = cur.env
        else:
            return False
    return False


def _try_build_grid_cache(
    env: Any,
    state: datatypes.SimulatorState,
    precision_mode: str | None,
    *,
    require_vec_obs: bool = False,
) -> tuple[jax.Array, ...] | None:
    """Build a 2D spatial roadgraph grid once per scenario on CUDA GPU when eligible."""
    if _mode.is_math_exact() or _mode.is_math_exact(precision_mode):
        return None
    if (
        state.shape != ()
        or state.sdc_paths is None
        or state.log_traffic_light is None
        or state.roadgraph_points is None
    ):
        return None
    build_other = _has_vec_obs_wrapper(env)
    if require_vec_obs and not build_other:
        return None
    base_env = _vmax_metrics._unwrap_planning_env(env)
    if base_env is None or int(base_env.config.init_steps) != 11:
        return None

    lt, rg, sp = state.log_trajectory, state.roadgraph_points, state.sdc_paths
    if (
        lt.x.ndim != 2
        or lt.x.shape[0] < 1
        or not (11 <= lt.x.shape[1] <= 128)
        or rg.x.ndim != 1
        or rg.x.shape[0] < _GRID_CACHE_MIN_RG_POINTS
        or sp.x.ndim != 2
        or not (1 <= sp.x.shape[0] <= 128)
        or sp.x.shape[1] < 1
    ):
        return None
    sp_onr = sp.on_route[:, 0] if sp.on_route.ndim == 2 else sp.on_route
    f32_arrs = (
        lt.x, lt.y, lt.vel_x, lt.vel_y,
        rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y,
        sp.x, sp.y, sp.arc_length,
    )
    if (
        any(a.dtype != jnp.float32 for a in f32_arrs)
        or rg.types.dtype != jnp.int32
        or state.object_metadata.is_sdc.dtype != jnp.bool_
        or rg.valid.dtype != jnp.bool_
        or sp.valid.dtype != jnp.bool_
        or sp_onr.dtype != jnp.bool_
        or not _ck.can_use_cuda_ffi(*f32_arrs)
    ):
        return None

    return _ck.rg_grid_build_cuda(
        lt.x, lt.y, lt.vel_x, lt.vel_y, state.object_metadata.is_sdc,
        rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.types, rg.valid,
        sp.x, sp.y, sp.arc_length, sp.valid, sp_onr,
        init_steps=11,
        build_other=build_other,
    )


class BraxWrapper(Wrapper):
    """Brax-like interface wrapper for the Waymax environment."""

    def __init__(
        self,
        env: waymax_env.PlanningAgentEnvironment,
        termination_keys: list[str] = ("offroad", "overlap"),
    ) -> None:
        """Initialize the Brax-like interface wrapper for the Waymax environment.

        Args:
            env: The environment to wrap.
            termination_keys: The keys of the metrics that define the termination condition of the environment.

        """
        super().__init__(env)

        self._termination_keys = termination_keys
        self._precision_mode = _mode.resolve_env_precision_mode(env)

    def termination(self, state: datatypes.SimulatorState, raw_metrics: dict[str, Any] | None = None) -> jax.Array:
        """Return the termination condition of the environment."""
        with _mode.precision_mode(_mode.get_precision_mode(self._precision_mode)):
            metrics = self.env.metrics(state) if raw_metrics is None else raw_metrics

            termination = 0
            for key in self._termination_keys:
                termination += metrics[key].value

            return jnp.array(termination > 0, dtype=jnp.int32)

    def metrics(self, state: datatypes.SimulatorState, raw_metrics: dict[str, Any] | None = None) -> types.Metrics:
        """Return the metrics of the environment."""
        with _mode.precision_mode(_mode.get_precision_mode(self._precision_mode)):
            metrics = self.env.metrics(state) if raw_metrics is None else raw_metrics
            return {key: metric.value for key, metric in metrics.items()}

    def _reset_impl(
        self,
        state: datatypes.SimulatorState,
        rng: jax.Array | None = None,
        *,
        need_obs: bool = True,
        need_metrics: bool = True,
        metric_keys: tuple[str, ...] | None = None,
        grid_cache: tuple[jax.Array, ...] | None = None,
    ) -> EnvTransition:
        """Internal reset that can skip unused initial observation and metric scans."""
        _wm_checks.assert_equal(state.shape, ())

        with _mode.precision_mode(_mode.get_precision_mode(self._precision_mode)):
            state = self.env.reset(state, rng)

            if not need_obs:
                obs = jnp.zeros((), dtype=jnp.float32)
            elif grid_cache is not None:
                obs = self._observe_with_grid_cache(state, grid_cache)
            else:
                obs = self.observe(state)
            reward = jnp.zeros(state.shape + self.discount_spec().shape, dtype=jnp.float32)
            flag = jnp.ones(state.shape + self.discount_spec().shape, dtype=jnp.bool_)
            done = jnp.zeros(state.shape + self.discount_spec().shape, dtype=jnp.bool_)
            if need_metrics or metric_keys is None:
                raw_metrics, _ = _vmax_metrics.compute_shared_metrics(self.env, state, grid_cache=grid_cache)
                metric_dict = self.metrics(state, raw_metrics=raw_metrics)
            else:
                zero_f32 = jnp.zeros(state.shape, dtype=jnp.float32)
                metric_dict = {key: zero_f32 for key in metric_keys}

        info = {
            "steps": jnp.zeros(state.shape, dtype=jnp.int32),
            "rewards": jnp.zeros(state.shape, dtype=jnp.float32),
            "truncation": jnp.zeros(state.shape, dtype=jnp.bool_),
            "scenario_id": jnp.zeros(state.shape, dtype=jnp.int32),
        }

        return EnvTransition(
            state=state,
            observation=obs,
            reward=reward,
            done=done,
            flag=flag,
            metrics=metric_dict,
            info=info,
        )

    def reset(self, state: datatypes.SimulatorState, rng: jax.Array | None = None) -> EnvTransition:
        """Reset the environment and initializes the simulation state.

        This initializer sets the initial env_transition and fills the initial simulation
        trajectory with invalid values.

        Args:
            state: An uninitialized state.
            rng: Random key for initializing the state.

        Returns:
            The initialized simulation state.

        """
        return self._reset_impl(state, rng)

    def _step_impl(
        self,
        env_transition: EnvTransition,
        action: datatypes.Action,
        *,
        rg_prior: tuple[jax.Array, jax.Array, jax.Array] | None = None,
        return_max_rg_sq: bool = False,
        need_obs: bool = True,
        grid_cache: tuple[jax.Array, ...] | None = None,
    ) -> EnvTransition | tuple[EnvTransition, jax.Array]:
        """Internal step supporting roadgraph predecessor info, 2D spatial grid, and exact distance certificates."""
        _wm_checks.assert_equal(env_transition.state.shape, ())

        with _mode.precision_mode(_mode.get_precision_mode(self._precision_mode)):
            next_state = self.env.step(env_transition.state, action)
            use_grid = grid_cache if (rg_prior is None and not return_max_rg_sq) else None

            if not need_obs:
                obs = env_transition.observation
                obs_max_rg_sq = jnp.float32(0.0)
            elif return_max_rg_sq and hasattr(self.env, "_observe_with_max_rg_sq"):
                obs, obs_max_rg_sq = self.env._observe_with_max_rg_sq(next_state)
            elif use_grid is not None:
                obs = self._observe_with_grid_cache(next_state, use_grid)
                obs_max_rg_sq = jnp.float32(0.0)
            else:
                obs = self.observe(next_state)
                obs_max_rg_sq = jnp.float32(jnp.inf) if return_max_rg_sq else jnp.float32(0.0)

            # Compute all environment metrics ONCE (sharing lane lookup, sdc_paths
            # cur/prev route scans, and SavGol kinematics) and reuse across reward,
            # termination, and logging.
            reward_cfg = _find_reward_config(self.env)
            need_comfort_reward = reward_cfg is not None and "comfort" in reward_cfg
            need_prev_progression = reward_cfg is not None and "progression" in reward_cfg
            raw_metrics, metric_extras = _vmax_metrics.compute_shared_metrics(
                self.env,
                next_state,
                need_comfort_reward=need_comfort_reward,
                need_prev_progression=need_prev_progression,
                rg_prior=rg_prior,
                return_max_rg_sq=return_max_rg_sq,
                grid_cache=use_grid,
            )
            reward = self.reward_from_metrics(
                next_state,
                action,
                raw_metrics,
                metric_extras=metric_extras,
            )

            termination = self.termination(next_state, raw_metrics=raw_metrics)
            truncation = self.truncation(next_state)
            done = jnp.logical_or(termination, truncation)
            flag = jnp.logical_not(termination)
            metric_dict = self.metrics(next_state, raw_metrics=raw_metrics)

        info = {
            "steps": env_transition.info["steps"] + 1,
            "rewards": env_transition.info["rewards"] + reward,
            "truncation": truncation,
            "scenario_id": env_transition.info["scenario_id"],
        }

        next_tr = EnvTransition(
            state=next_state,
            reward=reward,
            observation=obs,
            done=done,
            flag=flag,
            metrics=metric_dict,
            info=info,
        )
        if return_max_rg_sq:
            met_max_rg_sq = metric_extras.get("max_rg_sq", jnp.float32(jnp.inf))
            combined_max_rg_sq = jnp.where(
                (met_max_rg_sq < 0.0)
                | (obs_max_rg_sq < 0.0)
                | (~jnp.isfinite(met_max_rg_sq))
                | (~jnp.isfinite(obs_max_rg_sq)),
                jnp.float32(jnp.inf),
                jnp.maximum(met_max_rg_sq, obs_max_rg_sq),
            )
            return next_tr, combined_max_rg_sq
        return next_tr

    def step(self, env_transition: EnvTransition, action: datatypes.Action) -> EnvTransition:
        """Advance simulation by one timestep using the dynamics model.

        Args:
            env_transition: The env_transition containing the current state.
            action: The action to apply to the current state.

        Returns:
            The next_env_transition corresponding to the transition taken.

        """
        return self._step_impl(env_transition, action)


class VmapWrapper(Wrapper):
    """Vectorizes Brax env."""

    def reset(self, state: datatypes.SimulatorState, rng: jax.Array | None = None) -> EnvTransition:
        """Vectorized reset function for the environment.

        Args:
            state: The state to reset the environment to.
            rng: Random key for initializing the state.

        Returns:
            The next environment transition.

        """
        return jax.vmap(self.env.reset)(state, rng)

    def step(self, env_transition: EnvTransition, action: jax.Array) -> EnvTransition:
        """Vectorized step function for the environment.

        Args:
            env_transition: The current environment transition.
            action: The action to apply to the environment.

        Returns:
            The next environment transition.

        """
        return jax.vmap(self.env.step)(env_transition, action)


class AutoResetWrapper(Wrapper):
    """Automatically resets Brax envs that are done."""

    def __init__(self, env: waymax_env.PlanningAgentEnvironment) -> None:
        """Initialize the AutoResetWrapper.

        Args:
            env: The environment to wrap.

        """
        super().__init__(env)
        self._scenario_buffer = None
        self._total_scenarios = None

    def step(self, env_transition: EnvTransition, action: jax.Array) -> EnvTransition:
        """Apply the step function to the environment.

        If the environment is done, pull the next scenario from the scenario buffer, reset the environment,
        and replace the state, observation, and info in the transition with the new scenario.

        Args:
            env_transition: The current environment transition.
            action: The action to apply to the environment.

        Returns:
            The next environment transition.

        """
        step_info = dict(env_transition.info)
        step_info["rewards"] = step_info["rewards"] * (1 - env_transition.done)
        step_info["steps"] = step_info["steps"] * (1 - env_transition.done)

        next_env_transition = self.env.step(env_transition.replace(info=step_info), action)

        done = next_env_transition.done
        scenario_id = self._increment_scenario_id(next_env_transition, self._total_scenarios)
        next_info = dict(next_env_transition.info)
        next_info["scenario_id"] = scenario_id

        obs_is_state = (
            next_env_transition.observation is next_env_transition.state
            and self._scenario_buffer.observation is self._scenario_buffer.state
        )

        def where_done(x, y):
            d = jnp.reshape(done, [x.shape[0]] + [1] * (len(x.shape) - 1)) if done.shape else done
            return jnp.where(d, x, y)

        if obs_is_state:
            def _do_reset(_):
                next_buf_state = operations.dynamic_index(
                    self._scenario_buffer.state,
                    scenario_id,
                    keepdims=False,
                )
                return jax.tree.map(where_done, next_buf_state, next_env_transition.state)

            updated_state = jax.lax.cond(
                jnp.any(done),
                _do_reset,
                lambda _: next_env_transition.state,
                None,
            )
            updated_obs = updated_state
        else:
            def _do_reset(_):
                next_buf_state, next_buf_obs = operations.dynamic_index(
                    (self._scenario_buffer.state, self._scenario_buffer.observation),
                    scenario_id,
                    keepdims=False,
                )
                return (
                    jax.tree.map(where_done, next_buf_state, next_env_transition.state),
                    jax.tree.map(where_done, next_buf_obs, next_env_transition.observation),
                )

            updated_state, updated_obs = jax.lax.cond(
                jnp.any(done),
                _do_reset,
                lambda _: (next_env_transition.state, next_env_transition.observation),
                None,
            )

        # Because AutoResetWrapper replaces observation with the NEXT scenario's initial
        # observation on any done (termination or truncation), clear bootstrap flag on done
        # so off-policy Bellman targets never bootstrap across unrelated scenarios.
        return next_env_transition.replace(
            state=updated_state,
            observation=updated_obs,
            flag=jnp.logical_and(next_env_transition.flag, jnp.logical_not(done)),
            info=next_info,
        )

    def init_and_reset(self, scenario_buffer, rng: jax.Array | None = None):
        """Initialize the scenario buffer and reset the environment.

        Args:
            scenario_buffer: The new scenario buffer.
            rng: Random key for initializing the state.

        Returns:
            The updated scenario buffer.

        """
        self._scenario_buffer = jax.vmap(self.env.reset)(scenario_buffer, rng)

        batch_dims = scenario_buffer.batch_dims
        if len(batch_dims) == 1:
            self._total_scenarios = batch_dims[0]
            self._current_scenario_id = 0
        elif len(batch_dims) == 2:
            self._total_scenarios = batch_dims[1]
            self._current_scenario_id = jnp.zeros((scenario_buffer.batch_dims[0],), dtype=jnp.int32)

        return self._pull_next_scenario(self._current_scenario_id)

    def _pull_next_scenario(self, scenario_id):
        return operations.dynamic_index(self._scenario_buffer, scenario_id, keepdims=False)

    def _increment_scenario_id(self, env_transition: EnvTransition, total_scenarios: int):
        return (env_transition.info["scenario_id"] + env_transition.done) % total_scenarios
