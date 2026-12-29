# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""High-throughput external / custom-model evaluation session and runner.

Provides ``BatchedEvalSession`` and ``evaluate_policy`` so custom PyTorch, JAX,
NumPy, or ONNX policies get the same fused exact 2D-grid CUDA evaluation speed
as built-in V-Max policies, with zero-copy GPU DLPack / direct-stream interop,
recycled pinned-host DMA for NumPy/ONNX GPU policies, whole-episode
``jax.lax.scan`` fusion for pure JAX policies, hardware-adaptive defaults, and
transparent pure-JAX CPU / ``math_exact`` fallback.
"""

from __future__ import annotations

import copy
import ctypes
import dataclasses
import functools
import sys
import weakref
from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import Any, Literal

import jax
import jax.dlpack as jdlpack
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm
from waymax import datatypes as wm_datatypes
from waymax import env as wm_env
from waymax.dataloader import _pinned_host as _wm_pinned_host

from vmax import _cpu_kernels as _cpuk
from vmax import _cuda_kernels as _ck
from vmax import hardware as _hardware
from vmax import mode as _mode
from vmax.agents.pipeline import inference as _inference
from vmax.scripts.evaluate import _cuda_episode as _ce
from vmax.scripts.evaluate.reporting import _finalize_gpu_reduced_metrics, append_episode_metrics
from vmax.simulator import wrappers
from vmax.simulator.wrappers.base import Wrapper as _BaseWrapper
from vmax.simulator.wrappers.observation import ObservationWrapper as _ObsWrapper
from vmax.simulator.wrappers.observation import pack_vec_obs_cuda_attrs


ObsMode = Literal["auto", "vec", "state_window", "none"]
Framework = Literal["jax", "torch", "numpy"]

_STATE_WINDOW_CHANNELS = ("x", "y", "yaw", "vel_x", "vel_y", "length", "width")

# Row mapping from VmaxDirectReduceEpisodeMetrics [18, B] to _get_gpu_episode_reducer order.
_ALL14_REDUCED_SLICES: dict[str, tuple[int, ...]] = {
    "log_divergence": (0,),
    "overlap": (1,),
    "offroad": (2,),
    "sdc_wrongway": (3,),
    "sdc_progression": (4,),
    "sdc_off_route": (5,),
    "run_red_light": (6,),
    "ttc": (7, 8, 9),
    "at_fault_collision": (10,),
    "comfort": (11,),
    "speed_limit": (12, 13),
    "on_multiple_lanes": (14, 15),
    "driving_direction_compliance": (16,),
    "progress_ratio_nuplan": (17,),
}


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=("hist_vals", "hist_valid", "win_start", "timestep"),
    meta_fields=(),
)
@dataclasses.dataclass(frozen=True)
class StateWindow:
    """Compact sliding trajectory window for external models.

    Attributes:
        hist_vals: Array of shape ``(B, 7, N, H)`` float32 with channels
            ``[x, y, yaw, vel_x, vel_y, length, width]``.
        hist_valid: Array of shape ``(B, N, H)`` bool.
        win_start: Array of shape ``(B,)`` int32 start timestep index of the window.
        timestep: Array of shape ``(B,)`` int32 current simulation timestep.
    """

    hist_vals: Any
    hist_valid: Any
    win_start: Any
    timestep: Any


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=("obs", "state_window", "done", "steps", "timestep", "step_index"),
    meta_fields=("batch_size",),
)
@dataclasses.dataclass(frozen=True)
class StepBatch:
    """Batch returned by ``BatchedEvalSession.reset()`` and ``.step()``."""

    obs: Any | None
    state_window: StateWindow | None
    done: Any
    steps: Any
    timestep: Any
    batch_size: int
    step_index: int


@dataclasses.dataclass(frozen=True)
class _ExtSpec:
    metric_keys: tuple[str, ...]
    term_mask: int
    init_steps: int
    num_steps: int
    dynamics_mode: int  # 0=InvertibleBicycleModel (2D), 1=StateDynamics (5D)
    action_dim: int
    dt: float
    max_accel: float
    max_steering: float
    normalize_actions: bool
    allow_injection: bool
    math_exact: bool = False


_ExtCudaSpec = _ExtSpec
_ExtCpuSpec = _ExtSpec


def _find_wrapper_of_type(env: Any, cls: type) -> Any | None:
    cur = env
    while cur is not None:
        if isinstance(cur, cls):
            return cur
        if isinstance(cur, _BaseWrapper):
            cur = cur.env
        else:
            return None
    return None


def _find_planning_env_in_chain(env: Any) -> wm_env.PlanningAgentEnvironment | None:
    cur = env
    while cur is not None:
        if isinstance(cur, wm_env.PlanningAgentEnvironment) and not isinstance(cur, _BaseWrapper):
            return cur
        if isinstance(cur, _BaseWrapper):
            cur = cur.env
        else:
            return None
    return None


def _clone_chain_with_term_keys(
    top_env: Any,
    target_brax: wrappers.BraxWrapper,
    term_keys: tuple[str, ...],
) -> tuple[Any, wrappers.BraxWrapper]:
    if top_env is target_brax:
        cloned = copy.copy(target_brax)
        cloned._termination_keys = term_keys
        return cloned, cloned
    cloned_inner, cloned_brax = _clone_chain_with_term_keys(top_env.env, target_brax, term_keys)
    cloned_top = copy.copy(top_env)
    cloned_top.env = cloned_inner
    return cloned_top, cloned_brax


def _prepare_eval_env(
    env: Any,
    termination_keys: Sequence[str] | None = None,
) -> tuple[Any, wrappers.BraxWrapper]:
    single_env = env.env if isinstance(env, wrappers.VmapWrapper) else env
    found_brax = _find_wrapper_of_type(single_env, wrappers.BraxWrapper)
    if found_brax is None:
        term_keys = tuple(termination_keys) if termination_keys is not None else ("offroad", "overlap")
        wrapped = wrappers.BraxWrapper(single_env, termination_keys=term_keys)
        return wrapped, wrapped
    if termination_keys is not None:
        req_keys = tuple(termination_keys)
        if req_keys != tuple(found_brax._termination_keys):
            return _clone_chain_with_term_keys(single_env, found_brax, req_keys)
    return single_env, found_brax


def _find_obs_wrapper_from_env(env: Any) -> _ObsWrapper | None:
    brax = _find_wrapper_of_type(env, wrappers.BraxWrapper)
    inner = brax.env if brax is not None else env
    return _ce._find_obs_wrapper(inner)


def _has_obs_transform(env: Any) -> bool:
    """Return True if ``env`` attaches an ``ObservationWrapper`` or custom ``observe()`` transform."""
    brax = _find_wrapper_of_type(env, wrappers.BraxWrapper)
    cur = brax.env if brax is not None else env
    while cur is not None:
        if isinstance(cur, _ObsWrapper):
            return True
        if isinstance(cur, _BaseWrapper):
            if type(cur).observe is not _BaseWrapper.observe:
                return True
            cur = cur.env
        else:
            return type(cur).observe not in (
                wm_env.PlanningAgentEnvironment.observe,
                wm_env.BaseEnvironment.observe,
            )
    return False


def _resolve_obs_mode(single_env: Any, obs_mode: ObsMode) -> Literal["vec", "state_window", "none"]:
    if obs_mode == "auto":
        return "vec" if _has_obs_transform(single_env) else "state_window"
    if obs_mode not in ("vec", "state_window", "none"):
        raise ValueError(f"Unsupported obs_mode={obs_mode!r}; expected 'auto', 'vec', 'state_window', or 'none'.")
    if obs_mode == "vec" and not _has_obs_transform(single_env):
        raise ValueError(
            "obs_mode='vec' requires an environment with an ObservationWrapper or custom observe(); "
            "use obs_mode='state_window' or 'none' for raw environments.",
        )
    return obs_mode


def _squeeze_scenarios(scenarios: wm_datatypes.SimulatorState) -> wm_datatypes.SimulatorState:
    shape = scenarios.shape
    if len(shape) == 2 and shape[1] == 1:
        return jax.tree.map(lambda x: x[:, 0], scenarios)
    if len(shape) == 1:
        return scenarios
    if len(shape) == 0:
        return jax.tree.map(lambda x: x[jnp.newaxis], scenarios)
    raise ValueError(f"Expected scenarios with shape (B,), (B, 1), or (), got {shape!r}.")


def _resolve_ext_spec(
    brax_env: wrappers.BraxWrapper,
    sc: wm_datatypes.SimulatorState,
    *,
    is_cpu: bool = False,
    squeeze_axis1: bool = False,
    expand_axis0: bool = False,
) -> _ExtSpec | None:
    if is_cpu and not _cpuk.is_available():
        return None
    checked = _ce._check_base_env_common(
        brax_env, require_vmap=False, allow_math_exact=is_cpu, allow_state_dynamics=True,
    )
    if checked is None:
        return None
    base_env, _, (dyn_mode, act_dim, dt, max_acc, max_str, norm_act), term_mask, metric_keys, is_math = checked
    init_steps = int(base_env.config.init_steps)
    num_steps = _ce._check_state_arrays_common(
        sc,
        init_steps,
        int(base_env.config.max_num_objects),
        require_80_steps=False,
        squeeze_axis1=squeeze_axis1,
        expand_axis0=expand_axis0,
        check_batch_trace=not is_cpu,
        array_check_fn=None if is_cpu else _ck.can_use_cuda_ffi,
    )
    if num_steps is None:
        return None
    return _ExtSpec(
        metric_keys=metric_keys,
        term_mask=term_mask,
        init_steps=init_steps,
        num_steps=num_steps,
        dynamics_mode=dyn_mode,
        action_dim=act_dim,
        dt=dt,
        max_accel=max_acc,
        max_steering=max_str,
        normalize_actions=norm_act,
        allow_injection=bool(base_env.config.allow_new_objects_after_warmup),
        math_exact=is_math if is_cpu else False,
    )


def _resolve_ext_cuda_spec(
    brax_env: wrappers.BraxWrapper,
    sc: wm_datatypes.SimulatorState,
    *,
    squeeze_axis1: bool = False,
    expand_axis0: bool = False,
) -> _ExtSpec | None:
    return _resolve_ext_spec(
        brax_env, sc, is_cpu=False, squeeze_axis1=squeeze_axis1, expand_axis0=expand_axis0,
    )


def _resolve_ext_cpu_spec(
    brax_env: wrappers.BraxWrapper,
    sc: wm_datatypes.SimulatorState,
    *,
    squeeze_axis1: bool = False,
    expand_axis0: bool = False,
) -> _ExtSpec | None:
    return _resolve_ext_spec(brax_env, sc, is_cpu=True, squeeze_axis1=squeeze_axis1, expand_axis0=expand_axis0)


def _cpu_contig_np(arr: Any, dtype: Any, *, squeeze_axis1: bool = False, expand_axis0: bool = False) -> np.ndarray:
    a = np.asarray(arr)
    if squeeze_axis1:
        a = a.reshape((a.shape[0], *a.shape[2:]))
    elif expand_axis0:
        a = a[np.newaxis]
    if a.dtype != dtype:
        a = a.astype(dtype, copy=False)
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a)
    return a


def _export_cpu_leaf(arr_np: np.ndarray, framework: Framework, torch_device: Any = None) -> Any:
    if framework == "numpy":
        return arr_np
    if framework == "jax":
        return _cpuk.wrap_cpu_jax(arr_np)
    if framework == "torch":
        torch = sys.modules.get("torch")
        if torch is None:
            import torch

        t = torch.from_numpy(arr_np)
        if torch_device is not None:
            dev = torch.device(torch_device)
            if t.device != dev:
                t = t.to(dev)
        return t
    raise ValueError(f"Unsupported framework={framework!r}; expected 'jax', 'torch', or 'numpy'.")


def _import_actions_cpu_np(
    actions: Any,
    batch_size: int,
    action_dim: int | None,
) -> np.ndarray:
    if isinstance(actions, np.ndarray):
        arr = actions
    elif isinstance(actions, jax.Array):
        arr = np.asarray(actions)
    elif type(actions).__module__.startswith("torch"):
        t = actions.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        arr = t.numpy()
    elif hasattr(actions, "__dlpack__"):
        arr = np.asarray(jdlpack.from_dlpack(actions))
    else:
        arr = np.asarray(actions, dtype=np.float32)

    if arr.ndim == 3 and arr.shape[1] == 1:
        arr = arr[:, 0, :]
    if arr.ndim != 2 or arr.shape[0] != batch_size or (action_dim is not None and arr.shape[1] != action_dim):
        exp = (batch_size, action_dim if action_dim is not None else "A")
        raise ValueError(f"Expected actions of shape {exp}, got {arr.shape}.")
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr


_OBS_CPU_TUPLE_KEYS = (
    "past_steps", "num_closest_obj", "rg_top_k", "num_closest_tl",
    "num_target_pts", "points_gap", "max_meters",
    "obj_feat_packed", "rg_feat_packed", "tl_feat_packed",
    "has_path_target", "obj_feat_dim", "rg_feat_dim", "tl_feat_dim", "obs_dim",
)


def _obs_attrs_to_cpu_tuple(obs_attrs: dict[str, Any] | None) -> tuple[Any, ...]:
    if obs_attrs is None:
        return ()
    return tuple(float(obs_attrs[k]) if k == "max_meters" else int(obs_attrs[k]) for k in _OBS_CPU_TUPLE_KEYS)


def _acquire_pinned_or_empty(nbytes: int) -> np.ndarray:
    buf = _wm_pinned_host.acquire_pinned_buffer(nbytes)
    if buf is not None:
        return buf
    return np.empty((nbytes,), dtype=np.uint8)


def _export_leaf(arr: Any, framework: Framework, torch_device: Any = None) -> Any:
    if framework == "numpy":
        return np.asarray(jax.device_get(arr))
    if framework == "torch":
        torch = sys.modules.get("torch")
        if torch is None:
            import torch

        if isinstance(arr, jax.Array):
            arr.block_until_ready()
        t = torch.from_dlpack(arr)
        if torch_device is not None:
            dev = torch.device(torch_device)
            if t.device != dev:
                t = t.to(dev)
        return t
    raise ValueError(f"Unsupported framework={framework!r}; expected 'jax', 'torch', or 'numpy'.")


def _export_array(arr: Any, framework: Framework, torch_device: Any = None) -> Any:
    if framework == "jax":
        return arr
    if isinstance(arr, jax.Array):
        return _export_leaf(arr, framework, torch_device)
    return jax.tree.map(lambda leaf: _export_leaf(leaf, framework, torch_device), arr)


def _cuda_ptr(arr: Any) -> int | None:
    """Return raw CUDA device pointer if ``arr`` is C-contiguous on CUDA, else ``None``."""
    cai = getattr(arr, "__cuda_array_interface__", None)
    if cai is None:
        return None
    strides = cai.get("strides")
    if strides is not None:
        shape = cai["shape"]
        expected = np.dtype(cai["typestr"]).itemsize
        for dim, st in zip(reversed(shape), reversed(strides)):
            if dim > 1 and st != expected:
                return None
            expected *= max(1, dim)
    data = cai.get("data")
    if not data or not data[0]:
        return None
    return int(data[0])


def _resolve_direct_torch_device(target_hw_id: int | None, torch_device: Any) -> Any | None:
    if target_hw_id is None:
        return None
    try:
        torch = sys.modules.get("torch")
        if torch is None:
            import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    dev = torch.device(f"cuda:{target_hw_id}") if torch_device is None else torch.device(torch_device)
    if dev.type != "cuda":
        return None
    dev_idx = 0 if dev.index is None else int(dev.index)
    return dev if dev_idx == target_hw_id else None


def _prepare_direct_torch_actions(
    actions: Any,
    batch_size: int,
    action_dim: int | None,
    torch_dev: Any,
    torch_mod: Any = None,
) -> Any:
    if torch_mod is None:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            import torch as torch_mod
    if isinstance(actions, torch_mod.Tensor):
        t = actions.detach()
        if (
            t.ndim == 2
            and t.shape[0] == batch_size
            and (action_dim is None or t.shape[1] == action_dim)
            and t.device == torch_dev
            and t.dtype == torch_mod.float32
            and t.is_contiguous()
        ):
            return t
    elif isinstance(actions, jax.Array):
        actions.block_until_ready()
        t = torch_mod.from_dlpack(actions)
    elif hasattr(actions, "__dlpack__"):
        t = torch_mod.from_dlpack(actions)
    else:
        t = torch_mod.as_tensor(actions, dtype=torch_mod.float32, device=torch_dev)
    if t.ndim == 3 and t.shape[1] == 1:
        t = t[:, 0, :]
    if t.ndim != 2 or t.shape[0] != batch_size or (action_dim is not None and t.shape[1] != action_dim):
        exp = (batch_size, action_dim if action_dim is not None else "A")
        raise ValueError(f"Expected actions of shape {exp}, got {tuple(t.shape)}.")
    if t.device != torch_dev or t.dtype != torch_mod.float32:
        t = t.to(device=torch_dev, dtype=torch_mod.float32)
    if not t.is_contiguous():
        t = t.contiguous()
    return t


_DIRECT_STATIC_FIELDS = (
    "log_x", "log_y", "log_z", "log_vx", "log_vy", "log_yaw", "log_l", "log_w", "log_v",
    "is_sdc", "obj_types",
    "rg_x", "rg_y", "rg_dx", "rg_dy", "rg_ids", "rg_types", "rg_valid",
    "sp_x", "sp_y", "sp_arc", "sp_ids", "sp_valid", "sp_on_route",
    "tl_x", "tl_y", "tl_state", "tl_lane_ids", "tl_valid",
    "g_xyzi", "g_dir", "cell_offs", "lc_qm", "occ_bits",
    "grid_origin", "sdc_info", "max_exp_spd", "exp_cum",
    "sp_start_d", "sp_end_d", "sp_last_valid", "sp_chunk_bbox",
)


def _populate_direct_args(
    spec: _ExtCudaSpec,
    obs_mode_int: int,
    eff_win: int,
    obs_attrs: dict[str, Any] | None,
    static_args: tuple[Any, ...],
    state_bufs: tuple[jax.Array, ...],
    dims: tuple[int, int, int, int, int, int, int],
    dev_id: int,
) -> _ck.VmaxExtStepDirectArgs | None:
    *flat_static, grid_pack = static_args
    all_static = (*flat_static, *grid_pack)
    static_ptrs = [_cuda_ptr(a) for a in all_static]
    mut_ptrs = [_cuda_ptr(state_bufs[i]) for i in (0, 7, 8, 9)]
    if any(p is None for p in static_ptrs) or any(p is None for p in mut_ptrs):
        return None
    args = _ck.VmaxExtStepDirectArgs()
    args.sdc_buf = mut_ptrs[0]
    args.prog_max_buf = mut_ptrs[1]
    args.prev_rl_buf = mut_ptrs[2]
    args.ep_metrics = mut_ptrs[3]
    for name, ptr in zip(_DIRECT_STATIC_FIELDS, static_ptrs):
        setattr(args, name, ptr)

    b_dim, n_obj, t_len, p_rg, m_paths, l_pts, n_tl = dims
    args.device_id = int(dev_id)
    args.B = int(b_dim)
    args.N = int(n_obj)
    args.T = int(t_len)
    args.P = int(p_rg)
    args.M_paths = int(m_paths)
    args.L_pts = int(l_pts)
    args.C_ch = (int(l_pts) + 31) // 32
    args.N_tl = int(n_tl)
    args.init_steps = int(spec.init_steps)
    args.num_steps = int(spec.num_steps)
    args.dynamics_mode = int(spec.dynamics_mode)
    args.obs_mode = int(obs_mode_int)
    args.win_steps = int(eff_win)
    args.dt = float(spec.dt)
    args.max_accel = float(spec.max_accel)
    args.max_steering = float(spec.max_steering)
    args.normalize_actions = int(spec.normalize_actions)
    args.allow_injection = int(spec.allow_injection)
    args.term_mask = int(spec.term_mask)

    attrs = obs_attrs if (obs_mode_int == 1 and obs_attrs is not None) else _ck._DUMMY_OBS_ATTRS
    for key in _OBS_CPU_TUPLE_KEYS:
        setattr(args, key, float(attrs[key]) if key == "max_meters" else int(attrs[key]))
    return args


def _torch_tensor_to_jax_f32(tensor: Any) -> jax.Array:
    torch = sys.modules.get("torch")
    if torch is None:
        import torch

    t = tensor.detach()
    if t.dtype != torch.float32:
        t = t.to(dtype=torch.float32)
    if not t.is_contiguous():
        t = t.contiguous()
    jax_is_gpu = jax.default_backend() == "gpu"
    same_platform = (jax_is_gpu and t.device.type == "cuda") or ((not jax_is_gpu) and t.device.type == "cpu")
    if same_platform:
        try:
            if t.device.type == "cuda":
                torch.cuda.current_stream(t.device).synchronize()
            return jdlpack.from_dlpack(t)
        except Exception:
            pass
    return jnp.asarray(t.cpu().numpy(), dtype=jnp.float32)


def _import_actions(
    actions: Any,
    batch_size: int,
    action_dim: int | None,
    *,
    target_device: Any = None,
    target_hw_id: int | None = None,
) -> jax.Array:
    same_cuda = False
    if isinstance(actions, jax.Array):
        arr = actions.astype(jnp.float32) if actions.dtype != jnp.float32 else actions
    elif isinstance(actions, np.ndarray):
        arr = jnp.asarray(actions, dtype=jnp.float32)
    elif type(actions).__module__.startswith("torch"):
        arr = _torch_tensor_to_jax_f32(actions)
        if target_hw_id is not None and actions.device.type == "cuda":
            dev_idx = 0 if actions.device.index is None else int(actions.device.index)
            same_cuda = dev_idx == target_hw_id
    elif hasattr(actions, "__dlpack__"):
        arr = jdlpack.from_dlpack(actions)
        if arr.dtype != jnp.float32:
            arr = arr.astype(jnp.float32)
    else:
        arr = jnp.asarray(actions, dtype=jnp.float32)

    if target_device is not None and not same_cuda:
        devs = arr.devices()
        if not devs or next(iter(devs)) != target_device:
            arr = jax.device_put(arr, target_device)

    if arr.ndim == 3 and arr.shape[1] == 1:
        arr = arr[:, 0, :]
    if arr.ndim != 2 or arr.shape[0] != batch_size or (action_dim is not None and arr.shape[1] != action_dim):
        exp = (batch_size, action_dim if action_dim is not None else "A")
        raise ValueError(f"Expected actions of shape {exp}, got {arr.shape}.")
    return arr


@partial(jax.jit, static_argnums=(2, 3))
def _unpack_finalize_cuda(
    ep_stack: jax.Array,
    steps_1d: jax.Array,
    metric_keys: tuple[str, ...],
    copy_bufs: bool,
) -> tuple[dict[str, jax.Array], jax.Array]:
    ep_in = jnp.copy(ep_stack) if copy_bufs else ep_stack
    st_in = jnp.copy(steps_1d) if copy_bufs else steps_1d
    return _ce._unpack_ep_metrics(ep_in, metric_keys), st_in[:, jnp.newaxis]


def _extract_state_window_jax(
    sim_traj: wm_datatypes.Trajectory,
    timestep: jax.Array,
    win_steps: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pure-JAX exact equivalent of ``block128_extract_state_window`` for fallback path."""
    t_len = int(sim_traj.x.shape[-1])
    eff_win = min(int(win_steps), t_len)

    def _one(x, y, yaw, vx, vy, length, width, valid, t_cur):
        start_t = jnp.clip(t_cur - eff_win + 1, 0, t_len - eff_win)
        s_x = jax.lax.dynamic_slice_in_dim(x, start_t, eff_win, axis=-1)
        s_y = jax.lax.dynamic_slice_in_dim(y, start_t, eff_win, axis=-1)
        s_yaw = jax.lax.dynamic_slice_in_dim(yaw, start_t, eff_win, axis=-1)
        s_vx = jax.lax.dynamic_slice_in_dim(vx, start_t, eff_win, axis=-1)
        s_vy = jax.lax.dynamic_slice_in_dim(vy, start_t, eff_win, axis=-1)
        s_l = jax.lax.dynamic_slice_in_dim(length, start_t, eff_win, axis=-1)
        s_w = jax.lax.dynamic_slice_in_dim(width, start_t, eff_win, axis=-1)
        s_v = jax.lax.dynamic_slice_in_dim(valid, start_t, eff_win, axis=-1)
        vals = jnp.stack((s_x, s_y, s_yaw, s_vx, s_vy, s_l, s_w), axis=0)
        return vals, s_v, start_t.astype(jnp.int32)

    return jax.vmap(_one)(
        sim_traj.x, sim_traj.y, sim_traj.yaw, sim_traj.vel_x, sim_traj.vel_y,
        sim_traj.length, sim_traj.width, sim_traj.valid, timestep,
    )


# ---------------- Module-Level Cached CUDA Init / Step JITs ----------------


def _zero_copy_norm_leaf(a: jax.Array, squeeze_axis1: bool, expand_axis0: bool) -> jax.Array:
    """Zero-copy XLA bitcast normalizing (B, 1, ...) or (...) to (B, ...)."""
    if squeeze_axis1:
        return a.reshape((a.shape[0], *a.shape[2:]))
    if expand_axis0:
        return a.reshape((1, *a.shape))
    return a


def _attrs_key_from_dict(obs_attrs: dict[str, Any] | None) -> tuple[tuple[str, Any], ...]:
    if not obs_attrs:
        return ()
    return tuple(sorted((k, float(v) if k == "max_meters" else int(v)) for k, v in obs_attrs.items()))


def _attrs_dict_from_key(attrs_key: tuple[tuple[str, Any], ...]) -> dict[str, Any] | None:
    if not attrs_key:
        return None
    out: dict[str, Any] = {}
    for k, v in attrs_key:
        if k == "max_meters":
            out[k] = np.float32(v)
        elif k == "obj_feat_packed":
            out[k] = np.int64(v)
        else:
            out[k] = np.int32(v)
    return out


@functools.lru_cache(maxsize=64)
def _get_cuda_init_jit_cached(
    init_steps: int,
    num_steps: int,
    obs_mode_int: int,
    eff_win: int,
    attrs_key: tuple[tuple[str, Any], ...],
    pack_meta: bool,
    squeeze_axis1: bool,
    expand_axis0: bool,
):
    obs_attrs = _attrs_dict_from_key(attrs_key)
    build_other = obs_mode_int == 1
    t0 = int(init_steps) - 1

    @jax.jit
    def _init(
        lx, ly, lz, lvx, lvy, lyaw, ll, lw, lv,
        is_sdc, obj_types,
        rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
        sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_onr,
        tl_x, tl_y, tl_state, tl_ids, tl_valid,
    ):
        if squeeze_axis1 or expand_axis0:
            lx = _zero_copy_norm_leaf(lx, squeeze_axis1, expand_axis0)
            ly = _zero_copy_norm_leaf(ly, squeeze_axis1, expand_axis0)
            lz = _zero_copy_norm_leaf(lz, squeeze_axis1, expand_axis0)
            lvx = _zero_copy_norm_leaf(lvx, squeeze_axis1, expand_axis0)
            lvy = _zero_copy_norm_leaf(lvy, squeeze_axis1, expand_axis0)
            lyaw = _zero_copy_norm_leaf(lyaw, squeeze_axis1, expand_axis0)
            ll = _zero_copy_norm_leaf(ll, squeeze_axis1, expand_axis0)
            lw = _zero_copy_norm_leaf(lw, squeeze_axis1, expand_axis0)
            lv = _zero_copy_norm_leaf(lv, squeeze_axis1, expand_axis0)
            is_sdc = _zero_copy_norm_leaf(is_sdc, squeeze_axis1, expand_axis0)
            obj_types = _zero_copy_norm_leaf(obj_types, squeeze_axis1, expand_axis0)
            rg_x = _zero_copy_norm_leaf(rg_x, squeeze_axis1, expand_axis0)
            rg_y = _zero_copy_norm_leaf(rg_y, squeeze_axis1, expand_axis0)
            rg_z = _zero_copy_norm_leaf(rg_z, squeeze_axis1, expand_axis0)
            rg_dx = _zero_copy_norm_leaf(rg_dx, squeeze_axis1, expand_axis0)
            rg_dy = _zero_copy_norm_leaf(rg_dy, squeeze_axis1, expand_axis0)
            rg_ids = _zero_copy_norm_leaf(rg_ids, squeeze_axis1, expand_axis0)
            rg_types = _zero_copy_norm_leaf(rg_types, squeeze_axis1, expand_axis0)
            rg_valid = _zero_copy_norm_leaf(rg_valid, squeeze_axis1, expand_axis0)
            sp_x = _zero_copy_norm_leaf(sp_x, squeeze_axis1, expand_axis0)
            sp_y = _zero_copy_norm_leaf(sp_y, squeeze_axis1, expand_axis0)
            sp_arc = _zero_copy_norm_leaf(sp_arc, squeeze_axis1, expand_axis0)
            sp_ids = _zero_copy_norm_leaf(sp_ids, squeeze_axis1, expand_axis0)
            sp_valid = _zero_copy_norm_leaf(sp_valid, squeeze_axis1, expand_axis0)
            tl_x = _zero_copy_norm_leaf(tl_x, squeeze_axis1, expand_axis0)
            tl_y = _zero_copy_norm_leaf(tl_y, squeeze_axis1, expand_axis0)
            tl_state = _zero_copy_norm_leaf(tl_state, squeeze_axis1, expand_axis0)
            tl_ids = _zero_copy_norm_leaf(tl_ids, squeeze_axis1, expand_axis0)
            tl_valid = _zero_copy_norm_leaf(tl_valid, squeeze_axis1, expand_axis0)
        b_dim = lx.shape[0]
        sp_onr_2d = sp_onr.reshape((b_dim, sp_x.shape[1]))
        grid_pack = _ck.rg_grid_build_cuda(
            lx, ly, lvx, lvy, is_sdc,
            rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_types, rg_valid,
            sp_x, sp_y, sp_arc, sp_valid, sp_onr_2d,
            init_steps=init_steps,
            build_other=build_other,
        )
        (
            g_xyzi, _, cell_offs, _, occ_bits, grid_origin, sdc_info,
            _, exp_cum, _, _, sp_last_valid, sp_chunk_bbox,
        ) = grid_pack
        sdc_buf, obs_buf, win_vals, win_valid, win_start, prog_max, prev_rl = _ck.ext_init_cuda(
            lx, ly, lvx, lvy, lyaw, ll, lw, lv, obj_types,
            rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
            sp_x, sp_y, sp_ids, sp_valid, sp_onr_2d,
            tl_x, tl_y, tl_state, tl_ids, tl_valid,
            g_xyzi, cell_offs, occ_bits, grid_origin, sdc_info, exp_cum, sp_last_valid, sp_chunk_bbox,
            init_steps=init_steps,
            obs_mode=obs_mode_int,
            win_steps=eff_win,
            obs_attrs=obs_attrs,
        )
        done_buf = jnp.zeros((b_dim,), dtype=jnp.bool_)
        steps_buf = jnp.zeros((b_dim,), dtype=jnp.int32)
        ep_metrics = jnp.full((14, b_dim, num_steps), -2.0, dtype=jnp.float32)
        ts_buf = jnp.full((b_dim,), t0, dtype=jnp.int32)
        meta_view = (
            jnp.stack((win_start, steps_buf, ts_buf, done_buf.astype(jnp.int32)), axis=0)
            if pack_meta
            else ts_buf
        )
        return (
            grid_pack,
            (
                sdc_buf, obs_buf, win_vals, win_valid, win_start,
                done_buf, steps_buf, prog_max, prev_rl, ep_metrics,
            ),
            meta_view,
        )

    return _init


@functools.lru_cache(maxsize=64)
def _get_cuda_step_jit_cached(
    spec: _ExtCudaSpec,
    obs_mode_int: int,
    eff_win: int,
    attrs_key: tuple[tuple[str, Any], ...],
    alias_outputs: bool,
    pack_meta: bool,
    squeeze_axis1: bool,
    expand_axis0: bool,
):
    obs_attrs = _attrs_dict_from_key(attrs_key)
    t0 = jnp.int32(int(spec.init_steps) - 1)
    donate_idx = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9) if alias_outputs else (0, 7, 8, 9)

    @partial(jax.jit, donate_argnums=donate_idx)
    def _step(
        sdc_buf, obs_buf, win_vals, win_valid, win_start,
        done_buf, steps_buf, prog_max, prev_rl, ep_metrics,
        actions, step_s, static_args,
    ):
        (
            lx, ly, lz, lvx, lvy, lyaw, ll, lw, lv,
            is_sdc, obj_types,
            rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
            sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_onr,
            tl_x, tl_y, tl_state, tl_ids, tl_valid,
            grid_pack,
        ) = static_args
        if squeeze_axis1 or expand_axis0:
            lx = _zero_copy_norm_leaf(lx, squeeze_axis1, expand_axis0)
            ly = _zero_copy_norm_leaf(ly, squeeze_axis1, expand_axis0)
            lz = _zero_copy_norm_leaf(lz, squeeze_axis1, expand_axis0)
            lvx = _zero_copy_norm_leaf(lvx, squeeze_axis1, expand_axis0)
            lvy = _zero_copy_norm_leaf(lvy, squeeze_axis1, expand_axis0)
            lyaw = _zero_copy_norm_leaf(lyaw, squeeze_axis1, expand_axis0)
            ll = _zero_copy_norm_leaf(ll, squeeze_axis1, expand_axis0)
            lw = _zero_copy_norm_leaf(lw, squeeze_axis1, expand_axis0)
            lv = _zero_copy_norm_leaf(lv, squeeze_axis1, expand_axis0)
            is_sdc = _zero_copy_norm_leaf(is_sdc, squeeze_axis1, expand_axis0)
            obj_types = _zero_copy_norm_leaf(obj_types, squeeze_axis1, expand_axis0)
            rg_x = _zero_copy_norm_leaf(rg_x, squeeze_axis1, expand_axis0)
            rg_y = _zero_copy_norm_leaf(rg_y, squeeze_axis1, expand_axis0)
            rg_dx = _zero_copy_norm_leaf(rg_dx, squeeze_axis1, expand_axis0)
            rg_dy = _zero_copy_norm_leaf(rg_dy, squeeze_axis1, expand_axis0)
            rg_ids = _zero_copy_norm_leaf(rg_ids, squeeze_axis1, expand_axis0)
            rg_types = _zero_copy_norm_leaf(rg_types, squeeze_axis1, expand_axis0)
            rg_valid = _zero_copy_norm_leaf(rg_valid, squeeze_axis1, expand_axis0)
            sp_x = _zero_copy_norm_leaf(sp_x, squeeze_axis1, expand_axis0)
            sp_y = _zero_copy_norm_leaf(sp_y, squeeze_axis1, expand_axis0)
            sp_arc = _zero_copy_norm_leaf(sp_arc, squeeze_axis1, expand_axis0)
            sp_ids = _zero_copy_norm_leaf(sp_ids, squeeze_axis1, expand_axis0)
            sp_valid = _zero_copy_norm_leaf(sp_valid, squeeze_axis1, expand_axis0)
            tl_x = _zero_copy_norm_leaf(tl_x, squeeze_axis1, expand_axis0)
            tl_y = _zero_copy_norm_leaf(tl_y, squeeze_axis1, expand_axis0)
            tl_state = _zero_copy_norm_leaf(tl_state, squeeze_axis1, expand_axis0)
            tl_ids = _zero_copy_norm_leaf(tl_ids, squeeze_axis1, expand_axis0)
            tl_valid = _zero_copy_norm_leaf(tl_valid, squeeze_axis1, expand_axis0)
        sp_onr_2d = sp_onr.reshape((lx.shape[0], sp_x.shape[1]))
        out_bufs = _ck.ext_step_cuda(
            sdc_buf, obs_buf, win_vals, win_valid, win_start,
            done_buf, steps_buf, prog_max, prev_rl, ep_metrics,
            actions, step_s,
            lx, ly, lz, lvx, lvy, lyaw, ll, lw, lv,
            is_sdc, obj_types,
            rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
            sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_onr_2d,
            tl_x, tl_y, tl_state, tl_ids, tl_valid,
            grid_pack,
            init_steps=spec.init_steps,
            num_steps=spec.num_steps,
            dynamics_mode=spec.dynamics_mode,
            obs_mode=obs_mode_int,
            win_steps=eff_win,
            dt=spec.dt,
            max_accel=spec.max_accel,
            max_steering=spec.max_steering,
            normalize_actions=spec.normalize_actions,
            allow_injection=spec.allow_injection,
            term_mask=spec.term_mask,
            obs_attrs=obs_attrs,
            alias_outputs=alias_outputs,
        )
        n_ws, n_done, n_steps = out_bufs[4], out_bufs[5], out_bufs[6]
        ts_buf = t0 + n_steps
        meta_view = (
            jnp.stack((n_ws, n_steps, ts_buf, n_done.astype(jnp.int32)), axis=0)
            if pack_meta
            else ts_buf
        )
        return out_bufs, meta_view

    return _step


def _is_jax_jitted(fn: Any) -> bool:
    """Return True if ``fn`` is already wrapped by ``@jax.jit`` (pure, no per-call side effects)."""
    if isinstance(fn, functools.partial):
        fn = fn.func
    if isinstance(fn, jax.stages.Wrapped):
        return True
    return type(fn).__name__ in ("PjitFunction", "JitWrapped") and hasattr(fn, "lower")


class _LazyRngKey:
    """Defers ``jax.random.PRNGKey`` / ``split`` unless the ``jax_fallback`` path runs."""

    __slots__ = ("_key", "_seed")

    def __init__(self, seed: int) -> None:
        self._seed = int(seed)
        self._key: Any = None

    def next_key(self) -> jax.Array:
        if self._key is None:
            self._key = jax.random.PRNGKey(self._seed)
        self._key, sub = jax.random.split(self._key)
        return sub


def _extract_static30(sc: wm_datatypes.SimulatorState) -> tuple[jax.Array, ...]:
    lt, rg, sp, tl = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    return (
        lt.x, lt.y, lt.z, lt.vel_x, lt.vel_y, lt.yaw, lt.length, lt.width, lt.valid,
        sc.object_metadata.is_sdc, sc.object_metadata.object_types,
        rg.x, rg.y, rg.z, rg.dir_x, rg.dir_y, rg.ids, rg.types, rg.valid,
        sp.x, sp.y, sp.arc_length, sp.ids, sp.valid, sp.on_route,
        tl.x, tl.y, tl.state, tl.lane_ids, tl.valid,
    )


def _extract_dims(
    sc: wm_datatypes.SimulatorState, *, squeeze_axis1: bool, expand_axis0: bool,
) -> tuple[int, int, int, int, int, int, int]:
    lt, rg, sp, tl = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
    ax1 = 2 if squeeze_axis1 else (0 if expand_axis0 else 1)
    ax2 = 3 if squeeze_axis1 else (1 if expand_axis0 else 2)
    b_dim = 1 if expand_axis0 else int(lt.x.shape[0])
    return (
        b_dim,
        int(lt.x.shape[ax1]),
        int(lt.x.shape[ax2]),
        int(rg.x.shape[ax1]),
        int(sp.x.shape[ax1]),
        int(sp.x.shape[ax2]),
        int(tl.state.shape[ax1]),
    )


def _prepare_aligned_host_layout(
    b_dim: int, obs_mode_int: int, obs_dim: int, win_n: int, win_h: int,
) -> tuple[dict[str, int], int]:
    """Computes 64B-aligned byte offsets for one contiguous direct-host step slab."""
    cur = 0

    def _add(nbytes: int) -> int:
        nonlocal cur
        cur = (cur + 63) & ~63
        off = cur
        cur += nbytes
        return off

    offs: dict[str, int] = {
        "done": _add(b_dim),
        "steps": _add(b_dim * 4),
        "ts": _add(b_dim * 4),
    }
    if obs_mode_int == 1:
        offs["obs"] = _add(b_dim * obs_dim * 4)
    elif obs_mode_int == 2:
        offs["ws"] = _add(b_dim * 4)
        offs["wv"] = _add(b_dim * 7 * win_n * win_h * 4)
        offs["wm"] = _add(b_dim * win_n * win_h)
    return offs, max(64, (cur + 63) & ~63)


class BatchedEvalSession:
    """High-throughput batched evaluation session for external custom models.

    Uses single-launch fused CUDA kernels with an exact 2D roadgraph spatial grid
    and compact donated SDC buffers on CUDA GPU (supporting both
    ``InvertibleBicycleModel`` and ``StateDynamics``, plus ``"vec"``,
    ``"state_window"``, and ``"none"`` observation modes), direct CUDA stream
    launches for PyTorch and NumPy/ONNX policies, and transparently falls back
    to native C++ CPU or a donated-buffer pure-JAX ``BraxWrapper`` runner on
    CPU, ``math_exact``, or custom environments.
    """

    def __init__(
        self,
        env: Any,
        *,
        obs_mode: ObsMode = "auto",
        window_steps: int = 11,
        framework: Framework = "jax",
        torch_device: Any = None,
        termination_keys: Sequence[str] | None = None,
        donate_outputs: bool = False,
    ) -> None:
        if window_steps < 1:
            raise ValueError(f"window_steps must be >= 1, got {window_steps}.")
        if framework not in ("jax", "torch", "numpy"):
            raise ValueError(f"Unsupported framework={framework!r}; expected 'jax', 'torch', or 'numpy'.")
        self._single_env, self._brax_env = _prepare_eval_env(env, termination_keys=termination_keys)
        self._obs_mode = _resolve_obs_mode(self._single_env, obs_mode)
        self._window_steps = int(window_steps)
        self._framework: Framework = framework
        self._torch_device = torch_device
        self._donate_outputs = bool(donate_outputs)
        self._precision_mode = _mode.resolve_env_precision_mode(self._single_env)

        # Session runtime state
        self._backend: Literal["none", "cuda_ext", "jax_fallback"] = "none"
        self._active = False
        self._batch_size = 0
        self._num_steps = 0
        self._init_steps = 11
        self._step_idx = 0
        self._action_dim: int | None = None
        self._static_scenario: wm_datatypes.SimulatorState | None = None
        self._raw_scenario_unsqueezed: wm_datatypes.SimulatorState | None = None
        self._target_device: Any = None
        self._target_hw_id: int | None = None

        # CUDA fast-path buffers (JITs cached at module level!)
        self._cuda_spec: _ExtCudaSpec | None = None
        self._cuda_obs_attrs: dict[str, Any] | None = None
        self._cuda_static_args: tuple[Any, ...] | None = None
        self._cuda_state_bufs: tuple[jax.Array, ...] | None = None
        self._cuda_meta_view: jax.Array | None = None
        self._cuda_step_cache: dict[tuple[Any, ...], Any] = {}
        self._active_cuda_step_fn: Any = None
        self._step_scalars_cache: dict[tuple[int, Any], tuple[jax.Array, ...]] = {}
        self._step_scalars: tuple[jax.Array, ...] = ()

        # Direct CUDA stream launcher state (PyTorch on same CUDA GPU -> zero per-step JAX/DLPack!)
        self._direct_active = False
        self._direct_dirty = False
        self._direct_last_stream = 0
        self._direct_lib: Any = None
        self._direct_torch_mod: Any = None
        self._direct_torch_dev: Any = None
        self._direct_args: _ck.VmaxExtStepDirectArgs | None = None
        self._direct_obs_mode_int = 0
        self._direct_obs_dim = 1
        self._direct_win_n = 1
        self._direct_win_h = 1
        self._direct_dummy_f32: Any = None
        self._direct_dummy_u8: Any = None
        self._direct_dummy_i32: Any = None
        self._direct_prev_obs: Any = None
        self._direct_prev_wv: Any = None
        self._direct_prev_wm: Any = None
        self._direct_prev_ws: Any = None
        self._direct_prev_done: Any = None
        self._direct_prev_steps: Any = None
        self._direct_last_act: Any = None

        # Direct CUDA + recycled pinned-host engine (framework="numpy" on GPU, zero PyTorch!)
        self._direct_host_active = False
        self._host_stream: int = 0
        self._host_stream_dev: int = -1
        self._host_dev_slabs: list[int] = [0, 0]
        self._host_dev_slab_cap: int = 0
        self._host_dev_slab_dev: int = -1
        self._host_act_dev: int = 0
        self._host_act_dev_cap: int = 0
        self._host_act_dev_dev: int = -1
        self._host_act_pinned: np.ndarray | None = None
        self._host_dummy_dev: int = 0
        self._host_dummy_dev_cap: int = 0
        self._host_dummy_dev_dev: int = -1
        self._host_dummy_stride: int = 64
        self._host_red_dev: int = 0
        self._host_red_dev_cap: int = 0
        self._host_red_dev_dev: int = -1
        self._host_ping: int = 0
        self._host_offs: dict[str, int] = {}
        self._host_total_bytes: int = 0
        self._host_in_ptrs: tuple[int, ...] = ()
        self._host_last_done_np: np.ndarray | None = None
        self._host_last_steps_np: np.ndarray | None = None

        # Native C++17/AVX2 CPU session state (zero-copy 64B-aligned DLPack/NumPy/Torch)
        self._cpu_active = False
        self._cpu_sess: Any = None
        self._cpu_spec: _ExtCpuSpec | None = None
        self._cpu_obs_mode_int = 0
        self._cpu_obs_dim = 0
        self._cpu_win_n = 0
        self._cpu_win_h = 0
        self._cpu_t_len = 0
        self._cpu_pinned_refs: tuple[Any, ...] = ()
        self._cpu_step_layout: tuple[Any, ...] | None = None
        self._cpu_last_all_done = False
        self._cpu_last_jax_done: Any = None
        self._cpu_jax_zeros_b: dict[int, jax.Array] = {}
        self._cpu_jax_const_i32: dict[tuple[int, int], jax.Array] = {}

        # Fallback pure-JAX buffers & JIT caches (keyed by (eff_win, donate_fb))
        self._fb_has_noisy_init = _find_wrapper_of_type(self._single_env, wrappers.NoisyInitWrapper) is not None
        _fb_planning_env = _find_planning_env_in_chain(self._single_env)
        self._fb_cfg_init_steps = int(_fb_planning_env.config.init_steps) if _fb_planning_env is not None else 11
        self._fb_tr: Any = None
        self._fb_ep_metrics: dict[str, jax.Array] | None = None
        self._fb_done: jax.Array | None = None
        self._fb_steps: jax.Array | None = None
        self._fb_cache: dict[tuple[int, tuple[int, ...]], tuple[Any, Any]] = {}
        self._fb_reset_fn: Any = None
        self._fb_step_fn: Any = None

    @property
    def backend(self) -> str:
        """Active execution backend after ``reset()`` (``'cuda_ext'`` or ``'jax_fallback'``)."""
        return self._backend

    @property
    def using_native_cpu(self) -> bool:
        """Return True iff the native C++17/AVX2 CPU session engine is active."""
        return self._cpu_active

    @property
    def execution_backend(self) -> str:
        """Detailed backend identifier: ``'cuda_ext'``, ``'cpu_ext'``, ``'jax_fallback'``, or ``'none'``."""
        if self._cpu_active:
            return "cpu_ext"
        return self._backend

    def _free_host_cuda_resources(self, _c_void_p: Any = ctypes.c_void_p) -> None:
        lib = self._direct_lib
        if lib is None or _c_void_p is None:
            return
        # Avoid contextlib.suppress here because module globals can be None during interpreter shutdown.
        for idx in (0, 1):
            if self._host_dev_slabs[idx]:
                try:  # noqa: SIM105
                    lib.VmaxDirectFreeDevice(int(self._host_dev_slab_dev), _c_void_p(self._host_dev_slabs[idx]))
                except Exception:
                    pass
                self._host_dev_slabs[idx] = 0
        self._host_dev_slab_cap = 0
        self._host_dev_slab_dev = -1
        for ptr_attr, cap_attr, dev_attr in (
            ("_host_act_dev", "_host_act_dev_cap", "_host_act_dev_dev"),
            ("_host_dummy_dev", "_host_dummy_dev_cap", "_host_dummy_dev_dev"),
            ("_host_red_dev", "_host_red_dev_cap", "_host_red_dev_dev"),
        ):
            ptr = getattr(self, ptr_attr)
            if ptr:
                try:  # noqa: SIM105
                    lib.VmaxDirectFreeDevice(int(getattr(self, dev_attr)), _c_void_p(ptr))
                except Exception:
                    pass
                setattr(self, ptr_attr, 0)
                setattr(self, cap_attr, 0)
                setattr(self, dev_attr, -1)
        if self._host_stream:
            try:  # noqa: SIM105
                lib.VmaxDirectDestroyStream(int(self._host_stream_dev), _c_void_p(self._host_stream))
            except Exception:
                pass
            self._host_stream = 0
            self._host_stream_dev = -1
        self._host_act_pinned = None

    def __del__(self) -> None:
        try:  # noqa: SIM105
            self._free_host_cuda_resources()
        except Exception:
            pass

    def close(self) -> None:
        """Release any pinned native CPU or direct CUDA session buffers."""
        self._clear_direct_state()
        self._free_host_cuda_resources()
        if self._cpu_sess is not None:
            try:  # noqa: SIM105
                self._cpu_sess.close()
            except Exception:
                pass
        self._cpu_active = False
        self._cpu_pinned_refs = ()

    @property
    def using_direct_cuda(self) -> bool:
        """Return True iff direct CUDA stream launch is active (zero per-step JAX/DLPack overhead)."""
        return self._direct_active or self._direct_host_active

    @property
    def obs_mode(self) -> str:
        """Resolved observation mode (``'vec'``, ``'state_window'``, or ``'none'``)."""
        return self._obs_mode

    @property
    def termination_keys(self) -> tuple[str, ...]:
        """Termination metric keys configured on the wrapped environment."""
        return tuple(self._brax_env._termination_keys)

    @property
    def num_steps(self) -> int:
        """Total rollout horizon for the current batch."""
        return self._num_steps

    @property
    def batch_size(self) -> int:
        """Current batch size."""
        return self._batch_size

    @property
    def static_scenario(self) -> wm_datatypes.SimulatorState | None:
        """Squeezed ``(B,)`` static ``SimulatorState`` for the current batch."""
        if self._static_scenario is None and self._raw_scenario_unsqueezed is not None:
            self._static_scenario = _squeeze_scenarios(self._raw_scenario_unsqueezed)
        return self._static_scenario

    @property
    def sdc_trajectory(self) -> Any:
        """Current SDC trajectory ``(B, 6, T)`` ``[x, y, vx, vy, yaw, valid]`` in active framework."""
        if not self._active:
            raise RuntimeError("Session is not active; call reset() first.")
        if self._cpu_active:
            assert self._cpu_sess is not None
            (out_np,) = _cpuk.alloc_aligned_views([((self._batch_size, 6, self._cpu_t_len), np.float32)])
            assert out_np is not None
            self._cpu_sess.sdc_trajectory(out_np)
            return _export_cpu_leaf(out_np, self._framework, self._torch_device)
        if self._backend == "cuda_ext":
            self._sync_direct_stream()
            assert self._cuda_state_bufs is not None
            arr = jnp.copy(self._cuda_state_bufs[0])
            if self._direct_active or self._direct_host_active:
                jax.block_until_ready(arr)
            return _export_array(arr, self._framework, self._torch_device)
        assert self._fb_tr is not None
        st = self._fb_tr.state.sim_trajectory
        sdc_i = jnp.argmax(self._fb_tr.state.object_metadata.is_sdc, axis=-1)
        b_idx = jnp.arange(self._batch_size, dtype=jnp.int32)
        arr = jnp.stack(
            (
                st.x[b_idx, sdc_i],
                st.y[b_idx, sdc_i],
                st.vel_x[b_idx, sdc_i],
                st.vel_y[b_idx, sdc_i],
                st.yaw[b_idx, sdc_i],
                st.valid[b_idx, sdc_i].astype(jnp.float32),
            ),
            axis=1,
        )
        return _export_array(arr, self._framework, self._torch_device)

    def _get_step_scalars(self, num_steps: int) -> tuple[jax.Array, ...]:
        key = (num_steps, self._target_device)
        cached = self._step_scalars_cache.get(key)
        if cached is None:
            if self._target_device is not None:
                cached = tuple(jax.device_put(np.int32(i), self._target_device) for i in range(num_steps))
            else:
                cached = tuple(jnp.asarray(i, dtype=jnp.int32) for i in range(num_steps))
            self._step_scalars_cache[key] = cached
        return cached

    def _cache_target_device(self, sample_arr: jax.Array) -> None:
        devs = sample_arr.devices()
        dev = next(iter(devs)) if devs else None
        self._target_device = dev
        if dev is not None and getattr(dev, "platform", "") == "gpu":
            self._target_hw_id = int(getattr(dev, "local_hardware_id", getattr(dev, "id", 0)))
        else:
            self._target_hw_id = None

    def _sync_direct_stream(self) -> None:
        if self._direct_dirty and self._direct_lib is not None and self._target_hw_id is not None:
            err = int(
                self._direct_lib.VmaxDirectStreamSync(
                    int(self._target_hw_id),
                    ctypes.c_void_p(self._direct_last_stream),
                ),
            )
            if err != 0:
                raise RuntimeError(f"VmaxDirectStreamSync failed with CUDA error {err}.")
            self._direct_dirty = False
            self._direct_last_act = None

    def _clear_direct_state(self) -> None:
        self._sync_direct_stream()
        self._direct_active = False
        self._direct_host_active = False
        self._direct_args = None
        self._direct_prev_obs = None
        self._direct_prev_wv = None
        self._direct_prev_wm = None
        self._direct_prev_ws = None
        self._direct_prev_done = None
        self._direct_prev_steps = None
        self._direct_last_act = None
        self._host_in_ptrs = ()
        self._host_last_done_np = None
        self._host_last_steps_np = None

    def _ensure_host_dev_buf(self, ptr_attr: str, cap_attr: str, dev_attr: str, nbytes: int) -> int:
        assert self._direct_lib is not None and self._target_hw_id is not None
        dev_id = int(self._target_hw_id)
        req = max(64, (int(nbytes) + 255) & ~255)
        cur_ptr = getattr(self, ptr_attr)
        if cur_ptr and getattr(self, dev_attr) == dev_id and getattr(self, cap_attr) >= req:
            return cur_ptr
        if cur_ptr:
            self._direct_lib.VmaxDirectFreeDevice(int(getattr(self, dev_attr)), ctypes.c_void_p(cur_ptr))
        out_p = ctypes.c_void_p(0)
        err = int(self._direct_lib.VmaxDirectAllocDevice(dev_id, req, ctypes.byref(out_p)))
        if err != 0:
            raise RuntimeError(f"VmaxDirectAllocDevice failed with CUDA error {err}.")
        ptr_val = int(out_p.value or 0)
        setattr(self, ptr_attr, ptr_val)
        setattr(self, cap_attr, req)
        setattr(self, dev_attr, dev_id)
        return ptr_val

    def _ensure_host_stream(self) -> int:
        assert self._direct_lib is not None and self._target_hw_id is not None
        dev_id = int(self._target_hw_id)
        if self._host_stream and self._host_stream_dev == dev_id:
            return self._host_stream
        if self._host_stream:
            self._direct_lib.VmaxDirectDestroyStream(int(self._host_stream_dev), ctypes.c_void_p(self._host_stream))
            self._host_stream = 0
        out_st = ctypes.c_void_p(0)
        err = int(self._direct_lib.VmaxDirectCreateStream(dev_id, ctypes.byref(out_st)))
        if err != 0:
            raise RuntimeError(f"VmaxDirectCreateStream failed with CUDA error {err}.")
        self._host_stream = int(out_st.value or 0)
        self._host_stream_dev = dev_id
        return self._host_stream

    def _ensure_host_dev_slabs(self, total_bytes: int) -> None:
        assert self._direct_lib is not None and self._target_hw_id is not None
        dev_id = int(self._target_hw_id)
        req = max(64, (int(total_bytes) + 255) & ~255)
        if self._host_dev_slabs[0] and self._host_dev_slab_dev == dev_id and self._host_dev_slab_cap >= req:
            return
        for idx in (0, 1):
            if self._host_dev_slabs[idx]:
                self._direct_lib.VmaxDirectFreeDevice(
                    int(self._host_dev_slab_dev), ctypes.c_void_p(self._host_dev_slabs[idx]),
                )
                self._host_dev_slabs[idx] = 0
        for idx in (0, 1):
            out_p = ctypes.c_void_p(0)
            err = int(self._direct_lib.VmaxDirectAllocDevice(dev_id, req, ctypes.byref(out_p)))
            if err != 0:
                raise RuntimeError(f"VmaxDirectAllocDevice(host_slab) failed with CUDA error {err}.")
            self._host_dev_slabs[idx] = int(out_p.value or 0)
        self._host_dev_slab_cap = req
        self._host_dev_slab_dev = dev_id

    def _try_activate_direct_torch(
        self,
        spec: _ExtCudaSpec,
        obs_mode_int: int,
        eff_win: int,
        obs_attrs: dict[str, Any] | None,
        dims: tuple[int, int, int, int, int, int, int],
        init_batch: StepBatch,
    ) -> None:
        if self._framework != "torch" or self._batch_size <= 0:
            return
        lib = _ck.get_direct_lib()
        torch_dev = _resolve_direct_torch_device(self._target_hw_id, self._torch_device)
        if lib is None or torch_dev is None or self._cuda_static_args is None or self._cuda_state_bufs is None:
            return
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            import torch as torch_mod
        # Ensure JAX reset kernels finish before PyTorch's stream reads/writes the shared GPU buffers.
        jax.block_until_ready((self._cuda_state_bufs, self._cuda_meta_view, self._cuda_static_args[-1]))
        assert self._target_hw_id is not None
        args = _populate_direct_args(
            spec, obs_mode_int, eff_win, obs_attrs,
            self._cuda_static_args, self._cuda_state_bufs, dims, self._target_hw_id,
        )
        if args is None:
            return

        b_dim = self._batch_size
        self._direct_dummy_f32 = torch_mod.zeros((b_dim,), dtype=torch_mod.float32, device=torch_dev)
        self._direct_dummy_u8 = torch_mod.zeros((b_dim,), dtype=torch_mod.bool, device=torch_dev)
        self._direct_dummy_i32 = torch_mod.zeros((b_dim,), dtype=torch_mod.int32, device=torch_dev)
        self._direct_prev_done = init_batch.done.contiguous()
        self._direct_prev_steps = init_batch.steps.contiguous()
        self._direct_prev_obs = init_batch.obs.contiguous() if obs_mode_int == 1 else self._direct_dummy_f32
        if obs_mode_int == 2:
            assert init_batch.state_window is not None
            self._direct_prev_wv = init_batch.state_window.hist_vals.contiguous()
            self._direct_prev_wm = init_batch.state_window.hist_valid.contiguous()
            self._direct_prev_ws = init_batch.state_window.win_start.contiguous()
        else:
            self._direct_prev_wv = self._direct_dummy_f32
            self._direct_prev_wm = self._direct_dummy_u8
            self._direct_prev_ws = self._direct_dummy_i32
        self._direct_lib = lib
        self._direct_torch_mod = torch_mod
        self._direct_torch_dev = torch_dev
        self._direct_args = args
        self._direct_obs_mode_int = obs_mode_int
        self._direct_obs_dim = int(args.obs_dim) if obs_mode_int == 1 else 1
        self._direct_win_n = int(args.N) if obs_mode_int == 2 else 1
        self._direct_win_h = int(eff_win) if obs_mode_int == 2 else 1
        self._direct_dirty = True
        self._direct_last_stream = int(torch_mod.cuda.current_stream(torch_dev).cuda_stream)
        self._direct_last_act = None
        self._direct_active = True

    def _try_activate_direct_host(
        self,
        spec: _ExtCudaSpec,
        obs_mode_int: int,
        eff_win: int,
        obs_attrs: dict[str, Any] | None,
        dims: tuple[int, int, int, int, int, int, int],
        init_batch: StepBatch,
    ) -> None:
        """Activates direct CUDA + recycled pinned-host engine for ``framework='numpy'`` on GPU."""
        if self._framework != "numpy" or self._batch_size <= 0 or self._target_hw_id is None:
            return
        lib = _ck.get_direct_lib()
        if lib is None or getattr(lib, "VmaxDirectExtStepHost", None) is None:
            return
        if self._cuda_static_args is None or self._cuda_state_bufs is None:
            return
        jax.block_until_ready((self._cuda_state_bufs, self._cuda_meta_view, self._cuda_static_args[-1]))
        args = _populate_direct_args(
            spec, obs_mode_int, eff_win, obs_attrs,
            self._cuda_static_args, self._cuda_state_bufs, dims, self._target_hw_id,
        )
        if args is None:
            return
        in_ptrs = tuple(_cuda_ptr(self._cuda_state_bufs[i]) for i in (1, 2, 3, 4, 5, 6))
        if any(p is None for p in in_ptrs):
            return

        self._direct_lib = lib
        b_dim = self._batch_size
        obs_dim = int(args.obs_dim) if obs_mode_int == 1 else 1
        win_n = int(args.N) if obs_mode_int == 2 else 1
        win_h = int(eff_win) if obs_mode_int == 2 else 1
        offs, total_bytes = _prepare_aligned_host_layout(b_dim, obs_mode_int, obs_dim, win_n, win_h)
        self._ensure_host_stream()
        self._ensure_host_dev_slabs(total_bytes)
        act_bytes = b_dim * int(spec.action_dim) * 4
        self._ensure_host_dev_buf("_host_act_dev", "_host_act_dev_cap", "_host_act_dev_dev", act_bytes)
        if self._host_act_pinned is None or self._host_act_pinned.nbytes < act_bytes:
            self._host_act_pinned = _acquire_pinned_or_empty(max(64, act_bytes))
        # Allocate 4 disjoint 64B-aligned dummy regions (obs, wv, wm, ws) so
        # concurrent blocks never race on mixed 4-byte/1-byte dummy writes.
        dummy_stride = max(64, (b_dim * 4 + 63) & ~63)
        self._host_dummy_stride = dummy_stride
        self._ensure_host_dev_buf("_host_dummy_dev", "_host_dummy_dev_cap", "_host_dummy_dev_dev", dummy_stride * 4)

        self._direct_args = args
        self._direct_obs_mode_int = obs_mode_int
        self._direct_obs_dim = obs_dim
        self._direct_win_n = win_n
        self._direct_win_h = win_h
        self._host_offs = offs
        self._host_total_bytes = total_bytes
        self._host_ping = 0
        self._host_in_ptrs = tuple(int(p) for p in in_ptrs)  # type: ignore[arg-type]
        self._host_last_done_np = np.asarray(init_batch.done, dtype=np.bool_)
        self._host_last_steps_np = np.asarray(init_batch.steps, dtype=np.int32)
        self._direct_last_stream = self._host_stream
        self._direct_dirty = False
        self._direct_host_active = True

    def _step_direct_host(self, actions: Any) -> StepBatch:
        args = self._direct_args
        assert args is not None and self._direct_lib is not None and self._host_act_pinned is not None
        act_np = _import_actions_cpu_np(actions, self._batch_size, self._action_dim)
        act_view = np.ndarray(act_np.shape, dtype=np.float32, buffer=self._host_act_pinned)
        np.copyto(act_view, act_np)

        b_dim = self._batch_size
        obs_m = self._direct_obs_mode_int
        offs = self._host_offs
        dst_slab = self._host_dev_slabs[self._host_ping]
        dummy = self._host_dummy_dev
        d_stride = self._host_dummy_stride
        in_obs, in_wv, in_wm, in_ws, in_done, in_steps = self._host_in_ptrs

        out_done = dst_slab + offs["done"]
        out_steps = dst_slab + offs["steps"]
        out_ts = dst_slab + offs["ts"]
        out_obs = (dst_slab + offs["obs"]) if obs_m == 1 else (dummy + 0 * d_stride)
        out_wv = (dst_slab + offs["wv"]) if obs_m == 2 else (dummy + 1 * d_stride)
        out_wm = (dst_slab + offs["wm"]) if obs_m == 2 else (dummy + 2 * d_stride)
        out_ws = (dst_slab + offs["ws"]) if obs_m == 2 else (dummy + 3 * d_stride)

        args.stream_ptr = self._host_stream
        args.step_s_val = int(self._step_idx)
        args.actions = self._host_act_dev
        args.in_obs_buf = in_obs
        args.in_win_vals_buf = in_wv
        args.in_win_valid_buf = in_wm
        args.in_win_start_buf = in_ws
        args.in_done_buf = in_done
        args.in_steps_buf = in_steps
        args.out_obs_buf = out_obs
        args.out_win_vals_buf = out_wv
        args.out_win_valid_buf = out_wm
        args.out_win_start_buf = out_ws
        args.out_done_buf = out_done
        args.out_steps_buf = out_steps
        args.out_timestep_buf = out_ts

        host_slab = _acquire_pinned_or_empty(self._host_total_bytes)
        err = int(
            self._direct_lib.VmaxDirectExtStepHost(
                ctypes.byref(args),
                ctypes.c_void_p(int(act_view.ctypes.data)),
                ctypes.c_void_p(self._host_act_dev),
                int(act_np.shape[1]),
                ctypes.c_void_p(dst_slab),
                ctypes.c_void_p(int(host_slab.ctypes.data)),
                int(self._host_total_bytes),
            ),
        )
        if err != 0:
            raise RuntimeError(f"VmaxDirectExtStepHost failed with CUDA error {err}.")

        self._host_in_ptrs = (out_obs, out_wv, out_wm, out_ws, out_done, out_steps)
        self._host_ping ^= 1
        self._step_idx += 1

        done_np = np.ndarray((b_dim,), dtype=np.bool_, buffer=host_slab, offset=offs["done"])
        steps_np = np.ndarray((b_dim,), dtype=np.int32, buffer=host_slab, offset=offs["steps"])
        ts_np = np.ndarray((b_dim,), dtype=np.int32, buffer=host_slab, offset=offs["ts"])
        self._host_last_done_np = done_np
        self._host_last_steps_np = steps_np

        obs_out = (
            np.ndarray((b_dim, self._direct_obs_dim), dtype=np.float32, buffer=host_slab, offset=offs["obs"])
            if obs_m == 1
            else None
        )
        win_out = None
        if obs_m == 2:
            win_out = StateWindow(
                hist_vals=np.ndarray(
                    (b_dim, 7, self._direct_win_n, self._direct_win_h),
                    dtype=np.float32, buffer=host_slab, offset=offs["wv"],
                ),
                hist_valid=np.ndarray(
                    (b_dim, self._direct_win_n, self._direct_win_h),
                    dtype=np.bool_, buffer=host_slab, offset=offs["wm"],
                ),
                win_start=np.ndarray((b_dim,), dtype=np.int32, buffer=host_slab, offset=offs["ws"]),
                timestep=ts_np,
            )
        return StepBatch(
            obs=obs_out,
            state_window=win_out,
            done=done_np,
            steps=steps_np,
            timestep=ts_np,
            batch_size=b_dim,
            step_index=self._step_idx,
        )

    def _step_direct_torch(self, actions: Any) -> StepBatch:
        torch_mod = self._direct_torch_mod
        dev = self._direct_torch_dev
        args = self._direct_args
        assert args is not None and torch_mod is not None
        act_t = _prepare_direct_torch_actions(actions, self._batch_size, self._action_dim, dev, torch_mod)
        cur_stream_obj = torch_mod.cuda.current_stream(dev)
        cur_stream = int(cur_stream_obj.cuda_stream)
        if self._direct_dirty and cur_stream != self._direct_last_stream:
            self._sync_direct_stream()
        # Protect action and previous-step input tensors from premature reuse across CUDA streams.
        act_t.record_stream(cur_stream_obj)
        self._direct_prev_done.record_stream(cur_stream_obj)
        self._direct_prev_steps.record_stream(cur_stream_obj)
        if self._direct_obs_mode_int == 1:
            self._direct_prev_obs.record_stream(cur_stream_obj)
        elif self._direct_obs_mode_int == 2:
            self._direct_prev_wv.record_stream(cur_stream_obj)
            self._direct_prev_wm.record_stream(cur_stream_obj)
            self._direct_prev_ws.record_stream(cur_stream_obj)

        b_dim = self._batch_size
        obs_m = self._direct_obs_mode_int
        meta_i32 = torch_mod.empty((3, b_dim), dtype=torch_mod.int32, device=dev)
        out_ws, out_steps, out_ts = meta_i32[0], meta_i32[1], meta_i32[2]
        out_done = torch_mod.empty((b_dim,), dtype=torch_mod.bool, device=dev)
        if obs_m == 1:
            out_obs = torch_mod.empty((b_dim, self._direct_obs_dim), dtype=torch_mod.float32, device=dev)
            out_wv, out_wm = self._direct_dummy_f32, self._direct_dummy_u8
        elif obs_m == 2:
            out_obs = self._direct_dummy_f32
            out_wv = torch_mod.empty(
                (b_dim, 7, self._direct_win_n, self._direct_win_h), dtype=torch_mod.float32, device=dev,
            )
            out_wm = torch_mod.empty(
                (b_dim, self._direct_win_n, self._direct_win_h), dtype=torch_mod.bool, device=dev,
            )
        else:
            out_obs, out_wv, out_wm = self._direct_dummy_f32, self._direct_dummy_f32, self._direct_dummy_u8

        args.stream_ptr = cur_stream
        args.step_s_val = int(self._step_idx)
        args.actions = act_t.data_ptr()
        args.in_obs_buf = self._direct_prev_obs.data_ptr()
        args.in_win_vals_buf = self._direct_prev_wv.data_ptr()
        args.in_win_valid_buf = self._direct_prev_wm.data_ptr()
        args.in_win_start_buf = self._direct_prev_ws.data_ptr()
        args.in_done_buf = self._direct_prev_done.data_ptr()
        args.in_steps_buf = self._direct_prev_steps.data_ptr()
        args.out_obs_buf = out_obs.data_ptr()
        args.out_win_vals_buf = out_wv.data_ptr()
        args.out_win_valid_buf = out_wm.data_ptr()
        args.out_win_start_buf = out_ws.data_ptr()
        args.out_done_buf = out_done.data_ptr()
        args.out_steps_buf = out_steps.data_ptr()
        args.out_timestep_buf = out_ts.data_ptr()

        err = int(self._direct_lib.VmaxExtStepDirect(ctypes.byref(args)))
        if err != 0:
            raise RuntimeError(f"VmaxExtStepDirect failed with CUDA error {err}.")

        self._direct_prev_obs = out_obs
        self._direct_prev_wv = out_wv
        self._direct_prev_wm = out_wm
        self._direct_prev_ws = out_ws
        self._direct_prev_done = out_done
        self._direct_prev_steps = out_steps
        self._direct_last_act = act_t
        self._direct_last_stream = cur_stream
        self._direct_dirty = True
        self._step_idx += 1

        win_out = (
            StateWindow(hist_vals=out_wv, hist_valid=out_wm, win_start=out_ws, timestep=out_ts)
            if obs_m == 2
            else None
        )
        return StepBatch(
            obs=out_obs if obs_m == 1 else None,
            state_window=win_out,
            done=out_done,
            steps=out_steps,
            timestep=out_ts,
            batch_size=b_dim,
            step_index=self._step_idx,
        )

    def _export_step_batch(
        self,
        obs_arr: Any,
        wv: Any,
        wm: Any,
        ws: Any,
        done_arr: Any,
        steps_arr: Any,
        ts_arr: Any,
        *,
        export_fn: Callable[..., Any] = _export_array,
        ts_exported: Any = None,
        ws_exported: Any = None,
        done_exported: Any = None,
        steps_exported: Any = None,
    ) -> StepBatch:
        fw, tdev = self._framework, self._torch_device
        # Single batched D2H transfer for non-direct numpy export (avoids 4-6 syncs!).
        if fw == "numpy" and export_fn is _export_array:
            if self._obs_mode == "vec" and obs_arr is not None:
                obs_np, done_np, steps_np, ts_np = jax.device_get((obs_arr, done_arr, steps_arr, ts_arr))
                return StepBatch(
                    obs=jax.tree.map(np.asarray, obs_np),
                    state_window=None,
                    done=np.asarray(done_np),
                    steps=np.asarray(steps_np),
                    timestep=np.asarray(ts_np),
                    batch_size=self._batch_size,
                    step_index=self._step_idx,
                )
            if self._obs_mode == "state_window":
                wv_np, wm_np, ws_np, done_np, steps_np, ts_np = jax.device_get(
                    (wv, wm, ws, done_arr, steps_arr, ts_arr),
                )
                ts_a = np.asarray(ts_np)
                return StepBatch(
                    obs=None,
                    state_window=StateWindow(
                        hist_vals=np.asarray(wv_np),
                        hist_valid=np.asarray(wm_np),
                        win_start=np.asarray(ws_np),
                        timestep=ts_a,
                    ),
                    done=np.asarray(done_np),
                    steps=np.asarray(steps_np),
                    timestep=ts_a,
                    batch_size=self._batch_size,
                    step_index=self._step_idx,
                )
            done_np, steps_np, ts_np = jax.device_get((done_arr, steps_arr, ts_arr))
            return StepBatch(
                obs=None,
                state_window=None,
                done=np.asarray(done_np),
                steps=np.asarray(steps_np),
                timestep=np.asarray(ts_np),
                batch_size=self._batch_size,
                step_index=self._step_idx,
            )

        ts_exp = export_fn(ts_arr, fw, tdev) if ts_exported is None else ts_exported
        obs_exp = export_fn(obs_arr, fw, tdev) if (self._obs_mode == "vec" and obs_arr is not None) else None
        win_exp = None
        if self._obs_mode == "state_window":
            ws_val = export_fn(ws, fw, tdev) if ws_exported is None else ws_exported
            win_exp = StateWindow(
                hist_vals=export_fn(wv, fw, tdev),
                hist_valid=export_fn(wm, fw, tdev),
                win_start=ws_val,
                timestep=ts_exp,
            )
        return StepBatch(
            obs=obs_exp,
            state_window=win_exp,
            done=export_fn(done_arr, fw, tdev) if done_exported is None else done_exported,
            steps=export_fn(steps_arr, fw, tdev) if steps_exported is None else steps_exported,
            timestep=ts_exp,
            batch_size=self._batch_size,
            step_index=self._step_idx,
        )

    def _build_step_batch_cuda(self) -> StepBatch:
        assert self._cuda_state_bufs is not None and self._cuda_meta_view is not None
        _, obs_buf, win_vals, win_valid, win_start, done_buf, steps_buf, _, _, _ = self._cuda_state_bufs
        if self._framework == "torch":
            torch = sys.modules.get("torch")
            if torch is None:
                import torch

            jax.block_until_ready((self._cuda_state_bufs, self._cuda_meta_view))
            meta_t = _export_array(self._cuda_meta_view, "torch", self._torch_device)
            return self._export_step_batch(
                obs_buf, win_vals, win_valid, win_start, done_buf, steps_buf, None,
                ws_exported=meta_t[0], steps_exported=meta_t[1], ts_exported=meta_t[2],
                done_exported=meta_t[3].to(dtype=torch.bool),
            )
        return self._export_step_batch(
            obs_buf, win_vals, win_valid, win_start, done_buf, steps_buf, self._cuda_meta_view,
        )

    def _ensure_fallback_fns(self, eff_win: int) -> None:
        donate_fb = (0, 1, 2, 3) if (self._donate_outputs and self._framework != "torch") else (1,)
        cache_key = (eff_win, donate_fb)
        cached = self._fb_cache.get(cache_key)
        if cached is not None:
            self._fb_reset_fn, self._fb_step_fn = cached
            return
        single_env = self._single_env
        obs_mode = self._obs_mode
        need_obs = obs_mode == "vec"
        is_plain_brax = type(single_env) is wrappers.BraxWrapper
        planning_env = _find_planning_env_in_chain(single_env)
        metric_keys = tuple(planning_env.config.metrics.metrics_to_run) if planning_env is not None else None
        cfg_init_steps = self._fb_cfg_init_steps

        reset_one = (
            partial(
                single_env._reset_impl,
                need_obs=need_obs,
                need_metrics=metric_keys is None,
                metric_keys=metric_keys,
            )
            if is_plain_brax
            else single_env.reset
        )
        step_one = partial(single_env._step_impl, need_obs=need_obs) if is_plain_brax else single_env.step

        @_mode.mode_aware_jit
        def _fb_reset(sc: wm_datatypes.SimulatorState, reset_keys: jax.Array):
            tr = jax.vmap(reset_one)(sc, reset_keys)
            b_dim = sc.shape[0]
            t_len = int(tr.state.sim_trajectory.x.shape[-1])
            # Keep the full unperturbed cfg_init_steps horizon (do not subtract
            # NoisyInitWrapper's 10 steps): when all noisy attempts terminate, reset
            # falls back to t = cfg_init_steps - 1 (matching utils._resolve_eval_buf_len).
            buf_len = max(1, t_len - cfg_init_steps)
            ep_metrics = {k: jnp.full((b_dim, buf_len), -2.0, dtype=jnp.float32) for k in tr.metrics}
            done = tr.done.astype(jnp.bool_)
            steps = jnp.zeros((b_dim,), dtype=jnp.int32)
            if obs_mode == "state_window":
                wv, wm, ws = _extract_state_window_jax(tr.state.sim_trajectory, tr.state.timestep, eff_win)
            else:
                wv = jnp.zeros((b_dim, 1, 1, 1), dtype=jnp.float32)
                wm = jnp.zeros((b_dim, 1, 1), dtype=jnp.bool_)
                ws = jnp.zeros((b_dim,), dtype=jnp.int32)
            return tr, ep_metrics, done, steps, wv, wm, ws

        @partial(_mode.mode_aware_jit, donate_argnums=donate_fb)
        def _fb_step(
            tr,
            ep_metrics: dict[str, jax.Array],
            c_done: jax.Array,
            c_steps: jax.Array,
            actions_data: jax.Array,
            step_s: jax.Array,
        ):
            active = jnp.logical_not(c_done)
            actions = _inference._create_valid_action(actions_data)
            max_t = int(tr.state.sim_trajectory.x.shape[-1]) - 1
            safe_ts = jnp.minimum(tr.state.timestep, jnp.int32(max(0, max_t - 1)))
            tr_in = tr.replace(state=tr.state.replace(timestep=jnp.where(active, tr.state.timestep, safe_ts)))
            tr_next = jax.vmap(step_one)(tr_in, actions)

            n_done = jnp.logical_or(c_done, tr_next.done.astype(jnp.bool_))
            n_steps = jnp.where(active, c_steps + jnp.int32(1), c_steps)
            n_ts = jnp.where(active, tr_next.state.timestep, tr.state.timestep)
            n_sim_traj = jax.tree.map(
                lambda new, old: jnp.where(active[:, None, None], new, old),
                tr_next.state.sim_trajectory,
                tr.state.sim_trajectory,
            )
            n_info = jax.tree.map(
                lambda new, old: jnp.where(active.reshape((-1,) + (1,) * (new.ndim - 1)), new, old),
                tr_next.info,
                tr.info,
            )
            if need_obs:
                n_obs = jax.tree.map(
                    lambda new, old: jnp.where(active.reshape((-1,) + (1,) * (new.ndim - 1)), new, old),
                    tr_next.observation,
                    tr.observation,
                )
            else:
                n_obs = tr.observation
            tr_out = tr_next.replace(
                state=tr_next.state.replace(sim_trajectory=n_sim_traj, timestep=n_ts),
                observation=n_obs,
                done=n_done,
                info=n_info,
            )
            b_idx = jnp.arange(c_done.shape[0], dtype=jnp.int32)
            n_ep = {}
            for k, val in tr_next.metrics.items():
                old_v = ep_metrics[k][b_idx, step_s]
                n_ep[k] = ep_metrics[k].at[b_idx, step_s].set(jnp.where(active, val, old_v))
            if obs_mode == "state_window":
                wv, wm, ws = _extract_state_window_jax(n_sim_traj, n_ts, eff_win)
            else:
                wv = jnp.zeros((c_done.shape[0], 1, 1, 1), dtype=jnp.float32)
                wm = jnp.zeros((c_done.shape[0], 1, 1), dtype=jnp.bool_)
                ws = jnp.zeros((c_done.shape[0],), dtype=jnp.int32)
            obs_ret = n_obs if need_obs else jnp.zeros((c_done.shape[0], 1), dtype=jnp.float32)
            return tr_out, n_ep, n_done, n_steps, obs_ret, wv, wm, ws, n_ts

        self._fb_cache[cache_key] = (_fb_reset, _fb_step)
        self._fb_reset_fn = _fb_reset
        self._fb_step_fn = _fb_step

    def _build_step_batch_fallback(
        self,
        obs_arr: jax.Array,
        wv: jax.Array,
        wm: jax.Array,
        ws: jax.Array,
        done_arr: jax.Array,
        steps_arr: jax.Array,
        timestep_arr: jax.Array,
    ) -> StepBatch:
        return self._export_step_batch(obs_arr, wv, wm, ws, done_arr, steps_arr, timestep_arr)

    def _prepare_cpu_step_layout(self) -> None:
        b_dim = self._batch_size
        obs_m = self._cpu_obs_mode_int
        specs: list[tuple[tuple[int, ...], Any] | None] = [
            ((b_dim, self._cpu_obs_dim), np.float32) if obs_m == 1 else None,
            ((b_dim, 7, self._cpu_win_n, self._cpu_win_h), np.float32) if obs_m == 2 else None,
            ((b_dim, self._cpu_win_n, self._cpu_win_h), np.bool_) if obs_m == 2 else None,
            ((b_dim,), np.int32) if obs_m == 2 else None,
            ((b_dim,), np.bool_),
            ((b_dim,), np.int32),
            ((b_dim,), np.int32),
        ]
        self._cpu_step_layout = _cpuk.prepare_aligned_layout(specs)

    def _alloc_cpu_step_views(self) -> list[np.ndarray | None]:
        assert self._cpu_step_layout is not None
        shapes, offsets, dtypes, total = self._cpu_step_layout
        return _cpuk.alloc_aligned_views_precomputed(shapes, offsets, dtypes, total)

    def _get_cpu_jax_const_i32(self, val: int) -> jax.Array:
        key = (self._batch_size, val)
        arr = self._cpu_jax_const_i32.get(key)
        if arr is None:
            arr = jnp.full((self._batch_size,), val, dtype=jnp.int32)
            self._cpu_jax_const_i32[key] = arr
        return arr

    def _build_step_batch_cpu(
        self,
        views: list[np.ndarray | None],
        *,
        status_flags: int = 0,
    ) -> StepBatch:
        obs_np, wv_np, wm_np, ws_np, done_np, steps_np, ts_np = views
        assert done_np is not None and steps_np is not None and ts_np is not None
        fw = self._framework
        obs_m = self._cpu_obs_mode_int

        if fw == "jax":
            wrap_fn = _cpuk.wrap_cpu_jax_aligned
            all_active_after = bool(status_flags & 1)
            done_unchanged = bool(status_flags & 2)
            ws_eq_steps = bool(status_flags & 8)
            if all_active_after:
                done_exp = self._cpu_jax_zeros_b.get(self._batch_size)
                if done_exp is None:
                    done_exp = jnp.zeros((self._batch_size,), dtype=jnp.bool_)
                    self._cpu_jax_zeros_b[self._batch_size] = done_exp
                self._cpu_last_jax_done = done_exp
                steps_exp = self._get_cpu_jax_const_i32(self._step_idx)
                t0 = max(0, min(self._init_steps - 1, self._cpu_t_len - 1))
                cur_t = t0 + self._step_idx
                ts_exp = self._get_cpu_jax_const_i32(cur_t)
                ws_exp = (
                    self._get_cpu_jax_const_i32(
                        max(0, min(cur_t - self._cpu_win_h + 1, self._cpu_t_len - self._cpu_win_h)),
                    )
                    if obs_m == 2
                    else None
                )
            else:
                if done_unchanged and self._cpu_last_jax_done is not None:
                    done_exp = self._cpu_last_jax_done
                else:
                    done_exp = wrap_fn(done_np)
                    self._cpu_last_jax_done = done_exp
                steps_exp = wrap_fn(steps_np)
                ts_exp = wrap_fn(ts_np)
                ws_exp = (steps_exp if ws_eq_steps else wrap_fn(ws_np)) if obs_m == 2 and ws_np is not None else None

            obs_exp = wrap_fn(obs_np) if (obs_m == 1 and obs_np is not None) else None
            win_exp = None
            if obs_m == 2:
                assert wv_np is not None and wm_np is not None and ws_exp is not None
                win_exp = StateWindow(
                    hist_vals=wrap_fn(wv_np),
                    hist_valid=wrap_fn(wm_np),
                    win_start=ws_exp,
                    timestep=ts_exp,
                )
            return StepBatch(
                obs=obs_exp,
                state_window=win_exp,
                done=done_exp,
                steps=steps_exp,
                timestep=ts_exp,
                batch_size=self._batch_size,
                step_index=self._step_idx,
            )

        return self._export_step_batch(
            obs_np, wv_np, wm_np, ws_np, done_np, steps_np, ts_np, export_fn=_export_cpu_leaf,
        )

    def _try_reset_cpu(
        self,
        sc: wm_datatypes.SimulatorState,
        obs_mode_int: int,
        eff_win: int,
        *,
        squeeze_axis1: bool = False,
        expand_axis0: bool = False,
    ) -> StepBatch | None:
        cpu_spec = _resolve_ext_cpu_spec(
            self._single_env, sc, squeeze_axis1=squeeze_axis1, expand_axis0=expand_axis0,
        )
        if cpu_spec is None:
            return None
        b_dim, n_obj, t_len, p_rg, m_paths, l_pts, n_tl = _extract_dims(
            sc, squeeze_axis1=squeeze_axis1, expand_axis0=expand_axis0,
        )

        obs_attrs: dict[str, Any] | None = None
        if obs_mode_int == 1:
            obs_wrapper = _find_obs_wrapper_from_env(self._single_env)
            if obs_wrapper is None:
                return None
            obs_attrs = pack_vec_obs_cuda_attrs(
                obs_wrapper,
                n_obj=n_obj,
                max_past_steps=cpu_spec.init_steps,
                p_rg=p_rg,
                l_pts=l_pts,
                n_tl=n_tl,
            )
            if obs_attrs is None:
                return None
        ext = _cpuk.get_ext()
        if ext is None:
            return None
        if self._cpu_sess is None:
            self._cpu_sess = ext.VmaxCpuSession()

        def _v(arr: Any, dt: Any) -> np.ndarray:
            return _cpu_contig_np(arr, dt, squeeze_axis1=squeeze_axis1, expand_axis0=expand_axis0)

        lt, rg, sp, tl = sc.log_trajectory, sc.roadgraph_points, sc.sdc_paths, sc.log_traffic_light
        sp_onr_np = _v(sp.on_route, np.bool_)
        if sp_onr_np.ndim == 3 and sp_onr_np.shape[2] == 1:
            sp_onr_np = sp_onr_np.reshape((b_dim, m_paths))

        log_seq = (
            _v(lt.x, np.float32), _v(lt.y, np.float32), _v(lt.z, np.float32),
            _v(lt.vel_x, np.float32), _v(lt.vel_y, np.float32), _v(lt.yaw, np.float32),
            _v(lt.length, np.float32), _v(lt.width, np.float32), _v(lt.valid, np.bool_),
        )
        is_sdc_np = _v(sc.object_metadata.is_sdc, np.bool_)
        obj_types_np = _v(sc.object_metadata.object_types, np.int32)
        rg_seq = (
            _v(rg.x, np.float32), _v(rg.y, np.float32), _v(rg.z, np.float32),
            _v(rg.dir_x, np.float32), _v(rg.dir_y, np.float32),
            _v(rg.ids, np.int32), _v(rg.types, np.int32), _v(rg.valid, np.bool_),
        )
        sp_seq = (
            _v(sp.x, np.float32), _v(sp.y, np.float32), _v(sp.arc_length, np.float32),
            _v(sp.ids, np.int32), _v(sp.valid, np.bool_), sp_onr_np,
        )
        tl_seq = (
            _v(tl.x, np.float32), _v(tl.y, np.float32),
            _v(tl.state, np.int32), _v(tl.lane_ids, np.int32), _v(tl.valid, np.bool_),
        )

        self._cpu_obs_mode_int = obs_mode_int
        self._cpu_obs_dim = int(obs_attrs["obs_dim"]) if obs_mode_int == 1 and obs_attrs is not None else 0
        self._cpu_win_n = n_obj
        self._cpu_win_h = eff_win
        self._cpu_t_len = t_len
        self._prepare_cpu_step_layout()

        views = self._alloc_cpu_step_views()
        ok = self._cpu_sess.reset(
            log_seq, is_sdc_np, obj_types_np, rg_seq, sp_seq, tl_seq,
            b_dim, n_obj, t_len, p_rg, m_paths, l_pts, n_tl,
            cpu_spec.init_steps, cpu_spec.num_steps, cpu_spec.dynamics_mode,
            obs_mode_int, eff_win, cpu_spec.term_mask,
            1 if cpu_spec.normalize_actions else 0,
            1 if cpu_spec.allow_injection else 0,
            1 if cpu_spec.math_exact else 0,
            float(cpu_spec.dt), float(cpu_spec.max_accel), float(cpu_spec.max_steering),
            _obs_attrs_to_cpu_tuple(obs_attrs),
            views,
        )
        if not ok:
            self._cpu_pinned_refs = ()
            self._cpu_active = False
            return None

        self._cpu_pinned_refs = (log_seq, is_sdc_np, obj_types_np, rg_seq, sp_seq, tl_seq)
        self._cpu_spec = cpu_spec
        self._cpu_active = True
        self._cpu_last_all_done = False
        self._cpu_last_jax_done = None
        self._backend = "jax_fallback"
        self._cuda_spec = None
        self._cuda_static_args = None
        self._cuda_state_bufs = None
        self._cuda_meta_view = None
        self._fb_tr = None
        self._init_steps = cpu_spec.init_steps
        self._num_steps = cpu_spec.num_steps
        self._action_dim = cpu_spec.action_dim
        self._target_device = _cpuk.get_cpu_dlpack_device()
        self._target_hw_id = None
        self._active = True
        return self._build_step_batch_cpu(views, status_flags=1)

    def _get_cuda_step_jit(
        self,
        spec: _ExtCudaSpec,
        obs_mode_int: int,
        eff_win: int,
        obs_attrs: dict[str, Any] | None,
        *,
        squeeze_axis1: bool = False,
        expand_axis0: bool = False,
    ) -> Any:
        attrs_key = _attrs_key_from_dict(obs_attrs)
        alias_outputs = self._donate_outputs and (self._framework != "torch")
        pack_meta = self._framework == "torch"
        cache_key = (
            spec, obs_mode_int, eff_win, attrs_key, alias_outputs,
            pack_meta, squeeze_axis1, expand_axis0,
        )
        fn = self._cuda_step_cache.get(cache_key)
        if fn is None:
            fn = _get_cuda_step_jit_cached(*cache_key)
            self._cuda_step_cache[cache_key] = fn
        return fn

    def _try_reset_cuda(
        self,
        scenarios: wm_datatypes.SimulatorState,
        obs_mode_int: int,
        eff_win: int,
        *,
        squeeze_axis1: bool,
        expand_axis0: bool,
    ) -> StepBatch | None:
        cuda_spec = _resolve_ext_cuda_spec(
            self._single_env, scenarios, squeeze_axis1=squeeze_axis1, expand_axis0=expand_axis0,
        )
        if cuda_spec is None:
            return None
        dims = _extract_dims(scenarios, squeeze_axis1=squeeze_axis1, expand_axis0=expand_axis0)
        obs_attrs: dict[str, Any] | None = None
        if obs_mode_int == 1:
            obs_wrapper = _find_obs_wrapper_from_env(self._single_env)
            if obs_wrapper is None:
                return None
            obs_attrs = pack_vec_obs_cuda_attrs(
                obs_wrapper,
                n_obj=dims[1],
                max_past_steps=cuda_spec.init_steps,
                p_rg=dims[3],
                l_pts=dims[5],
                n_tl=dims[6],
            )
            if obs_attrs is None:
                return None

        self._static_scenario = None if (squeeze_axis1 or expand_axis0) else scenarios
        self._raw_scenario_unsqueezed = scenarios if (squeeze_axis1 or expand_axis0) else None
        self._backend = "cuda_ext"
        self._cuda_spec = cuda_spec
        self._cuda_obs_attrs = obs_attrs
        self._init_steps = cuda_spec.init_steps
        self._num_steps = cuda_spec.num_steps
        self._action_dim = cuda_spec.action_dim

        static30 = _extract_static30(scenarios)
        attrs_key = _attrs_key_from_dict(obs_attrs)
        pack_meta = self._framework == "torch"
        init_fn = _get_cuda_init_jit_cached(
            cuda_spec.init_steps, cuda_spec.num_steps, obs_mode_int, eff_win,
            attrs_key, pack_meta, squeeze_axis1, expand_axis0,
        )
        grid_pack, state_bufs, meta_view = init_fn(*static30)
        # static_args for step drops rg.z (index 13 in static30).
        self._cuda_static_args = (*static30[:13], *static30[14:], grid_pack)
        self._cuda_state_bufs = state_bufs
        self._cuda_meta_view = meta_view
        self._cache_target_device(state_bufs[0])
        self._active_cuda_step_fn = self._get_cuda_step_jit(
            cuda_spec, obs_mode_int, eff_win, obs_attrs,
            squeeze_axis1=squeeze_axis1, expand_axis0=expand_axis0,
        )
        self._step_scalars = self._get_step_scalars(cuda_spec.num_steps)
        self._fb_tr = None
        self._active = True
        init_batch = self._build_step_batch_cuda()
        if self._framework == "torch":
            self._try_activate_direct_torch(cuda_spec, obs_mode_int, eff_win, obs_attrs, dims, init_batch)
        elif self._framework == "numpy":
            self._try_activate_direct_host(cuda_spec, obs_mode_int, eff_win, obs_attrs, dims, init_batch)
        return init_batch

    def reset(
        self,
        scenarios: wm_datatypes.SimulatorState,
        rng_key: jax.Array | None = None,
    ) -> StepBatch:
        """Initialize a new batch of scenarios and return initial observations / state windows."""
        self._clear_direct_state()
        if self._cpu_active:
            if self._cpu_sess is not None:
                self._cpu_sess.close()
            self._cpu_active = False
            self._cpu_pinned_refs = ()
        shape = scenarios.shape
        squeeze_axis1 = len(shape) == 2 and shape[1] == 1
        expand_axis0 = len(shape) == 0
        if not (squeeze_axis1 or expand_axis0 or len(shape) == 1):
            raise ValueError(f"Expected scenarios with shape (B,), (B, 1), or (), got {shape!r}.")
        batch_size = 1 if expand_axis0 else int(shape[0])
        t_len = int(scenarios.log_trajectory.x.shape[-1])
        eff_win = min(self._window_steps, t_len)
        self._batch_size = batch_size
        self._step_idx = 0
        obs_mode_int = {"none": 0, "vec": 1, "state_window": 2}[self._obs_mode]

        # Zero-copy native CPU path: avoids copying 300+ MiB via scenarios[:, 0]!
        if _cpuk.is_available():
            self._static_scenario = None if (squeeze_axis1 or expand_axis0) else scenarios
            self._raw_scenario_unsqueezed = scenarios if (squeeze_axis1 or expand_axis0) else None
            cpu_batch = self._try_reset_cpu(
                scenarios, obs_mode_int, eff_win,
                squeeze_axis1=squeeze_axis1, expand_axis0=expand_axis0,
            )
            if cpu_batch is not None:
                return cpu_batch

        # Zero-copy CUDA path: avoids 50-array _squeeze_jit copy on (B, 1, ...) batches!
        cuda_batch = self._try_reset_cuda(
            scenarios, obs_mode_int, eff_win,
            squeeze_axis1=squeeze_axis1, expand_axis0=expand_axis0,
        )
        if cuda_batch is not None:
            return cuda_batch

        # Transparent fallback path (CPU / math_exact / custom wrappers / custom dynamics)
        sc = _squeeze_scenarios(scenarios)
        self._static_scenario = sc
        self._raw_scenario_unsqueezed = None
        self._backend = "jax_fallback"
        self._cuda_spec = None
        self._cuda_static_args = None
        self._cuda_state_bufs = None
        self._cuda_meta_view = None
        self._ensure_fallback_fns(eff_win)
        if isinstance(rng_key, _LazyRngKey):
            rng_key = rng_key.next_key()
        elif rng_key is None:
            rng_key = jax.random.PRNGKey(0)
        reset_keys = jax.random.split(rng_key, batch_size)
        with _mode.precision_mode(_mode.get_precision_mode(self._precision_mode)):
            tr, ep_metrics, done, steps, wv, wm, ws = self._fb_reset_fn(sc, reset_keys)
        self._fb_tr = tr
        self._fb_ep_metrics = ep_metrics
        self._fb_done = done
        self._fb_steps = steps
        self._cache_target_device(done)
        first_ep = next(iter(ep_metrics.values()), None)
        buf_len = int(first_ep.shape[1]) if first_ep is not None else max(1, t_len - self._fb_cfg_init_steps)
        if self._fb_has_noisy_init:
            ts_np, done_np = jax.device_get((tr.state.timestep, done))
            ts_arr = np.asarray(ts_np)
            done_arr = np.asarray(done_np, dtype=np.bool_)
            active_ts = ts_arr[~done_arr]
            if active_ts.size > 0:
                min_ts = int(np.min(active_ts))
                self._num_steps = max(1, min(buf_len, (t_len - 1) - min_ts))
                self._init_steps = min_ts + 1
            else:
                self._num_steps = 1
                self._init_steps = max(1, t_len - 1)
        else:
            self._num_steps = buf_len
            self._init_steps = t_len - self._num_steps
        self._step_scalars = self._get_step_scalars(self._num_steps)
        try:
            act_shape = self._brax_env.action_spec().data.shape
            self._action_dim = int(act_shape[-1])
        except Exception:
            self._action_dim = None
        self._active = True
        obs_arr = tr.observation if self._obs_mode == "vec" else jnp.zeros((batch_size, 1), dtype=jnp.float32)
        return self._build_step_batch_fallback(obs_arr, wv, wm, ws, done, steps, tr.state.timestep)

    def step(self, actions: Any) -> StepBatch:
        """Advance active scenarios by one timestep and return updated observations / windows."""
        if not self._active:
            raise RuntimeError("Session is not active; call reset() before step().")
        if self._step_idx >= self._num_steps:
            raise RuntimeError(
                f"Episode horizon reached ({self._num_steps} steps); call finalize() or reset() for a new batch.",
            )

        if self._direct_active:
            return self._step_direct_torch(actions)

        if self._direct_host_active:
            return self._step_direct_host(actions)

        if self._cpu_active:
            assert self._cpu_sess is not None
            if (
                isinstance(actions, np.ndarray)
                and actions.dtype == np.float32
                and actions.ndim == 2
                and actions.shape[0] == self._batch_size
                and (self._action_dim is None or actions.shape[1] == self._action_dim)
                and actions.flags.c_contiguous
            ):
                act_buf: Any = actions
            elif (
                isinstance(actions, jax.Array)
                and actions.dtype == jnp.float32
                and actions.ndim == 2
                and actions.shape[0] == self._batch_size
                and (self._action_dim is None or actions.shape[1] == self._action_dim)
            ):
                act_buf = memoryview(actions)
                if not act_buf.c_contiguous:
                    act_buf = _import_actions_cpu_np(actions, self._batch_size, self._action_dim)
            else:
                act_buf = _import_actions_cpu_np(actions, self._batch_size, self._action_dim)
            views = self._alloc_cpu_step_views()
            status_flags = int(self._cpu_sess.step(act_buf, views) or 0)
            self._cpu_last_all_done = bool(status_flags & 4)
            self._step_idx += 1
            return self._build_step_batch_cpu(views, status_flags=status_flags)

        act_jax = _import_actions(
            actions,
            self._batch_size,
            self._action_dim,
            target_device=self._target_device,
            target_hw_id=self._target_hw_id,
        )
        step_s = self._step_scalars[self._step_idx]

        if self._backend == "cuda_ext":
            assert self._active_cuda_step_fn is not None
            assert self._cuda_state_bufs is not None
            assert self._cuda_static_args is not None
            self._cuda_state_bufs, self._cuda_meta_view = self._active_cuda_step_fn(
                *self._cuda_state_bufs, act_jax, step_s, self._cuda_static_args,
            )
            self._step_idx += 1
            return self._build_step_batch_cuda()

        assert self._fb_tr is not None
        assert self._fb_ep_metrics is not None
        assert self._fb_done is not None
        assert self._fb_steps is not None
        with _mode.precision_mode(_mode.get_precision_mode(self._precision_mode)):
            tr_out, n_ep, n_done, n_steps, obs_ret, wv, wm, ws, n_ts = self._fb_step_fn(
                self._fb_tr, self._fb_ep_metrics, self._fb_done, self._fb_steps, act_jax, step_s,
            )
        self._fb_tr = tr_out
        self._fb_ep_metrics = n_ep
        self._fb_done = n_done
        self._fb_steps = n_steps
        self._step_idx += 1
        return self._build_step_batch_fallback(obs_ret, wv, wm, ws, n_done, n_steps, n_ts)

    def all_done(self) -> bool:
        """Return True iff every scenario in the current batch has terminated (syncs 1 bool)."""
        if not self._active:
            return True
        if self._cpu_active:
            return self._cpu_last_all_done
        if self._direct_host_active:
            return bool(np.all(self._host_last_done_np)) if self._host_last_done_np is not None else True
        if self._direct_active:
            torch_mod = self._direct_torch_mod
            cur_stream = int(torch_mod.cuda.current_stream(self._direct_torch_dev).cuda_stream)
            if self._direct_dirty and cur_stream != self._direct_last_stream:
                self._sync_direct_stream()
            return bool(self._direct_prev_done.all().item())
        if self._backend == "cuda_ext":
            assert self._cuda_state_bufs is not None
            return bool(jax.device_get(jnp.all(self._cuda_state_bufs[5])))
        assert self._fb_done is not None
        return bool(jax.device_get(jnp.all(self._fb_done)))

    def _try_finalize_reduced(self) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]] | None:
        """Fast direct-CUDA episode metric reduction on active stream (0 JIT compile, 1 tiny DMA)."""
        if not (self._direct_active or self._direct_host_active):
            return None
        if self._cuda_spec is None or self._cuda_state_bufs is None or self._direct_lib is None:
            return None
        reduce_fn = getattr(self._direct_lib, "VmaxDirectReduceEpisodeMetrics", None)
        if reduce_fn is None or self._target_hw_id is None:
            return None
        metric_keys = self._cuda_spec.metric_keys
        if not metric_keys or not all(k in _ALL14_REDUCED_SLICES for k in metric_keys):
            return None
        ep_ptr = _cuda_ptr(self._cuda_state_bufs[9])
        if ep_ptr is None:
            return None

        b_dim = self._batch_size
        s_len = self._num_steps
        if self._direct_active:
            assert self._direct_torch_mod is not None and self._direct_prev_steps is not None
            cur_stream = int(self._direct_torch_mod.cuda.current_stream(self._direct_torch_dev).cuda_stream)
            if self._direct_dirty and cur_stream != self._direct_last_stream:
                self._sync_direct_stream()
            stream_ptr = cur_stream
            steps_dev_ptr = int(self._direct_prev_steps.data_ptr())
        else:
            stream_ptr = self._host_stream
            steps_dev_ptr = self._host_in_ptrs[5]

        red_bytes = 18 * b_dim * 4
        red_dev = self._ensure_host_dev_buf("_host_red_dev", "_host_red_dev_cap", "_host_red_dev_dev", red_bytes)
        steps_off = 0
        red_off = (b_dim * 4 + 63) & ~63
        host_slab = _acquire_pinned_or_empty(red_off + red_bytes)
        steps_host = np.ndarray((b_dim,), dtype=np.int32, buffer=host_slab, offset=steps_off)
        red_host = np.ndarray((18, b_dim), dtype=np.float32, buffer=host_slab, offset=red_off)

        err = int(
            reduce_fn(
                int(self._target_hw_id),
                ctypes.c_void_p(stream_ptr),
                ctypes.c_void_p(ep_ptr),
                ctypes.c_void_p(steps_dev_ptr),
                ctypes.c_void_p(red_dev),
                ctypes.c_void_p(int(steps_host.ctypes.data)),
                ctypes.c_void_p(int(red_host.ctypes.data)),
                int(b_dim),
                int(s_len),
            ),
        )
        if err != 0:
            raise RuntimeError(f"VmaxDirectReduceEpisodeMetrics failed with CUDA error {err}.")
        if self._direct_active:
            self._direct_dirty = False
            self._direct_last_act = None

        if not (bool(np.all(steps_host > 0)) and int(np.max(steps_host)) <= s_len):
            return None
        row_indices = [r for k in metric_keys for r in _ALL14_REDUCED_SLICES[k]]
        return steps_host.copy(), red_host[row_indices].copy(), metric_keys

    def finalize(self) -> tuple[dict[str, jax.Array], jax.Array]:
        """Return ``(episode_metrics, steps_done)`` compatible with ``append_episode_metrics``."""
        if not self._active:
            raise RuntimeError("Session is not active; call reset() first.")
        if self._cpu_active:
            assert self._cpu_sess is not None
            assert self._cpu_spec is not None
            m_specs: list[tuple[tuple[int, ...], Any] | None] = [None] * 14
            for k in self._cpu_spec.metric_keys:
                m_specs[_ce._ALL14_KEY_TO_IDX[k]] = ((self._batch_size, self._num_steps), np.float32)
            all_views = _cpuk.alloc_aligned_views([*m_specs, ((self._batch_size,), np.int32)])
            m_views = all_views[:14]
            st_np = all_views[14]
            assert st_np is not None
            self._cpu_sess.finalize(m_views, st_np)
            ep_out: dict[str, jax.Array] = {}
            for k in self._cpu_spec.metric_keys:
                mv = m_views[_ce._ALL14_KEY_TO_IDX[k]]
                assert mv is not None
                ep_out[k] = _cpuk.wrap_cpu_jax(mv)
            st_out = _cpuk.wrap_cpu_jax(st_np[:, np.newaxis])
            return ep_out, st_out
        mid_episode = self._step_idx < self._num_steps
        if self._backend == "cuda_ext":
            assert self._cuda_spec is not None
            assert self._cuda_state_bufs is not None
            if self._direct_active:
                self._sync_direct_stream()
                steps_np = self._direct_prev_steps.detach().cpu().numpy()
                steps_jax = jax.device_put(np.ascontiguousarray(steps_np, dtype=np.int32), self._target_device)
                ep_out, st_out = _unpack_finalize_cuda(
                    self._cuda_state_bufs[9], steps_jax, self._cuda_spec.metric_keys, mid_episode,
                )
                if mid_episode:
                    jax.block_until_ready((ep_out, st_out))
                return ep_out, st_out
            if self._direct_host_active:
                assert self._host_last_steps_np is not None
                steps_jax = jax.device_put(
                    np.ascontiguousarray(self._host_last_steps_np, dtype=np.int32),
                    self._target_device,
                )
                ep_out, st_out = _unpack_finalize_cuda(
                    self._cuda_state_bufs[9], steps_jax, self._cuda_spec.metric_keys, mid_episode,
                )
                if mid_episode:
                    jax.block_until_ready((ep_out, st_out))
                return ep_out, st_out
            return _unpack_finalize_cuda(
                self._cuda_state_bufs[9], self._cuda_state_bufs[6], self._cuda_spec.metric_keys, mid_episode,
            )
        assert self._fb_ep_metrics is not None
        assert self._fb_steps is not None
        ep_out = jax.tree.map(jnp.copy, self._fb_ep_metrics) if mid_episode else self._fb_ep_metrics
        steps_out = jnp.copy(self._fb_steps) if mid_episode else self._fb_steps
        return ep_out, steps_out[:, jnp.newaxis]


_SCAN_RUNNER_CACHE: dict[int, tuple[Any, dict[tuple[Any, ...], Any]]] = {}
_SCAN_RUNNER_MAX_POLICIES = 8


def _make_jax_scan_episode_runner(
    policy_fn: Callable[..., Any],
    spec: _ExtCudaSpec,
    obs_mode_int: int,
    eff_win: int,
    obs_attrs: dict[str, Any] | None,
    horizon: int,
    squeeze_axis1: bool,
    expand_axis0: bool,
    *,
    policy_wref: Any = None,
):
    """Builds a whole-episode fused ``jax.lax.scan`` CUDA runner for pure JAX policies."""
    build_other = obs_mode_int == 1
    t0 = jnp.int32(int(spec.init_steps) - 1)
    act_dim = int(spec.action_dim)
    # Keep only a weakref to policy_fn inside the JIT closure when cached so GC
    # can collect policy_fn and trigger cache eviction with zero VRAM retention.
    strong_fn = None if policy_wref is not None else policy_fn

    @jax.jit
    def _run_episode(static30: tuple[jax.Array, ...]):
        if squeeze_axis1 or expand_axis0:
            s = tuple(
                _zero_copy_norm_leaf(a, squeeze_axis1, expand_axis0) if i != 24 else a
                for i, a in enumerate(static30)
            )
        else:
            s = static30
        (
            lx, ly, lz, lvx, lvy, lyaw, ll, lw, lv,
            is_sdc, obj_types,
            rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
            sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_onr,
            tl_x, tl_y, tl_state, tl_ids, tl_valid,
        ) = s
        b_dim = lx.shape[0]
        sp_onr_2d = sp_onr.reshape((b_dim, sp_x.shape[1]))
        grid_pack = _ck.rg_grid_build_cuda(
            lx, ly, lvx, lvy, is_sdc,
            rg_x, rg_y, rg_z, rg_dx, rg_dy, rg_types, rg_valid,
            sp_x, sp_y, sp_arc, sp_valid, sp_onr_2d,
            init_steps=spec.init_steps,
            build_other=build_other,
        )
        (
            g_xyzi, _, cell_offs, _, occ_bits, grid_origin, sdc_info,
            _, exp_cum, _, _, sp_last_valid, sp_chunk_bbox,
        ) = grid_pack
        sdc_buf, obs_buf, win_vals, win_valid, win_start, prog_max, prev_rl = _ck.ext_init_cuda(
            lx, ly, lvx, lvy, lyaw, ll, lw, lv, obj_types,
            rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
            sp_x, sp_y, sp_ids, sp_valid, sp_onr_2d,
            tl_x, tl_y, tl_state, tl_ids, tl_valid,
            g_xyzi, cell_offs, occ_bits, grid_origin, sdc_info, exp_cum, sp_last_valid, sp_chunk_bbox,
            init_steps=spec.init_steps,
            obs_mode=obs_mode_int,
            win_steps=eff_win,
            obs_attrs=obs_attrs,
        )
        init_carry = (
            sdc_buf, obs_buf, win_vals, win_valid, win_start,
            jnp.zeros((b_dim,), dtype=jnp.bool_),
            jnp.zeros((b_dim,), dtype=jnp.int32),
            prog_max, prev_rl,
            jnp.full((14, b_dim, spec.num_steps), -2.0, dtype=jnp.float32),
        )

        def _body(carry, step_s):
            (
                c_sdc, c_obs, c_wv, c_wm, c_ws, c_done, c_steps, c_pmax, c_prl, c_ep,
            ) = carry
            ts_buf = t0 + c_steps
            win_obj = (
                StateWindow(hist_vals=c_wv, hist_valid=c_wm, win_start=c_ws, timestep=ts_buf)
                if obs_mode_int == 2
                else None
            )
            batch = StepBatch(
                obs=c_obs if obs_mode_int == 1 else None,
                state_window=win_obj,
                done=c_done,
                steps=c_steps,
                timestep=ts_buf,
                batch_size=int(b_dim),
                step_index=step_s,
            )
            fn = strong_fn if strong_fn is not None else policy_wref()
            if fn is None:
                raise RuntimeError("Cached policy_fn was garbage collected.")
            act = jnp.asarray(fn(batch), dtype=jnp.float32)
            if act.ndim == 3 and act.shape[1] == 1:
                act = act[:, 0, :]
            if act.ndim != 2 or act.shape[0] != b_dim or act.shape[1] != act_dim:
                raise ValueError(f"Expected actions of shape {(b_dim, act_dim)}, got {act.shape}.")
            nxt_carry = _ck.ext_step_cuda(
                c_sdc, c_obs, c_wv, c_wm, c_ws, c_done, c_steps, c_pmax, c_prl, c_ep,
                act, step_s,
                lx, ly, lz, lvx, lvy, lyaw, ll, lw, lv,
                is_sdc, obj_types,
                rg_x, rg_y, rg_dx, rg_dy, rg_ids, rg_types, rg_valid,
                sp_x, sp_y, sp_arc, sp_ids, sp_valid, sp_onr_2d,
                tl_x, tl_y, tl_state, tl_ids, tl_valid,
                grid_pack,
                init_steps=spec.init_steps,
                num_steps=spec.num_steps,
                dynamics_mode=spec.dynamics_mode,
                obs_mode=obs_mode_int,
                win_steps=eff_win,
                dt=spec.dt,
                max_accel=spec.max_accel,
                max_steering=spec.max_steering,
                normalize_actions=spec.normalize_actions,
                allow_injection=spec.allow_injection,
                term_mask=spec.term_mask,
                obs_attrs=obs_attrs,
                alias_outputs=True,
            )
            return nxt_carry, None

        final_carry, _ = jax.lax.scan(_body, init_carry, jnp.arange(horizon, dtype=jnp.int32))
        ep_stack, steps_1d = final_carry[9], final_carry[6]
        return _ce._unpack_ep_metrics(ep_stack, spec.metric_keys), steps_1d[:, jnp.newaxis]

    return _run_episode


def _get_jax_scan_runner_cached(
    policy_fn: Callable[..., Any],
    skey: tuple[Any, ...],
    spec: _ExtCudaSpec,
    obs_mode_int: int,
    eff_win: int,
    obs_attrs: dict[str, Any] | None,
    horizon: int,
    squeeze_axis1: bool,
    expand_axis0: bool,
    local_cache: dict[tuple[Any, ...], Any],
):
    """Returns a cached scan runner with automatic weakref eviction on policy GC."""
    runner = local_cache.get(skey)
    if runner is not None:
        return runner
    pid = id(policy_fn)
    entry = _SCAN_RUNNER_CACHE.get(pid)
    if entry is not None:
        wref, by_skey = entry
        if wref() is policy_fn:
            runner = by_skey.get(skey)
            if runner is not None:
                local_cache[skey] = runner
                return runner
        else:
            _SCAN_RUNNER_CACHE.pop(pid, None)
            entry = None
    try:
        if entry is None:
            def _evict(_ref: Any, _pid: int = pid) -> None:
                if _SCAN_RUNNER_CACHE.get(_pid, (None,))[0] is _ref:
                    _SCAN_RUNNER_CACHE.pop(_pid, None)

            wref = weakref.ref(policy_fn, _evict)
            by_skey: dict[tuple[Any, ...], Any] = {}
            if len(_SCAN_RUNNER_CACHE) >= _SCAN_RUNNER_MAX_POLICIES:
                _SCAN_RUNNER_CACHE.pop(next(iter(_SCAN_RUNNER_CACHE)))
            _SCAN_RUNNER_CACHE[pid] = (wref, by_skey)
        else:
            wref, by_skey = entry
        runner = _make_jax_scan_episode_runner(
            policy_fn, spec, obs_mode_int, eff_win, obs_attrs, horizon, squeeze_axis1, expand_axis0,
            policy_wref=wref,
        )
        if len(by_skey) >= 16:
            by_skey.pop(next(iter(by_skey)))
        by_skey[skey] = runner
    except TypeError:
        runner = _make_jax_scan_episode_runner(
            policy_fn, spec, obs_mode_int, eff_win, obs_attrs, horizon, squeeze_axis1, expand_axis0,
        )
    local_cache[skey] = runner
    return runner


def recommend_external_eval_config(
    *,
    max_num_objects: int = 128,
    include_sdc_paths: bool = True,
    batch_size: int | str = _hardware.AUTO,
    num_workers: int | str = _hardware.AUTO,
    prefetch_size: int | str = _hardware.AUTO,
    backend: str | None = _hardware.AUTO,
    num_scenarios: int | None = None,
) -> _hardware.VMaxRuntimeConfig:
    """Return conservative hardware-adaptive defaults for external / custom-model evaluation.

    Automatically selects GPU when available (falling back to CPU when no GPU is
    detected), reserves VRAM headroom for the user's external model (e.g. PyTorch),
    and honors any explicit manual overrides.
    """
    return _hardware.recommend_vmax_runtime_config(
        backend=backend,
        workload="eval",
        policy_type="external",
        max_num_objects=max_num_objects,
        include_sdc_paths=include_sdc_paths,
        num_scenarios=num_scenarios,
        eval_batch_size=batch_size,
        num_workers=num_workers,
        prefetch_size=prefetch_size,
    )


def _try_run_jax_scan_batch(
    policy_fn: Callable[..., Any],
    single_env: Any,
    scenarios: wm_datatypes.SimulatorState,
    obs_mode_int: int,
    window_steps: int,
    max_steps: int | None,
    scan_runners: dict[tuple[Any, ...], Any],
) -> tuple[bool, tuple[dict[str, jax.Array], jax.Array] | None]:
    """Attempts whole-episode fused CUDA scan for one batch; returns ``(keep_trying, result)``."""
    shape = scenarios.shape
    sq1 = len(shape) == 2 and shape[1] == 1
    ex0 = len(shape) == 0
    if not (sq1 or ex0 or len(shape) == 1):
        return True, None
    cuda_spec = _resolve_ext_cuda_spec(single_env, scenarios, squeeze_axis1=sq1, expand_axis0=ex0)
    if cuda_spec is None:
        return True, None
    dims = _extract_dims(scenarios, squeeze_axis1=sq1, expand_axis0=ex0)
    obs_attrs = None
    if obs_mode_int == 1:
        obs_wrapper = _find_obs_wrapper_from_env(single_env)
        if obs_wrapper is None:
            return True, None
        obs_attrs = pack_vec_obs_cuda_attrs(
            obs_wrapper,
            n_obj=dims[1],
            max_past_steps=cuda_spec.init_steps,
            p_rg=dims[3],
            l_pts=dims[5],
            n_tl=dims[6],
        )
        if obs_attrs is None:
            return True, None
    eff_win = min(int(window_steps), dims[2])
    horizon = cuda_spec.num_steps if max_steps is None else min(cuda_spec.num_steps, int(max_steps))
    skey = (
        cuda_spec, obs_mode_int, eff_win, _attrs_key_from_dict(obs_attrs), horizon, sq1, ex0,
    )
    runner = _get_jax_scan_runner_cached(
        policy_fn, skey, cuda_spec, obs_mode_int, eff_win, obs_attrs,
        horizon, sq1, ex0, scan_runners,
    )
    try:
        return True, runner(_extract_static30(scenarios))
    except (
        TypeError, ValueError, RuntimeError,
        jax.errors.JAXTypeError,
        jax.errors.ConcretizationTypeError,
        jax.errors.TracerArrayConversionError,
    ):
        scan_runners.clear()
        _SCAN_RUNNER_CACHE.pop(id(policy_fn), None)
        return False, None


def _unpack_eval_item(raw_item: Any) -> tuple[Any, int]:
    if isinstance(raw_item, tuple):
        return raw_item[0], int(raw_item[1])
    return raw_item, int(raw_item.shape[0]) if getattr(raw_item, "shape", ()) else 1


def _flush_pending_metrics(
    pending: tuple[dict[str, jax.Array], jax.Array, int] | None,
    eval_metrics: dict[str, list[Any]],
    term_keys: list[str],
    pbar: Any,
) -> dict[str, list[Any]]:
    if pending is None:
        return eval_metrics
    prev_ep, prev_steps, prev_valid = pending
    updated = append_episode_metrics(prev_steps, eval_metrics, prev_ep, term_keys, prev_valid)
    if pbar is not None:
        pbar.update(prev_valid)
    return updated


def _rollout_one_batch(
    session: BatchedEvalSession,
    policy_fn: Callable[..., Any],
    scenarios: wm_datatypes.SimulatorState,
    lazy_rng: _LazyRngKey,
    *,
    max_steps: int | None,
    pass_session: bool,
    check_done_every: int,
) -> tuple[tuple[np.ndarray, np.ndarray, tuple[str, ...]] | None, tuple[dict[str, jax.Array], jax.Array] | None]:
    batch = session.reset(scenarios, rng_key=lazy_rng)  # type: ignore[arg-type]
    horizon = session.num_steps if max_steps is None else min(session.num_steps, int(max_steps))
    for step_idx in range(horizon):
        actions = policy_fn(batch, session) if pass_session else policy_fn(batch)
        # Release reference to previous batch before donated step in JAX mode.
        batch = None  # type: ignore[assignment]
        batch = session.step(actions)
        if check_done_every > 0 and ((step_idx + 1) % check_done_every == 0) and session.all_done():
            break
    reduced = session._try_finalize_reduced()
    if reduced is not None:
        return reduced, None
    return None, session.finalize()


def evaluate_policy(
    policy_fn: Callable[..., Any],
    env: Any,
    data_generator: Iterable[Any],
    *,
    obs_mode: ObsMode = "auto",
    window_steps: int = 11,
    framework: Framework = "jax",
    torch_device: Any = None,
    termination_keys: Sequence[str] | None = None,
    seed: int = 0,
    max_steps: int | None = None,
    check_done_every: int = 0,
    pass_session: bool = False,
    progress: bool = False,
    donate_outputs: bool = False,
    jit_scan: bool | Literal["auto"] = "auto",
) -> dict[str, list[Any]]:
    """Evaluate any custom policy (PyTorch, JAX, NumPy, ONNX) over a V-Max data generator.

    Args:
        policy_fn: Callable taking ``StepBatch`` (or ``(StepBatch, BatchedEvalSession)``
            when ``pass_session=True``) and returning actions of shape ``(B, A)``.
        env: V-Max evaluation environment (``VmapWrapper(BraxWrapper(...))`` or ``BraxWrapper``).
        data_generator: Iterable yielding batched ``SimulatorState`` or
            ``(SimulatorState, valid_count)`` pairs (from ``make_data_generator``).
        obs_mode: ``'auto'``, ``'vec'``, ``'state_window'``, or ``'none'``.
        window_steps: History length ``H`` when ``obs_mode='state_window'``.
        framework: Array interop format (``'jax'``, ``'torch'`` via DLPack, or ``'numpy'``).
        torch_device: Optional target ``torch.device`` when ``framework='torch'``.
        termination_keys: Optional override for episode termination keys.
        seed: Base RNG seed for resets.
        max_steps: Optional cap on rollout steps per episode (defaults to full horizon).
        check_done_every: If ``> 0``, check ``session.all_done()`` every ``k`` steps to
            exit early once all scenarios in a batch terminate (useful for heavy models).
        pass_session: If True, invoke ``policy_fn(step_batch, session)``.
        progress: If True, display a tqdm progress bar.
        donate_outputs: If True, donate per-step output buffers in JAX mode.
        jit_scan: Controls whole-episode ``jax.lax.scan`` fusion on CUDA GPU when
            ``framework='jax'`` (``'auto'`` enables automatically when ``policy_fn`` is
            ``@jax.jit``-wrapped; ``True`` attempts tracing any pure JAX callable with
            transparent fallback on trace error; ``False`` disables scan fusion).

    Returns:
        Aggregated per-episode metric dictionary identical to ``run_evaluation()``.
    """
    if max_steps is not None and int(max_steps) < 1:
        raise ValueError(f"max_steps must be >= 1 or None, got {max_steps}.")
    if jit_scan not in (True, False, "auto"):
        raise ValueError(f"jit_scan must be True, False, or 'auto', got {jit_scan!r}.")
    session = BatchedEvalSession(
        env,
        obs_mode=obs_mode,
        window_steps=window_steps,
        framework=framework,
        torch_device=torch_device,
        termination_keys=termination_keys,
        donate_outputs=donate_outputs,
    )
    term_keys = list(termination_keys) if termination_keys is not None else list(session.termination_keys)
    lazy_rng = _LazyRngKey(seed)
    eval_metrics: dict[str, list[Any]] = {"episode_length": [], "accuracy": []}
    pbar = tqdm(desc="Evaluating custom policy", unit=" scenario") if progress else None
    pending: tuple[dict[str, jax.Array], jax.Array, int] | None = None

    # Whole-episode jax.lax.scan fusion for pure JAX policies on CUDA GPU.
    want_scan = (
        framework == "jax"
        and not pass_session
        and check_done_every == 0
        and not _cpuk.is_available()
        and (jit_scan is True or (jit_scan == "auto" and _is_jax_jitted(policy_fn)))
    )
    scan_runners: dict[tuple[Any, ...], Any] = {}
    obs_mode_int = {"none": 0, "vec": 1, "state_window": 2}[session.obs_mode]

    try:
        for raw_item in data_generator:
            scenarios, valid_count = _unpack_eval_item(raw_item)
            if valid_count <= 0:
                continue

            if want_scan:
                want_scan, scan_res = _try_run_jax_scan_batch(
                    policy_fn, session._single_env, scenarios,
                    obs_mode_int, window_steps, max_steps, scan_runners,
                )
                if scan_res is not None:
                    eval_metrics = _flush_pending_metrics(pending, eval_metrics, term_keys, pbar)
                    pending = (scan_res[0], scan_res[1], valid_count)
                    continue

            reduced, finalized = _rollout_one_batch(
                session, policy_fn, scenarios, lazy_rng,
                max_steps=max_steps, pass_session=pass_session, check_done_every=check_done_every,
            )
            eval_metrics = _flush_pending_metrics(pending, eval_metrics, term_keys, pbar)
            pending = None
            if reduced is not None:
                eval_metrics = _finalize_gpu_reduced_metrics(
                    reduced[0], reduced[1], reduced[2], eval_metrics, term_keys, valid_count,
                )
                if pbar is not None:
                    pbar.update(valid_count)
            else:
                assert finalized is not None
                pending = (finalized[0], finalized[1], valid_count)

        eval_metrics = _flush_pending_metrics(pending, eval_metrics, term_keys, pbar)
    finally:
        session.close()
        if pbar is not None:
            pbar.close()
    return eval_metrics
