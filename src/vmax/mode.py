# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Unified dual-mode precision & opt-in compute dtype control for V-MaxFX.

Precision modes (``algo_exact`` vs ``math_exact``) synchronize directly with
``waymax.mode`` via ``register_fallback_env_var("VMAX_PRECISION_MODE")`` so
environment variables, context managers, and runtime setters always stay aligned
across both libraries without coupling V-Max logic into waymaxFX.

Compute dtype (``float32`` default, ``bfloat16`` / ``float16`` opt-in) is strictly orthogonal
to ``precision_mode`` so mixed-precision acceleration never pollutes ``algo_exact``
FP32 evaluation. ``mode_aware_jit`` and ``mode_aware_pmap`` isolate compiled XLA
executables across ``(precision_mode, compute_dtype)`` and support both free
functions and bound class methods.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import os
import weakref
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from waymax.mode import (
    PrecisionMode,
    get_precision_mode,
    is_math_exact,
    normalize_precision_mode,
    precision_mode,
    register_fallback_env_var,
    set_precision_mode,
)


if TYPE_CHECKING:
    import jax.numpy as jnp


# Register VMAX_PRECISION_MODE cleanly into waymax without coupling waymaxFX to V-Max.
register_fallback_env_var("VMAX_PRECISION_MODE")

_DTYPE_ENV_VAR = "VMAX_COMPUTE_DTYPE"

_DTYPE_CTX: contextvars.ContextVar[jnp.dtype | None] = contextvars.ContextVar(
    "vmax_compute_dtype",
    default=None,
)
_EXPLICIT_DEFAULT_DTYPE: jnp.dtype | None = None
_DEFAULT_FLOAT32_DTYPE: jnp.dtype | None = None


def _parse_dtype(dtype: Any) -> jnp.dtype:
    import jax.numpy as jnp

    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key in ("fp32", "float32", "f32"):
            return jnp.dtype(jnp.float32)
        if key in ("bf16", "bfloat16"):
            return jnp.dtype(jnp.bfloat16)
        if key in ("fp16", "float16", "f16"):
            return jnp.dtype(jnp.float16)
        raise ValueError(f"Unsupported compute dtype {dtype!r}; expected 'float32', 'bfloat16', or 'float16'.")
    dt = jnp.dtype(dtype)
    if dt not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16)):
        raise ValueError(f"Unsupported compute dtype {dt}; expected float32, bfloat16, or float16.")
    return dt


def get_compute_dtype() -> jnp.dtype:
    """Returns active neural-network compute dtype (default ``jnp.float32``)."""
    ctx_dt = _DTYPE_CTX.get()
    if ctx_dt is not None:
        return ctx_dt
    if _EXPLICIT_DEFAULT_DTYPE is not None:
        return _EXPLICIT_DEFAULT_DTYPE
    env_val = os.environ.get(_DTYPE_ENV_VAR)
    if env_val:
        return _parse_dtype(env_val)
    global _DEFAULT_FLOAT32_DTYPE
    if _DEFAULT_FLOAT32_DTYPE is None:
        import jax.numpy as jnp

        _DEFAULT_FLOAT32_DTYPE = jnp.dtype(jnp.float32)
    return _DEFAULT_FLOAT32_DTYPE


def set_compute_dtype(dtype: str | Any | None) -> jnp.dtype:
    """Sets process-level default opt-in compute dtype (``float32``, ``bfloat16``, or ``float16``)."""
    global _EXPLICIT_DEFAULT_DTYPE
    _EXPLICIT_DEFAULT_DTYPE = None if dtype is None else _parse_dtype(dtype)
    return get_compute_dtype()


@contextlib.contextmanager
def compute_dtype(dtype: str | Any) -> Iterator[jnp.dtype]:
    """Context manager temporarily switching opt-in neural compute dtype."""
    parsed = _parse_dtype(dtype)
    token = _DTYPE_CTX.set(parsed)
    try:
        yield parsed
    finally:
        _DTYPE_CTX.reset(token)


def _cache_key() -> tuple[PrecisionMode, jnp.dtype]:
    return (get_precision_mode(), get_compute_dtype())


def _bound_signature(fun: Callable[..., Any]) -> inspect.Signature | None:
    """Return ``fun``'s signature with the leading bound ``self`` parameter removed."""
    try:
        sig = inspect.signature(fun)
    except (TypeError, ValueError):
        return None
    params = list(sig.parameters.values())
    return sig.replace(parameters=params[1:]) if params else sig


def _shift_bound_compiler_kwargs(compiler_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Adjust compiler kwargs when binding an unbound method (dropping leading ``self``)."""
    kwargs = dict(compiler_kwargs)
    if "static_argnames" in kwargs:
        sa = kwargs["static_argnames"]
        if isinstance(sa, str):
            sa = (sa,)
        filtered = tuple(name for name in sa if name != "self")
        if filtered:
            kwargs["static_argnames"] = filtered
        else:
            kwargs.pop("static_argnames", None)
    for key in ("static_argnums", "donate_argnums"):
        if key in kwargs and kwargs[key] is not None:
            raw = kwargs[key]
            nums = (raw,) if isinstance(raw, int) else tuple(raw)
            shifted = tuple(n - 1 if n > 0 else n for n in nums if n != 0)
            if shifted:
                kwargs[key] = shifted[0] if isinstance(raw, int) else shifted
            else:
                kwargs.pop(key, None)
    return kwargs


class _BoundModeDtypeDispatch:
    """Bound method proxy keeping ``instance`` alive without leaking it in cache."""

    __slots__ = ("_compiled", "_instance")

    def __init__(self, instance: Any, compiled: _ModeDtypeIsolatedCompiled) -> None:
        self._instance = instance
        self._compiled = compiled

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._compiled(*args, **kwargs)

    def lower(self, *args: Any, **kwargs: Any) -> Any:
        return self._compiled.lower(*args, **kwargs)

    def clear_cache(self) -> None:
        self._compiled.clear_cache()

    @property
    def cached_keys(self) -> tuple[tuple[PrecisionMode, jnp.dtype], ...]:
        return self._compiled.cached_keys

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _BoundModeDtypeDispatch):
            return self._instance is other._instance and self._compiled is other._compiled
        return NotImplemented

    def __getattr__(self, name: str) -> Any:
        return getattr(self._compiled, name)


class _ModeDtypeIsolatedCompiled:
    """Dispatcher isolating compiled JAX executables by ``(precision_mode, compute_dtype)``."""

    def __init__(
        self,
        fun: Callable[..., Any],
        compiler: Callable[..., Any],
        compiler_kwargs: dict[str, Any],
    ) -> None:
        self._fun = fun
        self._compiler = compiler
        self._compiler_kwargs = dict(compiler_kwargs)
        self._compiled_by_key: dict[tuple[PrecisionMode, jnp.dtype], Any] = {}
        self._bound_cache: weakref.WeakKeyDictionary[Any, _ModeDtypeIsolatedCompiled] = weakref.WeakKeyDictionary()
        functools.update_wrapper(self, fun)

    def __get__(self, instance: Any, owner: Any = None) -> Any:
        """Descriptor protocol so ``@vmax.jit`` works on class methods without leaking ``self``."""
        if instance is None:
            return self
        try:
            bound = self._bound_cache.get(instance)
        except TypeError:
            kwargs = _shift_bound_compiler_kwargs(self._compiler_kwargs)
            return _ModeDtypeIsolatedCompiled(self._fun.__get__(instance, owner), self._compiler, kwargs)
        if bound is None:
            kwargs = _shift_bound_compiler_kwargs(self._compiler_kwargs)
            try:
                inst_ref = weakref.ref(instance)
                orig_fun = self._fun

                def _weak_bound_fn(*args: Any, **kw: Any) -> Any:
                    inst = inst_ref()
                    if inst is None:
                        raise ReferenceError("Bound instance was garbage collected.")
                    return orig_fun(inst, *args, **kw)

                functools.update_wrapper(_weak_bound_fn, orig_fun)
                bound_sig = _bound_signature(orig_fun)
                if bound_sig is not None:
                    _weak_bound_fn.__signature__ = bound_sig  # type: ignore[attr-defined]
                bound = _ModeDtypeIsolatedCompiled(_weak_bound_fn, self._compiler, kwargs)
                self._bound_cache[instance] = bound
            except TypeError:
                return _ModeDtypeIsolatedCompiled(self._fun.__get__(instance, owner), self._compiler, kwargs)
        return _BoundModeDtypeDispatch(instance, bound)

    def _get_compiled(self) -> Any:
        key = _cache_key()
        compiled = self._compiled_by_key.get(key)
        if compiled is None:
            pm, dt = key

            def _bound(*args: Any, **kwargs: Any) -> Any:
                with precision_mode(pm), compute_dtype(dt):
                    return self._fun(*args, **kwargs)

            functools.update_wrapper(_bound, self._fun)
            _bound.__name__ = f"{getattr(self._fun, '__name__', 'fn')}__{pm.value}__{dt.name}"
            compiled = self._compiler(_bound, **self._compiler_kwargs)
            self._compiled_by_key[key] = compiled
        return compiled

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._get_compiled()(*args, **kwargs)

    def lower(self, *args: Any, **kwargs: Any) -> Any:
        return self._get_compiled().lower(*args, **kwargs)

    def clear_cache(self) -> None:
        for fn in self._compiled_by_key.values():
            if hasattr(fn, "clear_cache"):
                fn.clear_cache()
        self._compiled_by_key.clear()

    @property
    def cached_keys(self) -> tuple[tuple[PrecisionMode, jnp.dtype], ...]:
        return tuple(self._compiled_by_key.keys())


def _lazy_jax_jit(fun: Callable[..., Any], **jit_kwargs: Any) -> Any:
    import jax

    return jax.jit(fun, **jit_kwargs)


def _lazy_jax_pmap(fun: Callable[..., Any], **pmap_kwargs: Any) -> Any:
    import jax

    return jax.pmap(fun, **pmap_kwargs)


def mode_aware_jit(fun: Callable[..., Any] | None = None, **jit_kwargs: Any):
    """Drop-in ``jax.jit`` isolating XLA caches per ``(precision_mode, compute_dtype)``."""
    if fun is None:
        return lambda f: _ModeDtypeIsolatedCompiled(f, _lazy_jax_jit, jit_kwargs)
    return _ModeDtypeIsolatedCompiled(fun, _lazy_jax_jit, jit_kwargs)


def mode_aware_pmap(fun: Callable[..., Any] | None = None, **pmap_kwargs: Any):
    """Drop-in ``jax.pmap`` isolating XLA caches per ``(precision_mode, compute_dtype)``."""
    if fun is None:
        return lambda f: _ModeDtypeIsolatedCompiled(f, _lazy_jax_pmap, pmap_kwargs)
    return _ModeDtypeIsolatedCompiled(fun, _lazy_jax_pmap, pmap_kwargs)


def resolve_env_precision_mode(env: Any) -> str | PrecisionMode | None:
    """Walk wrapper chain to extract explicit ``EnvironmentConfig.precision_mode`` if any."""
    cur = env
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cfg = getattr(cur, "config", None)
        pm = getattr(cfg, "precision_mode", None)
        if pm is not None:
            return pm
        cur = getattr(cur, "env", None) or getattr(cur, "_stateless_env", None)
    return None


__all__ = [
    "PrecisionMode",
    "compute_dtype",
    "get_compute_dtype",
    "get_precision_mode",
    "is_math_exact",
    "mode_aware_jit",
    "mode_aware_pmap",
    "normalize_precision_mode",
    "precision_mode",
    "resolve_env_precision_mode",
    "set_compute_dtype",
    "set_precision_mode",
]
