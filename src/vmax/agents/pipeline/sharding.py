# Copyright 2026 V-MaxFX Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Modern ``jax.sharding`` multi-GPU data-parallel and async prefetch utilities."""

from __future__ import annotations

import contextlib
import queue
import threading
from collections.abc import Callable, Iterator
from typing import Any

import jax
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vmax import mode as _mode


def make_data_parallel_mesh(axis_name: str = "batch", devices: list | None = None) -> Mesh:
    """Create a 1D data-parallel device mesh over available local accelerators."""
    devs = list(jax.local_devices() if devices is None else devices)
    return jax.make_mesh((len(devs),), (axis_name,), axis_types=(AxisType.Auto,), devices=devs)


def shard_batch(tree: Any, mesh: Mesh, axis_name: str = "batch") -> Any:
    """Shard a pytree along its leading batch/device axis across ``mesh``."""
    spec = NamedSharding(mesh, P(axis_name))
    return jax.device_put(tree, spec)


def replicate_tree(tree: Any, mesh: Mesh) -> Any:
    """Replicate a pytree across every device in ``mesh``."""
    spec = NamedSharding(mesh, P())
    return jax.device_put(tree, spec)


def make_sharded_step(
    fn: Callable[..., Any],
    mesh: Mesh,
    in_specs: Any,
    out_specs: Any,
    axis_name: str = "batch",
    donate_argnums: tuple[int, ...] = (),
) -> Callable[..., Any]:
    """Compile a mode-aware ``shard_map`` + ``jit`` multi-GPU function.

    Uses ``jax.shard_map`` inside ``vmax.mode.mode_aware_jit`` so:
    1. Multi-GPU SPMD collectives (``lax.pmean(..., axis_name)``) run natively on
       modern ``jax.sharding`` meshes without deprecated ``pmap`` device wrappers.
    2. Switching ``precision_mode`` or ``compute_dtype`` automatically compiles an
       isolated XLA executable.
    """
    if axis_name not in mesh.axis_names:
        raise ValueError(f"axis_name {axis_name!r} not in mesh.axis_names {mesh.axis_names}")
    sharded_fn = jax.shard_map(
        fn,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs,
    )
    return _mode.mode_aware_jit(sharded_fn, donate_argnums=donate_argnums)


class AsyncPrefetchIterator(Iterator[Any]):
    """Background producer that prefetches & shards scenario batches onto GPU(s).

    Overlaps CPU TFRecord parsing with active GPU rollout/SGD compute.
    """

    def __init__(
        self,
        source: Iterator[Any],
        prefetch_size: int = 2,
        mesh: Mesh | None = None,
        axis_name: str = "batch",
    ) -> None:
        self._source = iter(source)
        self._mesh = mesh
        self._axis_name = axis_name
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, prefetch_size))
        self._sentinel = object()
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _put_unless_closed(self, obj: Any) -> bool:
        while not self._closed.is_set():
            try:
                self._queue.put(obj, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _worker(self) -> None:
        try:
            for item in self._source:
                if self._closed.is_set():
                    break
                if self._mesh is not None:
                    item = shard_batch(item, self._mesh, self._axis_name)
                if not self._put_unless_closed(item):
                    break
        except BaseException as exc:  # pragma: no cover - propagated to consumer
            self._put_unless_closed(exc)
        finally:
            if not self._closed.is_set():
                self._put_unless_closed(self._sentinel)
            else:
                with contextlib.suppress(queue.Full):
                    self._queue.put_nowait(self._sentinel)

    def __iter__(self) -> AsyncPrefetchIterator:
        return self

    def __next__(self) -> Any:
        item = self._queue.get()
        if item is self._sentinel:
            raise StopIteration
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        """Stop prefetching, unblock the worker cleanly, and release queued items."""
        self._closed.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
