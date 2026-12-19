"""Single-device host loop for pure JAX updates."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp

from harness.artifacts import RunArtifacts, record_result, update_run_manifest
from harness.context import RunContext
from harness.jax_checkpoints import restore_checkpoint, save_checkpoint
from harness.runners import queue_jax_checkpoint
from harness.seeding import seed_sequence_to_int


@dataclass(frozen=True, slots=True)
class JaxRunResult:
    state: Any
    env_steps: int
    updates: int
    checkpoints: tuple[Path, ...]


def _count(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _make_chunk(
    update: Callable[[Any], tuple[Any, dict[str, Any]]], state: Any, chunk_size: int
):
    _, metrics = jax.eval_shape(update, state)
    if not isinstance(metrics, dict):
        raise TypeError("update must return (state, dict[str, scalar])")
    for name, metric in metrics.items():
        if (
            not isinstance(name, str)
            or not name
            or name in {"env_steps", "updates", "recorded_at"}
        ):
            raise ValueError(f"Invalid or reserved metric name: {name!r}")
        if (
            not isinstance(metric, jax.ShapeDtypeStruct)
            or metric.shape != ()
            or not (
                jnp.issubdtype(metric.dtype, jnp.integer)
                or jnp.issubdtype(metric.dtype, jnp.floating)
                or jnp.issubdtype(metric.dtype, jnp.bool_)
            )
        ):
            raise ValueError(f"Expected a real scalar metric for {name!r}")

    @jax.jit
    def chunk(state, count):
        # Dynamic count keeps irregular save boundaries on one compiled shape.
        # Padding never executes an update or consumes a random key.
        padding = {name: jnp.zeros((), m.dtype) for name, m in metrics.items()}

        def step(carry, index):
            return jax.lax.cond(index < count, update, lambda s: (s, padding), carry)

        return jax.lax.scan(step, state, jnp.arange(chunk_size))

    return chunk


def run_jax(
    context: RunContext,
    *,
    init: Callable[[jax.Array], Any],
    update: Callable[[Any], tuple[Any, dict[str, Any]]],
    env_steps_per_update: int,
    target_env_steps: int,
    chunk_size: int = 8,
    checkpoint_steps: Iterable[int] = (),
    model_snapshot: Callable[[Any], Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> JaxRunResult:
    """Run whole updates up to the first boundary at or above an absolute budget.

    The recipe owns all dynamic state, including random keys. Emit scalar
    metrics for each update. Host counters and checkpoint thresholds are
    lifetime counts, including work before a resume. The first returned path
    is the true initialization or the supplied resume point.
    """
    batch = _count(env_steps_per_update, "env_steps_per_update", minimum=1)
    target = _count(target_env_steps, "target_env_steps")
    chunk_size = _count(chunk_size, "chunk_size", minimum=1)
    seed = _count(context.seed, "context.seed")
    metadata = {} if metadata is None else metadata
    final_update = (target + batch - 1) // batch
    schedule = {final_update: []}
    thresholds = sorted({_count(t, "checkpoint step") for t in checkpoint_steps})
    for threshold in thresholds:
        boundary = (threshold + batch - 1) // batch
        if boundary <= final_update:
            schedule.setdefault(boundary, []).append(threshold)

    start = perf_counter()
    # Seed once at full width. Repeated fold_in calls can cancel under unsafe_rbg.
    key_seed = seed if seed < 2**64 else seed_sequence_to_int(seed, bits=64)
    with jax.enable_x64(True):
        key = jax.random.key(jnp.uint64(key_seed))
    state = init(key)
    updates = 0
    checkpoints = []
    if context.resume_from is not None:
        state, updates = restore_checkpoint(
            context.resume_from,
            state,
            seed=seed,
            env_steps_per_update=batch,
            metadata=metadata,
        )
        if updates > final_update:
            raise ValueError("Resume checkpoint is beyond the requested final update")
        checkpoints.append(context.resume_from)
    else:
        schedule.setdefault(0, [])

    artifacts = RunArtifacts.from_context(context)
    artifacts.prepare()
    manifest = update_run_manifest(
        context,
        jax_runner={
            "target_env_steps": target,
            "env_steps_per_update": batch,
            "chunk_size": chunk_size,
            "checkpoint_steps": thresholds,
            "metadata": metadata,
        },
    )
    experiment_module = (manifest or {}).get("experiment", {}).get("module")
    if updates < final_update:
        chunk = _make_chunk(update, state, chunk_size)

    first_chunk = None
    subsequent_seconds = 0.0
    subsequent_steps = 0
    checkpoint_seconds = 0.0
    for boundary, crossed in sorted(schedule.items()):
        if context.resume_from is not None and boundary <= updates:
            continue
        while updates < boundary:
            count = min(chunk_size, boundary - updates)
            chunk_start = perf_counter()
            state, metrics = chunk(state, count)
            metrics = jax.device_get(metrics)
            if not metrics:
                jax.block_until_ready(state)
            elapsed = perf_counter() - chunk_start
            if first_chunk is None:
                first_chunk = {"seconds": elapsed, "env_steps": count * batch}
            else:
                subsequent_seconds += elapsed
                subsequent_steps += count * batch
            for index in range(count):
                updates += 1
                record_result(
                    context,
                    {
                        "updates": updates,
                        "env_steps": updates * batch,
                        **{
                            name: values[index].item()
                            for name, values in metrics.items()
                        },
                    },
                )
        path = artifacts.checkpoints_dir / f"step_{updates * batch:012d}"
        checkpoint_start = perf_counter()
        save_checkpoint(
            path,
            state,
            updates=updates,
            env_steps_per_update=batch,
            seed=seed,
            thresholds=crossed,
            model_snapshot=model_snapshot,
            metadata=metadata,
        )
        checkpoints.append(path)
        checkpoint_seconds += perf_counter() - checkpoint_start
        queue_jax_checkpoint(context, path, experiment_module=experiment_module)

    update_run_manifest(
        context,
        env_steps=updates * batch,
        updates=updates,
        jax_timing={
            "runner_seconds": perf_counter() - start,
            "first_chunk_including_compile": first_chunk,
            "subsequent_chunk_seconds": subsequent_seconds,
            "subsequent_env_steps": subsequent_steps,
            "checkpoint_seconds": checkpoint_seconds,
        },
    )
    return JaxRunResult(state, updates * batch, updates, tuple(checkpoints))
