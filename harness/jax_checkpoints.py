"""Atomic JAX checkpoints. Only the caller's trusted template constructs objects."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


_FORMAT_VERSION = 1


def _flatten(tree: Any):
    """Describe logical leaves, exposing typed keys as their raw storage."""
    leaves, definition = jax.tree_util.tree_flatten_with_path(tree)
    arrays = []
    specs = []
    for path, leaf in leaves:
        array = jnp.asarray(leaf)
        spec = {
            "path": jax.tree_util.keystr(path),
            "shape": list(array.shape),
            "dtype": str(array.dtype),
        }
        if jnp.issubdtype(array.dtype, jax.dtypes.prng_key):
            spec["key_impl"] = str(jax.random.key_impl(array))
            array = jax.random.key_data(array)
        arrays.append(array)
        specs.append(spec)
    return definition, specs, arrays


def _write_tree(path: Path, tree: Any) -> dict[str, Any]:
    definition, specs, arrays = _flatten(tree)
    digest = hashlib.sha256()
    # Raw bytes also round-trip JAX-specific dtypes such as bfloat16. Readers
    # derive all allocation sizes and dtypes from the template, never the file.
    with path.open("wb") as handle:
        for array in jax.device_get(arrays):
            data = np.asarray(array).ravel().view(np.uint8)
            digest.update(data)
            handle.write(data)
    return {
        "tree": str(definition),
        "leaves": specs,
        "weak_types": [array.weak_type for array in arrays],
        "sha256": digest.hexdigest(),
    }


def _read_tree(path: Path, info: dict[str, Any], template: Any) -> Any:
    definition, specs, arrays = _flatten(template)
    if info["tree"] != str(definition) or info["leaves"] != specs:
        raise ValueError(f"Incompatible pytree, shape or dtype for {path}")
    leaves = []
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for array, spec, weak in zip(arrays, specs, info["weak_types"], strict=True):
            raw = np.empty(array.shape, dtype=array.dtype)
            data = raw.ravel().view(np.uint8)
            if handle.readinto(data) != data.nbytes:
                raise ValueError(f"Truncated checkpoint file {path}")
            digest.update(data)
            value = jax.device_put(raw)
            if "key_impl" in spec:
                value = jax.random.wrap_key_data(value, impl=spec["key_impl"])
            elif weak:
                # A weak initializer can become strongly typed after an update.
                # Preserve the saved promotion behavior for weak leaves.
                value = array.at[...].set(value)
            leaves.append(value)
        if handle.read(1) or digest.hexdigest() != info["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")
    return definition.unflatten(leaves)


def save_checkpoint(
    path: Path,
    state: Any,
    *,
    updates: int,
    env_steps_per_update: int,
    seed: int,
    thresholds: list[int],
    metadata: dict[str, Any],
    model_snapshot: Callable[[Any], Any] | None = None,
) -> None:
    """Publish a complete immutable directory, optionally with a model projection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".saving-") as staging:
        directory = Path(staging)
        info = {
            "format_version": _FORMAT_VERSION,
            "byteorder": sys.byteorder,
            "updates": updates,
            "env_steps": updates * env_steps_per_update,
            "env_steps_per_update": env_steps_per_update,
            "seed": seed,
            "thresholds": thresholds,
            "metadata": metadata,
            "state": _write_tree(directory / "state.bin", state),
        }
        if model_snapshot is not None:
            info["model"] = _write_tree(directory / "model.bin", model_snapshot(state))
        (directory / "metadata.json").write_text(
            json.dumps(info, allow_nan=False, sort_keys=True) + "\n"
        )
        directory.rename(path)


def read_checkpoint_metadata(path: Path) -> dict[str, Any]:
    """Inspect progress, crossed thresholds and recipe settings without loading arrays."""
    info = json.loads((path / "metadata.json").read_text())
    if info["format_version"] != _FORMAT_VERSION or info["byteorder"] != sys.byteorder:
        raise ValueError(f"Unsupported checkpoint format for {path}")
    return info


def restore_checkpoint(
    path: Path,
    template: Any,
    *,
    env_steps_per_update: int,
    seed: int,
    metadata: dict[str, Any],
) -> tuple[Any, int]:
    """Restore full training state and the exact host update count."""
    info = read_checkpoint_metadata(path)
    if info["seed"] != seed or info["env_steps_per_update"] != env_steps_per_update:
        raise ValueError("Resume requires the same seed and env_steps_per_update")
    # Normalize tuples to JSON arrays but distinguish e.g. True from 1.
    if json.dumps(info["metadata"], sort_keys=True) != json.dumps(
        metadata, sort_keys=True, allow_nan=False
    ):
        raise ValueError("Resume requires the same recipe metadata")
    updates = info["updates"]
    if (
        type(updates) is not int
        or updates < 0
        or updates * env_steps_per_update != info["env_steps"]
    ):
        raise ValueError("Inconsistent checkpoint progress")
    return _read_tree(path / "state.bin", info["state"], template), updates


def load_model_snapshot(path: Path, template: Any) -> Any:
    """Restore an inference pytree using only metadata.json and model.bin."""
    info = read_checkpoint_metadata(path)
    if "model" not in info:
        raise ValueError(f"No model snapshot in {path}")
    return _read_tree(path / "model.bin", info["model"], template)
