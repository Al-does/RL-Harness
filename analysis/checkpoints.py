"""Generic run records and JAX checkpoint discovery."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from harness.artifacts import MANIFEST_FILENAME, METRICS_FILENAME, RunArtifacts
from harness.context import RunContext


def _paths(source: RunContext | RunArtifacts) -> RunArtifacts:
    return (
        RunArtifacts.from_context(source)
        if isinstance(source, RunContext)
        else source
    )


def read_manifest(source: RunContext | RunArtifacts) -> dict[str, Any]:
    return json.loads(_paths(source).manifest_path.read_text())


def training_iteration_from_row(row: Mapping[str, Any]) -> float | None:
    """Return a positive training iteration from compact or verbose rows."""
    for key in ("iteration", "training_iteration", "updates"):
        value = row.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if value > 0:
                return float(value)
    for key, value in row.items():
        if (
            key.endswith("/training_iteration")
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value > 0
        ):
            return float(value)
    return None


def _progress_candidates(source: RunContext | RunArtifacts) -> list[Path]:
    artifacts = _paths(source)
    return [
        artifacts.results_dir / "training_curves.jsonl",
        artifacts.results_dir / "progress.jsonl",
        artifacts.metrics_path,
        artifacts.artifacts_dir / "progress.jsonl",
    ]


def read_progress(source: RunContext | RunArtifacts) -> list[dict[str, Any]]:
    for path in _progress_candidates(source):
        if not path.exists():
            continue
        return [
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        ]
    return []


def discover_checkpoints(
    source: RunContext | RunArtifacts,
) -> list[Path]:
    """Find published JAX training checkpoints under the run's artifact tree."""
    return sorted(
        path
        for path in _paths(source).artifacts_dir.rglob("step_*")
        if (path / "metadata.json").is_file() and (path / "state.bin").is_file()
    )


__all__ = [
    "MANIFEST_FILENAME",
    "METRICS_FILENAME",
    "discover_checkpoints",
    "read_manifest",
    "read_progress",
    "training_iteration_from_row",
]
