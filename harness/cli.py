"""Command-line entry point for importable experiment recipes."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any

# Ray inspects this at import time, so set it before loading an experiment that
# imports RLlib. Workers should use the already-synchronized project runtime.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

from harness.artifacts import (
    finish_run_manifest,
    maybe_upload_run_artifacts,
    start_run_manifest,
)
from harness.context import DEFAULT_SEED, RunContext, new_run_id
from harness.hardware import PROFILES, HardwareProfile, detect_profile, preflight_jax


@dataclass(frozen=True, slots=True)
class LoadedExperiment:
    module_name: str
    module: ModuleType
    file: Path
    run: Callable[[RunContext], Any]

    @property
    def directory(self) -> Path:
        return self.file.parent


def load_experiment(module_name: str) -> LoadedExperiment:
    """Import and validate one ``...experiment`` recipe module."""
    module = importlib.import_module(module_name)
    module_file = getattr(module, "__file__", None)
    if module_file is None:
        raise TypeError(f"{module_name!r} has no source file")
    path = Path(module_file).resolve()
    if path.name != "experiment.py":
        raise ValueError(
            f"{module_name!r} must resolve to a leaf experiment.py"
        )
    run = getattr(module, "run", None)
    if not callable(run):
        raise TypeError(f"{module_name!r} must define callable run(context)")
    return LoadedExperiment(module_name, module, path, run)


def _hardware_profile(name: str) -> HardwareProfile:
    resolved = detect_profile() if name == "auto" else name
    return PROFILES[resolved]


def make_run_context(
    experiment: LoadedExperiment,
    *,
    seed: int | None = DEFAULT_SEED,
    run_id: str | None = None,
    smoke: bool = False,
    publish_smoke: bool = False,
    resume_from: Path | None = None,
    results_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    hardware_profile: str = "auto",
) -> RunContext:
    """Resolve operational CLI inputs into the immutable run context."""
    if publish_smoke and not smoke:
        raise ValueError("publish_smoke requires smoke=True")
    resolved_run_id = run_id or new_run_id()
    use_ephemeral_smoke_paths = smoke and not publish_smoke
    result_path = (
        Path(results_dir)
        if results_dir is not None
        else (
            experiment.directory / ".smoke" / resolved_run_id / "results"
            if use_ephemeral_smoke_paths
            else experiment.directory / "results" / resolved_run_id
        )
    )
    artifact_path = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else (
            experiment.directory / ".smoke" / resolved_run_id / "artifacts"
            if use_ephemeral_smoke_paths
            else experiment.directory / "artifacts" / resolved_run_id
        )
    )
    return RunContext(
        experiment_dir=experiment.directory,
        results_dir=result_path,
        artifacts_dir=artifact_path,
        seed=seed,
        run_id=resolved_run_id,
        smoke=smoke,
        publish_smoke=publish_smoke,
        resume_from=resume_from,
        hardware=_hardware_profile(hardware_profile),
    )


def execute_experiment(
    experiment: LoadedExperiment,
    context: RunContext,
    *,
    command: Sequence[str] | None = None,
    runtime_overrides: dict[str, Any] | None = None,
    upload_artifacts: bool | None = None,
) -> Any:
    """Run an experiment while recording start, completion, and failure."""
    if upload_artifacts is None:
        upload_artifacts = context.upload_artifacts
    if context.publish_smoke:
        if upload_artifacts is False:
            raise ValueError(
                "publish-smoke runs require artifact upload"
            )
        upload_artifacts = True
    elif context.smoke and upload_artifacts is None:
        upload_artifacts = False
    context = replace(context, upload_artifacts=upload_artifacts)
    start_run_manifest(
        context,
        experiment_module=experiment.module_name,
        experiment_file=experiment.file,
        command=list(command) if command is not None else None,
        runtime_overrides=runtime_overrides,
    )
    try:
        result = experiment.run(context)
    except BaseException as error:
        maybe_upload_run_artifacts(
            context,
            upload=upload_artifacts,
            experiment_module=experiment.module_name,
        )
        finish_run_manifest(context, status="failed", error=error)
        raise
    maybe_upload_run_artifacts(
        context,
        upload=upload_artifacts,
        experiment_module=experiment.module_name,
    )
    finish_run_manifest(context, status="completed")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an importable RL experiment recipe."
    )
    parser.add_argument(
        "experiment",
        help="dotted module path ending in .experiment",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--runtime",
        choices=("jax", "legacy"),
        help=(
            "device preflight before recipe import (default: jax, or legacy "
            "when Ray and Torch are both installed). Historical RLlib/Tune "
            "recipes require rl-harness[legacy]."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="request the experiment's minimal wiring-check budget",
    )
    parser.add_argument(
        "--publish-smoke",
        action="store_true",
        help=(
            "write smoke outputs to normal results/artifacts paths and require "
            "artifact upload; intended for live remote infrastructure checks"
        ),
    )
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument(
        "--hardware-profile",
        "--hardware",
        default="auto",
        choices=["auto", *sorted(PROFILES)],
        help=(
            "operational hardware profile (--hardware is accepted as a "
            "short alias for remote launchers)"
        ),
    )
    parser.add_argument(
        "--upload-artifacts",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "upload artifacts/ to Backblaze B2 when configured "
            "(default: upload when B2_* environment variables are set)"
        ),
    )
    return parser


def _default_runtime() -> str:
    # Ray's scratch directory can appear as a namespace package on sys.path.
    for name in ("ray", "torch"):
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            return "jax"
    return "legacy"


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.publish_smoke and not args.smoke:
        parser.error("--publish-smoke requires --smoke")
    if args.publish_smoke and args.upload_artifacts is False:
        parser.error("--publish-smoke cannot be combined with --no-upload-artifacts")
    args.runtime = args.runtime or _default_runtime()
    try:
        return _launch(args)
    except ModuleNotFoundError as error:
        if error.name in {"ray", "ray.rllib", "ray.tune", "torch"}:
            error.add_note(
                "Historical recipes require rl-harness[legacy]. If your project "
                "defines a legacy group, use uv run --group legacy rl-harness "
                "... --runtime legacy."
            )
        raise


def _launch(args: argparse.Namespace) -> int:
    if args.runtime == "jax":
        import jax

        device = preflight_jax(args.hardware_profile)
        profile = args.hardware_profile
        if profile == "auto":
            profile = "cuda4090" if device.platform == "gpu" else "cpu"
        with jax.default_device(device):
            return _run(args, profile)
    return _run(args, args.hardware_profile)


def _run(args: argparse.Namespace, profile: str) -> int:
    experiment = load_experiment(args.experiment)
    context = make_run_context(
        experiment,
        seed=args.seed,
        run_id=args.run_id,
        smoke=args.smoke,
        publish_smoke=args.publish_smoke,
        resume_from=args.resume_from,
        results_dir=args.results_dir,
        artifacts_dir=args.artifacts_dir,
        hardware_profile=profile,
    )
    upload_artifacts = (
        True
        if args.publish_smoke and args.upload_artifacts is None
        else args.upload_artifacts
    )
    execute_experiment(
        experiment,
        context,
        runtime_overrides={
            "runtime": args.runtime,
            "hardware_profile": args.hardware_profile,
            "seed": args.seed,
            "smoke": args.smoke,
            "publish_smoke": args.publish_smoke,
            "resume_from": args.resume_from,
            "upload_artifacts": upload_artifacts,
        },
        upload_artifacts=upload_artifacts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
