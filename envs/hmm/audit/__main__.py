"""CLI entrypoint for ``python -m envs.hmm.audit``."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import dataclasses
import json
from pathlib import Path
import sys
from typing import Any

from envs.hmm.audit.report import audit_environment
from envs.hmm.audit.spec import AuditSpec, _resolve_symbol, load_spec
from envs.hmm.model import HMMModel
from envs.hmm.audit.sweep import (
    DEFAULT_OBJECTIVES,
    InvariantCheck,
    ParetoObjective,
    SweepCandidate,
    run_sweep,
)
from envs.hmm.audit.viewer import (
    build_viewer_data,
    build_viewer_data_from_sweep,
    build_viewer_environment,
    load_critiques_from_dir,
    load_trainability_artifact,
    write_viewer_html,
)


def _parse_ks(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return tuple(int(p) for p in parts)


def _parse_json_mapping(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, Mapping):
        raise ValueError("--kwargs must decode to a JSON object")
    return dict(parsed)


def _load_sweep_spec(
    source: str,
    *,
    kwargs: Mapping[str, Any],
) -> tuple[
    list[SweepCandidate],
    tuple[ParetoObjective, ...],
    tuple[InvariantCheck, ...],
    dict[str, Any],
]:
    path = Path(source)
    if path.exists() and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        return _parse_sweep_mapping(data)

    symbol = _resolve_symbol(source)
    loaded = symbol(**kwargs) if callable(symbol) else symbol
    if isinstance(loaded, Mapping):
        return _parse_sweep_mapping(loaded)
    if isinstance(loaded, Sequence):
        candidates = [
            item
            if isinstance(item, SweepCandidate)
            else SweepCandidate(
                name=str(item["name"]),
                spec=AuditSpec.from_dict(item["spec"]),
                params=dict(item.get("params", {})),
            )
            for item in loaded
        ]
        return candidates, DEFAULT_OBJECTIVES, (), {}
    raise TypeError(
        f"sweep spec {source!r} returned unsupported type {type(loaded).__name__}"
    )


def _parse_sweep_mapping(
    data: Mapping[str, Any],
) -> tuple[
    list[SweepCandidate],
    tuple[ParetoObjective, ...],
    tuple[InvariantCheck, ...],
    dict[str, Any],
]:
    raw_candidates = data.get("candidates", [])
    candidates: list[SweepCandidate] = []
    for item in raw_candidates:
        if isinstance(item, SweepCandidate):
            candidates.append(item)
        else:
            spec_raw = item["spec"]
            spec = (
                spec_raw
                if isinstance(spec_raw, AuditSpec)
                else AuditSpec.from_dict(spec_raw)
            )
            candidates.append(
                SweepCandidate(
                    name=str(item.get("name", spec.name)),
                    spec=spec,
                    params=dict(item.get("params", {})),
                )
            )
    raw_objectives = data.get("objectives")
    objectives = (
        tuple(
            obj if isinstance(obj, ParetoObjective) else ParetoObjective.from_dict(obj)
            for obj in raw_objectives
        )
        if raw_objectives
        else DEFAULT_OBJECTIVES
    )
    raw_invariants = data.get("hard_invariants", ())
    invariants = tuple(
        inv if isinstance(inv, InvariantCheck) else InvariantCheck.from_dict(inv)
        for inv in raw_invariants
    )
    audit_kwargs = dict(data.get("audit_kwargs", {}))
    return candidates, objectives, invariants, audit_kwargs


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m envs.hmm.audit",
        description="Deterministic CPU environment-audit toolkit for finite HMMs/POMDPs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit a single HMM/POMDP specification.")
    p_audit.add_argument(
        "--spec",
        required=True,
        help="Path to a JSON spec file or 'package.module:factory' import path.",
    )
    p_audit.add_argument(
        "--kwargs",
        default=None,
        help="Optional JSON object of keyword arguments passed to the spec factory.",
    )
    p_audit.add_argument("--episode-length", type=int, default=None)
    p_audit.add_argument("--delay", type=int, choices=(0, 1), default=None)
    p_audit.add_argument("--no-reset-emission", action="store_true")
    p_audit.add_argument("--suffix-ks", default="1,2,3,4")
    p_audit.add_argument("--n-episodes", type=int, default=128)
    p_audit.add_argument("--seed", type=int, default=42)
    p_audit.add_argument("--steering", action="store_true")
    p_audit.add_argument("--output-json", type=Path, default=None)
    p_audit.add_argument("--output-md", type=Path, default=None)
    p_audit.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
    )

    p_sweep = sub.add_parser(
        "sweep", help="Run a parametric sweep and report the Pareto frontier."
    )
    p_sweep.add_argument(
        "--spec",
        required=True,
        help="Path to a JSON sweep file or 'package.module:sweep_factory' import path.",
    )
    p_sweep.add_argument("--kwargs", default=None)
    p_sweep.add_argument("--n-episodes", type=int, default=None)
    p_sweep.add_argument("--seed", type=int, default=None)
    p_sweep.add_argument("--pareto-only", action="store_true")
    p_sweep.add_argument("--output-json", type=Path, default=None)
    p_sweep.add_argument("--output-csv", type=Path, default=None)
    p_sweep.add_argument("--output-md", type=Path, default=None)
    p_sweep.add_argument(
        "--format",
        choices=("markdown", "csv", "json"),
        default="markdown",
    )

    p_view = sub.add_parser(
        "view",
        help="Generate a self-contained interactive HTML viewer for one or more specs or a sweep.",
    )
    p_view.add_argument(
        "--spec",
        action="append",
        default=None,
        help="Path to a JSON spec file or 'package.module:factory' import path (repeatable).",
    )
    p_view.add_argument(
        "--sweep",
        default=None,
        help="Path to a JSON sweep file or 'package.module:sweep_factory' import path.",
    )
    p_view.add_argument("--kwargs", default=None)
    p_view.add_argument("--pareto-only", action="store_true")
    p_view.add_argument("--episode-length", type=int, default=None)
    p_view.add_argument("--delay", type=int, choices=(0, 1), default=None)
    p_view.add_argument("--no-reset-emission", action="store_true")
    p_view.add_argument("--suffix-ks", default=None)
    p_view.add_argument("--n-episodes", type=int, default=None)
    p_view.add_argument("--seed", type=int, default=None)
    p_view.add_argument("--steering", action="store_true")
    p_view.add_argument("--max-cloud-points", type=int, default=2000)
    p_view.add_argument("--n-sample-episodes", type=int, default=2)
    p_view.add_argument("--max-episode-steps", type=int, default=96)
    p_view.add_argument(
        "--critic-dir",
        type=Path,
        default=None,
        help="Directory of Stage 2 critic markdown files (attached to the first --spec).",
    )
    p_view.add_argument(
        "--critic-json",
        type=Path,
        default=None,
        help="JSON file with Stage 2 critic entries (attached to the first --spec).",
    )
    p_view.add_argument(
        "--trainability",
        type=Path,
        default=None,
        help="Stage 3 trainability report markdown or JSON (attached to the first --spec).",
    )
    p_view.add_argument("--title", default=None)
    p_view.add_argument("--description", default=None)
    p_view.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "audit":
        overrides: dict[str, Any] = {}
        if args.episode_length is not None:
            overrides["episode_length"] = args.episode_length
        if args.delay is not None:
            overrides["delay"] = args.delay
        if args.no_reset_emission:
            overrides["reset_emission"] = False

        spec = load_spec(
            args.spec,
            kwargs=_parse_json_mapping(args.kwargs),
            overrides=overrides,
        )
        report = audit_environment(
            spec,
            suffix_ks=_parse_ks(args.suffix_ks),
            n_episodes=args.n_episodes,
            seed=args.seed,
            compute_steering=args.steering,
        )
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(report.to_json() + "\n", encoding="utf-8")
        if args.output_md is not None:
            args.output_md.parent.mkdir(parents=True, exist_ok=True)
            args.output_md.write_text(report.to_markdown(), encoding="utf-8")

        if args.format == "json":
            sys.stdout.write(report.to_json() + "\n")
        else:
            sys.stdout.write(report.to_markdown())
        return 0

    if args.command == "sweep":
        candidates, objectives, invariants, audit_kwargs = _load_sweep_spec(
            args.spec, kwargs=_parse_json_mapping(args.kwargs)
        )
        if args.n_episodes is not None:
            audit_kwargs["n_episodes"] = args.n_episodes
        if args.seed is not None:
            audit_kwargs["seed"] = args.seed

        result = run_sweep(
            candidates,
            objectives=objectives,
            hard_invariants=invariants,
            audit_kwargs=audit_kwargs,
        )
        json_text = json.dumps(result.to_dict(), indent=2) + "\n"
        csv_text = result.to_csv(pareto_only=args.pareto_only)
        md_text = result.to_markdown(pareto_only=args.pareto_only)

        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json_text, encoding="utf-8")
        if args.output_csv is not None:
            args.output_csv.parent.mkdir(parents=True, exist_ok=True)
            args.output_csv.write_text(csv_text, encoding="utf-8")
        if args.output_md is not None:
            args.output_md.parent.mkdir(parents=True, exist_ok=True)
            args.output_md.write_text(md_text, encoding="utf-8")

        if args.format == "json":
            sys.stdout.write(json_text)
        elif args.format == "csv":
            sys.stdout.write(csv_text)
        else:
            sys.stdout.write(md_text)
        return 0

    if args.command == "view":
        if bool(args.spec) == bool(args.sweep):
            parser.error("view requires either --spec (one or more) or --sweep, not both")

        critiques = None
        if args.critic_json is not None:
            parsed_crit = json.loads(args.critic_json.read_text(encoding="utf-8"))
            if isinstance(parsed_crit, Mapping):
                critiques = [dict(parsed_crit)]
            elif isinstance(parsed_crit, list):
                critiques = [dict(item) for item in parsed_crit]
            else:
                raise ValueError("--critic-json must decode to a JSON object or list")

        trainability = (
            load_trainability_artifact(args.trainability)
            if args.trainability is not None
            else None
        )

        overrides: dict[str, Any] = {}
        if args.episode_length is not None:
            overrides["episode_length"] = args.episode_length
        if args.delay is not None:
            overrides["delay"] = args.delay
        if args.no_reset_emission:
            overrides["reset_emission"] = False

        if args.sweep:
            candidates, objectives, invariants, audit_kwargs = _load_sweep_spec(
                args.sweep, kwargs=_parse_json_mapping(args.kwargs)
            )
            if overrides:
                updated_candidates = []
                for cand in candidates:
                    base_spec = (
                        AuditSpec.from_hmm_model(cand.spec, name=cand.name)
                        if isinstance(cand.spec, HMMModel)
                        else cand.spec
                    )
                    updated_candidates.append(
                        dataclasses.replace(
                            cand, spec=dataclasses.replace(base_spec, **overrides)
                        )
                    )
                candidates = updated_candidates
            if args.suffix_ks is not None:
                audit_kwargs["suffix_ks"] = _parse_ks(args.suffix_ks)
            if args.n_episodes is not None:
                audit_kwargs["n_episodes"] = args.n_episodes
            if args.seed is not None:
                audit_kwargs["seed"] = args.seed
            if args.steering:
                audit_kwargs["compute_steering"] = True
            sweep_seed = (
                args.seed
                if args.seed is not None
                else int(audit_kwargs.get("seed", 42))
            )
            sweep_result = run_sweep(
                candidates,
                objectives=objectives,
                hard_invariants=invariants,
                audit_kwargs=audit_kwargs,
            )
            viewer_data = build_viewer_data_from_sweep(
                sweep_result,
                pareto_only=args.pareto_only,
                title=args.title or "HMM / Transducer Sweep Comparison",
                description=args.description,
                max_cloud_points=args.max_cloud_points,
                n_sample_episodes=args.n_sample_episodes,
                max_episode_steps=args.max_episode_steps,
                seed=sweep_seed,
            )
        else:
            suffix_ks = _parse_ks(
                args.suffix_ks if args.suffix_ks is not None else "1,2,3,4"
            )
            n_episodes = args.n_episodes if args.n_episodes is not None else 128
            base_seed = args.seed if args.seed is not None else 42
            spec_kwargs = _parse_json_mapping(args.kwargs)
            entries = []
            for idx, spec_src in enumerate(args.spec):
                spec = load_spec(spec_src, kwargs=spec_kwargs, overrides=overrides)
                entry_critiques = critiques
                if idx == 0 and entry_critiques is None and args.critic_dir is not None:
                    entry_critiques = load_critiques_from_dir(
                        args.critic_dir, candidate_name=spec.name
                    )
                report = audit_environment(
                    spec,
                    suffix_ks=suffix_ks,
                    n_episodes=n_episodes,
                    seed=base_seed + idx * 17,
                    compute_steering=args.steering,
                )
                entries.append(
                    build_viewer_environment(
                        spec,
                        report,
                        max_cloud_points=args.max_cloud_points,
                        n_sample_episodes=args.n_sample_episodes,
                        max_episode_steps=args.max_episode_steps,
                        seed=base_seed + idx * 17,
                        critiques=entry_critiques if idx == 0 else None,
                        trainability=trainability if idx == 0 else None,
                    )
                )
            default_title = (
                f"HMM Environment Viewer: {entries[0]['name']}"
                if len(entries) == 1
                else f"HMM Environment Comparison ({len(entries)} environments)"
            )
            viewer_data = build_viewer_data(
                entries,
                title=args.title or default_title,
                description=args.description,
            )

        out_path = write_viewer_html(viewer_data, args.output)
        sys.stdout.write(f"Wrote interactive viewer to {out_path}\n")
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
