"""Parametric sweep runner, invariant checking, and Pareto frontier formatting."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import dataclass, field
import io
from typing import Any, Literal

import numpy as np

from envs.hmm.audit.report import AuditReport, audit_environment
from envs.hmm.audit.spec import AuditSpec
from envs.hmm.model import HMMModel


_OPS: dict[str, Callable[[float, float], bool]] = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


@dataclass(frozen=True, slots=True)
class SweepCandidate:
    """One named parameter configuration to evaluate in a sweep."""

    name: str
    spec: AuditSpec | HMMModel
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class InvariantCheck:
    """Hard invariant check on an AuditReport (either declarative or predicate)."""

    name: str
    metric: str | None = None
    op: str | None = None
    threshold: float | bool | None = None
    predicate: Callable[[AuditReport], bool] | None = None

    def __post_init__(self) -> None:
        if self.predicate is None:
            if self.metric is None or self.op is None or self.threshold is None:
                raise ValueError(
                    "InvariantCheck requires either 'predicate' or "
                    "('metric', 'op', 'threshold')"
                )
            if self.op not in _OPS:
                raise ValueError(f"unsupported operator {self.op!r}")

    def evaluate(self, report: AuditReport) -> bool:
        if self.predicate is not None:
            return bool(self.predicate(report))
        assert self.metric is not None and self.op is not None
        value = report.get_metric(self.metric)
        if value is None:
            return False
        if isinstance(self.threshold, bool):
            return bool(value) == self.threshold if self.op == "==" else bool(value) != self.threshold
        val_f = float(value)
        if not np.isfinite(val_f):
            return False
        return _OPS[self.op](val_f, float(self.threshold))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InvariantCheck:
        return cls(
            name=str(data["name"]),
            metric=str(data["metric"]),
            op=str(data["op"]),
            threshold=data["threshold"],
        )


@dataclass(frozen=True, slots=True)
class ParetoObjective:
    """Objective axis for Pareto-nondominated selection."""

    metric: str
    direction: Literal["max", "min"] = "max"
    label: str | None = None

    def __post_init__(self) -> None:
        if self.direction not in ("max", "min"):
            raise ValueError("direction must be 'max' or 'min'")

    @property
    def display_name(self) -> str:
        return self.label if self.label is not None else self.metric

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ParetoObjective:
        return cls(
            metric=str(data["metric"]),
            direction=data.get("direction", "max"),
            label=data.get("label"),
        )


DEFAULT_OBJECTIVES: tuple[ParetoObjective, ...] = (
    ParetoObjective("baselines.bayes_value", "max", label="bayes"),
    ParetoObjective("baselines.memoryless_gap", "max", label="mem_gap"),
    ParetoObjective("dynamics.mixing_time", "min", label="mix_time"),
)


@dataclass(frozen=True, slots=True)
class SweepRow:
    """Evaluation outcome for a single sweep candidate."""

    candidate: SweepCandidate
    report: AuditReport
    objective_values: dict[str, float | None]
    invariant_violations: tuple[str, ...]
    warnings: tuple[str, ...]
    is_feasible: bool
    is_pareto: bool

    def to_flat_dict(self) -> dict[str, Any]:
        row: dict[str, Any] = {"name": self.candidate.name}
        for key, value in self.candidate.params.items():
            row[f"param.{key}"] = value
        row["feasible"] = self.is_feasible
        row["pareto"] = self.is_pareto
        for metric, value in self.objective_values.items():
            row[metric] = value
        row["baselines.constant_gap"] = self.report.baselines.constant_gap
        row["baselines.action_entropy_bits"] = self.report.baselines.action_entropy_bits
        row["warnings"] = ";".join(self.warnings)
        row["violations"] = ";".join(self.invariant_violations)
        return row


def _objective_score(value: float | None, direction: Literal["max", "min"]) -> float:
    if value is None or not np.isfinite(value):
        return -float("inf")
    return float(value) if direction == "max" else -float(value)


def _pareto_mask(
    scores: np.ndarray,
    feasible: np.ndarray,
    *,
    tol: float = 1e-12,
) -> np.ndarray:
    """Return boolean mask of Pareto-nondominated feasible rows (all axes maximized)."""
    n = scores.shape[0]
    is_pareto = np.zeros(n, dtype=bool)
    feasible_indices = np.flatnonzero(feasible)
    for i in feasible_indices:
        dominated = False
        for j in feasible_indices:
            if i == j:
                continue
            ge_all = bool(np.all(scores[j] >= scores[i] - tol))
            gt_any = bool(np.any(scores[j] > scores[i] + tol))
            if ge_all and gt_any:
                dominated = True
                break
        if not dominated:
            is_pareto[i] = True
    return is_pareto


@dataclass(frozen=True, slots=True)
class SweepResult:
    """Full output of a parametric environment sweep."""

    rows: tuple[SweepRow, ...]
    objectives: tuple[ParetoObjective, ...]
    hard_invariants: tuple[InvariantCheck, ...]

    @property
    def feasible_rows(self) -> tuple[SweepRow, ...]:
        return tuple(row for row in self.rows if row.is_feasible)

    @property
    def pareto_rows(self) -> tuple[SweepRow, ...]:
        return tuple(row for row in self.rows if row.is_pareto)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_candidates": len(self.rows),
            "n_feasible": len(self.feasible_rows),
            "n_pareto": len(self.pareto_rows),
            "objectives": [
                {
                    "metric": obj.metric,
                    "direction": obj.direction,
                    "label": obj.display_name,
                }
                for obj in self.objectives
            ],
            "pareto_names": [row.candidate.name for row in self.pareto_rows],
            "rows": [
                {
                    "name": row.candidate.name,
                    "params": dict(row.candidate.params),
                    "feasible": row.is_feasible,
                    "pareto": row.is_pareto,
                    "objective_values": dict(row.objective_values),
                    "invariant_violations": list(row.invariant_violations),
                    "warnings": list(row.warnings),
                    "report": row.report.to_dict(),
                }
                for row in self.rows
            ],
        }

    def to_csv(self, *, pareto_only: bool = False) -> str:
        selected = self.pareto_rows if pareto_only else self.rows
        param_keys: list[str] = []
        for row in self.rows:
            for k in row.candidate.params:
                if k not in param_keys:
                    param_keys.append(k)
        fieldnames = (
            ["name"]
            + [f"param.{k}" for k in param_keys]
            + ["feasible", "pareto"]
            + [obj.metric for obj in self.objectives]
            + [
                "baselines.constant_gap",
                "baselines.action_entropy_bits",
                "warnings",
                "violations",
            ]
        )
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in selected:
            flat = row.to_flat_dict()
            writer.writerow({k: flat.get(k, "") for k in fieldnames})
        return buf.getvalue()

    def to_markdown(self, *, pareto_only: bool = False) -> str:
        selected = self.pareto_rows if pareto_only else self.rows
        headers = (
            ["Candidate", "Feasible", "Pareto"]
            + [f"{obj.display_name} ({obj.direction})" for obj in self.objectives]
            + ["Warnings", "Violations"]
        )
        sep = ["---"] * len(headers)
        lines = [
            f"| {' | '.join(headers)} |",
            f"| {' | '.join(sep)} |",
        ]
        for row in selected:
            cells = [
                row.candidate.name,
                "yes" if row.is_feasible else "no",
                "yes" if row.is_pareto else "no",
            ]
            for obj in self.objectives:
                val = row.objective_values.get(obj.metric)
                cells.append("n/a" if val is None else f"{val:.4f}")
            cells.append(", ".join(row.warnings) if row.warnings else "-")
            cells.append(
                ", ".join(row.invariant_violations) if row.invariant_violations else "-"
            )
            lines.append(f"| {' | '.join(cells)} |")
        return "\n".join(lines) + "\n"


def run_sweep(
    candidates: Sequence[SweepCandidate],
    *,
    objectives: Sequence[ParetoObjective] = DEFAULT_OBJECTIVES,
    hard_invariants: Sequence[InvariantCheck] = (),
    audit_kwargs: Mapping[str, Any] | None = None,
) -> SweepResult:
    """Evaluate a sequence of candidates, check invariants, and identify the Pareto front."""
    obj_tuple = tuple(objectives)
    inv_tuple = tuple(hard_invariants)
    kwargs = dict(audit_kwargs or {})

    reports: list[AuditReport] = []
    obj_maps: list[dict[str, float | None]] = []
    violations_list: list[tuple[str, ...]] = []
    feasible_flags: list[bool] = []
    score_rows: list[list[float]] = []

    for candidate in candidates:
        spec = (
            AuditSpec.from_hmm_model(candidate.spec, name=candidate.name)
            if isinstance(candidate.spec, HMMModel)
            else candidate.spec
        )
        report = audit_environment(spec, **kwargs)
        reports.append(report)

        violations = tuple(
            inv.name for inv in inv_tuple if not inv.evaluate(report)
        )
        violations_list.append(violations)
        feasible_flags.append(len(violations) == 0)

        obj_map: dict[str, float | None] = {}
        scores: list[float] = []
        for obj in obj_tuple:
            raw = report.get_metric(obj.metric)
            val = None if raw is None else float(raw)
            obj_map[obj.metric] = val
            scores.append(_objective_score(val, obj.direction))
        obj_maps.append(obj_map)
        score_rows.append(scores)

    if candidates:
        score_mat = np.asarray(score_rows, dtype=np.float64)
        feasible_arr = np.asarray(feasible_flags, dtype=bool)
        pareto_flags = _pareto_mask(score_mat, feasible_arr)
    else:
        pareto_flags = np.zeros(0, dtype=bool)

    rows = tuple(
        SweepRow(
            candidate=cand,
            report=rep,
            objective_values=omap,
            invariant_violations=viol,
            warnings=rep.warnings,
            is_feasible=feas,
            is_pareto=bool(pareto),
        )
        for cand, rep, omap, viol, feas, pareto in zip(
            candidates, reports, obj_maps, violations_list, feasible_flags, pareto_flags
        )
    )
    return SweepResult(
        rows=rows,
        objectives=obj_tuple,
        hard_invariants=inv_tuple,
    )
