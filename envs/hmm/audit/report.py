"""Unified AuditReport and audit_environment(...) entrypoint."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from typing import Any

import numpy as np

from envs.hmm.audit.baselines import BaselinesReport, evaluate_baselines
from envs.hmm.audit.dynamics import DynamicsReport, analyze_dynamics
from envs.hmm.audit.geometry import (
    GeometryReport,
    analyze_steering,
    analyze_subspaces,
    check_lumpability,
)
from envs.hmm.audit.spec import AuditSpec
from envs.hmm.model import HMMModel


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Complete deterministic CPU audit scorecard for an HMM or POMDP."""

    name: str
    n_states: int
    n_tokens: int
    n_actions: int
    is_controlled: bool
    is_edge_emitting: bool
    episode_length: int
    delay: int
    reset_emission: bool
    dynamics: DynamicsReport
    baselines: BaselinesReport
    geometry: GeometryReport
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metadata": {
                "n_states": int(self.n_states),
                "n_tokens": int(self.n_tokens),
                "n_actions": int(self.n_actions),
                "is_controlled": bool(self.is_controlled),
                "is_edge_emitting": bool(self.is_edge_emitting),
                "episode_length": int(self.episode_length),
                "delay": int(self.delay),
                "reset_emission": bool(self.reset_emission),
            },
            "dynamics": self.dynamics.to_dict(),
            "baselines": self.baselines.to_dict(),
            "geometry": self.geometry.to_dict(),
            "warnings": list(self.warnings),
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def get_metric(self, path: str) -> Any:
        """Resolve a dotted metric path such as 'baselines.memoryless_gap'."""
        current: Any = self.to_dict()
        for part in path.split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                raise KeyError(f"unknown audit metric path: {path!r}")
        return current

    def to_markdown(self) -> str:
        d = self.dynamics
        b = self.baselines
        g = self.geometry
        s = g.subspaces
        lines = [
            f"# HMM Audit: {self.name}",
            "",
            (
                f"- **Structure:** {self.n_states} states, {self.n_tokens} tokens, "
                f"{self.n_actions} actions ({'controlled' if self.is_controlled else 'passive'}, "
                f"{'edge-emitting' if self.is_edge_emitting else 'state-emitting'})"
            ),
            (
                f"- **Lifecycle:** `episode_length={self.episode_length}`, "
                f"`delay={self.delay}`, `reset_emission={self.reset_emission}`"
            ),
            (
                f"- **Warnings:** {', '.join(self.warnings) if self.warnings else 'none'}"
            ),
            "",
            "## Dynamics",
            "",
            f"- Spectral gap: `{d.spectral_gap:.6f}` (`|lambda_2| = {d.second_eigenvalue_modulus:.6f}`, mixing time = `{d.mixing_time:.3f}`)",
            f"- Mean dwell time: `{d.mean_dwell_time:.3f}` (expected transitions/episode: `{d.expected_transitions_per_episode:.2f}`)",
            f"- Token entropy: `{d.token_entropy_bits:.4f}` bits (`{d.normalized_token_entropy:.3f}` normalized), `H(O|S) = {d.conditional_token_entropy_bits:.4f}` bits, `I(S;O) = {d.token_state_mutual_information_bits:.4f}` bits",
            f"- Emission separability: rank `{d.emission_rank}`, cond `{d.emission_condition_number:.3f}`, min pairwise TV `{d.min_pairwise_emission_tv:.4f}`",
            "",
            "## Reference Baselines (per-step return)",
            "",
            "| Policy | Per-step | Episode return | Method |",
            "| :--- | ---: | ---: | :--- |",
            f"| Random | {b.random_value:.6f} | {b.random_episode_return:.3f} | exact |",
            f"| Best constant (a={b.best_constant_action}) | {b.best_constant_value:.6f} | {b.best_constant_episode_return:.3f} | exact |",
            f"| Memoryless (k=1) | {b.memoryless_value:.6f} | {b.memoryless_episode_return:.3f} | {b.memoryless_method} |",
        ]
        for k, val in sorted(b.suffix_values.items()):
            if k == 1:
                continue
            lines.append(
                f"| Suffix (k={k}) | {val:.6f} | {val * self.episode_length:.3f} | {b.suffix_methods[k]} |"
            )
        lines.append(
            f"| Bayes reference | {b.bayes_value:.6f} | {b.bayes_episode_return:.3f} | {b.bayes_method} |"
        )
        if b.fib_upper_bound is not None:
            lines.append(
                f"| FIB upper bound | {b.fib_upper_bound:.6f} | {b.fib_upper_bound * self.episode_length:.3f} | exact_upper |"
            )
        lines.extend(
            [
                "",
                f"- Constant gap: `{b.constant_gap:.6f}`, Memoryless gap: `{b.memoryless_gap:.6f}`",
                f"- Action entropy: `{b.action_entropy_bits:.4f}` bits (`{b.normalized_action_entropy:.3f}` normalized, max action freq = `{b.max_action_frequency:.4f}`)",
                "",
                "## Geometry",
                "",
                f"- Simplex dim: `{s.simplex_dim}`, immediate reward rank: `{s.immediate_reward_rank}` (null dim `{s.immediate_null_dim}`), emission null dim: `{s.emission_null_dim}`",
                f"- Alpha value rank: `{s.alpha_value_rank}`, decision rank: `{s.alpha_decision_rank}`, unforced belief dim: `{s.unforced_belief_dim}`, control rank: `{s.control_rank}`",
            ]
        )
        if g.lumpability is not None:
            lp = g.lumpability
            lines.append(
                f"- Lumpability ({lp.n_fine_states}->{lp.n_coarse_states}): "
                f"`is_lumpable={lp.is_lumpable}`, max residual `{lp.overall_max_residual:.3e}`"
            )
        if g.steering is not None:
            st = g.steering
            lines.append(
                f"- Steering: median margin `{st.median_action_margin:.4f}`, "
                f"supported actions `{st.n_supported_actions}/{self.n_actions}`, "
                f"counterfactual pair yield `{st.counterfactual_pair_yield:.3f}`"
            )
        return "\n".join(lines) + "\n"


def audit_environment(
    spec_or_model: AuditSpec | HMMModel,
    *,
    suffix_ks: Sequence[int] = (1, 2, 3, 4),
    n_episodes: int = 128,
    seed: int = 42,
    aggregation_matrix: np.ndarray | None = None,
    compute_steering: bool = False,
    perturbation_deltas: Sequence[float] = (0.01, 0.05, 0.1),
    support_floor: float = 0.05,
    softmax_temperature: float | None = None,
    constant_tol: float = 1e-3,
    action_collapse_threshold: float = 0.95,
    shortcut_capture_threshold: float = 0.95,
    pbvi_beliefs: int = 128,
    pbvi_max_iters: int = 64,
    max_exact_suffix_states: int = 4096,
    lumpability_tol: float = 1e-10,
    subspace_tol: float = 1e-9,
) -> AuditReport:
    """Run the full deterministic CPU environment audit on an AuditSpec or HMMModel."""
    spec = (
        AuditSpec.from_hmm_model(spec_or_model)
        if isinstance(spec_or_model, HMMModel)
        else spec_or_model
    )
    dynamics = analyze_dynamics(spec)
    baselines = evaluate_baselines(
        spec,
        suffix_ks=suffix_ks,
        n_episodes=n_episodes,
        seed=seed,
        constant_tol=constant_tol,
        action_collapse_threshold=action_collapse_threshold,
        shortcut_capture_threshold=shortcut_capture_threshold,
        pbvi_beliefs=pbvi_beliefs,
        pbvi_max_iters=pbvi_max_iters,
        max_exact_suffix_states=max_exact_suffix_states,
    )
    subspaces = analyze_subspaces(
        spec,
        alpha_vectors=baselines.alpha_vectors,
        tol=subspace_tol,
    )
    agg = (
        aggregation_matrix
        if aggregation_matrix is not None
        else spec.aggregation_matrix
    )
    lumpability = (
        check_lumpability(spec, agg, tol=lumpability_tol)
        if agg is not None
        else None
    )
    steering = (
        analyze_steering(
            spec,
            alpha_vectors=baselines.alpha_vectors,
            alpha_actions=baselines.alpha_actions,
            beliefs=baselines.sampled_beliefs,
            perturbation_deltas=perturbation_deltas,
            support_floor=support_floor,
            softmax_temperature=softmax_temperature,
            alpha_schedule=baselines.alpha_schedule,
            belief_horizons=baselines.sampled_belief_horizons,
        )
        if compute_steering
        else None
    )
    geometry = GeometryReport(
        subspaces=subspaces,
        lumpability=lumpability,
        steering=steering,
    )

    warnings: list[str] = []
    if baselines.constant_action_degenerate:
        warnings.append("constant_action_degenerate")
    if baselines.action_collapse:
        warnings.append("action_collapse")
    if baselines.short_suffix_shortcut:
        warnings.append("short_suffix_shortcut")
    if not dynamics.is_ergodic:
        warnings.append("non_ergodic")
    if subspaces.emission_null_dim > 0:
        warnings.append("emission_null_subspace")
    if subspaces.unforced_belief_dim > 0:
        warnings.append("unforced_belief_coordinates")
    if spec.is_controlled and subspaces.control_rank == 0:
        warnings.append("control_rank_collapse")
    if lumpability is not None and not lumpability.is_lumpable:
        warnings.append("not_lumpable")

    return AuditReport(
        name=spec.name,
        n_states=spec.n_states,
        n_tokens=spec.n_tokens,
        n_actions=spec.n_actions,
        is_controlled=spec.is_controlled,
        is_edge_emitting=spec.is_edge_emitting,
        episode_length=spec.episode_length,
        delay=spec.delay,
        reset_emission=spec.reset_emission,
        dynamics=dynamics,
        baselines=baselines,
        geometry=geometry,
        warnings=tuple(warnings),
    )
