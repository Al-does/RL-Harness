"""Lumpability, belief-subspace rank/nullspace, and causal-steering diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from envs.hmm.audit.spec import AuditSpec
from envs.hmm.model import HMMModel


def _simplex_tangent_basis(n_states: int) -> np.ndarray:
    """Orthonormal basis of {delta in R^S : sum(delta) = 0}, shape (S - 1, S)."""
    if n_states <= 1:
        return np.zeros((0, n_states), dtype=np.float64)
    proj = np.eye(n_states, dtype=np.float64) - np.full(
        (n_states, n_states), 1.0 / n_states, dtype=np.float64
    )
    u, svals, _ = np.linalg.svd(proj)
    keep = svals > 1e-10
    return u[:, keep].T


def _tangent_rank_and_nullspace(
    functional_rows: np.ndarray,
    tangent_basis: np.ndarray,
    *,
    tol: float = 1e-9,
) -> tuple[int, int, np.ndarray]:
    """Return (rank, null_dim, null_basis) of linear functionals restricted to simplex tangent."""
    n_tangent, n_states = tangent_basis.shape
    if n_tangent == 0:
        return 0, 0, np.zeros((0, n_states), dtype=np.float64)
    mat = np.asarray(functional_rows, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[None, :]
    if mat.shape[0] == 0:
        return 0, n_tangent, tangent_basis.copy()
    projected = mat @ tangent_basis.T  # (m, S - 1)
    # Only request full_matrices when m < n_tangent so Vt is (n_tangent, n_tangent)
    # without ever allocating an (m, m) U matrix for large m.
    _, svals, vt = np.linalg.svd(
        projected, full_matrices=(projected.shape[0] < projected.shape[1])
    )
    rank = int(np.sum(svals > tol))
    null_dim = n_tangent - rank
    null_basis = vt[rank:] @ tangent_basis if null_dim > 0 else np.zeros((0, n_states), dtype=np.float64)
    return rank, null_dim, null_basis


@dataclass(frozen=True, slots=True)
class LumpabilityReport:
    """Exact lumpability / controlled-bisimulation residuals for an aggregation matrix."""

    n_fine_states: int
    n_coarse_states: int
    transition_max_residual: float
    transition_frobenius_residual: float
    emission_max_residual: float
    emission_frobenius_residual: float
    edge_max_residual: float | None
    edge_frobenius_residual: float | None
    reward_max_residual: float
    reward_frobenius_residual: float
    overall_max_residual: float
    per_action_max_residuals: np.ndarray
    is_lumpable: bool
    tolerance: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_fine_states": int(self.n_fine_states),
            "n_coarse_states": int(self.n_coarse_states),
            "transition_max_residual": float(self.transition_max_residual),
            "transition_frobenius_residual": float(self.transition_frobenius_residual),
            "emission_max_residual": float(self.emission_max_residual),
            "emission_frobenius_residual": float(self.emission_frobenius_residual),
            "edge_max_residual": None
            if self.edge_max_residual is None
            else float(self.edge_max_residual),
            "edge_frobenius_residual": None
            if self.edge_frobenius_residual is None
            else float(self.edge_frobenius_residual),
            "reward_max_residual": float(self.reward_max_residual),
            "reward_frobenius_residual": float(self.reward_frobenius_residual),
            "overall_max_residual": float(self.overall_max_residual),
            "per_action_max_residuals": [float(v) for v in self.per_action_max_residuals],
            "is_lumpable": bool(self.is_lumpable),
            "tolerance": float(self.tolerance),
        }


def check_lumpability(
    spec_or_model: AuditSpec | HMMModel,
    aggregation_matrix: np.ndarray,
    *,
    tol: float = 1e-10,
) -> LumpabilityReport:
    """Compute exact lumpability and controlled-bisimulation residuals.

    For a state-aggregation matrix ``L`` of shape ``(S, C)``, checks invariance
    of ``T_a @ L``, ``E_a``, ``edge_matrices[a, o] @ L`` (when edge-emitting),
    and ``reward_matrix`` within each coarse equivalence class.
    """
    spec = (
        AuditSpec.from_hmm_model(spec_or_model)
        if isinstance(spec_or_model, HMMModel)
        else spec_or_model
    )
    agg = np.asarray(aggregation_matrix, dtype=np.float64)
    if agg.ndim != 2 or agg.shape[0] != spec.n_states or agg.shape[1] == 0:
        raise ValueError(
            f"aggregation_matrix must have shape ({spec.n_states}, n_coarse), "
            f"got {agg.shape}"
        )
    if not np.isfinite(agg).all() or (agg < 0.0).any():
        raise ValueError("aggregation_matrix must be finite and non-negative")
    if not np.allclose(agg.sum(axis=1), 1.0, atol=1e-12):
        raise ValueError("each row of aggregation_matrix must sum to one")

    # Orthogonal projector onto col(L)
    u, svals, _ = np.linalg.svd(agg, full_matrices=False)
    keep = svals > 1e-12
    u_col = u[:, keep]
    i_minus_p = np.eye(spec.n_states, dtype=np.float64) - u_col @ u_col.T

    t_max = 0.0
    t_frob_sq = 0.0
    e_max = 0.0
    e_frob_sq = 0.0
    edge_max: float | None = 0.0 if spec.is_edge_emitting else None
    edge_frob_sq = 0.0
    per_action = np.zeros(spec.n_actions, dtype=np.float64)

    r_res = i_minus_p @ spec.reward_matrix
    r_max = float(np.max(np.abs(r_res))) if r_res.size > 0 else 0.0
    r_frob = float(np.linalg.norm(r_res, ord="fro"))

    for a in range(spec.n_actions):
        ta_res = i_minus_p @ (spec.transition_matrices[a] @ agg)
        ta_m = float(np.max(np.abs(ta_res)))
        t_max = max(t_max, ta_m)
        t_frob_sq += float(np.sum(ta_res**2))

        ea_res = i_minus_p @ spec.emission_matrices[a]
        ea_m = float(np.max(np.abs(ea_res)))
        e_max = max(e_max, ea_m)
        e_frob_sq += float(np.sum(ea_res**2))

        ra_m = float(np.max(np.abs(r_res[:, a])))
        a_max = max(ta_m, ea_m, ra_m)

        if spec.edge_matrices is not None:
            assert edge_max is not None
            for o in range(spec.n_tokens):
                ko_res = i_minus_p @ (spec.edge_matrices[a, o] @ agg)
                ko_m = float(np.max(np.abs(ko_res)))
                edge_max = max(edge_max, ko_m)
                edge_frob_sq += float(np.sum(ko_res**2))
                a_max = max(a_max, ko_m)

        per_action[a] = a_max

    edge_frob = float(np.sqrt(edge_frob_sq)) if spec.is_edge_emitting else None
    overall_max = max(t_max, e_max, r_max, 0.0 if edge_max is None else edge_max)

    return LumpabilityReport(
        n_fine_states=spec.n_states,
        n_coarse_states=int(agg.shape[1]),
        transition_max_residual=t_max,
        transition_frobenius_residual=float(np.sqrt(t_frob_sq)),
        emission_max_residual=e_max,
        emission_frobenius_residual=float(np.sqrt(e_frob_sq)),
        edge_max_residual=edge_max,
        edge_frobenius_residual=edge_frob,
        reward_max_residual=r_max,
        reward_frobenius_residual=r_frob,
        overall_max_residual=overall_max,
        per_action_max_residuals=per_action,
        is_lumpable=bool(overall_max <= tol),
        tolerance=float(tol),
    )


@dataclass(frozen=True, slots=True)
class SubspaceReport:
    """Plan-relevant alpha-vector rank, control rank, and unforced belief subspaces."""

    simplex_dim: int
    immediate_reward_rank: int
    immediate_null_dim: int
    immediate_null_basis: np.ndarray
    emission_rank_on_simplex: int
    emission_null_dim: int
    emission_null_basis: np.ndarray
    alpha_value_rank: int
    alpha_decision_rank: int
    unforced_belief_dim: int
    unforced_belief_basis: np.ndarray
    finite_horizon_reward_rank: int
    finite_horizon_null_dim: int
    finite_horizon_null_basis: np.ndarray
    control_rank: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "simplex_dim": int(self.simplex_dim),
            "immediate_reward_rank": int(self.immediate_reward_rank),
            "immediate_null_dim": int(self.immediate_null_dim),
            "immediate_null_basis": [
                [float(x) for x in row] for row in self.immediate_null_basis
            ],
            "emission_rank_on_simplex": int(self.emission_rank_on_simplex),
            "emission_null_dim": int(self.emission_null_dim),
            "emission_null_basis": [
                [float(x) for x in row] for row in self.emission_null_basis
            ],
            "alpha_value_rank": int(self.alpha_value_rank),
            "alpha_decision_rank": int(self.alpha_decision_rank),
            "unforced_belief_dim": int(self.unforced_belief_dim),
            "unforced_belief_basis": [
                [float(x) for x in row] for row in self.unforced_belief_basis
            ],
            "finite_horizon_reward_rank": int(self.finite_horizon_reward_rank),
            "finite_horizon_null_dim": int(self.finite_horizon_null_dim),
            "finite_horizon_null_basis": [
                [float(x) for x in row] for row in self.finite_horizon_null_basis
            ],
            "control_rank": int(self.control_rank),
        }


def analyze_subspaces(
    spec_or_model: AuditSpec | HMMModel,
    *,
    alpha_vectors: np.ndarray | None = None,
    tol: float = 1e-9,
    max_krylov_depth: int | None = None,
) -> SubspaceReport:
    """Detect emission-null, immediate-reward-null, and unforced belief subspaces."""
    spec = (
        AuditSpec.from_hmm_model(spec_or_model)
        if isinstance(spec_or_model, HMMModel)
        else spec_or_model
    )
    tangent = _simplex_tangent_basis(spec.n_states)
    simplex_dim = max(0, spec.n_states - 1)

    imm_rank, imm_null_dim, imm_null_basis = _tangent_rank_and_nullspace(
        spec.reward_matrix.T, tangent, tol=tol
    )

    if spec.is_controlled:
        emiss_rows = spec.emission_matrices.transpose(0, 2, 1).reshape(
            -1, spec.n_states
        )
    else:
        emiss_rows = spec.emission_matrices[0].T
    emiss_rank, emiss_null_dim, emiss_null_basis = _tangent_rank_and_nullspace(
        emiss_rows, tangent, tol=tol
    )

    alphas = (
        spec.reward_matrix.T.copy()
        if alpha_vectors is None
        else np.asarray(alpha_vectors, dtype=np.float64)
    )
    alpha_val_rank, unforced_dim, unforced_basis = _tangent_rank_and_nullspace(
        alphas, tangent, tol=tol
    )
    if alphas.shape[0] > 1:
        diffs = alphas[1:] - alphas[0:1]
        alpha_dec_rank, _, _ = _tangent_rank_and_nullspace(diffs, tangent, tol=tol)
    else:
        alpha_dec_rank = 0

    # Finite-horizon Krylov observability-reward space generated by K[a, o] on R
    kernels = spec.step_kernels()
    depth = (
        min(spec.n_states, spec.episode_length, 6)
        if max_krylov_depth is None
        else max(1, min(int(max_krylov_depth), spec.episode_length))
    )
    span_rows = spec.reward_matrix.T.copy()
    # Orthonormalize nonzero reward span via SVD (avoids inventing directions for zero/rank-deficient R)
    _, svals_init, vt_init = np.linalg.svd(span_rows, full_matrices=False)
    cur_basis = vt_init[svals_init > tol]  # (r, S)
    if cur_basis.shape[0] > 0:
        for _ in range(depth - 1):
            # Backward propagate each vector v by K[a, o] @ v
            propagated = np.einsum("aoij,rj->aori", kernels, cur_basis).reshape(
                -1, spec.n_states
            )
            combined = np.vstack([cur_basis, propagated])
            _, svals, vt = np.linalg.svd(combined, full_matrices=False)
            keep = svals > tol
            new_basis = vt[keep]
            if new_basis.shape[0] <= cur_basis.shape[0]:
                break
            cur_basis = new_basis
            if cur_basis.shape[0] >= spec.n_states:
                break

    fh_rank, fh_null_dim, fh_null_basis = _tangent_rank_and_nullspace(
        cur_basis, tangent, tol=tol
    )

    if spec.n_actions > 1:
        k_diffs = (kernels[1:] - kernels[0:1]).reshape(spec.n_actions - 1, -1)
        svals_ctrl = np.linalg.svd(k_diffs, compute_uv=False)
        control_rank = int(np.sum(svals_ctrl > tol))
    else:
        control_rank = 0

    return SubspaceReport(
        simplex_dim=simplex_dim,
        immediate_reward_rank=imm_rank,
        immediate_null_dim=imm_null_dim,
        immediate_null_basis=imm_null_basis,
        emission_rank_on_simplex=emiss_rank,
        emission_null_dim=emiss_null_dim,
        emission_null_basis=emiss_null_basis,
        alpha_value_rank=alpha_val_rank,
        alpha_decision_rank=alpha_dec_rank,
        unforced_belief_dim=unforced_dim,
        unforced_belief_basis=unforced_basis,
        finite_horizon_reward_rank=fh_rank,
        finite_horizon_null_dim=fh_null_dim,
        finite_horizon_null_basis=fh_null_basis,
        control_rank=control_rank,
    )


@dataclass(frozen=True, slots=True)
class SteeringReport:
    """Causal-steering boundary sensitivity and counterfactual support yield."""

    n_beliefs_evaluated: int
    mean_action_margin: float
    median_action_margin: float
    min_flip_norm_median: float
    boundary_sensitivity_by_delta: dict[float, float]
    support_floor: float
    action_support: np.ndarray
    n_supported_actions: int
    counterfactual_pair_yield: float
    supported_step_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_beliefs_evaluated": int(self.n_beliefs_evaluated),
            "mean_action_margin": float(self.mean_action_margin),
            "median_action_margin": float(self.median_action_margin),
            "min_flip_norm_median": None
            if not np.isfinite(self.min_flip_norm_median)
            else float(self.min_flip_norm_median),
            "boundary_sensitivity_by_delta": {
                str(d): float(v) for d, v in self.boundary_sensitivity_by_delta.items()
            },
            "support_floor": float(self.support_floor),
            "action_support": [float(v) for v in self.action_support],
            "n_supported_actions": int(self.n_supported_actions),
            "counterfactual_pair_yield": float(self.counterfactual_pair_yield),
            "supported_step_fraction": float(self.supported_step_fraction),
        }


def analyze_steering(
    spec: AuditSpec,
    *,
    alpha_vectors: np.ndarray,
    alpha_actions: np.ndarray,
    beliefs: np.ndarray,
    perturbation_deltas: Sequence[float] = (0.01, 0.05, 0.1),
    support_floor: float = 0.05,
    softmax_temperature: float | None = None,
    alpha_schedule: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    belief_horizons: np.ndarray | None = None,
) -> SteeringReport:
    """Compute action-boundary margin sensitivity and counterfactual support yield."""
    b_arr = np.asarray(beliefs, dtype=np.float64)
    if b_arr.ndim == 1:
        b_arr = b_arr[None, :]
    n_beliefs = int(b_arr.shape[0])
    n_actions = spec.n_actions
    n_states = spec.n_states

    q_vals = np.full((n_beliefs, n_actions), -float("inf"), dtype=np.float64)
    active_vecs = np.zeros((n_beliefs, n_actions, n_states), dtype=np.float64)
    best_actions = np.zeros(n_beliefs, dtype=np.int64)

    def _fill_q_for_indices(
        row_idx: np.ndarray,
        step_alphas: np.ndarray,
        step_actions: np.ndarray,
    ) -> None:
        sub_b = b_arr[row_idx]
        # Match _rollout_alpha_policy tie-breaking (first maximizing alpha vector)
        all_scores = sub_b @ step_alphas.T  # (n_sub, K)
        best_actions[row_idx] = step_actions[np.argmax(all_scores, axis=1)]
        for a in range(n_actions):
            mask = step_actions == a
            if not np.any(mask):
                continue
            vecs = step_alphas[mask]
            scores = sub_b @ vecs.T  # (n_sub, K_a)
            best_idx = np.argmax(scores, axis=1)
            q_vals[row_idx, a] = scores[np.arange(row_idx.size), best_idx]
            active_vecs[row_idx, a, :] = vecs[best_idx]

    if alpha_schedule is not None and belief_horizons is not None:
        h_arr = np.asarray(belief_horizons, dtype=np.int64)
        for h_idx in np.unique(h_arr):
            rows = np.flatnonzero(h_arr == h_idx)
            step_alphas, step_actions = alpha_schedule[int(h_idx)]
            _fill_q_for_indices(rows, step_alphas, step_actions)
    else:
        _fill_q_for_indices(np.arange(n_beliefs), alpha_vectors, alpha_actions)

    # Tangent projection matrix P_T = I - (1/S) 1 1^T
    p_t = np.eye(n_states, dtype=np.float64) - np.full(
        (n_states, n_states), 1.0 / n_states, dtype=np.float64
    )

    margins = np.zeros(n_beliefs, dtype=np.float64)
    min_flip_norms = np.full(n_beliefs, float("inf"), dtype=np.float64)

    if n_actions > 1:
        for i in range(n_beliefs):
            a1 = int(best_actions[i])
            q1 = q_vals[i, a1]
            v1 = active_vecs[i, a1]
            second_q = -float("inf")
            min_norm = float("inf")
            for a in range(n_actions):
                if a == a1 or not np.isfinite(q_vals[i, a]):
                    continue
                if q_vals[i, a] > second_q:
                    second_q = q_vals[i, a]
                gap = max(0.0, q1 - q_vals[i, a])
                diff_tan = p_t @ (v1 - active_vecs[i, a])
                denom = float(np.linalg.norm(diff_tan))
                if denom > 1e-12:
                    flip_norm = gap / denom
                    if flip_norm < min_norm:
                        min_norm = flip_norm
            margins[i] = max(0.0, q1 - second_q) if np.isfinite(second_q) else 0.0
            min_flip_norms[i] = min_norm

    sensitivity: dict[float, float] = {}
    for d in perturbation_deltas:
        d_f = float(d)
        sensitivity[d_f] = float(np.mean(min_flip_norms <= d_f))

    if softmax_temperature is not None and softmax_temperature > 0.0:
        finite_q = np.where(np.isfinite(q_vals), q_vals, -1e9)
        shifted = (finite_q - np.max(finite_q, axis=1, keepdims=True)) / float(
            softmax_temperature
        )
        probs = np.exp(shifted)
        probs /= np.sum(probs, axis=1, keepdims=True)
        action_support = np.mean(probs, axis=0)
    else:
        counts = np.bincount(best_actions, minlength=n_actions).astype(np.float64)
        action_support = counts / max(1, n_beliefs)

    supported_mask = action_support >= float(support_floor)
    n_supported = int(np.sum(supported_mask))
    if n_actions > 1:
        pair_yield = float(
            (n_supported * max(0, n_supported - 1)) / (n_actions * (n_actions - 1))
        )
    else:
        pair_yield = 0.0
    supported_step_frac = (
        float(np.sum(action_support[supported_mask])) if n_supported >= 2 else 0.0
    )

    return SteeringReport(
        n_beliefs_evaluated=n_beliefs,
        mean_action_margin=float(np.mean(margins)),
        median_action_margin=float(np.median(margins)),
        min_flip_norm_median=float(np.median(min_flip_norms)),
        boundary_sensitivity_by_delta=sensitivity,
        support_floor=float(support_floor),
        action_support=action_support,
        n_supported_actions=n_supported,
        counterfactual_pair_yield=pair_yield,
        supported_step_fraction=supported_step_frac,
    )


@dataclass(frozen=True, slots=True)
class GeometryReport:
    """Combined lumpability, subspace, and optional causal-steering report."""

    subspaces: SubspaceReport
    lumpability: LumpabilityReport | None = None
    steering: SteeringReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "subspaces": self.subspaces.to_dict(),
            "lumpability": None
            if self.lumpability is None
            else self.lumpability.to_dict(),
            "steering": None if self.steering is None else self.steering.to_dict(),
        }
