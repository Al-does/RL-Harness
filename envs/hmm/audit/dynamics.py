"""Dynamics, mixing, dwell-time, token-entropy, and emission-separability audits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from envs.hmm.audit.spec import AuditSpec
from envs.hmm.model import HMMModel, stationary_distribution


def _shannon_entropy_bits(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    mask = p > 0.0
    if not mask.any():
        return 0.0
    return float(max(0.0, -np.sum(p[mask] * np.log2(p[mask]))))


def _spectral_properties(
    transition_matrix: np.ndarray,
    initial_distribution: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float, int, bool]:
    """Return (stationary, |lambda_2|, spectral_gap, mixing_time, n_unit_eigs, is_ergodic)."""
    n_states = transition_matrix.shape[0]
    if n_states == 1:
        return np.array([1.0], dtype=np.float64), 0.0, 1.0, 1.0, 1, True

    eigvals = np.linalg.eigvals(transition_matrix.T)
    moduli = np.sort(np.abs(eigvals))[::-1]
    second_mod = float(min(moduli[1], 1.0))
    spectral_gap = float(max(0.0, 1.0 - second_mod))
    mixing_time = (
        float(1.0 / spectral_gap) if spectral_gap > 1e-12 else float("inf")
    )
    n_unit = int(np.sum(np.abs(eigvals - 1.0) < 1e-8))
    is_ergodic = bool(n_unit == 1 and second_mod < 1.0 - 1e-9)

    if n_unit == 1:
        pi = stationary_distribution(transition_matrix)
    else:
        # Reducible chain: compute the exact Cesaro limit via binary doubling
        # M_k = (1 / 2^k) sum_{j=0}^{2^k - 1} T^j and P_k = T^{2^k}.
        # After 30 doublings (2^30 > 1e9 steps), start @ P_30 eliminates transient
        # states and (start @ P_30) @ M_30 satisfies ||pi @ T - pi||_1 <= 2 / 2^30 < 2e-9
        # for every communicating class and every period.
        start = (
            np.full(n_states, 1.0 / n_states, dtype=np.float64)
            if initial_distribution is None
            else np.asarray(initial_distribution, dtype=np.float64)
        )
        p_pow = np.maximum(transition_matrix.astype(np.float64, copy=True), 0.0)
        p_pow /= p_pow.sum(axis=1, keepdims=True)
        cesaro = np.eye(n_states, dtype=np.float64)
        for _ in range(30):
            cesaro = 0.5 * (cesaro + cesaro @ p_pow)
            cesaro /= cesaro.sum(axis=1, keepdims=True)
            p_pow = p_pow @ p_pow
            p_pow /= p_pow.sum(axis=1, keepdims=True)
        pi = (start @ p_pow) @ cesaro
        pi = np.maximum(pi, 0.0)
        pi = pi / pi.sum()

    return pi, second_mod, spectral_gap, mixing_time, n_unit, is_ergodic


def _dwell_times(transition_matrix: np.ndarray) -> np.ndarray:
    diag = np.diag(transition_matrix)
    leave = 1.0 - diag
    dwell = np.empty_like(diag, dtype=np.float64)
    for i, prob in enumerate(leave):
        dwell[i] = float(1.0 / prob) if prob > 1e-15 else float("inf")
    return dwell


def _finite_horizon_state_occupancy(
    initial: np.ndarray,
    transition_matrix: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Exact sum_{t=0}^{horizon-1} initial @ T^t."""
    mu = initial.astype(np.float64, copy=True)
    total = np.zeros_like(mu)
    for _ in range(horizon):
        total += mu
        mu = mu @ transition_matrix
    return total


def _min_pairwise_tv(emission_matrix: np.ndarray) -> float:
    n_states = emission_matrix.shape[0]
    if n_states <= 1:
        return 1.0
    min_tv = float("inf")
    for i in range(n_states):
        for j in range(i + 1, n_states):
            tv = 0.5 * float(np.sum(np.abs(emission_matrix[i] - emission_matrix[j])))
            if tv < min_tv:
                min_tv = tv
    return min_tv


@dataclass(frozen=True, slots=True)
class DynamicsReport:
    """Summary of Markov dynamics, mixing, dwell times, and emission separability."""

    stationary_distribution: np.ndarray
    second_eigenvalue_modulus: float
    spectral_gap: float
    mixing_time: float
    n_unit_eigenvalues: int
    is_ergodic: bool
    dwell_times: np.ndarray
    mean_dwell_time: float
    expected_transitions_per_episode: float
    stationary_transitions_per_episode: float
    token_marginal: np.ndarray
    finite_horizon_token_marginal: np.ndarray
    token_entropy_bits: float
    normalized_token_entropy: float
    conditional_token_entropy_bits: float
    token_state_mutual_information_bits: float
    emission_singular_values: np.ndarray
    emission_min_singular_value: float
    emission_condition_number: float
    emission_rank: int
    emission_determinant: float | None
    min_pairwise_emission_tv: float
    per_action_stationary: np.ndarray | None = None
    per_action_second_eigenvalues: np.ndarray | None = None
    per_action_mixing_times: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        def _num(x: float | None) -> float | None:
            if x is None:
                return None
            return None if not np.isfinite(x) else float(x)

        def _arr(a: np.ndarray | None) -> list[Any] | None:
            if a is None:
                return None
            if a.ndim == 1:
                return [_num(float(v)) for v in a]
            return [[_num(float(v)) for v in row] for row in a]

        return {
            "stationary_distribution": _arr(self.stationary_distribution),
            "second_eigenvalue_modulus": _num(self.second_eigenvalue_modulus),
            "spectral_gap": _num(self.spectral_gap),
            "mixing_time": _num(self.mixing_time),
            "n_unit_eigenvalues": int(self.n_unit_eigenvalues),
            "is_ergodic": bool(self.is_ergodic),
            "dwell_times": _arr(self.dwell_times),
            "mean_dwell_time": _num(self.mean_dwell_time),
            "expected_transitions_per_episode": _num(
                self.expected_transitions_per_episode
            ),
            "stationary_transitions_per_episode": _num(
                self.stationary_transitions_per_episode
            ),
            "token_marginal": _arr(self.token_marginal),
            "finite_horizon_token_marginal": _arr(self.finite_horizon_token_marginal),
            "token_entropy_bits": _num(self.token_entropy_bits),
            "normalized_token_entropy": _num(self.normalized_token_entropy),
            "conditional_token_entropy_bits": _num(self.conditional_token_entropy_bits),
            "token_state_mutual_information_bits": _num(
                self.token_state_mutual_information_bits
            ),
            "emission_singular_values": _arr(self.emission_singular_values),
            "emission_min_singular_value": _num(self.emission_min_singular_value),
            "emission_condition_number": _num(self.emission_condition_number),
            "emission_rank": int(self.emission_rank),
            "emission_determinant": _num(self.emission_determinant),
            "min_pairwise_emission_tv": _num(self.min_pairwise_emission_tv),
            "per_action_stationary": _arr(self.per_action_stationary),
            "per_action_second_eigenvalues": _arr(self.per_action_second_eigenvalues),
            "per_action_mixing_times": _arr(self.per_action_mixing_times),
        }


def analyze_dynamics(spec_or_model: AuditSpec | HMMModel) -> DynamicsReport:
    """Compute stationary, spectral, dwell-time, token, and emission diagnostics."""
    spec = (
        AuditSpec.from_hmm_model(spec_or_model)
        if isinstance(spec_or_model, HMMModel)
        else spec_or_model
    )
    if spec.is_controlled:
        ref_transition = spec.transition_matrices.mean(axis=0)
        ref_emission = spec.emission_matrices.mean(axis=0)
        # Exact P(o | s) under uniform actions preserving (T_a, E_a) coupling
        ref_token_from_state = spec.step_kernels().sum(axis=3).mean(axis=0).T
    else:
        ref_transition = spec.transition_matrices[0]
        ref_emission = spec.emission_matrices[0]
        ref_token_from_state = ref_emission

    pi, second_mod, spectral_gap, mixing_time, n_unit, is_ergodic = (
        _spectral_properties(ref_transition, spec.initial_distribution)
    )
    dwell = _dwell_times(ref_transition)
    if np.any(np.isinf(dwell) & (pi > 0.0)):
        mean_dwell = float("inf")
    else:
        finite_mask = pi > 0.0
        mean_dwell = float(np.sum(pi[finite_mask] * dwell[finite_mask]))

    leave_prob = 1.0 - np.diag(ref_transition)
    init_decision = spec.initial_decision_distribution()
    occupancy_sum = _finite_horizon_state_occupancy(
        init_decision, ref_transition, spec.episode_length
    )
    expected_transitions = float(np.dot(occupancy_sum, leave_prob))
    stationary_transitions = float(spec.episode_length * np.dot(pi, leave_prob))

    token_marginal = pi @ ref_token_from_state
    token_marginal = np.maximum(token_marginal, 0.0)
    token_marginal /= token_marginal.sum()

    fh_token_marginal = (occupancy_sum / spec.episode_length) @ ref_token_from_state
    fh_token_marginal = np.maximum(fh_token_marginal, 0.0)
    fh_token_marginal /= fh_token_marginal.sum()

    token_entropy = _shannon_entropy_bits(token_marginal)
    max_entropy = float(np.log2(spec.n_tokens)) if spec.n_tokens > 1 else 0.0
    norm_token_entropy = token_entropy / max_entropy if max_entropy > 0.0 else 0.0

    cond_entropy = float(
        sum(
            pi[s] * _shannon_entropy_bits(ref_token_from_state[s])
            for s in range(spec.n_states)
            if pi[s] > 0.0
        )
    )
    mutual_info = float(max(0.0, token_entropy - cond_entropy))

    svals = np.linalg.svd(ref_emission, compute_uv=False)
    min_sval = float(svals[-1]) if svals.size > 0 else 0.0
    cond_num = (
        float(svals[0] / min_sval) if min_sval > 1e-12 else float("inf")
    )
    rank = int(np.linalg.matrix_rank(ref_emission))
    det = (
        float(abs(np.linalg.det(ref_emission)))
        if ref_emission.shape[0] == ref_emission.shape[1]
        else None
    )
    min_tv = _min_pairwise_tv(ref_emission)

    per_action_stat = None
    per_action_lam2 = None
    per_action_mix = None
    if spec.is_controlled:
        stat_list = []
        lam2_list = []
        mix_list = []
        for a in range(spec.n_actions):
            pi_a, lam2_a, _, mix_a, _, _ = _spectral_properties(
                spec.transition_matrices[a], spec.initial_distribution
            )
            stat_list.append(pi_a)
            lam2_list.append(lam2_a)
            mix_list.append(mix_a)
        per_action_stat = np.stack(stat_list, axis=0)
        per_action_lam2 = np.asarray(lam2_list, dtype=np.float64)
        per_action_mix = np.asarray(mix_list, dtype=np.float64)

    return DynamicsReport(
        stationary_distribution=pi,
        second_eigenvalue_modulus=second_mod,
        spectral_gap=spectral_gap,
        mixing_time=mixing_time,
        n_unit_eigenvalues=n_unit,
        is_ergodic=is_ergodic,
        dwell_times=dwell,
        mean_dwell_time=mean_dwell,
        expected_transitions_per_episode=expected_transitions,
        stationary_transitions_per_episode=stationary_transitions,
        token_marginal=token_marginal,
        finite_horizon_token_marginal=fh_token_marginal,
        token_entropy_bits=token_entropy,
        normalized_token_entropy=norm_token_entropy,
        conditional_token_entropy_bits=cond_entropy,
        token_state_mutual_information_bits=mutual_info,
        emission_singular_values=svals,
        emission_min_singular_value=min_sval,
        emission_condition_number=cond_num,
        emission_rank=rank,
        emission_determinant=det,
        min_pairwise_emission_tv=min_tv,
        per_action_stationary=per_action_stat,
        per_action_second_eigenvalues=per_action_lam2,
        per_action_mixing_times=per_action_mix,
    )
