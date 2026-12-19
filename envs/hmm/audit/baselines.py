"""Horizon-matched reference-policy brackets, Bayes/PBVI solvers, and action entropy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import itertools
from typing import Any

import numpy as np

from envs.hmm.audit.spec import AuditSpec
from envs.hmm.model import HMMModel


def _entropy_bits(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    mask = p > 0.0
    if not mask.any():
        return 0.0
    return float(max(0.0, -np.sum(p[mask] * np.log2(p[mask]))))


def _sample_categorical(rng: np.random.Generator, probs: np.ndarray) -> int:
    total = float(probs.sum())
    if total <= 0.0:
        return int(rng.integers(len(probs)))
    cdf = np.cumsum(probs / total)
    idx = int(np.searchsorted(cdf, rng.random(), side="right"))
    return min(idx, len(probs) - 1)


def _initial_token_vectors(spec: AuditSpec) -> tuple[bool, np.ndarray]:
    """Return (has_reset_visible, init_vectors).

    When ``has_reset_visible`` is True, ``init_vectors`` has shape ``(O, S)``
    giving the unnormalized joint belief mass after observing reset token ``o``.
    When False, ``init_vectors`` has shape ``(1, S)`` equal to ``[initial_distribution]``.
    """
    has_reset_visible = bool(spec.reset_emission and spec.delay == 0)
    if not has_reset_visible:
        return False, spec.initial_distribution[None, :].copy()
    if spec.is_edge_emitting:
        assert spec.reset_edge_matrices is not None
        vecs = np.einsum("i,oij->oj", spec.initial_distribution, spec.reset_edge_matrices)
        return True, vecs
    # State-emitting, reset_emission=True, delay=0
    vecs = spec.initial_distribution[None, :] * spec.emission_matrices[0].T
    return True, vecs


def _exact_random_value(spec: AuditSpec) -> float:
    t_avg = spec.transition_matrices.mean(axis=0)
    r_avg = spec.reward_matrix.mean(axis=1)
    mu = spec.initial_decision_distribution()
    total = 0.0
    for _ in range(spec.episode_length):
        total += float(np.dot(mu, r_avg))
        mu = mu @ t_avg
    return total / spec.episode_length


def _exact_constant_action_values(spec: AuditSpec) -> np.ndarray:
    init_mu = spec.initial_decision_distribution()
    values = np.empty(spec.n_actions, dtype=np.float64)
    for a in range(spec.n_actions):
        t_a = spec.transition_matrices[a]
        r_a = spec.reward_matrix[:, a]
        mu = init_mu.copy()
        total = 0.0
        for _ in range(spec.episode_length):
            total += float(np.dot(mu, r_a))
            mu = mu @ t_a
        values[a] = total / spec.episode_length
    return values


def _exact_passive_k_suffix(
    spec: AuditSpec,
    k: int,
    kernels: np.ndarray,
) -> float:
    """Exact optimal finite-horizon k-token suffix policy value for a passive HMM."""
    h = spec.episode_length
    k_eff = min(k, h)
    k0 = kernels[0]  # (O, S, S)
    t0 = spec.transition_matrices[0]
    r_mat = spec.reward_matrix  # (S, A)

    has_reset_visible, init_vecs = _initial_token_vectors(spec)

    total_reward = 0.0

    if has_reset_visible:
        # Step t = 0..min(k-2, h-1): prefixes of length 1..min(k-1, h)
        # Step t = k-1 (if h >= k): full length-k suffixes from reset
        cur = init_vecs  # shape (O^1, S)
        for length in range(1, min(k_eff, h) + 1):
            if length < k_eff:
                # Prefix of length < k occurs only at step t = length - 1
                total_reward += float(np.sum(np.max(cur @ r_mat, axis=1)))
            else:
                # Full length-k suffix: combine t = k-1 (cur) and t = k..h-1
                full_mass = cur.copy()
                if h > k_eff:
                    # Sum marginal state distributions mu_{t-k} for t = k..h-1
                    mu = spec.initial_decision_distribution()
                    m_sum = np.zeros_like(mu)
                    for _ in range(h - k_eff):
                        m_sum += mu
                        mu = mu @ t0
                    # Push m_sum forward k_eff steps through all O^{k_eff} suffixes
                    steady = m_sum[None, :]
                    for _ in range(k_eff):
                        steady = np.einsum("ns,osj->noj", steady, k0).reshape(-1, spec.n_states)
                    full_mass += steady
                total_reward += float(np.sum(np.max(full_mass @ r_mat, axis=1)))
                break
            if length < min(k_eff, h):
                cur = np.einsum("ns,osj->noj", cur, k0).reshape(-1, spec.n_states)
    else:
        # Step t = 0: empty visible suffix ()
        total_reward += float(np.max(spec.initial_distribution @ r_mat))
        if h > 1:
            # Prefixes of length 1..min(k-1, h-1) occur at steps t = 1..min(k-1, h-1)
            cur = spec.initial_distribution[None, :]
            max_step = min(k_eff, h - 1)
            for length in range(1, max_step + 1):
                cur = np.einsum("ns,osj->noj", cur, k0).reshape(-1, spec.n_states)
                if length < k_eff:
                    total_reward += float(np.sum(np.max(cur @ r_mat, axis=1)))
                else:
                    # Full length-k suffix: combine t = k (cur) and t = k+1..h-1
                    full_mass = cur.copy()
                    if h > k_eff + 1:
                        mu = spec.initial_distribution @ t0
                        m_sum = np.zeros_like(mu)
                        for _ in range(h - k_eff - 1):
                            m_sum += mu
                            mu = mu @ t0
                        steady = m_sum[None, :]
                        for _ in range(k_eff):
                            steady = np.einsum("ns,osj->noj", steady, k0).reshape(-1, spec.n_states)
                        full_mass += steady
                    total_reward += float(np.sum(np.max(full_mass @ r_mat, axis=1)))
                    break

    return total_reward / h


def _mc_passive_k_suffix(
    spec: AuditSpec,
    k: int,
    kernels: np.ndarray,
    *,
    n_episodes: int,
    seed: int,
) -> float:
    """Split-sample Monte Carlo estimate for passive k-suffix when O^k is large."""
    rng = np.random.default_rng(seed)
    h = spec.episode_length
    k0 = kernels[0]
    r_mat = spec.reward_matrix
    has_reset_visible, init_vecs = _initial_token_vectors(spec)
    init_probs = init_vecs.sum(axis=1)

    n_fit = max(1, n_episodes // 2)
    n_eval = max(1, n_episodes - n_fit)

    # Fit phase: accumulate exact belief vectors per observed suffix
    suffix_beliefs: dict[tuple[int, ...], np.ndarray] = {}
    for _ in range(n_fit):
        history: list[int] = []
        if has_reset_visible:
            o0 = _sample_categorical(rng, init_probs)
            b = init_vecs[o0] / init_probs[o0]
            history.append(o0)
        else:
            b = spec.initial_distribution.copy()
        for t in range(h):
            key = tuple(history[-k:])
            if key not in suffix_beliefs:
                suffix_beliefs[key] = b.copy()
            else:
                suffix_beliefs[key] += b
            if t + 1 < h:
                next_vecs = np.einsum("s,osj->oj", b, k0)
                obs_probs = next_vecs.sum(axis=1)
                o_next = _sample_categorical(rng, obs_probs)
                b = next_vecs[o_next] / obs_probs[o_next]
                history.append(o_next)

    default_action = int(np.argmax(_exact_constant_action_values(spec)))
    policy = {
        key: int(np.argmax(vec @ r_mat)) for key, vec in suffix_beliefs.items()
    }

    # Eval phase: unbiased Rao-Blackwellized evaluation on independent episodes
    total = 0.0
    for _ in range(n_eval):
        history = []
        if has_reset_visible:
            o0 = _sample_categorical(rng, init_probs)
            b = init_vecs[o0] / init_probs[o0]
            history.append(o0)
        else:
            b = spec.initial_distribution.copy()
        for t in range(h):
            key = tuple(history[-k:])
            a = policy.get(key, default_action)
            total += float(np.dot(b, r_mat[:, a]))
            if t + 1 < h:
                next_vecs = np.einsum("s,osj->oj", b, k0)
                obs_probs = next_vecs.sum(axis=1)
                o_next = _sample_categorical(rng, obs_probs)
                b = next_vecs[o_next] / obs_probs[o_next]
                history.append(o_next)

    return total / (n_eval * h)


def _build_suffix_automaton(
    n_tokens: int,
    k: int,
    has_reset_visible: bool,
) -> tuple[list[tuple[int, ...]], np.ndarray, dict[tuple[int, ...], int]]:
    """Build deterministic suffix-context transition table of shape (n_ctx, O)."""
    contexts: list[tuple[int, ...]] = []
    if not has_reset_visible:
        contexts.append(())
    for length in range(1, k + 1):
        for tup in itertools.product(range(n_tokens), repeat=length):
            contexts.append(tup)
    ctx_to_idx = {ctx: i for i, ctx in enumerate(contexts)}
    next_ctx = np.empty((len(contexts), n_tokens), dtype=np.int64)
    for i, ctx in enumerate(contexts):
        for o in range(n_tokens):
            nxt = (*ctx, o)[-k:]
            next_ctx[i, o] = ctx_to_idx[nxt]
    return contexts, next_ctx, ctx_to_idx


def _evaluate_controlled_suffix_policy(
    spec: AuditSpec,
    policy: np.ndarray,
    next_ctx: np.ndarray,
    init_dist: np.ndarray,
    kernels: np.ndarray,
) -> float:
    """Exact finite-horizon evaluation of a deterministic k-suffix policy."""
    h = spec.episode_length
    n_ctx, n_states = init_dist.shape
    r_mat = spec.reward_matrix  # (S, A)
    dist = init_dist.copy()
    total = 0.0
    for step in range(h):
        # Reward: sum_c dist[c] @ R[:, policy[c]]
        r_sel = r_mat[:, policy].T  # (n_ctx, S)
        total += float(np.sum(dist * r_sel))
        if step + 1 < h:
            # Transition: for each context c and obs o, push dist[c] through K[policy[c], o]
            k_sel = kernels[policy]  # (n_ctx, O, S, S)
            pushed = np.einsum("cs,cosj->coj", dist, k_sel)  # (n_ctx, O, S)
            nxt = np.zeros((n_ctx, n_states), dtype=np.float64)
            np.add.at(nxt, next_ctx, pushed)
            dist = nxt
    return total / h


def _solve_controlled_k_suffix(
    spec: AuditSpec,
    k: int,
    kernels: np.ndarray,
    *,
    seed: int,
    max_exact_policies: int = 4096,
    max_exact_contexts: int = 256,
    n_restarts: int = 8,
) -> tuple[float, str]:
    """Solve deterministic k-suffix policy for a controlled POMDP."""
    has_reset_visible, init_vecs = _initial_token_vectors(spec)
    # Estimate context count: (1 if not has_reset_visible else 0) + sum_{j=1}^k O^j
    n_ctx_est = (0 if has_reset_visible else 1) + sum(
        spec.n_tokens**j for j in range(1, k + 1)
    )
    if n_ctx_est > max_exact_contexts:
        # Fall back to constant-action lower bound when suffix space is huge
        best_const = float(np.max(_exact_constant_action_values(spec)))
        return best_const, "fallback_constant"

    contexts, next_ctx, ctx_to_idx = _build_suffix_automaton(
        spec.n_tokens, k, has_reset_visible
    )
    n_ctx = len(contexts)
    init_dist = np.zeros((n_ctx, spec.n_states), dtype=np.float64)
    if has_reset_visible:
        for o in range(spec.n_tokens):
            init_dist[ctx_to_idx[(o,)]] = init_vecs[o]
    else:
        init_dist[ctx_to_idx[()]] = spec.initial_distribution

    n_total_policies = spec.n_actions**n_ctx
    if n_total_policies <= max_exact_policies:
        best_val = -float("inf")
        for tup in itertools.product(range(spec.n_actions), repeat=n_ctx):
            pol = np.asarray(tup, dtype=np.int64)
            val = _evaluate_controlled_suffix_policy(
                spec, pol, next_ctx, init_dist, kernels
            )
            if val > best_val:
                best_val = val
        return best_val, "exact"

    # Coordinate ascent from best constant action + random restarts
    rng = np.random.default_rng(seed + 1009 * k)
    const_vals = _exact_constant_action_values(spec)
    best_const_a = int(np.argmax(const_vals))

    starts = [np.full(n_ctx, best_const_a, dtype=np.int64)]
    for _ in range(n_restarts):
        starts.append(rng.integers(0, spec.n_actions, size=n_ctx, dtype=np.int64))

    best_overall = -float("inf")
    for pol in starts:
        cur_val = _evaluate_controlled_suffix_policy(
            spec, pol, next_ctx, init_dist, kernels
        )
        for _ in range(4):
            improved = False
            for c in range(n_ctx):
                orig_a = int(pol[c])
                best_a = orig_a
                for a in range(spec.n_actions):
                    if a == orig_a:
                        continue
                    pol[c] = a
                    val = _evaluate_controlled_suffix_policy(
                        spec, pol, next_ctx, init_dist, kernels
                    )
                    if val > cur_val + 1e-12:
                        cur_val = val
                        best_a = a
                        improved = True
                pol[c] = best_a
            if not improved:
                break
        if cur_val > best_overall:
            best_overall = cur_val

    return best_overall, "best_found"


def _fib_and_qmdp_upper_bounds(
    spec: AuditSpec,
    kernels: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Exact finite-horizon FIB and QMDP upper bounds (and FIB alpha-vectors)."""
    h = spec.episode_length
    r_mat = spec.reward_matrix  # (S, A)
    has_reset_visible, init_vecs = _initial_token_vectors(spec)

    # QMDP backward induction
    v_qmdp = np.zeros(spec.n_states, dtype=np.float64)
    q_qmdp = np.zeros((spec.n_states, spec.n_actions), dtype=np.float64)
    for _ in range(h):
        q_qmdp = r_mat + np.einsum("aij,j->ia", spec.transition_matrices, v_qmdp)
        v_qmdp = np.max(q_qmdp, axis=1)
    if has_reset_visible:
        qmdp_total = float(np.sum(np.max(init_vecs @ q_qmdp, axis=1)))
    else:
        qmdp_total = float(np.max(spec.initial_distribution @ q_qmdp))

    # FIB backward induction: alpha[a, s]
    alpha = np.zeros((spec.n_actions, spec.n_states), dtype=np.float64)
    for _ in range(h):
        # next_q[a, o, a', s] = sum_{s'} K[a, o, s, s'] * alpha[a', s']
        next_q = np.einsum("aoij,bj->aobi", kernels, alpha)
        best_next = np.max(next_q, axis=2).sum(axis=1)  # (A, S)
        alpha = r_mat.T + best_next
    if has_reset_visible:
        fib_total = float(np.sum(np.max(init_vecs @ alpha.T, axis=1)))
    else:
        fib_total = float(np.max(spec.initial_distribution @ alpha.T))

    return fib_total / h, qmdp_total / h, alpha


def _collect_reachable_beliefs(
    spec: AuditSpec,
    kernels: np.ndarray,
    fib_alpha: np.ndarray,
    *,
    n_beliefs: int,
    seed: int,
) -> np.ndarray:
    """Collect a diverse deterministic set of reachable beliefs on the simplex."""
    rng = np.random.default_rng(seed)
    has_reset_visible, init_vecs = _initial_token_vectors(spec)
    init_probs = init_vecs.sum(axis=1)

    beliefs: list[np.ndarray] = [spec.initial_distribution.copy()]
    for s in range(spec.n_states):
        e = np.zeros(spec.n_states, dtype=np.float64)
        e[s] = 1.0
        beliefs.append(e)
    if has_reset_visible:
        for o in range(spec.n_tokens):
            if init_probs[o] > 1e-12:
                beliefs.append(init_vecs[o] / init_probs[o])

    def _try_add(b: np.ndarray) -> None:
        if len(beliefs) >= n_beliefs:
            return
        for existing in beliefs:
            if np.sum(np.abs(b - existing)) < 1e-3:
                return
        beliefs.append(b.copy())

    rollout_len = min(spec.episode_length, 64)
    modes = ("fib", "random", "mixed")
    ep = 0
    while len(beliefs) < n_beliefs and ep < 64:
        mode = modes[ep % len(modes)]
        ep += 1
        if has_reset_visible:
            o0 = _sample_categorical(rng, init_probs)
            b = init_vecs[o0] / init_probs[o0]
        else:
            b = spec.initial_distribution.copy()
        _try_add(b)
        for _ in range(rollout_len):
            if len(beliefs) >= n_beliefs:
                break
            if mode == "fib" or (mode == "mixed" and rng.random() < 0.7):
                a = int(np.argmax(fib_alpha @ b))
            else:
                a = int(rng.integers(spec.n_actions))
            next_vecs = np.einsum("s,osj->oj", b, kernels[a])
            obs_probs = next_vecs.sum(axis=1)
            o_next = _sample_categorical(rng, obs_probs)
            if obs_probs[o_next] <= 0.0:
                break
            b = next_vecs[o_next] / obs_probs[o_next]
            _try_add(b)

    return np.stack(beliefs[:n_beliefs], axis=0)


def _run_pbvi(
    spec: AuditSpec,
    kernels: np.ndarray,
    belief_points: np.ndarray,
    *,
    max_iters: int,
) -> tuple[np.ndarray, np.ndarray, bool, list[tuple[np.ndarray, np.ndarray]]]:
    """Run finite-horizon Point-Based Value Iteration.

    Returns ``(alpha_vectors, alpha_actions, is_full_horizon, schedule)``, where
    ``schedule[d - 1]`` holds ``(alphas, actions)`` for remaining horizon ``d``.
    """
    n_iters = min(spec.episode_length, max_iters)
    is_full_horizon = n_iters == spec.episode_length
    r_mat = spec.reward_matrix  # (S, A)
    n_actions = spec.n_actions
    n_tokens = spec.n_tokens
    n_states = spec.n_states

    alphas = np.zeros((1, n_states), dtype=np.float64)
    actions = np.zeros(1, dtype=np.int64)
    schedule: list[tuple[np.ndarray, np.ndarray]] = []

    for _ in range(n_iters):
        # g[a, o, k, s] = sum_{s'} K[a, o, s, s'] * alphas[k, s']
        g = np.einsum("aoij,kj->aoki", kernels, alphas)  # (A, O, K, S)
        # Scores of each (a, o, k) at each belief b: (A, O, M, K)
        scores = np.einsum("ms,aoks->aomk", belief_points, g)
        best_k = np.argmax(scores, axis=3)  # (A, O, M)

        n_b = belief_points.shape[0]
        # Gather best_g[a, o, m, s] = g[a, o, best_k[a, o, m], s]
        a_idx = np.arange(n_actions)[:, None, None]
        o_idx = np.arange(n_tokens)[None, :, None]
        best_g = g[a_idx, o_idx, best_k]  # (A, O, M, S)
        cand_alphas = r_mat.T[:, None, :] + best_g.sum(axis=1)  # (A, M, S)

        # Pick best action per belief point
        cand_vals = np.einsum("ms,ams->ma", belief_points, cand_alphas)  # (M, A)
        best_a = np.argmax(cand_vals, axis=1)  # (M,)
        m_idx = np.arange(n_b)
        chosen_alphas = cand_alphas[best_a, m_idx]  # (M, S)

        # Deduplicate alpha vectors while preserving their action tags
        kept_alphas: list[np.ndarray] = []
        kept_actions: list[int] = []
        for m in range(n_b):
            vec = chosen_alphas[m]
            act = int(best_a[m])
            is_dup = False
            for prev_vec, prev_act in zip(kept_alphas, kept_actions):
                if prev_act == act and np.max(np.abs(vec - prev_vec)) < 1e-9:
                    is_dup = True
                    break
            if not is_dup:
                kept_alphas.append(vec)
                kept_actions.append(act)

        alphas = np.stack(kept_alphas, axis=0)
        actions = np.asarray(kept_actions, dtype=np.int64)
        schedule.append((alphas, actions))

    return alphas, actions, is_full_horizon, schedule


def _rollout_alpha_policy(
    spec: AuditSpec,
    kernels: np.ndarray,
    alphas: np.ndarray,
    alpha_actions: np.ndarray,
    *,
    n_episodes: int,
    seed: int,
    max_belief_samples: int = 2048,
    alpha_schedule: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Rao-Blackwellized Monte Carlo rollout of an alpha-vector belief policy."""
    rng = np.random.default_rng(seed)
    h = spec.episode_length
    r_mat = spec.reward_matrix
    has_reset_visible, init_vecs = _initial_token_vectors(spec)
    init_probs = init_vecs.sum(axis=1)

    ep_returns = np.empty(n_episodes, dtype=np.float64)
    action_counts = np.zeros(spec.n_actions, dtype=np.int64)
    sampled_beliefs: list[np.ndarray] = []
    sampled_horizons: list[int] = []
    total_steps = n_episodes * h
    if total_steps <= max_belief_samples:
        sample_mask = np.ones(total_steps, dtype=bool)
    else:
        sample_rng = np.random.default_rng(seed + 104729)
        chosen = sample_rng.choice(total_steps, size=max_belief_samples, replace=False)
        sample_mask = np.zeros(total_steps, dtype=bool)
        sample_mask[chosen] = True
    step_counter = 0

    for ep in range(n_episodes):
        if has_reset_visible:
            o0 = _sample_categorical(rng, init_probs)
            b = init_vecs[o0] / init_probs[o0]
        else:
            b = spec.initial_distribution.copy()
        ep_total = 0.0
        for t in range(h):
            rem_idx = h - 1 - t
            if alpha_schedule is not None:
                step_alphas, step_actions = alpha_schedule[rem_idx]
            else:
                step_alphas, step_actions = alphas, alpha_actions
            idx = int(np.argmax(step_alphas @ b))
            a = int(step_actions[idx])
            action_counts[a] += 1
            ep_total += float(np.dot(b, r_mat[:, a]))
            if sample_mask[step_counter]:
                sampled_beliefs.append(b.copy())
                sampled_horizons.append(rem_idx)
            step_counter += 1
            if t + 1 < h:
                next_vecs = np.einsum("s,osj->oj", b, kernels[a])
                obs_probs = next_vecs.sum(axis=1)
                o_next = _sample_categorical(rng, obs_probs)
                b = next_vecs[o_next] / obs_probs[o_next]
        ep_returns[ep] = ep_total / h

    mean_val = float(np.mean(ep_returns))
    se = (
        float(np.std(ep_returns, ddof=1) / np.sqrt(n_episodes))
        if n_episodes > 1
        else 0.0
    )
    action_freqs = action_counts / max(1, int(action_counts.sum()))
    belief_arr = (
        np.stack(sampled_beliefs, axis=0)
        if sampled_beliefs
        else spec.initial_distribution[None, :].copy()
    )
    horizon_arr = (
        np.asarray(sampled_horizons, dtype=np.int64)
        if sampled_horizons
        else np.array([h - 1], dtype=np.int64)
    )
    return mean_val, se, action_freqs, belief_arr, horizon_arr


def _exact_passive_bayes_small_horizon(
    spec: AuditSpec,
    kernels: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact tree evaluation of passive Bayes return when O^H is small."""
    h = spec.episode_length
    k0 = kernels[0]
    r_mat = spec.reward_matrix
    has_reset_visible, init_vecs = _initial_token_vectors(spec)

    action_mass = np.zeros(spec.n_actions, dtype=np.float64)
    total = 0.0
    cur = init_vecs  # shape (n_nodes, S)
    for t in range(h):
        q_vals = cur @ r_mat  # (n_nodes, A)
        best_a = np.argmax(q_vals, axis=1)
        total += float(np.sum(q_vals[np.arange(len(cur)), best_a]))
        node_probs = cur.sum(axis=1)
        np.add.at(action_mass, best_a, node_probs)
        if t + 1 < h:
            cur = np.einsum("ns,osj->noj", cur, k0).reshape(-1, spec.n_states)
    return total / h, action_mass / h


@dataclass(frozen=True, slots=True)
class BaselinesReport:
    """Horizon-matched reference-policy returns, brackets, and degeneracy flags."""

    episode_length: int
    random_value: float
    random_episode_return: float
    best_constant_action: int
    best_constant_value: float
    best_constant_episode_return: float
    per_action_constant_values: np.ndarray
    memoryless_value: float
    memoryless_episode_return: float
    memoryless_method: str
    suffix_values: dict[int, float]
    suffix_methods: dict[int, str]
    bayes_value: float
    bayes_episode_return: float
    bayes_method: str
    bayes_lower_bound: float
    bayes_upper_bound: float
    bayes_std_error: float
    qmdp_upper_bound: float | None
    fib_upper_bound: float | None
    constant_gap: float
    memoryless_gap: float
    suffix_gaps: dict[int, float]
    action_frequencies: np.ndarray
    max_action_frequency: float
    action_entropy_bits: float
    normalized_action_entropy: float
    constant_action_degenerate: bool
    action_collapse: bool
    short_suffix_shortcut: bool
    alpha_vectors: np.ndarray
    alpha_actions: np.ndarray
    sampled_beliefs: np.ndarray
    alpha_schedule: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None
    sampled_belief_horizons: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_length": int(self.episode_length),
            "random_value": float(self.random_value),
            "random_episode_return": float(self.random_episode_return),
            "best_constant_action": int(self.best_constant_action),
            "best_constant_value": float(self.best_constant_value),
            "best_constant_episode_return": float(self.best_constant_episode_return),
            "per_action_constant_values": [
                float(v) for v in self.per_action_constant_values
            ],
            "memoryless_value": float(self.memoryless_value),
            "memoryless_episode_return": float(self.memoryless_episode_return),
            "memoryless_method": self.memoryless_method,
            "suffix_values": {str(k): float(v) for k, v in self.suffix_values.items()},
            "suffix_methods": {str(k): m for k, m in self.suffix_methods.items()},
            "bayes_value": float(self.bayes_value),
            "bayes_episode_return": float(self.bayes_episode_return),
            "bayes_method": self.bayes_method,
            "bayes_lower_bound": float(self.bayes_lower_bound),
            "bayes_upper_bound": float(self.bayes_upper_bound),
            "bayes_std_error": float(self.bayes_std_error),
            "qmdp_upper_bound": None
            if self.qmdp_upper_bound is None
            else float(self.qmdp_upper_bound),
            "fib_upper_bound": None
            if self.fib_upper_bound is None
            else float(self.fib_upper_bound),
            "constant_gap": float(self.constant_gap),
            "memoryless_gap": float(self.memoryless_gap),
            "suffix_gaps": {str(k): float(v) for k, v in self.suffix_gaps.items()},
            "action_frequencies": [float(v) for v in self.action_frequencies],
            "max_action_frequency": float(self.max_action_frequency),
            "action_entropy_bits": float(self.action_entropy_bits),
            "normalized_action_entropy": float(self.normalized_action_entropy),
            "constant_action_degenerate": bool(self.constant_action_degenerate),
            "action_collapse": bool(self.action_collapse),
            "short_suffix_shortcut": bool(self.short_suffix_shortcut),
        }


def evaluate_baselines(
    spec_or_model: AuditSpec | HMMModel,
    *,
    suffix_ks: Sequence[int] = (1, 2, 3, 4),
    n_episodes: int = 128,
    seed: int = 42,
    constant_tol: float = 1e-3,
    action_collapse_threshold: float = 0.95,
    shortcut_capture_threshold: float = 0.95,
    pbvi_beliefs: int = 128,
    pbvi_max_iters: int = 64,
    max_exact_suffix_states: int = 4096,
) -> BaselinesReport:
    """Compute horizon-matched random, constant, memoryless, k-suffix, and Bayes/PBVI baselines."""
    spec = (
        AuditSpec.from_hmm_model(spec_or_model)
        if isinstance(spec_or_model, HMMModel)
        else spec_or_model
    )
    h = spec.episode_length
    kernels = spec.step_kernels()

    random_val = _exact_random_value(spec)
    const_vals = _exact_constant_action_values(spec)
    best_const_a = int(np.argmax(const_vals))
    best_const_val = float(const_vals[best_const_a])

    # Ensure k=1 is always evaluated so memoryless is included
    ks = sorted({1, *(int(k) for k in suffix_ks if int(k) >= 1)})
    suffix_vals: dict[int, float] = {}
    suffix_methods: dict[int, str] = {}

    selected_schedule: tuple[tuple[np.ndarray, np.ndarray], ...] | None = None
    sampled_horizons: np.ndarray | None = None

    if not spec.is_controlled:
        for k in ks:
            if spec.n_tokens**min(k, h) <= max_exact_suffix_states:
                suffix_vals[k] = _exact_passive_k_suffix(spec, k, kernels)
                suffix_methods[k] = "exact"
            else:
                suffix_vals[k] = _mc_passive_k_suffix(
                    spec, k, kernels, n_episodes=n_episodes, seed=seed + 31 * k
                )
                suffix_methods[k] = "mc_estimate"

        # Passive exact Bayes policy is myopic in exact belief: alpha_vectors = R.T
        alphas = spec.reward_matrix.T.copy()
        alpha_actions = np.arange(spec.n_actions, dtype=np.int64)

        # Check exact dominance of a single constant action across the entire simplex
        dominates = bool(
            np.all(
                spec.reward_matrix[:, best_const_a : best_const_a + 1]
                >= spec.reward_matrix - 1e-12
            )
        )
        if dominates:
            bayes_val = best_const_val
            bayes_lb = best_const_val
            bayes_ub = best_const_val
            bayes_se = 0.0
            bayes_method = "exact"
            action_freqs = np.zeros(spec.n_actions, dtype=np.float64)
            action_freqs[best_const_a] = 1.0
            _, _, _, sampled_beliefs, _ = _rollout_alpha_policy(
                spec,
                kernels,
                alphas,
                alpha_actions,
                n_episodes=min(n_episodes, 32),
                seed=seed,
            )
        elif spec.n_tokens**h <= 4096:
            bayes_val, action_freqs = _exact_passive_bayes_small_horizon(spec, kernels)
            bayes_lb = bayes_val
            bayes_ub = bayes_val
            bayes_se = 0.0
            bayes_method = "exact"
            _, _, _, sampled_beliefs, _ = _rollout_alpha_policy(
                spec,
                kernels,
                alphas,
                alpha_actions,
                n_episodes=min(n_episodes, 32),
                seed=seed,
            )
        else:
            bayes_val, bayes_se, action_freqs, sampled_beliefs, _ = (
                _rollout_alpha_policy(
                    spec,
                    kernels,
                    alphas,
                    alpha_actions,
                    n_episodes=n_episodes,
                    seed=seed,
                )
            )
            # Ensure Bayes >= best exact suffix value up to numerical noise
            max_exact_suffix = max(
                (v for k, v in suffix_vals.items() if suffix_methods[k] == "exact"),
                default=best_const_val,
            )
            bayes_val = max(bayes_val, max_exact_suffix)
            bayes_lb = max(max_exact_suffix, bayes_val - 1.96 * bayes_se)
            bayes_ub = bayes_val + 1.96 * bayes_se
            bayes_method = "mc_bayes"

        qmdp_ub = None
        fib_ub = None
    else:
        for k in ks:
            val, method = _solve_controlled_k_suffix(
                spec, k, kernels, seed=seed
            )
            suffix_vals[k] = val
            suffix_methods[k] = method

        fib_ub, qmdp_ub, fib_alpha = _fib_and_qmdp_upper_bounds(spec, kernels)
        belief_points = _collect_reachable_beliefs(
            spec, kernels, fib_alpha, n_beliefs=pbvi_beliefs, seed=seed
        )
        pbvi_alphas, pbvi_actions, is_full_horizon, pbvi_schedule = _run_pbvi(
            spec, kernels, belief_points, max_iters=pbvi_max_iters
        )

        # Evaluate PBVI policy (exact non-stationary tree when full horizon) and FIB-greedy policy
        pbvi_mc, pbvi_se, pbvi_freqs, pbvi_beliefs_arr, pbvi_horizons_arr = (
            _rollout_alpha_policy(
                spec,
                kernels,
                pbvi_alphas,
                pbvi_actions,
                n_episodes=n_episodes,
                seed=seed,
                alpha_schedule=pbvi_schedule if is_full_horizon else None,
            )
        )
        fib_actions = np.arange(spec.n_actions, dtype=np.int64)
        fib_mc, fib_se, fib_freqs, fib_beliefs_arr, _ = _rollout_alpha_policy(
            spec,
            kernels,
            fib_alpha,
            fib_actions,
            n_episodes=n_episodes,
            seed=seed + 17,
        )

        det_floor = max(best_const_val, max(suffix_vals.values()))
        det_lb: float | None = None
        if is_full_horizon:
            has_reset_visible, init_vecs = _initial_token_vectors(spec)
            if has_reset_visible:
                det_lb = float(np.sum(np.max(init_vecs @ pbvi_alphas.T, axis=1))) / h
            else:
                det_lb = float(np.max(spec.initial_distribution @ pbvi_alphas.T)) / h
            det_floor = max(det_floor, det_lb)

        pbvi_score = det_lb if det_lb is not None else pbvi_mc
        if pbvi_score >= fib_mc:
            alphas = pbvi_alphas
            alpha_actions = pbvi_actions
            mc_val, mc_se = pbvi_mc, pbvi_se
            action_freqs = pbvi_freqs
            sampled_beliefs = pbvi_beliefs_arr
            use_det_pbvi = det_lb is not None
            if is_full_horizon:
                selected_schedule = tuple(pbvi_schedule)
                sampled_horizons = pbvi_horizons_arr
        else:
            alphas = fib_alpha
            alpha_actions = fib_actions
            mc_val, mc_se = fib_mc, fib_se
            action_freqs = fib_freqs
            sampled_beliefs = fib_beliefs_arr
            use_det_pbvi = False

        # Never raise the certified FIB/QMDP upper bound above min(fib_ub, qmdp_ub),
        # and guarantee bayes_lb <= bayes_val <= bayes_ub in all branches.
        bayes_ub = min(fib_ub, qmdp_ub)
        if use_det_pbvi and det_lb is not None:
            bayes_lb = min(det_floor, bayes_ub)
            bayes_val = bayes_lb
            bayes_se = 0.0
        else:
            mc_lb = mc_val - 1.96 * mc_se
            bayes_lb = min(max(det_floor, mc_lb), bayes_ub)
            bayes_val = max(bayes_lb, min(max(det_floor, mc_val), bayes_ub))
            bayes_se = mc_se
        bayes_method = "pbvi_fib_bracket"

    mem_val = suffix_vals[1]
    mem_method = suffix_methods[1]
    const_gap = max(0.0, bayes_val - best_const_val)
    mem_gap = max(0.0, bayes_val - mem_val)
    suffix_gaps = {k: max(0.0, bayes_val - v) for k, v in suffix_vals.items()}

    max_act_freq = float(np.max(action_freqs)) if action_freqs.size > 0 else 1.0
    act_entropy = _entropy_bits(action_freqs)
    max_act_ent = float(np.log2(spec.n_actions)) if spec.n_actions > 1 else 0.0
    norm_act_entropy = act_entropy / max_act_ent if max_act_ent > 0.0 else 0.0

    constant_degenerate = bool(const_gap <= constant_tol)
    action_collapse = bool(
        spec.n_actions > 1 and max_act_freq >= action_collapse_threshold
    )

    # Short-suffix shortcut: any evaluated suffix k <= 4 captures >= shortcut_capture_threshold
    # of the total constant-to-Bayes gain (when there is a non-trivial memoryless gap).
    short_ks = [k for k in ks if k <= 4]
    short_shortcut = False
    if const_gap > constant_tol and short_ks:
        best_short = max(suffix_vals[k] for k in short_ks)
        captured = (best_short - best_const_val) / const_gap
        if captured >= shortcut_capture_threshold:
            short_shortcut = True

    return BaselinesReport(
        episode_length=h,
        random_value=random_val,
        random_episode_return=random_val * h,
        best_constant_action=best_const_a,
        best_constant_value=best_const_val,
        best_constant_episode_return=best_const_val * h,
        per_action_constant_values=const_vals,
        memoryless_value=mem_val,
        memoryless_episode_return=mem_val * h,
        memoryless_method=mem_method,
        suffix_values=suffix_vals,
        suffix_methods=suffix_methods,
        bayes_value=bayes_val,
        bayes_episode_return=bayes_val * h,
        bayes_method=bayes_method,
        bayes_lower_bound=bayes_lb,
        bayes_upper_bound=bayes_ub,
        bayes_std_error=bayes_se,
        qmdp_upper_bound=qmdp_ub,
        fib_upper_bound=fib_ub,
        constant_gap=const_gap,
        memoryless_gap=mem_gap,
        suffix_gaps=suffix_gaps,
        action_frequencies=action_freqs,
        max_action_frequency=max_act_freq,
        action_entropy_bits=act_entropy,
        normalized_action_entropy=norm_act_entropy,
        constant_action_degenerate=constant_degenerate,
        action_collapse=action_collapse,
        short_suffix_shortcut=short_shortcut,
        alpha_vectors=alphas,
        alpha_actions=alpha_actions,
        sampled_beliefs=sampled_beliefs,
        alpha_schedule=selected_schedule,
        sampled_belief_horizons=sampled_horizons,
    )
