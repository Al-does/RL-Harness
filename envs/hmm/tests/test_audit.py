"""Unit and regression tests for the deterministic CPU HMM/POMDP audit toolkit."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from envs.gol.model import AGGREGATION as GOL_AGGREGATION
from envs.gol.model import controlled_kernels as gol_controlled_kernels
from envs.hmm.audit import (
    AuditSpec,
    InvariantCheck,
    ParetoObjective,
    SweepCandidate,
    analyze_dynamics,
    analyze_subspaces,
    audit_environment,
    check_lumpability,
    evaluate_baselines,
    run_sweep,
)
from envs.hmm.audit.__main__ import main as audit_cli_main
from envs.hmm.model import HMMModel
from envs.wing.model import wing_model


def _symmetric_two_state_hmm(
    *,
    stay: float = 0.9,
    emit_acc: float = 0.8,
    initial: np.ndarray | None = None,
) -> HMMModel:
    t = np.array(
        [[stay, 1.0 - stay], [1.0 - stay, stay]],
        dtype=np.float64,
    )
    e = np.array(
        [[emit_acc, 1.0 - emit_acc], [1.0 - emit_acc, emit_acc]],
        dtype=np.float64,
    )
    init = np.array([0.5, 0.5], dtype=np.float64) if initial is None else initial
    return HMMModel(
        initial_distribution=init,
        transition_matrix=t,
        emission_matrix=e,
        state_labels=("A", "B"),
        token_labels=("0", "1"),
    )


def _switching_bandit_controlled_spec(
    *,
    stay: float = 0.92,
    emit_acc: float = 0.75,
    episode_length: int = 32,
) -> AuditSpec:
    """Controlled 2-state POMDP where action 0/1 harvests state 0/1 and action 2 probes."""
    t_base = np.array([[stay, 1.0 - stay], [1.0 - stay, stay]], dtype=np.float64)
    # Action 0 and 1 evolve with base dynamics; action 2 is an active reset-toward-stay probe
    # with sharper emissions so both control and memory matter.
    transitions = np.stack([t_base, t_base, t_base], axis=0)
    e_noisy = np.array(
        [[emit_acc, 1.0 - emit_acc], [1.0 - emit_acc, emit_acc]],
        dtype=np.float64,
    )
    e_sharp = np.array([[0.95, 0.05], [0.05, 0.95]], dtype=np.float64)
    emissions = np.stack([e_noisy, e_noisy, e_sharp], axis=0)
    # Reward: harvesting the matching state gives +1, wrong state gives 0, probing gives +0.2
    reward = np.array(
        [
            [1.0, 0.0, 0.2],
            [0.0, 1.0, 0.2],
        ],
        dtype=np.float64,
    )
    return AuditSpec.from_controlled_transitions(
        transitions,
        emissions,
        initial_distribution=np.array([0.5, 0.5]),
        reward_matrix=reward,
        episode_length=episode_length,
        delay=0,
        reset_emission=True,
        state_labels=("S0", "S1"),
        token_labels=("0", "1"),
        action_labels=("harvest_0", "harvest_1", "probe"),
        name="switching_bandit",
    )


def test_dynamics_closed_form_two_state_hmm():
    stay = 0.9
    emit_acc = 0.8
    horizon = 50
    model = _symmetric_two_state_hmm(stay=stay, emit_acc=emit_acc)
    spec = AuditSpec.from_hmm_model(model, episode_length=horizon)
    dyn = analyze_dynamics(spec)

    # Eigenvalues of [[0.9, 0.1], [0.1, 0.9]] are 1.0 and 0.8
    assert np.allclose(dyn.stationary_distribution, [0.5, 0.5], atol=1e-12)
    assert dyn.is_ergodic is True
    assert dyn.n_unit_eigenvalues == 1
    assert np.isclose(dyn.second_eigenvalue_modulus, 0.8, atol=1e-12)
    assert np.isclose(dyn.spectral_gap, 0.2, atol=1e-12)
    assert np.isclose(dyn.mixing_time, 5.0, atol=1e-12)
    assert np.allclose(dyn.dwell_times, [10.0, 10.0], atol=1e-12)
    assert np.isclose(dyn.mean_dwell_time, 10.0, atol=1e-12)
    assert np.isclose(dyn.expected_transitions_per_episode, horizon * 0.1, atol=1e-10)
    assert np.allclose(dyn.token_marginal, [0.5, 0.5], atol=1e-12)
    assert np.isclose(dyn.token_entropy_bits, 1.0, atol=1e-12)
    assert np.isclose(dyn.normalized_token_entropy, 1.0, atol=1e-12)

    h_cond = -(emit_acc * np.log2(emit_acc) + (1 - emit_acc) * np.log2(1 - emit_acc))
    assert np.isclose(dyn.conditional_token_entropy_bits, h_cond, atol=1e-12)
    assert np.isclose(dyn.token_state_mutual_information_bits, 1.0 - h_cond, atol=1e-12)
    assert dyn.emission_rank == 2
    assert dyn.emission_determinant is not None
    assert np.isclose(dyn.emission_determinant, abs(2 * emit_acc - 1), atol=1e-12)
    assert np.isclose(dyn.min_pairwise_emission_tv, abs(2 * emit_acc - 1), atol=1e-12)


def test_wing_constant_action_degeneracy_and_emission_null_subspace():
    model = wing_model(alpha=0.94, x=0.4)
    spec = AuditSpec.from_hmm_model(
        model,
        reward_mode="next_token",
        episode_length=128,
        delay=0,
        reset_emission=True,
        name="wing_094_040",
    )
    report = audit_environment(spec, suffix_ks=(1, 2, 3, 4), n_episodes=64, seed=42)

    # Known degeneracy: max_b P(token 0 | b) = 0.391 < 0.5, so always-1 is exact Bayes-optimal
    b = report.baselines
    assert b.best_constant_action == 1
    assert b.bayes_method == "exact"
    assert np.isclose(b.bayes_value, b.best_constant_value, atol=1e-12)
    assert b.constant_gap <= 1e-12
    assert b.constant_action_degenerate is True
    assert b.action_collapse is True
    assert np.allclose(b.action_frequencies, [0.0, 1.0], atol=1e-12)
    assert np.isclose(b.action_entropy_bits, 0.0, atol=1e-12)
    assert "constant_action_degenerate" in report.warnings
    assert "action_collapse" in report.warnings

    # Known emission-null / unforced belief coordinate: delta proportional to (1, 0, -1)
    sub = report.geometry.subspaces
    assert sub.simplex_dim == 2
    assert sub.emission_null_dim == 1
    assert sub.immediate_null_dim == 1
    expected_dir = np.array([1.0, 0.0, -1.0]) / np.sqrt(2.0)
    assert np.isclose(abs(np.dot(sub.emission_null_basis[0], expected_dir)), 1.0, atol=1e-10)
    assert np.isclose(abs(np.dot(sub.immediate_null_basis[0], expected_dir)), 1.0, atol=1e-10)
    assert "emission_null_subspace" in report.warnings


def test_short_suffix_shortcut_detection():
    # High emission accuracy + moderate persistence -> 1-token or 2-token suffix captures >95% of gain
    easy_model = _symmetric_two_state_hmm(stay=0.85, emit_acc=0.95)
    easy_spec = AuditSpec.from_hmm_model(
        easy_model, reward_mode="state_guess", episode_length=128
    )
    easy_baselines = evaluate_baselines(
        easy_spec, suffix_ks=(1, 2, 3, 4), n_episodes=128, seed=42
    )
    assert easy_baselines.constant_action_degenerate is False
    assert easy_baselines.short_suffix_shortcut is True

    # Very slow switching + very noisy emissions -> 4-token suffix is far below full-history Bayes
    hard_model = _symmetric_two_state_hmm(stay=0.99, emit_acc=0.60)
    hard_spec = AuditSpec.from_hmm_model(
        hard_model, reward_mode="state_guess", episode_length=256
    )
    hard_baselines = evaluate_baselines(
        hard_spec, suffix_ks=(1, 2, 3, 4), n_episodes=128, seed=42
    )
    assert hard_baselines.constant_action_degenerate is False
    assert hard_baselines.short_suffix_shortcut is False
    assert hard_baselines.bayes_value > hard_baselines.suffix_values[4] + 0.05


def test_lumpability_exact_vs_perturbed():
    # Gol variant 2 has an exact 3-state controlled quotient; variant 3 does not
    k_v2 = gol_controlled_kernels(variant=2, speed="half", coarse=False)
    spec_v2 = AuditSpec.from_controlled_edges(
        k_v2,
        reward_on_dest_state=[0.0, 0.0, 1.0, 0.0],
        episode_length=32,
        reset_emission=False,
        aggregation_matrix=GOL_AGGREGATION,
        name="gol_v2",
    )
    lump_v2 = check_lumpability(spec_v2, GOL_AGGREGATION)
    assert lump_v2.is_lumpable is True
    assert lump_v2.overall_max_residual <= 1e-12
    assert lump_v2.edge_max_residual is not None
    assert lump_v2.edge_max_residual <= 1e-12

    k_v3 = gol_controlled_kernels(variant=3, speed="half", coarse=False)
    spec_v3 = AuditSpec.from_controlled_edges(
        k_v3,
        reward_on_dest_state=[0.0, 0.0, 1.0, 0.0],
        episode_length=32,
        reset_emission=False,
        aggregation_matrix=GOL_AGGREGATION,
        name="gol_v3",
    )
    lump_v3 = check_lumpability(spec_v3, GOL_AGGREGATION)
    assert lump_v3.is_lumpable is False
    assert lump_v3.overall_max_residual > 0.05
    assert lump_v3.edge_max_residual is not None
    assert lump_v3.edge_max_residual > 0.05

    # Perturbed state-emitting 4-state Markov chain
    agg = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float64)
    t_exact = np.array(
        [
            [0.5, 0.3, 0.1, 0.1],
            [0.2, 0.6, 0.15, 0.05],
            [0.1, 0.2, 0.4, 0.3],
            [0.25, 0.05, 0.2, 0.5],
        ],
        dtype=np.float64,
    )
    e_exact = np.array(
        [[0.8, 0.2], [0.8, 0.2], [0.3, 0.7], [0.3, 0.7]],
        dtype=np.float64,
    )
    m_exact = HMMModel(
        initial_distribution=np.full(4, 0.25),
        transition_matrix=t_exact,
        emission_matrix=e_exact,
    )
    assert check_lumpability(m_exact, agg).is_lumpable is True

    t_pert = t_exact.copy()
    t_pert[0, 0] -= 0.05
    t_pert[0, 2] += 0.05
    m_pert = HMMModel(
        initial_distribution=np.full(4, 0.25),
        transition_matrix=t_pert,
        emission_matrix=e_exact,
    )
    lump_pert = check_lumpability(m_pert, agg)
    assert lump_pert.is_lumpable is False
    assert lump_pert.transition_max_residual > 0.02


def test_controlled_pomdp_memory_gap_action_entropy_and_steering():
    spec = _switching_bandit_controlled_spec(
        stay=0.95, emit_acc=0.68, episode_length=32
    )
    report = audit_environment(
        spec,
        suffix_ks=(1, 2),
        n_episodes=64,
        seed=42,
        compute_steering=True,
        pbvi_beliefs=64,
        pbvi_max_iters=32,
    )

    assert report.is_controlled is True
    b = report.baselines
    assert b.bayes_method == "pbvi_fib_bracket"
    assert b.fib_upper_bound is not None
    assert b.qmdp_upper_bound is not None
    assert b.bayes_lower_bound <= b.bayes_upper_bound + 1e-9
    assert b.fib_upper_bound <= b.qmdp_upper_bound + 1e-9
    assert b.bayes_value > b.best_constant_value + 0.15
    assert b.bayes_value > b.memoryless_value + 0.02
    assert b.constant_action_degenerate is False
    assert b.action_collapse is False
    assert b.normalized_action_entropy > 0.5

    sub = report.geometry.subspaces
    assert sub.control_rank >= 1
    assert sub.emission_null_dim == 0
    assert sub.immediate_null_dim == 0

    st = report.geometry.steering
    assert st is not None
    assert st.n_beliefs_evaluated > 0
    assert st.n_supported_actions >= 2
    assert st.counterfactual_pair_yield > 0.0
    # Boundary sensitivity must be non-decreasing in delta
    s01 = st.boundary_sensitivity_by_delta[0.01]
    s05 = st.boundary_sensitivity_by_delta[0.05]
    s10 = st.boundary_sensitivity_by_delta[0.1]
    assert 0.0 <= s01 <= s05 <= s10 <= 1.0


def test_horizon_consistency_and_edge_vs_state_timing():
    # Non-stationary initial distribution so horizon length changes per-step return
    t = np.array([[0.9, 0.1], [0.4, 0.6]], dtype=np.float64)
    e = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float64)
    init = np.array([1.0, 0.0], dtype=np.float64)
    model = HMMModel(
        initial_distribution=init, transition_matrix=t, emission_matrix=e
    )

    spec_h4 = AuditSpec.from_hmm_model(
        model, reward_mode="state_guess", episode_length=4, delay=0, reset_emission=True
    )
    spec_h64 = AuditSpec.from_hmm_model(
        model, reward_mode="state_guess", episode_length=64, delay=0, reset_emission=True
    )
    b4 = evaluate_baselines(spec_h4, suffix_ks=(1, 2), n_episodes=32, seed=42)
    b64 = evaluate_baselines(spec_h64, suffix_ks=(1, 2), n_episodes=32, seed=42)

    assert b4.episode_length == 4
    assert b64.episode_length == 64
    assert np.isclose(b4.random_episode_return, b4.random_value * 4, atol=1e-12)
    assert np.isclose(b64.bayes_episode_return, b64.bayes_value * 64, atol=1e-12)
    # Starting in state 0 (above stationary occupancy of 0.8), always-0 scores higher at H=4 than H=64
    assert b4.per_action_constant_values[0] > b64.per_action_constant_values[0] + 0.05
    # Exact tree evaluation for small horizon H=4
    assert b4.bayes_method == "exact"
    assert b4.bayes_value >= b4.suffix_values[2] - 1e-12

    # Check delay=1 and reset_emission=False lifecycles on both state- and edge-emitting models
    spec_d1 = AuditSpec.from_hmm_model(
        model, reward_mode="next_token", episode_length=8, delay=1, reset_emission=True
    )
    b_d1 = evaluate_baselines(spec_d1, suffix_ks=(1, 2), n_episodes=32, seed=42)
    assert b_d1.bayes_method == "exact"
    assert b_d1.bayes_value >= b_d1.memoryless_value - 1e-12

    spec_no_reset = AuditSpec.from_hmm_model(
        model, reward_mode="state_guess", episode_length=8, delay=0, reset_emission=False
    )
    b_nr = evaluate_baselines(spec_no_reset, suffix_ks=(1, 2), n_episodes=32, seed=42)
    assert b_nr.bayes_method == "exact"
    assert b_nr.bayes_value >= b_nr.best_constant_value - 1e-12

    # Edge-emitting model with delay=1
    w_model = wing_model(alpha=0.9, x=0.8)
    w_d1 = AuditSpec.from_hmm_model(
        w_model, reward_mode="next_token", episode_length=8, delay=1, reset_emission=True
    )
    b_wd1 = evaluate_baselines(w_d1, suffix_ks=(1, 2), n_episodes=32, seed=42)
    assert b_wd1.bayes_method == "exact"
    assert b_wd1.bayes_value >= b_wd1.memoryless_value - 1e-12


def test_pareto_sweep_invariants_and_formatting():
    candidates = [
        SweepCandidate(
            name=f"stay{stay}_acc{acc}",
            params={"stay": stay, "emit_acc": acc},
            spec=AuditSpec.from_hmm_model(
                _symmetric_two_state_hmm(stay=stay, emit_acc=acc),
                reward_mode="state_guess",
                episode_length=64,
                name=f"stay{stay}_acc{acc}",
            ),
        )
        for stay in (0.7, 0.9, 0.97)
        for acc in (0.65, 0.8)
    ]
    invariants = (
        InvariantCheck(
            name="min_memoryless_gap",
            metric="baselines.memoryless_gap",
            op=">=",
            threshold=0.01,
        ),
        InvariantCheck(
            name="no_constant_degeneracy",
            predicate=lambda r: not r.baselines.constant_action_degenerate,
        ),
    )
    objectives = (
        ParetoObjective("baselines.bayes_value", "max", label="bayes"),
        ParetoObjective("baselines.memoryless_gap", "max", label="mem_gap"),
        ParetoObjective("dynamics.mixing_time", "min", label="mix_time"),
    )

    result = run_sweep(
        candidates,
        objectives=objectives,
        hard_invariants=invariants,
        audit_kwargs={"suffix_ks": (1, 2), "n_episodes": 32, "seed": 42},
    )

    assert len(result.rows) == 6
    assert len(result.feasible_rows) >= 1
    assert len(result.pareto_rows) >= 1
    assert all(row.is_feasible for row in result.pareto_rows)

    csv_all = result.to_csv(pareto_only=False)
    csv_pareto = result.to_csv(pareto_only=True)
    assert "param.stay" in csv_all
    assert len(csv_pareto.strip().splitlines()) == len(result.pareto_rows) + 1

    md = result.to_markdown(pareto_only=True)
    assert "| Candidate | Feasible | Pareto |" in md


def test_cli_audit_and_sweep_smoke(tmp_path: Path):
    out_json = tmp_path / "wing_audit.json"
    out_md = tmp_path / "wing_audit.md"
    code = audit_cli_main(
        [
            "audit",
            "--spec",
            "envs.wing.model:wing_model",
            "--kwargs",
            '{"alpha": 0.94, "x": 0.4}',
            "--episode-length",
            "32",
            "--n-episodes",
            "16",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
            "--format",
            "json",
        ]
    )
    assert code == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["baselines"]["constant_action_degenerate"] is True
    assert payload["geometry"]["subspaces"]["emission_null_dim"] == 1
    assert "# HMM Audit:" in out_md.read_text(encoding="utf-8")

    # Sweep CLI from JSON spec via subprocess (`python -m envs.hmm.audit`)
    sweep_json = tmp_path / "sweep.json"
    sweep_payload = {
        "candidates": [
            {
                "name": "wing_deg",
                "params": {"alpha": 0.94, "x": 0.4},
                "spec": {
                    "model_factory": "envs.wing.model:wing_model",
                    "model_kwargs": {"alpha": 0.94, "x": 0.4},
                    "episode_length": 32,
                    "name": "wing_deg",
                },
            },
            {
                "name": "wing_nondeg",
                "params": {"alpha": 0.95, "x": 0.8},
                "spec": {
                    "model_factory": "envs.wing.model:wing_model",
                    "model_kwargs": {"alpha": 0.95, "x": 0.8},
                    "episode_length": 32,
                    "name": "wing_nondeg",
                },
            },
        ],
        "hard_invariants": [
            {
                "name": "non_degenerate",
                "metric": "baselines.constant_action_degenerate",
                "op": "==",
                "threshold": False,
            }
        ],
        "audit_kwargs": {"suffix_ks": [1, 2], "n_episodes": 16, "seed": 42},
    }
    sweep_json.write_text(json.dumps(sweep_payload), encoding="utf-8")
    out_csv = tmp_path / "pareto.csv"
    out_sweep_md = tmp_path / "pareto.md"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "envs.hmm.audit",
            "sweep",
            "--spec",
            str(sweep_json),
            "--output-csv",
            str(out_csv),
            "--output-md",
            str(out_sweep_md),
            "--pareto-only",
            "--format",
            "csv",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "wing_nondeg" in proc.stdout
    assert "wing_deg" not in proc.stdout
    assert out_csv.exists()
    assert out_sweep_md.exists()


def test_subspaces_full_rank_and_spec_validation():
    model = _symmetric_two_state_hmm(stay=0.9, emit_acc=0.8)
    spec = AuditSpec.from_hmm_model(model, reward_mode="state_guess", episode_length=16)
    sub = analyze_subspaces(spec)
    assert sub.simplex_dim == 1
    assert sub.emission_null_dim == 0
    assert sub.immediate_null_dim == 0
    assert sub.unforced_belief_dim == 0
    assert sub.control_rank == 0

    with pytest.raises(ValueError, match="reset_emission=False requires delay=0"):
        AuditSpec.from_hmm_model(model, delay=1, reset_emission=False)

    # Verify envs.hmm does not eagerly import envs.hmm.audit
    code = (
        "import sys; import envs.hmm; "
        "assert 'envs.hmm.audit' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_review_regressions():
    # 1. Controlled edge-emitting delay=1 is explicitly rejected
    k_v2 = gol_controlled_kernels(variant=2, speed="half", coarse=False)
    with pytest.raises(ValueError, match="controlled edge-emitting specs"):
        AuditSpec.from_controlled_edges(
            k_v2,
            reward_on_dest_state=[0.0, 0.0, 1.0, 0.0],
            episode_length=8,
            delay=1,
            reset_emission=True,
        )

    # 2. Zero reward matrix produces zero finite-horizon reward rank (no invented QR directions)
    model = _symmetric_two_state_hmm(stay=0.9, emit_acc=0.8)
    zero_spec = AuditSpec.from_hmm_model(
        model,
        reward_matrix=np.zeros((2, 2), dtype=np.float64),
        episode_length=16,
    )
    zero_sub = analyze_subspaces(zero_spec)
    assert zero_sub.immediate_reward_rank == 0
    assert zero_sub.finite_horizon_reward_rank == 0
    assert zero_sub.finite_horizon_null_dim == 1

    # 3. One-step episode caps Krylov depth at episode_length=1
    wing_h1 = AuditSpec.from_hmm_model(
        wing_model(alpha=0.94, x=0.4),
        reward_mode="next_token",
        episode_length=1,
    )
    sub_h1 = analyze_subspaces(wing_h1)
    assert sub_h1.finite_horizon_null_dim == sub_h1.immediate_null_dim == 1

    # 4. Coupled action-dependent transitions & emissions never assign mass to impossible tokens
    t_coupled = np.array(
        [
            [[1.0, 0.0], [1.0, 0.0]],  # action 0 always moves to state 0
            [[0.0, 1.0], [0.0, 1.0]],  # action 1 always moves to state 1
        ],
        dtype=np.float64,
    )
    e_coupled = np.array(
        [
            [[1.0, 0.0], [0.0, 1.0]],  # under action 0: state 0 emits token 0
            [[0.0, 1.0], [1.0, 0.0]],  # under action 1: state 1 emits token 0
        ],
        dtype=np.float64,
    )
    coupled_spec = AuditSpec.from_controlled_transitions(
        t_coupled,
        e_coupled,
        initial_distribution=np.array([0.5, 0.5]),
        reward_matrix=np.array([[1.0, 0.0], [0.0, 1.0]]),
        episode_length=16,
        delay=0,
        reset_emission=False,
    )
    coupled_dyn = analyze_dynamics(coupled_spec)
    # Token 1 is impossible under both actions (action 0 -> s0 -> tok 0; action 1 -> s1 -> tok 0)
    assert np.allclose(coupled_dyn.token_marginal, [1.0, 0.0], atol=1e-12)
    assert np.allclose(coupled_dyn.finite_horizon_token_marginal, [1.0, 0.0], atol=1e-12)

    # 5. Reducible chain with transient start excludes transient state from stationary distribution
    t_reducible = np.array(
        [
            [0.0, 1.0, 0.0],  # transient state 0 -> absorbing state 1
            [0.0, 1.0, 0.0],  # absorbing state 1
            [0.0, 0.0, 1.0],  # absorbing state 2
        ],
        dtype=np.float64,
    )
    e_reducible = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float64)
    red_model = HMMModel(
        initial_distribution=np.array([1.0, 0.0, 0.0]),
        transition_matrix=t_reducible,
        emission_matrix=e_reducible,
    )
    red_dyn = analyze_dynamics(red_model)
    assert red_dyn.is_ergodic is False
    assert np.allclose(red_dyn.stationary_distribution, [0.0, 1.0, 0.0], atol=1e-12)

    # 6. Truncated PBVI never raises bayes_ub above certified FIB/QMDP upper bound
    ctrl_spec = _switching_bandit_controlled_spec(stay=0.9, emit_acc=0.75, episode_length=20)
    ctrl_base = evaluate_baselines(
        ctrl_spec, suffix_ks=(1,), n_episodes=16, seed=42, pbvi_beliefs=32, pbvi_max_iters=8
    )
    assert ctrl_base.fib_upper_bound is not None
    assert ctrl_base.qmdp_upper_bound is not None
    assert ctrl_base.bayes_lb if hasattr(ctrl_base, "bayes_lb") else True
    assert ctrl_base.bayes_lower_bound <= ctrl_base.bayes_value + 1e-12
    assert ctrl_base.bayes_value <= ctrl_base.bayes_upper_bound + 1e-12
    assert ctrl_base.bayes_upper_bound <= min(
        ctrl_base.fib_upper_bound, ctrl_base.qmdp_upper_bound
    ) + 1e-12

    # 7. Periodic reducible 8-state cycle yields stationary pi (pi @ T == pi)
    t_cycle = np.zeros((9, 9), dtype=np.float64)
    for i in range(8):
        t_cycle[i, (i + 1) % 8] = 1.0
    t_cycle[8, 8] = 1.0  # separate absorbing class so chain is reducible
    e_cycle = np.tile(np.array([[0.5, 0.5]], dtype=np.float64), (9, 1))
    init_cycle = np.zeros(9, dtype=np.float64)
    init_cycle[0] = 1.0
    cycle_dyn = analyze_dynamics(
        HMMModel(
            initial_distribution=init_cycle,
            transition_matrix=t_cycle,
            emission_matrix=e_cycle,
        )
    )
    assert np.allclose(cycle_dyn.stationary_distribution[:8], 1.0 / 8.0, atol=1e-8)
    assert cycle_dyn.stationary_distribution[8] < 1e-8
    assert np.allclose(
        cycle_dyn.stationary_distribution @ t_cycle,
        cycle_dyn.stationary_distribution,
        atol=1e-8,
    )

    # 8. Non-stationary 2-step PBVI policy: action 0 at t=0 sets up action 1 at t=1.
    # Steering must use the time-indexed alpha schedule and see support for both actions.
    t_ns = np.array(
        [
            [[0.0, 1.0], [0.0, 1.0]],  # action 0 moves to state 1
            [[1.0, 0.0], [1.0, 0.0]],  # action 1 moves to state 0
        ],
        dtype=np.float64,
    )
    e_ns = np.array(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
        ],
        dtype=np.float64,
    )
    r_ns = np.array(
        [
            [0.0, 0.1],  # state 0: action 1 gives +0.1 immediately, action 0 sets up state 1
            [0.0, 2.0],  # state 1: action 1 gives +2.0!
        ],
        dtype=np.float64,
    )
    ns_spec = AuditSpec.from_controlled_transitions(
        t_ns,
        e_ns,
        initial_distribution=np.array([1.0, 0.0]),
        reward_matrix=r_ns,
        episode_length=2,
        delay=0,
        reset_emission=False,
    )
    ns_rep = audit_environment(
        ns_spec,
        suffix_ks=(1,),
        n_episodes=32,
        seed=0,
        compute_steering=True,
        support_floor=0.1,
    )
    assert ns_rep.baselines.bayes_lower_bound <= ns_rep.baselines.bayes_value + 1e-12
    assert ns_rep.baselines.bayes_value <= ns_rep.baselines.bayes_upper_bound + 1e-12
    assert ns_rep.geometry.steering is not None
    # Optimal 2-step policy takes action 0 at t=0 and action 1 at t=1 (50/50 split)
    assert ns_rep.geometry.steering.n_supported_actions == 2
    assert np.allclose(ns_rep.geometry.steering.action_support, [0.5, 0.5], atol=0.1)



