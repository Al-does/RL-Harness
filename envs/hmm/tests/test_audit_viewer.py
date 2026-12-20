"""Unit and integration tests for envs.hmm.audit.viewer and the view CLI."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pytest

from envs.hmm.audit import (
    AuditSpec,
    SweepCandidate,
    audit_environment,
    build_viewer_data,
    build_viewer_data_from_sweep,
    build_viewer_environment,
    load_critiques_from_dir,
    load_trainability_artifact,
    render_viewer_html,
    run_sweep,
    safe_json_for_script,
    write_viewer_html,
)
from envs.hmm.audit.__main__ import main as audit_cli_main
from envs.hmm.model import HMMModel


def _make_state_emitting_spec(n_states: int, *, controlled: bool = False) -> AuditSpec:
    rng = np.random.default_rng(100 + n_states + int(controlled))
    n_tokens = max(2, min(4, n_states))
    n_actions = 3 if controlled else n_tokens
    t_list = []
    e_list = []
    base_t = np.eye(n_states) * 0.7 + (1.0 - np.eye(n_states)) * (0.3 / max(1, n_states - 1))
    base_e = rng.dirichlet(np.ones(n_tokens) * 2.0, size=n_states)
    for a in range(n_actions):
        if controlled:
            t_a = np.roll(base_t, shift=a, axis=1)
            t_a = 0.8 * t_a + 0.2 / n_states
            t_a /= t_a.sum(axis=1, keepdims=True)
            e_a = 0.85 * base_e + 0.15 / n_tokens
            e_a /= e_a.sum(axis=1, keepdims=True)
        else:
            t_a = base_t
            e_a = base_e
        t_list.append(t_a)
        e_list.append(e_a)
    reward = rng.uniform(0.0, 1.0, size=(n_states, n_actions))
    agg = None
    if n_states == 3:
        agg = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    return AuditSpec(
        initial_distribution=np.full(n_states, 1.0 / n_states),
        transition_matrices=np.stack(t_list, axis=0),
        emission_matrices=np.stack(e_list, axis=0),
        reward_matrix=reward,
        episode_length=32,
        delay=0,
        reset_emission=True,
        aggregation_matrix=agg,
        name=f"test_{n_states}s_{'ctrl' if controlled else 'passive'}",
    )


def _make_edge_emitting_controlled_spec() -> AuditSpec:
    # 3-state, 2-token, 2-action controlled edge-emitting POMDP
    edges = np.zeros((2, 2, 3, 3), dtype=np.float64)
    edges[0, 0] = [[0.5, 0.1, 0.0], [0.1, 0.4, 0.1], [0.0, 0.1, 0.3]]
    edges[0, 1] = [[0.2, 0.1, 0.1], [0.1, 0.2, 0.1], [0.2, 0.1, 0.3]]
    edges[1, 0] = [[0.2, 0.2, 0.1], [0.2, 0.2, 0.1], [0.1, 0.2, 0.2]]
    edges[1, 1] = [[0.1, 0.2, 0.2], [0.1, 0.2, 0.2], [0.1, 0.2, 0.2]]
    transitions = edges.sum(axis=1)
    emissions = edges.sum(axis=3).transpose(0, 2, 1)
    reward = np.array([[1.0, 0.0], [0.0, 0.5], [0.0, 1.0]], dtype=np.float64)
    return AuditSpec(
        initial_distribution=np.array([1.0 / 3, 1.0 / 3, 1.0 / 3]),
        transition_matrices=transitions,
        emission_matrices=emissions,
        edge_matrices=edges,
        reward_matrix=reward,
        episode_length=24,
        delay=0,
        reset_emission=False,
        state_labels=("Alpha", "Beta", "Gamma"),
        token_labels=("t0", "t1"),
        action_labels=("stay", "switch"),
        name="edge_ctrl_3s",
    )


def _extract_embedded_json(html_text: str) -> dict:
    match = re.search(
        r'<script id="viewer-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    assert match is not None, "Missing viewer-data script block"
    raw = match.group(1).replace(r"<\/", "</").replace(r"<\!--", "<!--")
    return json.loads(raw)


def test_safe_json_for_script_escapes_script_and_comment_sequences():
    payload = {
        "name": "bad</script><script>alert(1)</script><!--comment-->",
        "nan_val": float("nan"),
        "inf_val": float("inf"),
        "sep": "line\u2028break\u2029here",
    }
    encoded = safe_json_for_script(payload)
    assert "</script>" not in encoded
    assert "<!--" not in encoded
    assert "\u2028" not in encoded
    assert "\u2029" not in encoded
    assert "NaN" not in encoded
    assert "Infinity" not in encoded
    decoded = json.loads(encoded.replace(r"<\/", "</").replace(r"<\!--", "<!--"))
    assert decoded["name"] == payload["name"]
    assert decoded["nan_val"] is None
    assert decoded["inf_val"] is None


@pytest.mark.parametrize("n_states", [2, 3, 4, 6])
def test_viewer_supports_state_counts_and_renders_self_contained_html(n_states: int):
    spec = _make_state_emitting_spec(n_states, controlled=(n_states == 4))
    report = audit_environment(spec, n_episodes=16, seed=7, compute_steering=True)
    entry = build_viewer_environment(
        spec,
        report,
        max_cloud_points=120,
        n_sample_episodes=2,
        max_episode_steps=20,
        seed=7,
    )
    assert len(entry["cloud"]) <= 120
    assert len(entry["episodes"]) == 2
    assert len(entry["episodes"][0]["steps"]) == 20
    if n_states >= 5:
        assert entry["pca"] is not None
        assert len(entry["pca"]["components"]) == 3
    else:
        assert entry["pca"] is None

    viewer_data = build_viewer_data([entry], title=f"Viewer {n_states}S")
    html_out = render_viewer_html(viewer_data)
    assert "<!doctype html>" in html_out.lower()
    html_without_svg_ns = html_out.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in html_without_svg_ns
    assert "https://" not in html_without_svg_ns
    assert "plotly" not in html_out.lower()
    parsed = _extract_embedded_json(html_out)
    assert parsed["environments"][0]["name"] == spec.name
    assert parsed["environments"][0]["audit"]["geometry"]["steering"] is not None


def test_viewer_handles_edge_emitting_controlled_and_optional_stage2_3(tmp_path: Path):
    spec = _make_edge_emitting_controlled_spec()
    report = audit_environment(spec, n_episodes=16, seed=11, compute_steering=True)

    critic_dir = tmp_path / "critiques"
    critic_dir.mkdir()
    (critic_dir / "math.md").write_text(
        "# Math Critic\n\nVerdict: PASS — no degeneracies or short-suffix shortcuts.\n",
        encoding="utf-8",
    )
    (critic_dir / "science.md").write_text(
        "# Science Critic\n\nVerdict: CONCERN — moderate dwell time; watch mixing.\n",
        encoding="utf-8",
    )
    critiques = load_critiques_from_dir(critic_dir)
    assert len(critiques) == 2
    assert critiques[0]["verdict"] == "PASS"
    assert critiques[1]["verdict"] == "CONCERN"

    tr_md = tmp_path / "trainability_report.md"
    tr_md.write_text(
        "# Trainability Report: edge_ctrl_3s\n\n"
        "- **Verdict:** `EASY`\n"
        "- **Backend / GPU:** `Vast.ai 1x RTX 4090`\n"
        "- **Seeds screened:** `42, 43, 44`\n\n"
        "| Model / Reference | Return (mean ± std) | Action Entropy / Max Action Share | Init → Final Probe (1 - R²) | Notes |\n"
        "| :--- | :--- | :--- | :--- | :--- |\n"
        "| Matched Memoryless MLP (RL) | 0.42 ± 0.01 | 0.80 / 0.65 | 0.90 -> 0.85 | 200M |\n"
        "| Transformer (RL) | 0.68 ± 0.01 | 0.98 / 0.52 | 0.91 -> 0.04 | 200M |\n\n"
        "- **Transformer − Memoryless RL reward gap:** `+0.26`\n"
        "- **Fraction of Bayes memory gap recovered:** `92%`\n",
        encoding="utf-8",
    )
    trainability = load_trainability_artifact(tr_md)
    assert trainability["verdict"] == "EASY"
    assert len(trainability["models"]) == 2

    entry = build_viewer_environment(
        spec,
        report,
        max_cloud_points=100,
        n_sample_episodes=1,
        max_episode_steps=16,
        critiques=critiques,
        trainability=trainability,
    )
    assert entry["matrices"]["edge_matrices"] is not None
    assert entry["episodes"][0]["steps"][0]["o"] is None  # reset_emission=False

    out_file = write_viewer_html(build_viewer_data([entry]), tmp_path / "viewer.html")
    assert out_file.is_file()
    parsed = _extract_embedded_json(out_file.read_text(encoding="utf-8"))
    assert parsed["environments"][0]["trainability"]["verdict"] == "EASY"
    assert len(parsed["environments"][0]["critiques"]) == 2


def test_viewer_from_sweep_and_cli_multi_spec(tmp_path: Path):
    s1 = _make_state_emitting_spec(3, controlled=False)
    s2 = _make_edge_emitting_controlled_spec()
    sweep = run_sweep(
        [
            SweepCandidate(name="cand_passive", spec=s1, params={"kind": "passive"}),
            SweepCandidate(name="cand_ctrl", spec=s2, params={"kind": "ctrl"}),
        ],
        audit_kwargs={"n_episodes": 16, "seed": 42},
    )
    viewer_data = build_viewer_data_from_sweep(
        sweep,
        max_cloud_points=80,
        n_sample_episodes=1,
        max_episode_steps=12,
    )
    assert len(viewer_data["environments"]) == 2
    html_text = render_viewer_html(viewer_data)
    parsed = _extract_embedded_json(html_text)
    assert len(parsed["environments"]) == 2
    assert len(parsed["sweep_objectives"]) == 3

    # Exercise CLI view subcommand with two JSON specs
    def _spec_json(spec: AuditSpec) -> str:
        payload = {
            "name": spec.name,
            "initial_distribution": spec.initial_distribution.tolist(),
            "transition_matrices": spec.transition_matrices.tolist(),
            "emission_matrix": spec.emission_matrices[0].tolist(),
            "reward_matrix": spec.reward_matrix.tolist(),
            "episode_length": spec.episode_length,
            "delay": spec.delay,
            "reset_emission": spec.reset_emission,
        }
        if spec.edge_matrices is not None:
            payload["edge_matrices"] = spec.edge_matrices.tolist()
        return json.dumps(payload)

    spec1_path = tmp_path / "s1.json"
    spec2_path = tmp_path / "s2.json"
    spec1_path.write_text(_spec_json(s1), encoding="utf-8")
    spec2_path.write_text(_spec_json(s2), encoding="utf-8")
    cli_out = tmp_path / "cli_viewer.html"
    rc = audit_cli_main(
        [
            "view",
            "--spec",
            str(spec1_path),
            "--spec",
            str(spec2_path),
            "--n-episodes",
            "16",
            "--max-cloud-points",
            "60",
            "--n-sample-episodes",
            "1",
            "--max-episode-steps",
            "12",
            "--output",
            str(cli_out),
        ]
    )
    assert rc == 0
    assert cli_out.is_file()
    cli_parsed = _extract_embedded_json(cli_out.read_text(encoding="utf-8"))
    assert len(cli_parsed["environments"]) == 2


def test_viewer_handles_hmm_model_directly():
    model = HMMModel(
        initial_distribution=[0.5, 0.5],
        transition_matrix=[[0.85, 0.15], [0.15, 0.85]],
        emission_matrix=[[0.8, 0.2], [0.2, 0.8]],
    )
    entry = build_viewer_environment(
        model,
        max_cloud_points=50,
        n_sample_episodes=1,
        max_episode_steps=10,
        audit_kwargs={"n_episodes": 16},
    )
    assert entry["audit"]["metadata"]["n_states"] == 2
    assert len(entry["cloud"]) == 50
