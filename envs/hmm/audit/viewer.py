"""Self-contained interactive HTML viewer for finite HMM/POMDP environment audits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import html
from importlib.resources import files
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from envs.hmm.audit.baselines import _initial_token_vectors, _sample_categorical
from envs.hmm.audit.report import AuditReport, audit_environment
from envs.hmm.audit.spec import AuditSpec
from envs.hmm.audit.sweep import SweepResult
from envs.hmm.model import HMMModel

_DEFAULT_MAX_CLOUD_POINTS = 2000
_DEFAULT_N_SAMPLE_EPISODES = 2
_DEFAULT_MAX_EPISODE_STEPS = 96
_DEFAULT_MAX_ALPHA_VECTORS = 64

_VERDICT_RE = re.compile(r"\b(PASS|CONCERN|BLOCK)\b")
_DECLARED_VERDICT_RE = re.compile(
    r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?(?:overall\s+)?verdict(?:\*\*)?\s*[:\-—]\s*(?:\*\*)?\s*`?(PASS|CONCERN|BLOCK)`?\b"
)
_TRAINABILITY_VERDICT_RE = re.compile(
    r"\*\*Verdict:\*\*\s*`?(EASY|MODERATE|DIFFICULT|UNLEARNABLE)`?",
    re.IGNORECASE,
)


def _clean_float(value: float, *, ndigits: int = 6) -> float | None:
    val = float(value)
    if not math.isfinite(val):
        return None
    rounded = round(val, ndigits)
    return 0.0 if rounded == 0.0 else rounded


def _sanitize_json(value: Any, *, ndigits: int = 6) -> Any:
    """Recursively convert numpy types and round floats for compact JSON."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _clean_float(float(value), ndigits=ndigits)
    if isinstance(value, np.ndarray):
        return [_sanitize_json(item, ndigits=ndigits) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json(v, ndigits=ndigits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item, ndigits=ndigits) for item in value]
    return str(value)


def safe_json_for_script(data: Any) -> str:
    """Serialize JSON safely for inline ``<script>`` injection.

    Escapes ``</`` (preventing ``</script>`` breakout), ``<!--``, and JS line
    separators U+2028 / U+2029 so arbitrary state/token labels or critic notes
    cannot corrupt the HTML document.
    """
    raw = json.dumps(_sanitize_json(data), separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("</", "<\\/")
        .replace("<!--", "\\u003c!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _select_alpha_action(
    belief: np.ndarray,
    alpha_vectors: np.ndarray,
    alpha_actions: np.ndarray,
) -> int:
    scores = alpha_vectors @ belief
    return int(alpha_actions[int(np.argmax(scores))])


def _rollout_viewer_trajectories(
    spec: AuditSpec,
    report: AuditReport,
    *,
    max_cloud_points: int = _DEFAULT_MAX_CLOUD_POINTS,
    n_sample_episodes: int = _DEFAULT_N_SAMPLE_EPISODES,
    max_episode_steps: int = _DEFAULT_MAX_EPISODE_STEPS,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically sample exact Bayes-filtered belief clouds and episodes."""
    rng = np.random.default_rng(seed)
    kernels = spec.step_kernels()
    has_reset_visible, init_vecs = _initial_token_vectors(spec)
    init_probs = init_vecs.sum(axis=1)
    h = spec.episode_length
    ep_steps = min(h, max(1, int(max_episode_steps)))

    alphas = report.baselines.alpha_vectors
    alpha_actions = report.baselines.alpha_actions
    schedule = report.baselines.alpha_schedule

    def _step_policy(b: np.ndarray, t: int) -> int:
        if schedule is not None:
            rem = h - t
            step_idx = min(rem, len(schedule)) - 1
            step_alphas, step_actions = schedule[step_idx]
            return _select_alpha_action(b, step_alphas, step_actions)
        return _select_alpha_action(b, alphas, alpha_actions)

    def _init_episode() -> tuple[int, np.ndarray, int | None]:
        s = _sample_categorical(rng, spec.initial_distribution)
        if has_reset_visible:
            if spec.is_edge_emitting:
                assert spec.reset_edge_matrices is not None
                joint = spec.reset_edge_matrices[:, s, :].reshape(-1)
                idx = _sample_categorical(rng, joint)
                o0 = int(idx // spec.n_states)
                s = int(idx % spec.n_states)
            else:
                o0 = _sample_categorical(rng, spec.emission_matrices[0, s])
            mass = float(init_probs[o0])
            b = (
                init_vecs[o0] / mass
                if mass > 1e-15
                else spec.initial_distribution.copy()
            )
            return s, b, o0
        return s, spec.initial_distribution.copy(), None

    def _step_once(
        s: int,
        b: np.ndarray,
        a: int,
    ) -> tuple[int, np.ndarray, int, float]:
        r = float(spec.reward_matrix[s, a])
        joint = kernels[a, :, s, :].reshape(-1)
        idx = _sample_categorical(rng, joint)
        o_next = int(idx // spec.n_states)
        s_next = int(idx % spec.n_states)
        b_next = b @ kernels[a, o_next]
        denom = float(b_next.sum())
        if denom > 1e-15:
            b_next = b_next / denom
        else:
            b_next = spec.initial_distribution.copy()
        return s_next, b_next, o_next, r

    episodes: list[dict[str, Any]] = []
    cloud_beliefs: list[np.ndarray] = []
    cloud_actions: list[int] = []

    for ep_idx in range(max(0, int(n_sample_episodes))):
        s, b, visible_o = _init_episode()
        steps: list[dict[str, Any]] = []
        total_reward = 0.0
        for t in range(ep_steps):
            a = _step_policy(b, t)
            s_next, b_next, emitted_o, r = _step_once(s, b, a)
            total_reward += r
            steps.append(
                {
                    "t": t,
                    "s": int(s),
                    "o": None if visible_o is None else int(visible_o),
                    "a": int(a),
                    "r": _clean_float(r, ndigits=4),
                    "next_o": int(emitted_o),
                    "b": [_clean_float(x, ndigits=4) for x in b.tolist()],
                }
            )
            cloud_beliefs.append(b.copy())
            cloud_actions.append(a)
            s = s_next
            b = b_next
            visible_o = emitted_o
        episodes.append(
            {
                "id": ep_idx,
                "n_steps": len(steps),
                "total_reward": _clean_float(total_reward, ndigits=4),
                "mean_reward": _clean_float(total_reward / max(1, len(steps)), ndigits=4),
                "steps": steps,
            }
        )

    # Top up belief cloud up to max_cloud_points with fresh rollouts
    target = max(0, int(max_cloud_points))
    # Cap rollout budget so small horizons still terminate quickly
    max_extra_eps = max(4, (target // max(1, min(h, 64))) + 4)
    cloud_rollout_len = min(h, 128)
    for _ in range(max_extra_eps):
        if len(cloud_beliefs) >= target:
            break
        s, b, _ = _init_episode()
        for t in range(cloud_rollout_len):
            if len(cloud_beliefs) >= target:
                break
            a = _step_policy(b, t)
            cloud_beliefs.append(b.copy())
            cloud_actions.append(a)
            s, b, _, _ = _step_once(s, b, a)

    # Downsample deterministically if episodes alone exceeded max_cloud_points
    if len(cloud_beliefs) > target and target > 0:
        indices = np.linspace(0, len(cloud_beliefs) - 1, target, dtype=np.int64)
        cloud_beliefs = [cloud_beliefs[int(i)] for i in indices]
        cloud_actions = [cloud_actions[int(i)] for i in indices]

    cloud = [
        {
            "b": [_clean_float(x, ndigits=4) for x in b.tolist()],
            "a": int(a),
        }
        for b, a in zip(cloud_beliefs, cloud_actions)
    ]
    return cloud, episodes


def _compute_pca_3d(beliefs: np.ndarray) -> dict[str, Any] | None:
    """Compute a deterministic 3-component PCA basis for S >= 5 belief clouds."""
    if beliefs.ndim != 2 or beliefs.shape[0] < 2 or beliefs.shape[1] < 4:
        return None
    mean = beliefs.mean(axis=0)
    centered = beliefs - mean
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    var = (svals**2) / max(1, beliefs.shape[0] - 1)
    total_var = float(np.sum(var))
    k = min(3, vt.shape[0])
    comps = vt[:k].copy()
    # Deterministic sign convention: largest-magnitude coordinate positive
    for i in range(k):
        idx = int(np.argmax(np.abs(comps[i])))
        if comps[i, idx] < 0.0:
            comps[i] = -comps[i]
    ratios = (
        [float(var[i] / total_var) if total_var > 1e-15 else 0.0 for i in range(k)]
    )
    return {
        "mean": [_clean_float(x, ndigits=5) for x in mean.tolist()],
        "components": [
            [_clean_float(x, ndigits=5) for x in row.tolist()] for row in comps
        ],
        "explained_variance_ratio": [_clean_float(x, ndigits=4) for x in ratios],
    }


def _deduplicate_alphas(
    alpha_vectors: np.ndarray,
    alpha_actions: np.ndarray,
    *,
    max_vectors: int = _DEFAULT_MAX_ALPHA_VECTORS,
) -> tuple[list[list[float | None]], list[int]]:
    vecs: list[np.ndarray] = []
    acts: list[int] = []
    for vec, act in zip(alpha_vectors, alpha_actions):
        duplicate = False
        for existing, ex_act in zip(vecs, acts):
            if ex_act == int(act) and np.allclose(vec, existing, atol=1e-7):
                duplicate = True
                break
        if not duplicate:
            vecs.append(vec)
            acts.append(int(act))
            if len(vecs) >= max_vectors:
                break
    return (
        [[_clean_float(x, ndigits=5) for x in v.tolist()] for v in vecs],
        acts,
    )


_VERDICT_SEVERITY = {"BLOCK": 3, "CONCERN": 2, "PASS": 1}


def _extract_candidate_section(text: str, candidate_name: str) -> str | None:
    """Return the markdown section whose heading mentions ``candidate_name``, if any."""
    target = candidate_name.strip().lower()
    if not target:
        return None
    target_re = re.compile(rf"(?<![a-z0-9_-]){re.escape(target)}(?![a-z0-9_-])")
    lines = text.splitlines()
    start_idx: int | None = None
    start_level = 0
    for idx, line in enumerate(lines):
        m = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
        if not m:
            continue
        level = len(m.group(1))
        heading = m.group(2).strip().lower()
        if start_idx is None:
            if target_re.search(heading):
                start_idx = idx + 1
                start_level = level
        elif level <= start_level:
            return "\n".join(lines[start_idx:idx])
    if start_idx is not None:
        return "\n".join(lines[start_idx:])
    return None


def load_critiques_from_dir(
    critic_dir: Path,
    *,
    candidate_name: str | None = None,
) -> list[dict[str, str]]:
    """Parse Stage 2 critic markdown files (math/science/impl/downstream) into cards.

    When ``candidate_name`` is supplied and matches a markdown heading inside a
    multi-candidate critic file, only that candidate's section is parsed.
    Otherwise, if multiple verdicts appear in the file, the strictest verdict
    (``BLOCK`` > ``CONCERN`` > ``PASS``) is reported so a ``BLOCK`` is never
    masked by an earlier candidate's ``PASS``.
    """
    entries: list[dict[str, str]] = []
    for stem, label in (
        ("math", "Math Critic"),
        ("science", "Science Critic"),
        ("impl", "Impl Critic"),
        ("downstream", "Downstream Critic"),
        ("synthesis", "Synthesis"),
    ):
        md_path = critic_dir / f"{stem}.md"
        if not md_path.is_file():
            continue
        full_text = md_path.read_text(encoding="utf-8")
        section = (
            _extract_candidate_section(full_text, candidate_name)
            if candidate_name
            else None
        )
        text = section if section is not None else full_text
        declared = [v.upper() for v in _DECLARED_VERDICT_RE.findall(text)]
        matches = declared if declared else _VERDICT_RE.findall(text)
        if matches:
            verdict = max(matches, key=lambda v: _VERDICT_SEVERITY.get(v, 0))
        else:
            verdict = "INFO"
        summary_lines: list[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("---"):
                continue
            summary_lines.append(line)
            if len(summary_lines) >= 2:
                break
        entries.append(
            {
                "critic": label,
                "verdict": verdict,
                "summary": " ".join(summary_lines)[:320],
            }
        )
    return entries


def parse_trainability_markdown(md_path: Path) -> dict[str, Any]:
    """Extract structured summary fields from a Stage 3 trainability_report.md."""
    text = md_path.read_text(encoding="utf-8")
    verdict_match = _TRAINABILITY_VERDICT_RE.search(text)
    verdict = verdict_match.group(1).upper() if verdict_match else "UNKNOWN"

    def _extract_bullet(prefix: str) -> str | None:
        pattern = re.compile(
            rf"^\s*-\s*\*\*{re.escape(prefix)}\*\*\s*(.+)$",
            re.MULTILINE | re.IGNORECASE,
        )
        m = pattern.search(text)
        return m.group(1).strip().strip("`") if m else None

    models: list[dict[str, Any]] = []
    in_perf_table = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("| Model / Reference"):
            in_perf_table = True
            continue
        if in_perf_table:
            if not line.startswith("|"):
                in_perf_table = False
                continue
            if line.startswith("| :---") or line.startswith("|---"):
                continue
            cells = [c.strip().strip("`") for c in line.strip("|").split("|")]
            if len(cells) >= 4:
                name = cells[0]
                if not name or name.startswith("<"):
                    continue
                val_match = re.search(r"[-+]?\d+(?:\.\d+)?", cells[1])
                std_match = re.search(r"(?:±|\+/-)\s*(\d+(?:\.\d+)?)", cells[1])
                models.append(
                    {
                        "name": name,
                        "return_mean": float(val_match.group(0)) if val_match else None,
                        "return_std": float(std_match.group(1)) if std_match else None,
                        "return_raw": cells[1],
                        "action_entropy": cells[2],
                        "probe": cells[3],
                        "notes": cells[4] if len(cells) >= 5 else "",
                    }
                )

    return {
        "verdict": verdict,
        "models": models,
        "transformer_minus_memoryless": _extract_bullet(
            "Transformer − Memoryless RL reward gap:"
        )
        or _extract_bullet("Transformer - Memoryless RL reward gap:"),
        "memory_gap_recovered": _extract_bullet(
            "Fraction of Bayes memory gap recovered:"
        ),
        "next_action": _extract_bullet("Next action:"),
        "rationale": _extract_bullet("Rationale (2–3 sentences):")
        or _extract_bullet("Rationale:"),
        "provenance": {
            "backend": _extract_bullet("Backend / GPU:"),
            "seeds": _extract_bullet("Seeds screened:"),
            "cost": _extract_bullet("Total wall-clock & estimated GPU cost:"),
        },
    }


def load_trainability_artifact(path: Path) -> dict[str, Any]:
    """Load Stage 3 trainability data from either a JSON file or markdown report."""
    if path.suffix.lower() == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(parsed, Mapping):
            raise ValueError("trainability JSON must decode to an object")
        return dict(parsed)
    return parse_trainability_markdown(path)


def build_viewer_environment(
    spec_or_model: AuditSpec | HMMModel,
    report: AuditReport | None = None,
    *,
    name: str | None = None,
    max_cloud_points: int = _DEFAULT_MAX_CLOUD_POINTS,
    n_sample_episodes: int = _DEFAULT_N_SAMPLE_EPISODES,
    max_episode_steps: int = _DEFAULT_MAX_EPISODE_STEPS,
    seed: int = 42,
    critiques: Sequence[Mapping[str, Any]] | None = None,
    trainability: Mapping[str, Any] | None = None,
    params: Mapping[str, Any] | None = None,
    feasible: bool | None = None,
    pareto: bool | None = None,
    objective_values: Mapping[str, float | None] | None = None,
    invariant_violations: Sequence[str] | None = None,
    audit_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the self-contained JSON payload for one HMM/POMDP environment."""
    spec = (
        AuditSpec.from_hmm_model(spec_or_model)
        if isinstance(spec_or_model, HMMModel)
        else spec_or_model
    )
    resolved_report = (
        audit_environment(spec, **dict(audit_kwargs or {}))
        if report is None
        else report
    )

    state_labels = (
        list(spec.state_labels)
        if spec.state_labels is not None
        else [f"S{i}" for i in range(spec.n_states)]
    )
    token_labels = (
        list(spec.token_labels)
        if spec.token_labels is not None
        else [f"O{i}" for i in range(spec.n_tokens)]
    )
    action_labels = (
        list(spec.action_labels)
        if spec.action_labels is not None
        else [f"A{i}" for i in range(spec.n_actions)]
    )

    cloud, episodes = _rollout_viewer_trajectories(
        spec,
        resolved_report,
        max_cloud_points=max_cloud_points,
        n_sample_episodes=n_sample_episodes,
        max_episode_steps=max_episode_steps,
        seed=seed,
    )

    pca = None
    if spec.n_states >= 5 and len(cloud) >= 2:
        cloud_arr = np.asarray(
            [[0.0 if v is None else float(v) for v in pt["b"]] for pt in cloud],
            dtype=np.float64,
        )
        pca = _compute_pca_3d(cloud_arr)

    alpha_vecs, alpha_acts = _deduplicate_alphas(
        resolved_report.baselines.alpha_vectors,
        resolved_report.baselines.alpha_actions,
    )

    t_mats = (
        spec.transition_matrices
        if spec.is_controlled
        else spec.transition_matrices[:1]
    )
    e_mats = (
        spec.emission_matrices
        if spec.is_controlled
        else spec.emission_matrices[:1]
    )
    edge_mats = None
    if spec.edge_matrices is not None:
        edge_mats = (
            spec.edge_matrices
            if spec.is_controlled
            else spec.edge_matrices[:1]
        )

    return {
        "name": str(name) if name is not None else resolved_report.name,
        "labels": {
            "states": state_labels,
            "tokens": token_labels,
            "actions": action_labels,
        },
        "matrices": {
            "initial_distribution": _sanitize_json(spec.initial_distribution, ndigits=5),
            "transition_matrices": _sanitize_json(t_mats, ndigits=5),
            "emission_matrices": _sanitize_json(e_mats, ndigits=5),
            "edge_matrices": None
            if edge_mats is None
            else _sanitize_json(edge_mats, ndigits=5),
            "reward_matrix": _sanitize_json(spec.reward_matrix, ndigits=5),
            "aggregation_matrix": None
            if spec.aggregation_matrix is None
            else _sanitize_json(spec.aggregation_matrix, ndigits=5),
        },
        "audit": _sanitize_json(resolved_report.to_dict(), ndigits=6),
        "alphas": {
            "vectors": alpha_vecs,
            "actions": alpha_acts,
        },
        "cloud": cloud,
        "pca": pca,
        "episodes": episodes,
        "params": dict(params) if params else {},
        "feasible": feasible,
        "pareto": pareto,
        "objective_values": dict(objective_values) if objective_values else {},
        "invariant_violations": list(invariant_violations) if invariant_violations else [],
        "critiques": [dict(item) for item in critiques] if critiques else None,
        "trainability": dict(trainability) if trainability else None,
    }


def build_viewer_data(
    entries: Sequence[Mapping[str, Any]],
    *,
    title: str = "HMM / Transducer Environment Viewer",
    description: str | None = None,
    sweep_objectives: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble a top-level viewer payload from one or more environment entries."""
    if not entries:
        raise ValueError("build_viewer_data requires at least one environment entry")
    return {
        "schema_version": "1.0",
        "title": str(title),
        "description": description,
        "sweep_objectives": [dict(o) for o in sweep_objectives]
        if sweep_objectives
        else [],
        "environments": [dict(e) for e in entries],
    }


def build_viewer_data_from_sweep(
    sweep_result: SweepResult,
    *,
    pareto_only: bool = False,
    title: str = "HMM / Transducer Sweep Comparison",
    description: str | None = None,
    max_cloud_points: int = _DEFAULT_MAX_CLOUD_POINTS,
    n_sample_episodes: int = _DEFAULT_N_SAMPLE_EPISODES,
    max_episode_steps: int = _DEFAULT_MAX_EPISODE_STEPS,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a multi-environment viewer payload directly from a ``SweepResult``."""
    selected = sweep_result.pareto_rows if pareto_only else sweep_result.rows
    if not selected:
        selected = sweep_result.rows
    entries = [
        build_viewer_environment(
            row.candidate.spec,
            row.report,
            name=row.candidate.name,
            max_cloud_points=max_cloud_points,
            n_sample_episodes=n_sample_episodes,
            max_episode_steps=max_episode_steps,
            seed=seed + idx * 17,
            params=row.candidate.params,
            feasible=row.is_feasible,
            pareto=row.is_pareto,
            objective_values=row.objective_values,
            invariant_violations=row.invariant_violations,
        )
        for idx, row in enumerate(selected)
    ]
    objectives = [
        {
            "metric": obj.metric,
            "direction": obj.direction,
            "label": obj.display_name,
        }
        for obj in sweep_result.objectives
    ]
    return build_viewer_data(
        entries,
        title=title,
        description=description,
        sweep_objectives=objectives,
    )


def render_viewer_html(viewer_data: Mapping[str, Any]) -> str:
    """Render a self-contained single-file HTML viewer from a viewer payload."""
    template = (
        files("envs.hmm.audit")
        .joinpath("viewer_template.html")
        .read_text(encoding="utf-8")
    )
    title_text = html.escape(str(viewer_data.get("title", "HMM Environment Viewer")))
    payload_js = safe_json_for_script(viewer_data)
    if "/*__VIEWER_DATA__*/null" not in template:
        raise RuntimeError("viewer_template.html missing /*__VIEWER_DATA__*/null placeholder")
    return (
        template.replace("__VIEWER_TITLE__", title_text)
        .replace("/*__VIEWER_DATA__*/null", payload_js, 1)
    )


def write_viewer_html(viewer_data: Mapping[str, Any], output_path: str | Path) -> Path:
    """Write the self-contained interactive HTML viewer to ``output_path``."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_viewer_html(viewer_data), encoding="utf-8")
    return target.resolve()
