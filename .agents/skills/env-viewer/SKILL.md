---
name: env-viewer
description: Generate a self-contained, zero-setup interactive HTML viewer for one or more finite HMM/transducer environments (or a parametric sweep) showing computational-mechanics geometry, RL reference-policy brackets, belief subspaces, and optional Stage 2/3 verdicts. Use at Stage 4 of environment discovery or whenever inspecting/comparing candidate HMM/POMDP environments.
---

# HMM / Transducer Interactive Environment Viewer

**Recommended capability tier:** Mid / fast-coding or Lightweight / utility.

Use this skill to generate a single-file, zero-setup interactive HTML viewer
(`env_viewer.html`) for one selected HMM/transducer environment or a
side-by-side comparison of multiple candidates (e.g., a Stage 1/2 Pareto front
or Stage 4 promoted environment + baselines). The output has zero external
script/CDN dependencies, opens directly via `file://` in any browser, and
renders inline as a session attachment.

## What the Viewer Includes

- **Computational-mechanics attributes:** belief-simplex / filtered belief-cloud
  geometry (1-simplex density for \(S=2\), light RGB 2-simplex fractal cloud
  with optional alpha decision regions and quotient fibers for \(S=3\),
  drag-orbitable 3D tetrahedron for \(S=4\), and 3D PCA or 3-state simplex
  projection for \(S \ge 5\)), an interactive **Sequence Explorer** (Play/Pause,
  timeline slider, accumulating past dots with no connecting lines, clickable
  token/action strip, exact Bayesian belief readout), interactive SVG state
  transition graph, hoverable \(T_a / E_a / K_{a,o} / R\) heatmaps, stationary
  distribution, mixing time / spectral gap, dwell times, token entropy
  \(H(O)\), \(H(O\mid S)\), \(I(S; O)\), emission singular values, and optional
  lumpability residuals.
- **RL attributes:** horizon-matched reference-policy ladder (Random, Best
  Constant, Memoryless \(k=1\), \(k\)-suffix ladder, Bayes/PBVI lower & upper
  bounds, FIB/QMDP upper bounds, in per-step or episode-return units), memory
  and short-suffix gaps, optimal action-frequency distribution and \(H(A)\),
  warning badges, belief-subspace ranks/nullspaces, optional causal-steering
  boundary sensitivity & support yield, plus optional Stage 2 critic verdicts
  and Stage 3 GPU Trainability Report overlays.
- **Multi-environment comparison:** when given two or more environments or a
  `SweepResult`, opens in a **Compare** tab with an interactive Pareto tradeoff
  scatter plot, overlaid reference-policy brackets, and a sortable summary
  table linking into each environment's detailed view.

## Generating the Viewer via CLI

Run from `Al-does/RL-Harness` (or any experiment repo depending on
`rl-harness`):

```bash
# Single promoted environment with steering, Stage 2 critiques, and Stage 3 trainability
uv run python -m envs.hmm.audit view \
  --spec package.module:spec_factory \
  --steering \
  --critic-dir <exp_dir>/critiques \
  --trainability <exp_dir>/gpu_screen/trainability_report.md \
  --output <exp_dir>/results/env_viewer.html

# Compare multiple environments side-by-side
uv run python -m envs.hmm.audit view \
  --spec envs.mess3.model:passive_model \
  --spec envs.gol:gol_model \
  --output <exp_dir>/results/env_comparison.html

# Compare Pareto candidates from a Stage 1 sweep (JSON file or module:factory)
uv run python -m envs.hmm.audit view \
  --sweep <exp_dir>/sweep_spec.json \
  --pareto-only \
  --output <exp_dir>/results/pareto_viewer.html
```

For custom Python composition (e.g., attaching custom `AuditSpec` objects,
`SweepResult`, or structured Stage 2/3 dictionaries), call
`build_viewer_environment`, `build_viewer_data` (or
`build_viewer_data_from_sweep`), and `write_viewer_html` from
`envs.hmm.audit.viewer`.

## Compact File-Size & Commit Guidelines

- Keep default rollout sampling bounded (`--max-cloud-points 2000`,
  `--n-sample-episodes 2`, `--max-episode-steps 96`, rounded floats) so the
  self-contained `.html` stays compact (~150–400 KB).
- Save the generated viewer under
  `<your-experiment-repo>/experiments/env_discovery/<slug>_<YYYY_MM>/results/env_viewer.html`
  (never commit discovery working files into `Al-does/RL-Harness`).
- Attach the generated `.html` file directly in the final user message so it
  renders inline for zero-setup inspection (no local HTTP server needed).
