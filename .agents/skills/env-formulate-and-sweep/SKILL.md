---
name: env-formulate-and-sweep
description: Translate an environment Commission Brief into a constrained parametric HMM/transducer family, run deterministic CPU audits via envs.hmm.audit, and output a compact 3-5 candidate Pareto table. Use as the Stage 1 subagent in the HMM environment-discovery workflow.
---

# Stage 1: Formulation & CPU Parameter Sweep

**Recommended capability tier:** Frontier / high-reasoning (algebraic
formulation) → Mid / fast-coding (deterministic CPU sweep execution).

Your job is to turn `brief.md` into a mathematically constrained parametric
family, evaluate candidates deterministically on CPU using `envs.hmm.audit`,
and deliver a compact Pareto frontier of 3–5 non-dominated candidates for
Stage 2 multi-critic review.

## Inputs & Outputs

- **Read:** `<your-experiment-repo>/experiments/env_discovery/<slug>_<YYYY_MM>/brief.md`,
  `RL-Harness/envs/hmm/` (existing models, tasks, and `envs/hmm/audit/`).
- **Write (in the same discovery folder in your experiment repo):**
  - `sweep_spec.py` — parametric family definition, exact algebraic constraints,
    and sweep grid.
  - `pareto.csv` — compact scorecard of all feasible candidates (highlighting
    the top 3–5 Pareto-knee picks).
  - `candidates/<candidate_id>.json` — full deterministic `envs.hmm.audit`
    JSON scorecards for the shortlisted candidates.

## Workflow

### 1. Derive algebraic constraints before sweeping

Never brute-force a raw parameter grid when hard invariants can be solved
analytically:

- Enforce invariants by construction wherever possible (e.g., solving
  \(x_A + x_B = 2/3\) to zero out 1-token predictivity, fixing row sums for
  exact controlled lumpability, parameterizing invertible \(2\times 2\)
  component emissions directly, or constraining action tilts so control rank
  cannot collapse).
- Verify the **exact training horizon \(H\)**, `delay`, and `reset_emission`
  from `brief.md`. Every baseline return must be computed at horizon \(H\).
- Check whether the reward function is blind to any belief subspace (e.g.,
  emission-null directions such as \(\delta \propto (1, 0, -1)\) under 1-step
  token guessing). If `brief.md` requires full belief relevance, redesign the
  action/reward rule rather than hoping parameter tuning fixes a null space.

### 2. Run deterministic CPU audits via `envs.hmm.audit`

Do not rewrite ad-hoc NumPy scripts for standard HMM diagnostics. Invoke the
shared deterministic audit toolkit in `RL-Harness`:

```bash
uv run python -m envs.hmm.audit --help
```

Use `envs.hmm.audit` (`dynamics.py`, `baselines.py`, `geometry.py`, `sweep.py`)
to compute for every candidate:

- **Dynamics:** stationary distribution, second eigenvalue / mixing rate
  \(\lambda_2\), mean dwell times, expected state transitions per episode at
  horizon \(H\), emission determinant and condition number, and exact
  lumpability / bisimulation residual.
- **Horizon-matched baselines:** returns for random, best constant action,
  memoryless (current-token) policy, finite \(k\)-token suffix policies
  (\(k \in \{1, 2, 3, 4, 8, 16\}\)), and full-history Bayes / PBVI upper-lower
  brackets. Always preserve the exactness tag (`exact`, `bracket`, or
  `best_found`) — never present a lower bound or heuristic as an exact Bayes
  ceiling.
- **Geometry & action health:** optimal-policy action-frequency entropy and
  max single-action share, emission-null subspace dimension, plan-relevant
  alpha-vector dimensionality / drop-one regret, and (when downstream steering
  is checked in `brief.md`) counterfactual steering-pair support yield.

If a genuinely reusable audit metric is missing from `envs.hmm.audit`, flag it
for promotion to `RL-Harness` rather than burying undocumented math inside
`sweep_spec.py`.

### 3. Filter and build the 3–5 candidate Pareto table

- Immediately discard candidates violating any hard invariant in `brief.md`,
  candidates with constant-policy or near-constant degeneracy (e.g., max action
  share > 95% or Bayes − constant < 1 pp), and candidates with pathological
  dwell times (too few transitions per episode to learn).
- Select **3–5 Pareto-distinct candidates** spanning the key tradeoff knees
  (e.g., "highest memory gap", "strongest short-suffix resistance", "fastest
  mixing / easiest RL learnability", "balanced knee").
- Include exact parameter values, every Pareto axis from `brief.md`, exactness
  tags on Bayes values, and a one-line rationale per candidate.

## Handoff

Return the path to `sweep_spec.py`, `pareto.csv`, and the shortlisted
`candidates/*.json` scorecards to `env-discovery-orchestrator`. Do not launch
GPU training or modify `RL-Harness` directly during Stage 1.
