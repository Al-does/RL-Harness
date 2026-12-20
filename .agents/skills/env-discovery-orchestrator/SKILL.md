---
name: env-discovery-orchestrator
description: Coordinate end-to-end HMM and transducer environment discovery across Stages 1-4 (formulation/sweep, parallel multi-critic review, event-driven JAX GPU screening, and promotion) with explicit human decision gates. Use when leading a full environment-discovery workflow from a Commission Brief to a validated environment.
---

# HMM / Transducer Environment Discovery Orchestrator

**Recommended capability tier:** Frontier / high-reasoning.

You own the end-to-end state machine from `brief.md` to a promoted environment.
Keep every working record compact under
`<your-experiment-repo>/experiments/env_discovery/<slug>_<YYYY_MM>/` (never
commit discovery working files to `RL-Harness`).

## Precondition

Confirm a complete `brief.md` exists (authored via `env-commission`). If the
user or calling agent has not written one, run `env-commission` first and get
confirmation on hard invariants and the RL Intervention Policy before spending
compute.

## End-to-End State Machine

```text
brief.md
  │
  ├─► Stage 1: Formulation & CPU Sweep (`env-formulate-and-sweep`)
  │     outputs sweep_spec.py + pareto.csv (3–5 candidates)
  │
  ├─► Stage 2: Parallel Multi-Critic Panel (read-only, isolated)
  │     ├── env-critic-math       (Frontier)
  │     ├── env-critic-science    (Frontier)
  │     ├── env-critic-impl       (Mid)
  │     └── env-critic-downstream (Frontier; conditional on brief.md)
  │     └─► Reconcile verdicts (+ optional `env-viewer` Pareto HTML) → HUMAN GATE 1
  │
  ├─► Stage 3: Event-Driven JAX GPU Screening (`env-gpu-screen`)
  │     spawn GPU Runner with notify_on_response=True and SLEEP (no polling)
  │     └─► Post-Screen Science Critic Check → HUMAN GATE 2 (accept / pivot / scale)
  │
  └─► Stage 4: Promotion
        env_card.md + `env-viewer` HTML (`results/env_viewer.html`) + RL-Harness PR + experiment-repo recipe
```

## Subagent Delegation Matrix

When spawning subagents, always specify: (1) the exact skill to load,
(2) explicit read/write paths, (3) the recommended capability tier, and
(4) required output files.

| Stage | Skill to Invoke | Capability Tier | Read Scope | Write Scope |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `env-formulate-and-sweep` | Frontier (math) → Mid (sweep) | `brief.md`, `RL-Harness/envs/hmm/` | `sweep_spec.py`, `pareto.csv`, candidate JSON scorecards |
| 2 | `env-critic-math` | Frontier | `brief.md`, `sweep_spec.py`, `pareto.csv`, candidate JSONs | `critiques/math.md` only (read-only on code/spec) |
| 2 | `env-critic-science` | Frontier | `brief.md`, `pareto.csv`, candidate JSONs | `critiques/science.md` only (read-only on code/spec) |
| 2 | `env-critic-impl` | Mid | `brief.md`, candidate env/task/probe code, `RL-Harness/envs/hmm/` | `critiques/impl.md` only (read-only on code/spec) |
| 2 | `env-critic-downstream` *(conditional)* | Frontier | `brief.md`, `pareto.csv`, candidate JSONs/code | `critiques/downstream.md` only (read-only on code/spec) |
| 3 | `env-gpu-screen` | Mid / Lightweight (ops) — escalate to Frontier only on genuine RL plateau | `brief.md`, chosen candidate, `RL-Harness` Vast/RunPod skills | `gpu_screen/results/` compact outputs + `gpu_screen/trainability_report.md` |
| 4 | `env-viewer` *(also optional at Gate 1)* | Mid / Lightweight | chosen spec(s) / sweep, `critiques/`, `gpu_screen/trainability_report.md` | `results/env_viewer.html` (compact self-contained HTML, ~150–400 KB) |

Invoke `env-critic-downstream` whenever `brief.md` checks causal activation
steering, zero-shot/few-shot transfer, or counterfactual interventions.

## Stage 2: Multi-Critic Reconciliation Protocol

1. **Run critics in parallel** with isolated mandates so they do not anchor on
   each other's opinions.
2. **Require evidence-backed verdicts.** Every finding must carry
   `PASS`, `CONCERN`, or `BLOCK` plus falsifiable evidence (a concrete
   counterexample policy, numeric residual, or exact file/line reference).
   Reject vague or unsubstantiated blocks.
3. **Classify every `BLOCK` into one of two buckets:**
   - **Objective defect** (exact degeneracy, implementation/indexing bug,
     horizon mismatch, broken invariant, unforced null-space coordinate that
     violates `brief.md`): fix automatically or send back to Stage 1 before
     bothering the human.
   - **Tradeoff judgment / potential overreach** (e.g., `env-critic-math`
     blocking on a small \(k=8\) suffix gap while `env-critic-science` notes
     tightening it would ruin mixing/dwell time): run at most one short
     cross-critique pass between the disagreeing critics, then summarize the
     two-sentence tradeoff in `critiques/synthesis.md` for Human Gate 1.
4. **Pause at Human Gate 1:** present the compact Pareto table (3–5
   candidates), reconciled critic verdicts, and any unresolved tradeoff
   judgment. Ask the human to pick the Pareto knee (or adjust `brief.md`)
   before spending any GPU compute.

## Stage 3: Event-Driven GPU Delegation (Zero Polling)

Never sit awake polling a Vast box or a child GPU Runner session from a
Frontier orchestrator.

1. Spawn a **Mid / Lightweight** GPU Runner subagent invoking `env-gpu-screen`
   (alongside `vast-provisioning` / `vast-experiment-run`, or
   `runpod-provisioning` if Vast supply is dry) with
   **`notify_on_response=True`** (or the runtime's equivalent async completion
   callback).
2. Pass the exact branch/commit, chosen candidate parameters, `brief.md`
   (especially the RL Intervention Policy), matched baseline specs, and output
   path (`gpu_screen/results/` for remote-published compact outputs, since
   `devops/vast/self_destruct.py` only publishes files under
   `experiments/**/results/**`).
3. **Sleep / stop immediately after spawning.** Wait for the completion
   callback. Do not poll the child session or SSH into the box while it runs.
4. When woken by the GPU Runner:
   - Verify the runner confirmed **zero active GPU instances** and durable B2
     manifest checks.
   - Read `gpu_screen/trainability_report.md` and check scientific-validity
     compliance (zero forbidden interventions).
   - Run a quick **post-screen check** via `env-critic-science` on the Stage 3
     reward curves, baseline separation, and init→final probe \(1-R^2\) to
     catch short-window artifacts or Goodharting before full multi-seed spend.
5. **Pause at Human Gate 2:** present the Trainability Report verdict
   (`EASY` / `MODERATE` / `DIFFICULT` / `UNLEARNABLE`), post-screen science
   check, and a concrete recommendation:
   - **Accept & promote** to Stage 4 (and optional full multi-seed sweep),
   - **Loop back to Stage 1** to ease dynamics/mixing if `DIFFICULT`/`UNLEARNABLE`,
   - **Pivot / revise `brief.md`** if the hypothesis or invariants conflict
     with learnability.

## Stage 4: Promotion

Once approved at Human Gate 2:

1. Write `env_card.md` in `<your-experiment-repo>/experiments/env_discovery/<slug>_<YYYY_MM>/`
   summarizing exact parameters, `envs.hmm.audit` scorecard, Stage 2 verdicts,
   and Stage 3 trainability/baseline numbers.
2. Invoke `env-viewer` (`uv run python -m envs.hmm.audit view ...`) to generate
   a compact (~150–400 KB) self-contained interactive HTML viewer at
   `<your-experiment-repo>/experiments/env_discovery/<slug>_<YYYY_MM>/results/env_viewer.html`
   combining the selected environment's computational-mechanics geometry,
   horizon-matched RL brackets, Stage 2 critic verdicts, and Stage 3
   trainability results (plus any comparison candidates), and attach it inline
   with the final deliverable.
3. Follow the two-repo boundary (`AGENTS.md`, `docs/multi_repo.md`,
   `envs/hmm/AGENTS.md`):
   - Reusable domain model factory, task, solver, and unit tests → PR to
     `Al-does/RL-Harness` under `envs/<domain>/` (never import harness/learners/
     losses/analysis; never hardcode personal experiment repo names).
   - Study leaf (`experiment.py`) and compact `results/` (including
     `results/env_viewer.html`) → commit to **your experiment repo (fork of
     `rl-experiments`)**.
4. Do not merge PRs unless the human explicitly instructs you to.
