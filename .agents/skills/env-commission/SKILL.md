---
name: env-commission
description: Write an anti-Goodharting Commission Brief before designing or sweeping a new HMM or transducer RL environment. Use when an external research agent or researcher wants to request a new environment with explicit scientific falsification criteria, hard structural invariants, Pareto tradeoffs, downstream uses, and allowed vs. forbidden RL training interventions.
---

# Commission an HMM / Transducer Environment

**Recommended capability tier:** Frontier / high-reasoning.

Use this skill before Stage 1 (`env-formulate-and-sweep`) begins. Its sole job
is to produce a concise, falsifiable **Commission Brief** (`brief.md`) that
prevents downstream agents from Goodharting numeric thresholds or using
scientifically invalid RL shortcuts to make a flawed environment look
learnable.

## Output location

Write the brief in **your experiment repo (fork of `rl-experiments`)** under:

```text
experiments/env_discovery/<slug>_<YYYY_MM>/brief.md
```

Start from `references/brief_template.md` in this skill directory. Never commit
per-study discovery records into `RL-Harness`.

## Required sections (non-negotiable)

Every Commission Brief must fill out all six parts. Do not leave placeholders
or hide scientific choices behind defaults.

1. **Scientific Claim & Falsification Criteria**
   - State the exact hypothesis the environment is meant to test (e.g., whether
     a belief-quotient representation emerges under reward-only RL, or whether
     agents track an emission-null / multi-factor belief coordinate).
   - State what empirical outcome would *falsify* the hypothesis, and what
     outcome would invalidate the environment itself (as distinct from
     falsifying the hypothesis).

2. **Hard Structural Invariants**
   - Properties that **cannot** be traded away during parameter sweeps or RL
     tuning: e.g., exact controlled lumpability / bisimulation quotient,
     uniform marginal token distribution, invertible component emissions,
     edge- vs. state-emitting semantics, fixed episode horizon, actor
     observation interface (no reward, belief, or hidden state in actor inputs).
   - Explicitly specify the decision-time target (e.g., exact filter \(b_t\),
     coarse quotient filter \(c_t\), pointwise projection \(s_t\), or
     plan-relevant alpha-vector coordinates) and emission timing (`delay`,
     `reset_emission`).

3. **Soft Pareto Axes & Acceptable Tradeoffs**
   - List the metrics expected to be in tension: Bayes-optimal return ceiling,
     memory gap (Bayes minus memoryless), short-suffix resistance (Bayes minus
     \(k\)-token suffix for \(k \in \{1,2,3,4,8,16\}\)), optimal-policy action
     entropy, mixing rate \(\lambda_2\) / mean dwell time / expected
     transitions per episode, and (if applicable) counterfactual steering
     support yield.
   - Give rough preference ordering or minimum acceptable floors, while noting
     which axes may be relaxed to preserve learnability and mixing.

4. **Intended Downstream Uses**
   - Explicitly declare whether the environment will be used for:
     - held-out belief probing (`belief-geometry`),
     - **causal activation steering**,
     - **zero-shot / few-shot transfer**, or
     - **counterfactual interventions**.
   - Declaring any of the last three automatically activates the conditional
     `env-critic-downstream` critic in Stage 2.

5. **RL Intervention Policy (Scientific Validity Guardrail)**
   - Explicitly enumerate what Stage 3 (`env-gpu-screen`) is **allowed** vs.
     **forbidden** to do during trainability screening.
   - **Allowed by default (minimum-intervention standard):**
     - batch / minibatch decoupling (e.g., fixed smaller minibatch while
       scaling train batch to preserve Adam update density),
     - learning rate and AdamW weight decay,
     - sampling temperature applied identically in rollout sampling and PPO
       surrogate likelihoods (leaving greedy evaluation/probes untouched),
     - entropy coefficient annealing to 0 (including plateau-onset annealing),
     - architecture width/depth within a matched parameter budget (with
       explicit receptive-field verification),
     - training step budget scaling (e.g., pure-JAX 200M → 1B → 2B steps).
   - **Forbidden by default (unless explicitly exempted with justification):**
     - auxiliary next-token prediction or belief-prediction losses,
     - privileged state or belief inputs to the critic (asymmetric actor-critic
       with ground-truth latent state/belief),
     - reward shaping that alters the optimal policy or belief quotient,
     - leaking reward, latent state, or ground-truth belief into actor
       observations.

6. **Compute & Horizon Contract**
   - Exact training episode horizon \(H\) (all Stage 1 CPU baselines and Stage 2
     audits must match \(H\)).
   - Reference baseline models to compare in Stage 3 (e.g., Transformer vs.
     matched-parameter Memoryless MLP, and optionally GRU).
   - Screening budget ceiling (e.g., 1–3 seeds on a single RTX 4090 or
     24 GB equivalent).

## Anti-Goodharting checklist before handing off

Before handing `brief.md` to `env-discovery-orchestrator`:

- [ ] Could a trivial constant or low-action-entropy policy score near Bayes
      under the specified reward? If so, state the minimum action-entropy or
      non-constant gap invariant explicitly.
- [ ] Could a sweep satisfy a large memory gap only by making dwell times so
      slow that an episode sees <5 state transitions? State a transitions-per-
      episode floor.
- [ ] Are any belief coordinates in the emission-null space of the reward? If
      the claim requires those coordinates to be reward-relevant, say so as a
      hard invariant.
- [ ] Are all forbidden RL interventions clearly marked so Stage 3 cannot
      "solve" an untrainable environment by adding auxiliary losses or
      privileged critics?
