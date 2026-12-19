# Environment Commission Brief: `<env_slug>`

- **Date:** `<YYYY-MM-DD>`
- **Commissioning agent / researcher:** `<name or session>`
- **Target working folder:** `<your-experiment-repo>/experiments/env_discovery/<slug>_<YYYY_MM>/`

---

## 1. Scientific Claim & Falsification Criteria

- **Hypothesis:** What scientific claim will this environment test?
- **Falsification criterion (science):** What result from a cleanly trained RL
  agent would falsify the hypothesis?
- **Invalidation criterion (environment):** What failure mode would mean the
  environment itself cannot test the hypothesis (e.g., memoryless shortcut,
  unforced null-space coordinate, zero counterfactual support)?

---

## 2. Hard Structural Invariants (Non-Negotiable)

- **Process class:** `<edge-emitting HMM | state-emitting HMM | controlled transducer | factored HMM>`
- **Timing:** `delay = <0|1>`, `reset_emission = <True|False>`, `episode_length = <H>`
- **Actor observation interface:** `<e.g. token one-hot + previous-action one-hot; NO reward, state, or belief>`
- **Decision-time probe target(s):** `<exact definition, e.g. b_t, c_t, s_t, or alpha-vector coordinates>`
- **Exact algebraic / structural invariants:**
  - `<e.g. exact controlled lumpability residual == 0>`
  - `<e.g. uniform marginal token distribution>`
  - `<e.g. invertible component emission matrices>`
  - `<e.g. full control rank across reward-relevant states>`

---

## 3. Soft Pareto Axes & Acceptable Tradeoffs

List metrics in tension and rough preference ordering (do not over-constrain
soft axes into contradictory hard floors):

| Axis | Preference / Target | Minimum Floor (if any) |
| :--- | :--- | :--- |
| Bayes-optimal return ceiling (at horizon \(H\)) | `<e.g. maximize>` | `<e.g. >= 0.65>` |
| Memory gap (Bayes − memoryless) | `<e.g. >= 10 pp>` | `<e.g. >= 5 pp>` |
| Short-suffix resistance (Bayes − \(k=4, 8\)) | `<e.g. >= 3 pp at k=4>` | `<e.g. >= 1.5 pp>` |
| Optimal-policy action entropy / max action share | `<e.g. balanced>` | `<e.g. max share <= 0.85>` |
| Mixing / expected transitions per episode | `<e.g. >= 15 transitions/ep>` | `<e.g. >= 8 transitions/ep>` |
| Downstream support yield (if applicable) | `<e.g. >= 5% counterfactual pairs>` | `<e.g. >= 2%>` |

---

## 4. Intended Downstream Uses

Check all that apply (checking any of the last three enables
`env-critic-downstream` in Stage 2):

- [ ] Held-out belief probing (`belief-geometry`)
- [ ] Causal activation steering
- [ ] Zero-shot / few-shot transfer
- [ ] Counterfactual interventions

Notes on downstream protocol (e.g., decoder type, action-boundary structure,
required support floor): `<...>`.

---

## 5. RL Intervention Policy (Scientific Validity Guardrail)

### Allowed Interventions (minimum-intervention standard)

- Batch / minibatch decoupling (maintaining Adam update density)
- Learning rate and AdamW weight decay
- Sampling temperature applied consistently in rollout sampling and PPO
  surrogate likelihoods (greedy evaluation and probes untouched)
- Entropy annealing to 0 (including plateau-onset annealing)
- Architecture width / depth within a matched parameter budget (with verified
  receptive field)
- Training step budget scaling (e.g., pure-JAX 200M → 1B → 2B steps)

### Forbidden Interventions (default; list explicit exemptions only with justification)

- Auxiliary next-token or belief-prediction losses — **FORBIDDEN**
- Privileged latent state or belief inputs to critic — **FORBIDDEN**
- Reward shaping that alters the optimal policy or belief quotient — **FORBIDDEN**
- Leaking reward, state, or belief into actor observations — **FORBIDDEN**

**Explicit exemptions (if any):** `<None>`

---

## 6. Screening & Promotion Contract

- **Matched baselines for Stage 3:** `<e.g. Transformer vs. matched-parameter Memoryless MLP (+ optional GRU)>`
- **Stage 3 GPU budget ceiling:** `<e.g. 1-3 seeds, 1x RTX 4090 or 24 GB equivalent>`
- **Promotion target:** Reusable domain logic in `RL-Harness/envs/<domain>/`;
  study leaf and `env_card.md` in `<your-experiment-repo>/experiments/...`.
