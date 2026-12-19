# Trainability Report: `<env_slug>` (`<candidate_id>`)

- **Verdict:** `<EASY | MODERATE | DIFFICULT | UNLEARNABLE>`
- **Date:** `<YYYY-MM-DD>`
- **Commission Brief:** `../brief.md`

---

## 1. Run Provenance & Cleanup Verification

- **Experiment repo commit:** `<SHA>` (branch: `<branch>`)
- **RL-Harness commit:** `<SHA>`
- **Backend / GPU:** `<e.g. Vast.ai 1x RTX 4090>` (instance ID: `<id>`)
- **Seeds screened:** `<e.g. 42, 43, 44>`
- **Total wall-clock & estimated GPU cost:** `<e.g. 24 min, ~$0.18>`
- **B2 durability manifest verified:** `<yes / compact-only (reason)>`
- **Compact results pushed to launch branch:** `<yes / commit SHA>`
- **Active GPU instances remaining:** `0` (verified via `provision status`)

---

## 2. Performance vs. Horizon-Matched Audit Brackets

| Model / Reference | Return (mean ± std) | Action Entropy / Max Action Share | Init → Final Probe \(1 - R^2\) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Bayes bracket (`exact` / `bracket`) | `<val>` | `<val>` | — | from `envs.hmm.audit` |
| Best constant action | `<val>` | `0.0 / 1.00` | — | from `envs.hmm.audit` |
| Memoryless analytical baseline | `<val>` | `<val>` | — | from `envs.hmm.audit` |
| Matched Memoryless MLP (RL) | `<val>` | `<val>` | `<init -> final>` | `<steps, updates>` |
| Transformer (RL) | `<val>` | `<val>` | `<init -> final>` | `<steps, updates>` |
| Optional GRU (RL) | `<val>` | `<val>` | `<init -> final>` | `<steps, updates>` |

- **Transformer − Memoryless RL reward gap:** `<+X.XX>`
- **Fraction of Bayes memory gap recovered:** `<XX%>`

---

## 3. Interventions Tried (Minimum-Intervention Log)

Record every run in chronological order, including defaults and anything that
failed:

| Run # | Change vs. Default | Env Steps | Adam Updates | Transformer Return | Outcome | Wall-Clock / Cost |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Clean default recipe | `<e.g. 200M>` | `<N>` | `<val>` | `<e.g. converged / plateaued>` | `<time / $>` |

---

## 4. Scientific-Validity Compliance (`brief.md` RL Intervention Policy)

- [ ] Zero auxiliary next-token or belief-prediction losses used
- [ ] Zero privileged latent state or belief inputs to critic
- [ ] Zero reward shaping altering optimal policy or belief quotient
- [ ] Zero reward, state, or belief leakage into actor observations
- [ ] Verified model receptive field matches `brief.md`
- [ ] Any exemptions applied match `brief.md`: `<None>`

---

## 5. Recommendation for Human Gate 2

- **Next action:** `<Accept & promote to Stage 4 | Loop back to Stage 1 to ease dynamics | Revise brief.md>`
- **Rationale (2–3 sentences):** `<concise synthesis of learnability, memory separation, and scientific fit>`
