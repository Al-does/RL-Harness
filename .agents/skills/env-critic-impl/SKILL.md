---
name: env-critic-impl
description: Audit candidate HMM/transducer environment code, JAX parity, reward formulas, probe-target wiring, and model receptive fields for subtle bugs before GPU spend. Use as a Stage 2 read-only critic.
---

# Stage 2 Critic: Implementation, Timing & Probe-Wiring Audit

**Recommended capability tier:** Mid / fast-coding.
**Access mode:** Strictly read-only on `brief.md`, candidate environment/task/
probe code, and `RL-Harness/envs/hmm/`. Write only `critiques/impl.md`.

Your mandate is to catch silent code, indexing, timing, and architecture bugs
*before* any cloud GPU is rented. Every finding must cite exact file paths and
line numbers.

## Audit Checklist

1. **Edge- vs. state-emitting fidelity & JAX parity**
   - Verify transition/emission tensor axes and sampling order match the
     process class in `brief.md` (edge-emitting vs. state-emitting, controlled
     kernels axis order `(action, token, source, dest)` where applicable).
   - If a pure-JAX twin (`JaxHMMEnv`, `JaxControlledHMMEnv`, and `EdgeTask` in
     `envs/hmm/jax_env.py`, or a domain JAX adapter) is used for Stage 3
     screening, confirm token law, reset semantics, timing, and exact belief
     filtering match the NumPy `HMMEnv` path (or require a parity unit test
     before GPU launch).

2. **Delayed-emission off-by-one indexing**
   - Check `delay` and `reset_emission` timing end to end between env step,
     filter update, and probe target extraction.
   - Specifically watch for the recurring `delay=1` off-by-one bug where
     `belief_current @ emission_matrix` (or applying an extra transition) is
     shifted one step too far relative to the decision-time observation, and
     verify that `delay=1` privileged `pending_posterior` in `JaxHMMEnv` /
     `JaxControlledHMMEnv` never leaks into `obs` (only the visible token and
     optional executed-action features may enter `obs`).

3. **Probe-target confusion (`s_t` vs. `c_t` vs. `b_t`)**
   - Verify the probe adapter extracts the exact target declared in `brief.md`.
   - Specifically check for conflating pointwise state-projection
     \(s_t = b_{t, k}\) with the token-coarsened quotient filter \(c_t\), or
     extracting targets from private attributes (`_s`, `_filter`, `_obs_token`)
     instead of public `info` / documented accessors.

4. **Reward formula & solver parity**
   - Compare the reward calculation inside the environment task (`Task.reward`
     or JAX `reward_fn`) line-by-line against the solver / `envs.hmm.audit`
     spec and test scripts.
   - Watch for subtle logic bugs such as OR vs. additive reward aggregation
     (which can make a working POMDP solver appear broken or misalign Bayes
     ceilings).

5. **Receptive-field & architecture mismatches**
   - Verify the Stage 3 model's actual causal receptive field matches the
     claimed memory window.
   - Specifically watch for swapping strict \(W\)-frame RoPE for an \(L\)-layer
     banded \(W\)-token attention architecture, which silently expands the
     receptive field to \(L \times W\) lags (e.g., 4 layers × 32-token band =
     128 lags, not 32).
   - Confirm matched-parameter baselines (Memoryless MLP, optional GRU) truly
     match parameter count and observation encoding without leaking history
     into the memoryless baseline.

6. **Tiny smoke-probe & observation-leakage traps**
   - Verify probe evaluation uses enough held-out trajectories and steps so all
     previous-action / state combinations have support (tiny ~128-row smoke
     probes can lack previous-action support and yield spurious negative
     \(R^2\)).
   - Confirm actor observations contain **no** reward, latent state, or
     ground-truth belief unless explicitly exempted in `brief.md`.
   - Confirm two-repo architecture rules (`tests/test_architecture.py`): `envs/`
     never imports `harness`, `learners`, `losses`, `analysis`, `experiments`,
     `ray`, or `torch`, and no personal experiment repo names are hardcoded in
     `RL-Harness`.

## Output Format (`critiques/impl.md`)

- **Overall verdict:** `PASS`, `CONCERN`, or `BLOCK`.
- **Findings table:** `Severity`, `File:Line`, `Category`, `Falsifiable Evidence`
  (exact buggy expression, mismatched tensor shape, or failing invariant), and
  `Classification` (`objective_defect` — implementation bugs are almost always
  objective defects to fix before Gate 1).
