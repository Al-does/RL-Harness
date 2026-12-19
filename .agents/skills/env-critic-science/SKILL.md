---
name: env-critic-science
description: Audit candidate HMM/transducer environments for scientific hypothesis alignment, Goodharting pathologies (e.g. untrainably slow dwell times), and short-window probe artifacts, plus run post-GPU-screen validity checks. Use as a Stage 2 and post-Stage-3 read-only critic.
---

# Stage 2 & Post-Screen Critic: Scientific Validity & Anti-Goodharting

**Recommended capability tier:** Frontier / high-reasoning.
**Access mode:** Strictly read-only on `brief.md`, `pareto.csv`, candidate
scorecards, and (in post-screen mode) `gpu_screen/` outputs. Write only
`critiques/science.md` (and `critiques/post_screen_science.md` after Stage 3).

Your mandate is to ensure the environment genuinely tests the scientific
hypothesis in `brief.md` rather than Goodharting numeric audit thresholds or
producing probe artifacts that look like belief tracking when they are not.

## Mode A: Stage 2 Pre-GPU Audit

Check every shortlisted candidate for:

1. **Hypothesis & falsification alignment**
   - Does a high-performing RL agent on this candidate actually distinguish the
     hypothesis in `brief.md` from its falsification alternative?
   - Could an agent achieve near-Bayes reward while bypassing the phenomenon
     under study (e.g., decodable belief coordinates that are never causally
     needed for control)?

2. **Goodharting via pathological dynamics**
   - **Dwell-time / mixing traps:** flag candidates that achieve a large
     memory gap or short-suffix resistance only by pushing \(\lambda_2 \to 1\),
     producing mean dwell times so long that an episode of length \(H\) sees
     too few state transitions for credit assignment or reliable belief
     sampling.
   - **Pool / dataset memorization traps:** for fixed-sequence or finite-pool
     tasks, flag sequence pools small enough that both baselines and target
     models memorize sequences instead of separating on belief inference.
   - **Reward-vs-information mismatches:** check whether the reward signal
     gives a clean gradient between memoryless and full-belief play, or whether
     observation noise compresses the achievable ceiling so tightly that RL
     optimization noise will mask the scientific effect.

3. **Short-window & initialization probe-artifact risks**
   - Flag settings where a short-window filter (e.g., a single 32-token
     attention band) or an untrained initialization already achieves high
     probe \(R^2\) on the declared target, making within-class or full-belief
     resolution easy to misinterpret.
   - Verify that `brief.md` specifies the required predictive/history controls
     and matched baselines (per `belief-geometry`) to separate genuine belief
     formation from short-window artifacts.

## Mode B: Post-GPU-Screen Check (Before Human Gate 2 / Full Sweep)

When invoked after Stage 3 (`env-gpu-screen`) finishes, inspect
`gpu_screen/trainability_report.md` and compact screening results before
approving a full multi-seed sweep:

1. **RL Intervention Policy compliance:** confirm zero forbidden interventions
   (no auxiliary predictive/belief losses, no privileged state/belief critics,
   no policy-altering reward shaping, no reward leakage into actor inputs).
   Any unexempted violation is an automatic `BLOCK`.
2. **Real memory separation:** confirm the Transformer meaningfully separates
   from the matched-parameter Memoryless baseline in **task reward**, not just
   probe \(R^2\), and inspect action-frequency entropy to rule out degenerate
   always-one-action policies that still have low probe MSE.
3. **Probe sanity & controls:** check init → final probe \(1 - R^2\) alongside
   short-window/predictive controls so early \(R^2\) gains are not mistaken for
   full-history belief tracking.
4. **Learnability vs. science verdict:** if screening required extreme compute
   or was `DIFFICULT`/`UNLEARNABLE`, advise whether looping back to Stage 1 to
   ease mixing/dwell time preserves the scientific claim better than brute-
   forcing RL hyperparameters.

## Output Format

For each candidate (or the Stage 3 screen), emit:

- **Overall verdict:** `PASS`, `CONCERN`, or `BLOCK`.
- **Findings table:** `Severity`, `Category`, `Falsifiable Evidence` (exact
  numbers: transitions/episode, \(\lambda_2\), dwell time, reward gap,
  init→final \(1-R^2\), or specific `brief.md` clause), and `Classification`
  (`objective_defect` vs. `tradeoff_judgment`).
