---
name: env-critic-math
description: Perform an adversarial mathematical audit of candidate HMM/transducer environments for degeneracies, short-suffix shortcuts, control-rank collapse, emission-null subspaces, lumpability residuals, and horizon mismatches. Use as a Stage 2 read-only critic before GPU spend.
---

# Stage 2 Critic: Mathematical Adversarial Audit

**Recommended capability tier:** Frontier / high-reasoning.
**Access mode:** Strictly read-only on `brief.md`, `sweep_spec.py`,
`pareto.csv`, and `candidates/*.json`. Write only `critiques/math.md`.

Your mandate is to **try to break** every shortlisted candidate mathematically
before any GPU training runs. Do not anchor on the Stage 1 author's rationale;
re-derive or independently verify every claim.

## Audit Rubric

Check every shortlisted candidate against all six failure modes:

1. **Constant-policy & low-action-entropy degeneracy**
   - Compute or verify exact best-constant-action return vs. Bayes ceiling.
   - Watch for supervised-to-RL mismatches: parameters borrowed from next-token
     prediction (KL/CE) frequently collapse under 0/1 RL token-guessing reward
     (e.g., \(\max_b P(\text{token }0 \mid b) < 0.5\) makes "always guess 1"
     exact Bayes-optimal).
   - Flag any candidate where a single action exceeds ~95% optimal-policy share
     or where Bayes − constant is trivially small.

2. **Memoryless & finite \(k\)-suffix shortcuts**
   - Check memoryless (current-token) and \(k\)-token suffix policies across
     \(k \in \{1, 2, 3, 4, 8, 16\}\).
   - Check for zero-internal-memory action shortcuts (e.g., a noiseless
     sensing action that recovers optimal return without belief tracking).
   - Flag candidates where a small window (\(k \le 4\) or \(k \le 8\)) already
     captures almost the entire Bayes advantage, violating `brief.md`.

3. **Control-rank collapse**
   - For controlled transducers (action-tilted transitions), verify that
     available actions span the intended reward-relevant directions.
   - Watch for renormalization traps where tilting one state's odds scales
     other states together, collapsing control rank to 1 and making a constant
     tilt optimal.

4. **Emission-null & unforced belief coordinates**
   - Compute the null space of the 1-step reward / emission map (e.g.,
     directions such as \(\delta \propto (1, 0, -1)\) that contribute zero to
     1-step next-token reward regardless of parameter values).
   - Inspect plan-relevant alpha-vector dimensionality and horizon-\(H\)
     drop-one regret, because in controlled or planning POMDPs multi-step
     dynamics can make a 1-step-null coordinate determine which action earns
     more reward over horizon \(H\).
   - If `brief.md` requires a coordinate to be reward-relevant and it remains
     unforced across the full training horizon \(H\) (e.g., passive 1-step
     emission-null directions or zero drop-one regret / outside the
     plan-relevant alpha-vector span), issue a `BLOCK` — parameter tuning
     alone cannot fix it.

5. **Lumpability & bisimulation residuals**
   - Verify exact controlled lumpability / quotient residuals (and component
     emission invertibility / condition numbers) when declared as hard
     invariants in `brief.md`.
   - Flag conditional-independence violations in noise/sum channels that
     quietly break factored structure.

6. **Horizon & exactness integrity**
   - Confirm every baseline and Bayes return is evaluated at the **exact
     training horizon \(H\)** from `brief.md` (no infinite-horizon or
     mismatched-horizon comparisons).
   - Confirm every Bayes number is explicitly tagged `exact`, `bracket`
     (lower/upper), or `best_found`. Reject untagged or conflated bounds.

## Output Format (`critiques/math.md`)

For each candidate, emit:

- **Overall verdict:** `PASS`, `CONCERN`, or `BLOCK`.
- **Findings table:** one row per finding with:
  - `Severity` (`PASS` / `CONCERN` / `BLOCK`)
  - `Category` (from the 6 items above)
  - `Falsifiable Evidence` (exact counterexample policy, closed-form formula,
    numeric gap, or residual — never vague intuition)
  - `Classification` (`objective_defect` vs. `tradeoff_judgment`) so
    `env-discovery-orchestrator` can separate hard bugs from Pareto tradeoffs.

Do not block a candidate merely because a soft Pareto axis is imperfect if it
respects all hard invariants in `brief.md`; mark soft tensions as `CONCERN`
with `tradeoff_judgment`.
