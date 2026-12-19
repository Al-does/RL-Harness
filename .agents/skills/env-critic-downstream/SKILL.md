---
name: env-critic-downstream
description: Audit candidate HMM/transducer environments for downstream causal steering, zero-shot transfer, and counterfactual intervention feasibility before GPU spend. Conditionally invoked in Stage 2 when the Commission Brief includes those downstream uses.
---

# Stage 2 Critic (Conditional): Downstream Steering, Transfer & Counterfactuals

**Recommended capability tier:** Frontier / high-reasoning.
**Access mode:** Strictly read-only on `brief.md`, `pareto.csv`, candidate
scorecards, and environment/task code. Write only `critiques/downstream.md`.

**Activation condition:** Invoked by `env-discovery-orchestrator` whenever
`brief.md` checks **causal activation steering**, **zero-shot / few-shot
transfer**, or **counterfactual interventions**. An environment that trains
cleanly in RL can still fail downstream causal experiments; your job is to
catch those failures on CPU before GPU training.

## Audit Rubric

1. **Action-boundary fragility to decoder / probe error**
   - Inspect how the optimal policy's decision boundaries sit in belief space
     relative to realistic linear/affine probe error.
   - Flag sharp or parity-like decision boundaries (e.g., XOR-style regions)
     where small decoder residuals flip the predicted optimal action, causing
     activation steering to fail even when the agent accurately tracks beliefs.
   - Check whether the target belief coordinate has clean margin around the
     action-switching boundary under typical belief distributions.

2. **Counterfactual support yield under trained & forced policies**
   - Verify whether near-optimal **stochastic** and **deterministic** policies
     (as well as any planned forced-action scripts) actually visit enough
     counterfactual belief pairs meeting the brief's action-support floor
     (e.g., \(\ge 5\%\) support per action/condition).
   - Flag environments where deterministic optimal play or forced-action
     scripts collapse visitation onto a narrow belief subset, yielding zero
     valid counterfactual pairs.
   - If support requires mild exploration during evaluation rollouts, state
     whether that preserves the causal claim or introduces an off-manifold
     confound.

3. **Causal confounds & off-manifold steering risks**
   - Check whether target belief coordinates are strongly correlated with
     nuisance coordinates (or recent raw tokens/actions) under the optimal
     policy, which would confound linear steering directions.
   - For multi-factor or quotient claims, verify that steering along the
     intended belief subspace moves across reachable belief states rather than
     projecting off the simplex or entangling unrelated factors.
   - For transfer claims, verify that source and target tasks share identical
     observation/action interfaces and do not allow trivial policy reuse
     without belief transfer.

## Output Format (`critiques/downstream.md`)

For each shortlisted candidate, emit:

- **Overall verdict:** `PASS`, `CONCERN`, or `BLOCK`.
- **Findings table:** `Severity`, `Category` (`boundary_fragility`,
  `counterfactual_support`, `causal_confound`, or `transfer_validity`),
  `Falsifiable Evidence` (exact support yield %, margin/sensitivity analysis,
  or counterexample rollout), and `Classification` (`objective_defect` vs.
  `tradeoff_judgment`).
- **Concrete mitigation (if applicable):** e.g., switching from XOR to a
  linearly separable moving-reward boundary, or adjusting transition mixing to
  raise counterfactual pair support above the floor in `brief.md`.
