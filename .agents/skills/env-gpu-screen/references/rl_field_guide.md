# Advisory RL Field Guide for HMM / Transducer Screening

> **Advisory, not prescriptive.** There is **no** fixed or mandatory
> intervention order. Diagnose the actual failure mode first, try the clean
> default recipe before adding tweaks, and aim for **minimum training
> intervention** within the Commission Brief's scientific mandate.

Persistent RL difficulty is often genuine evidence that the *environment's*
dynamics (mixing time, dwell time, reward signal-to-noise) should be eased in
Stage 1 — not an invitation to brute-force hyperparameters or bend the
scientific protocol.

---

## 1. Hard Scientific Boundary (Never Cross Without Explicit Exemption)

Unless `brief.md` explicitly exempts an item with written justification, the
following are **forbidden** during Stage 3 screening:

- Auxiliary next-token prediction or belief-prediction losses.
- Privileged latent state or ground-truth belief inputs to the critic.
- Reward shaping that alters the optimal policy or belief quotient.
- Leaking reward, latent state, or ground-truth belief into actor observations.

---

## 2. Empirical Catalog: What Worked vs. What Failed

Drawn from HMM and transducer RL studies (MESS3, Wing, Strata, Demand Memory,
Factored Pusher, Belief-Quotient Ladder, MRRXOR, Cassandra, RockSample):

### Update density vs. batch scaling
- **Worked:** Decoupling a large train batch (e.g., 262k steps) from a smaller
  minibatch (32k) fixed completely flat chance-level reward on non-ergodic
  MESS3 H100 runs by restoring Adam update count. Similarly, shrinking both
  batch and minibatch 10× at a matched 64-minibatch ratio boosted Adam update
  density 2.5× and unlocked learning in Demand Memory.
- **Failed:** Scaling minibatch size proportionally with train batch starved
  Adam updates 8× (70 updates vs. 575 over 2.5M steps), leaving reward flat at
  chance even when the environment was easily learnable.
- **Diagnostic habit:** Always log total Adam optimizer updates alongside
  environment steps in `trainability_report.md`.

### Sampling temperature vs. entropy bonuses
- **Worked:** Setting `entropy_coeff = 0` with rollout/policy sampling
  temperature \(T = 1.5\) — applied **identically** in both rollout sampling
  and PPO surrogate log-likelihoods, while leaving greedy evaluation and probe
  rollouts untouched — produced clean belief convergence on persistent-nuisance
  HMMs without permanent entropy distortion.
- **Worked:** Plateau-onset entropy annealing (holding a modest bonus such as
  `0.015` until reward plateaus, then linearly annealing to `0`) also helped
  agents escape early local optima.
- **Watch out:** Constant nonzero entropy bonuses can keep policies permanently
  noisy, suppress sharp action boundaries, or mask representation collapse.

### Pure-JAX execution & v0.3 primitives
- **Worked:** Pure-JAX environments (`envs/hmm/jax_env.py`) and host loops
  (`harness.jax_runner.run_jax` with `learners.jax.{make_ppo, make_sac}`) cut
  200M-step runs to ~30–130 s and 2B-step runs to ~20 min on a single RTX 4090,
  making 200M → 1B → 2B budget scaling cheap enough for slow-switching HMMs.
  Build the learner once per config and pass the same bound `update` to
  `run_jax` so JAX reuses the JIT trace; inspect `jax_timing` in
  `run_manifest.json` to separate compile, chunk, and checkpoint costs.
- **Failed / diminishing returns:** Extending 4B → 6B steps once reward was
  already flat yielded negligible change (\(\pm 0.003\)). If reward is flat
  after a clean 1B–2B JAX run with healthy update density, diagnose the
  environment or optimizer rather than blindly multiplying steps.

### Regularization, matched baselines & receptive-field pitfalls
- **Worked:** AdamW weight decay (`1e-2` in Demand Memory, `1.0` in MRRXOR
  grokking) helped generalization and clean belief formation. Comparing
  `TransformerActorCritic` against a matched-parameter `MLPActorCritic`
  (Memoryless) and optional `GRUActorCritic` (using `collection="episodes"` for
  synchronized complete episodes, since `GRUActorCritic` has unbounded
  `lookback=None`) cleanly separated true memory use from token-level or
  sequence-pool memorization.
- **Watch out (receptive field):** The banded `TransformerActorCritic` retains
  `n_layers * context_len` raw observations for streaming lookback — swapping a
  strict 32-frame window for a 4-layer, 32-token banded transformer silently
  expands the effective receptive field to \(4 \times 32 = 128\) lags. Always
  verify the true causal window.
- **Watch out (auxiliary losses):** `losses.jax.AuxiliaryLoss` exists in v0.3
  for explicit auxiliary-head studies, but auxiliary next-token or
  belief-prediction heads remain **forbidden by default** during Stage 3
  screening unless explicitly exempted in `brief.md`.
- **Watch out (decodability \(\ne\) causal use):** High probe \(R^2\) can occur
  even when the greedy policy is degenerate (always-one-action) or driven by a
  short 32-token filter. Always check task reward separation, action-frequency
  entropy, and init → final probe \(1 - R^2\) with predictive controls.

### Historical note (`legacy-rllib` tag only)
Ray/RLlib and PyTorch were removed in `RL-Harness` v0.3.0. If reproducing an
older study pinned to the `legacy-rllib` tag, note the historical traps from
pre-v0.3 runs: RLlib clipped squared value error unless `vf_clip_param = 1e9`,
single causal pass + PyTorch SDPA beat `torch.compile`, and Ray object-store
spilling (>150 GB) caused severe slowdowns. None of these apply to v0.3 pure-JAX
runs.

---

## 3. Quick Diagnostic Questions When Reward Plateaus

1. **Is the ceiling actually higher?** Re-check the horizon-matched Bayes
   bracket and memoryless baseline from `envs.hmm.audit` — do not mistake an
   information-theoretic ceiling for an RL failure.
2. **Are Adam updates starved?** Check `total_updates = (steps / batch) * epochs * (batch / minibatch)`.
3. **Is the policy degenerate?** Inspect action-frequency entropy and max
   single-action share before assuming optimization failed.
4. **Is exploration stuck or over-noised?** Consider consistent \(T = 1.5\)
   with `entropy = 0` or plateau-onset entropy annealing to `0`.
5. **Are episodes seeing too few transitions?** If mean dwell time is a large
   fraction of horizon \(H\), flag `DIFFICULT`/`UNLEARNABLE` and recommend
   easing dynamics in Stage 1 instead of escalating compute.
