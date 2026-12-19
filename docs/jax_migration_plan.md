# Moving RL-Harness training to JAX

**Technical program proposal · 18 December 2026**

Scope covers the shared library, the starter fork, and adoption in existing research repos. Performance evidence comes from archived runs and a source review.

## Recommendation

Keep the current experiment interface. Move the reusable JAX training code already proven in research repos into RL-Harness, then retire RLlib and Ray Tune from active execution. Start with a single process on one accelerator. Give the entire rollout and learning update to JAX, and give Python responsibility for launching, scheduling work, recording results and making checkpoints durable.

**The unit of reuse should be smaller than a trainer.** A researcher should be able to change the transition law, replace a transformer with a GRU, add an auxiliary prediction, or write a new optimization loop without copying everything else. Keep the outermost training operation small enough that an unusual algorithm can replace it. A new study should usually contain the scientific choices, a few adapters and its analysis.

Start with three small pilots sharing PPO. **RockSample** exercises episodes that end mid-rollout. **Pusher-B** exercises whole episodes, delayed observations and optional next-token prediction. **Wing** exercises a controlled transducer with action-dependent dynamics and independently configurable rewards. Use all three to refine the interface, then challenge it with discrete SAC.

## What the current repos tell us

The shared library already has the right ownership boundaries. The CLI loads a leaf, creates an immutable runtime context and invokes `run(context)`. Ray enters through training helpers, models, hardware assumptions, checkpoint readers and launch infrastructure. We can keep the outer lifecycle. [Architecture][arch] · [CLI][cli] · [Composition rules][composition]

One research fork has 603 tracked experiment leaves across 100 top-level study directories. I found 74 Python files across 30 directories importing directly from one dated JAX history study, including its own files. PPO reuses that study's critic-free training machinery. SAC shares parts of the rollout and implements its own loop. These are good candidates for promotion. Rewriting all 603 leaves would put historical reproductions at risk for little benefit. [History trainer][history] · [PPO][ppo] · [SAC][sac]

### Performance evidence

| Archived workload | Observed result | Implication |
|---|---|---|
| RockSample [5,7], RTX 4090, one seed, width 64, configured batch 8,192 | 4,805 RLlib vs 239,847 JAX env steps/s, **49.9×** warmed. JAX first compiled call took 21.5 s. | Illustrates what a full loop rewrite can unlock on one workload. Compilation matters for short runs. |
| RockSample, 16 seeds at that batch | 493,799 steps/s aggregate, 30,862 per seed | Vectorizing independent runs can shorten a sweep while increasing individual latency. |
| Emission-asymmetry PPO, 15 completed 2.012B-step transformer runs | Median recorded elapsed 51.2 min. Median training share **89.9%**, compile share 1.6%. | Profile collection, sequence evaluation and optimizer work first. |
| History ladder, three 219M-step GRU128 runs, one seed across three variants | Median recorded elapsed 65.8 s. Median training share **43.8%**. | Instrument startup, compilation, evaluation and storage before optimizing the GRU. |

The RockSample benchmark excludes two initial RLlib iterations and the first JAX call. Its sampling layouts and measured step counts differ. It measures the combined implementation change. It cannot assign the gain to JAX, RLlib removal or rollout generation individually. The 65,536-batch result is a separate recipe. [Raw measurements][bench] · [Timing code][benchcode]

For the other rows I joined each completed, non-smoke manifest to its condition summary, selected the stated architecture and actual step count, and took medians of per-run times and fractions. Elapsed runs from manifest start to end. It excludes provisioning and some imports. The residual includes several activities without separate timers. These cohorts describe where to profile. Their workloads and hosts differ. [PPO cohort][cohort] · [History cohort][ladder] · [Manifest lifecycle][artifacts]

**One immediate opportunity.** The history schedule requests a checkpoint every 2M steps plus log-spaced updates. A 19,456 × 1,024 rollout advances 19,922,944 steps. The current loop invokes the writer once for each threshold crossed, using the same actual step for each. With the reviewed 2B recipe this yields **1,005 writer calls for 102 distinct states**, including initialization and final. The saved map already deduplicates probe inputs. Coalesce writes per actual state, record which thresholds it satisfied, and verify identical checkpoint contents and probe count. The time saved needs measurement. SAC already coalesces crossings. [Schedule and writer][writer] · [Loop][history] · [SAC loop][sac]

## The experience to preserve

A leaf keeps one `experiment.py` and `run(context)`. The CLI still accepts a dotted path, seed (default 42), smoke, hardware, output, upload and resume controls. The recipe chooses the environment, observation adapter, encoder, heads, distribution, algorithm, optimizer, budget, checkpoint policy and evaluation. Closely related leaves can share ordinary Python factories. A custom supervised, offline or meta-learning workflow can use only the pieces it needs.

For example, a Pusher-B author selects the delayed edge-emitting environment, a full-causal encoder, categorical policy and scalar value heads, PPO, and a whole-episode batch. To measure auxiliary prediction, the author adds a training-only head, a target function with a valid-row mask and a weighted cross-entropy term. The target function knows when the token becomes visible. The PPO update need never know what a token is. Removing that term should remove its computation and preserve the base initialization and data streams. [Existing mixin example][aux] · [JAX example][pusher]

Use ordinary callables and validated per-component settings. At composition time, validate shapes, required inputs, namespaces, parameter ownership and sequence requirements using an example batch. Report incompatible combinations before compilation. Avoid a global registry, giant experiment config, scientific CLI overrides and subclasses for every combination.

### How an experiment author changes an environment

Keep the existing split between probability data, task rules and the shared simulator. The collector needs a pure JAX `reset(key, params)` and `step(key, state, action, params)` pair. For an HMM or transducer, the shared simulator supplies both. Build and validate static arrays once in Python. Carry changing values as JAX arrays and pass explicit random keys through the rollout. [Current environment design](env_architecture.md) · [Task contract][envguide]

| What the author wants to change | What they supply | What they reuse |
|---|---|---|
| A transition or emission law | A model factory returning the prior and transition and emission matrices, or joint token and destination probabilities for edge emissions. For control, the task selects a kernel by executed action or computes it with a JAX function. | Validation, sampling, observation history, token delay, optional exact filtering and diagnostics. |
| The objective or task state | A task that resolves actions, initializes its own state and computes reward and the next task state from the decision and transition event. Keep before/after latent states and tokens available to the task. Expose only the selected observation to the policy. | The model and shared simulator. For example, a delayed guess can use a fixed-size queue carried across rollout chunks and cleared at episode end. [Future-state guessing](../envs/mess3/tasks/future_state_guess.py) |
| A different family such as RockSample | Its own pure reset and step functions with an explicit state of fixed shape per compiled run. | The same collector, action distribution, model, learner and run lifecycle. |

**Where the code lives.** Prototype an unproven environment or task in the experiment repo. A recipe can pass local functions directly. Promote it with its domain tests once it proves useful and the contract is clear. Established benchmarks such as [RockSample](../envs/rocksample/env.py) belong in RL-Harness from the outset. In both cases the generic runner stays independent of domain names.

**Gymnasium interoperability.** Offer a thin wrapper around the same JAX functions for interactive stepping, evaluation and tools that expect Gymnasium spaces. Keep existing NumPy environments as independent references where available. Calling a Python environment at every GPU step would make each transition wait for actions from the device and send observations back. Keep that round trip outside compiled training. A new environment needs only one implementation.

**Why Wing belongs in the first pass.** The [current JAX simulator][jaxenv] handles passive edge emissions. [Wing's task](../envs/wing/tasks/reward_state.py) constructs joint kernels with Kronecker products during multi-factor action resolution. For small discrete spaces, precompute the table and gather by action. For larger independent factors, sample each factor directly and preserve joint token and state ordering. Compare the resulting transition law, emission timing, posterior and destination reward with the reference. Measure memory and elapsed time before choosing between representations.

In the pilot, change a controlled kernel, then the rewarded factor, then add a task with memory from the research repo alone. Check each change against a scripted trajectory. If any requires editing the simulator or PPO, revise the extension point. When implementations disagree, use the intended scientific behavior to resolve the discrepancy and record the decision.

### Proposed ownership and interfaces

| Owner | Responsibilities and extension point |
|---|---|
| Research repo | Compose fresh components, supply task-specific targets and study orchestration, select scientific settings and compact reporting. Promote a reusable concept to the library once its contract is clear. |
| `envs/` | Pure single-environment reset and step with explicit keys, parameters and state. Return observation, reward, termination, truncation and requested diagnostics. Keep reusable tasks, filters and solvers with the domain. Gym/NumPy implementations remain independent references. |
| `learners/components` and `learners/models` | Initialize parameters and memory. Provide single-step inference and sequence training over the same parameters. Compose encoder, optional heads and an action distribution. The model supplies its history requirements and any training context. |
| `losses/` | Pure masked objective math on arrays. Auxiliary terms take selected outputs and a recipe-supplied target adapter, return a scalar and namespaced metrics. Primary critic or policy replacements have explicit algorithm integration. |
| `learners/` | Reusable collectors, trajectory utilities, returns, minibatching, optimizer transforms and algorithm-specific update functions. Each algorithm owns its state and chooses which helpers to use. |
| `harness/` | Execute a supplied initialization and chunk function, schedule host events, record metrics, checkpoint, resume, and clean up. Keep environment names, learner selection and research gates out of the runner. |
| `analysis/` and `devops/` | Analysis discovers snapshots and takes representation and target callables. Devops provisions, checks devices, verifies durability and publishes compact results. |

Start with JAX arrays, pytrees and Optax, matching the existing trainers. Accept other JAX model libraries through the same functions. Keep the dependency tests and extend them to check imports in a clean JAX installation. [Dependency tests][deps] · [Environment guidance][envguide] · [Multi-repo workflow][multi]

## What we have to replace from RLlib

This inventory covers the paths reviewed for this proposal. Each row maps a responsibility to the smallest useful replacement. The existing JAX studies already implement much of the math. The library work is to extract it, make the inputs explicit and let a recipe replace individual pieces.

| RLlib component used today | What the new stack must do | Where to start |
|---|---|---|
| `AlgorithmConfig`, `PPOConfig`, `RLModuleSpec` | Bind environment, model, learner, seed and training settings into a fresh run. Validate component requirements and save resolved settings. | Keep composition in Python in the leaf. Use the [auxiliary recipe][aux] to check that adding a head and loss stays local. |
| `Algorithm` build, train and stop | Initialize state, advance training, expose actual progress for stopping and release resources on failure or success. | Replace the call to `algorithm.train()` in the [runner][execution] with a supplied compiled chunk. Let the algorithm decide what one update does. |
| `SingleAgentEnvRunner` and `SingleAgentEpisode` | Batch policy sampling and transitions, seed fresh resets, retain unfinished trajectories and recurrent context, and reduce episode statistics without retaining an unbounded history. | Extract [streaming collection][rock] and [whole-episode collection][history]. Carry explicit state across chunks in place of [runner patches][envrunner]. |
| Episode processing, `Columns` and the GAE connector | Align observations, sampled actions, old log probabilities, rewards, values, masks and next observations. Compute bootstrapped returns and advantages. Preserve contiguous sequences where the objective needs them. | Share array and masking utilities. Keep GAE optional. [IDAAC][idaac] needs episode order before shuffling. |
| `RLModule` inference, exploration, training and value outputs | Initialize parameters and memory, advance one step or evaluate a sequence, and expose optional heads and representations. Sample and score actions under the same distribution. | Extract [model functions][models] and check rollout and training equivalence against the [transformer contract][transformer]. |
| `PPOTorchLearner` and learner extension hooks | Implement the PPO objective, epoch and minibatch loop, gradients, clipping and optimizer steps. Allow auxiliary terms, alternative critics and staged updates. | Start from [JAX PPO][rock] and [auxiliary CE][pusher]. Keep the existing harness's [PPG][ppg] phase logic and [IDAAC][idaac] optimizer ownership with those algorithms if ported. |
| Learner metric logging and Algorithm results | Accumulate losses, episode returns and lifetime counts with explicit denominators. Expose the progress needed for stopping and compact curves. | Reduce on device and feed the [curve writer][curves] at chunk boundaries. Replace nested RLlib keys with named quantities and units. |
| Algorithm save/restore and `RLModule` checkpoint loading | Persist the training state needed to resume and expose model snapshots for CPU analysis. | Replace [framework checkpoint discovery][readers] with a versioned snapshot index. Keep existing storage and analysis adapters. |

**Related Ray and Tune work.** The current [execution helpers][execution] also rely on Ray startup and resource settings, Tune trials, stopping, checkpoint frequency and retention, failure reporting and restart. Move device selection to preflight and trial policy to the ordinary run lifecycle below. A single-process job can pass updated parameters straight to the next rollout. This eliminates the worker orchestration and weight distribution that a separate sampler would need.

## How the fast path works

1. **Build once in Python.** Resolve the recipe, validate capabilities, create immutable function closures and choose a small set of batch shapes. Pass parameters, keys, optimizer state and changing coefficients as array inputs. Keep seed, step, output paths and changing scalar values out of compilation keys.
2. **Collect on device.** Vectorize independent environments. Scan time with batched policy inference, sampling, transition and memory updates. Keep environment and model state on device. Use a compact batch with common transition fields and only the extra fields the selected objectives require. Diagnostics, full activation histories and per-step KV caches can dominate memory.
3. **Learn on device.** Compute targets with the correct boundary masks, then scan epochs and minibatches. Shuffle whole sequences or valid chunks. Combine losses in one forward pass where compatible. Use stop-gradient and separate optimizer groups deliberately. Keep replay, target networks or auxiliary-phase buffers in algorithm state.
4. **Return at meaningful boundaries.** The common runner receives an opaque state plus small metric reductions and actual progress counts. A compiled chunk can contain several updates, ending in time for scheduled saves, evaluation or stopping decisions. Bound the number of compiled chunk sizes. Preserve per-update curves when requested. Host callbacks run outside the compiled path.

Keep a synchronized full-episode collector for Pusher-B and the history studies, and a fixed-length streaming collector for RockSample and continuing tasks. Share sampling, sequence and return primitives. Forcing every episode through general autoreset logic wastes work on the largest synchronized batches. Forcing complete episodes breaks continuing tasks. [RockSample collector][rock] · [History rollout][history] · [Current runner workarounds][runners]

PPO, critic-free Monte Carlo returns with a clipped surrogate, and supervised CE can reuse different subsets of the above. Discrete SAC needs its own replay sampling, twin critics, targets, optional temperature optimizer and update ratio. PPG and IDAAC require staged updates and distinct optimizer ownership. Prove this freedom by plugging the SAC update into the same outer runner before freezing the API. RockSample's learned surrogate and vectorized ES population are a second test of keeping the inner loop pure. [PPG][ppg] · [IDAAC][idaac] · [Meta-learning][meta]

## Design review and revisions

| Pressure test | Decision and proof required |
|---|---|
| A single done flag corrupts targets | Separate episode reset, bootstrap eligibility, trace continuation and padding. On termination use zero bootstrap. On a time limit use the final pre-reset observation when the recipe calls for it and cut the trace. At a rollout boundary bootstrap ongoing trajectories and preserve environment, filter and memory. Test all cases together in one batch. |
| A universal HMM port changes timing | Keep task action resolution, reward and task state together. Preserve state vs edge emission, delay, randomized first horizons, absent reset emissions, action history and optional diagnostics. Compare scripted transitions and posterior traces with Gym, and stochastic laws across independent samples. The current JAX twin covers only passive edge dynamics. |
| A discrete-only API excludes existing science | Exercise continuous MESS3 occupancy control before cutover. Preserve the distribution's sampled action and log probability separately from the action transformed or clipped for execution. Use the executed action for dynamics and filter history. Verify normalization, bounds and KL costs against the reference. |
| Cached rollout and learner disagree | Check step vs sequence logits, values and selected representations across resets, padding and update boundaries. Distinguish strict windows, per-layer banded attention and full causal attention. Record GRU chunk-start states for truncated BPTT. |
| Old KV entries survive a parameter update | RockSample carries a cache across updates while the learner recomputes history. Test the first steps of the next rollout. For exact window replay rebuild the cache from bounded raw history under the new parameters. Explicitly document any carried-state approximation and compare its effect and cost. |
| A faster implementation changes the objective | Share distribution math for sampling and scoring, including temperature and epsilon mixtures. Test initial importance ratios near one with identical parameters and context. Preserve entropy definition, value scaling, capped squared error, reduction axes, gradient clipping and optimizer step counts. Verify one frozen batch through gradients and one update. |
| Auxiliary work leaks into the policy | Keep privileged inputs in opt-in diagnostics or training-only targets. Verify the actor's observation schema, masks at episode ends, zero-weight identity, two simultaneous terms and intended gradient paths. Probe residuals and embeddings on demand, with intervention sites selected by the study. |
| Long runs overflow or change on restart | Keep exact host lifetime counts beyond 6B steps and use overflow-safe device schedule inputs. Separate env steps, agent steps, gradient updates and episodes. Use stable named random streams for initialization, environment, actions, shuffle, replay and evaluation. Changing probe cadence must preserve the training trace. |

These cases follow directly from [the passive JAX environment][jaxenv], [continuous control][continuous], [Wing constraints][wing], [Gol continuity][gol], [history models][models], [seed streams][seeds] and [the 6B continuation][continuation]. Treat any intentional change to historical behavior as a versioned scientific choice.

## Run lifecycle and migration risks

**Keep sweeps simple.** I found `run_tune` calls in 48 top-level study directories. The dominant direct Tune API is checkpoint configuration. Express sweeps as experiment-owned lists of independent runs with distinct IDs, seeds and statuses. Use existing remote launchers for concurrency. Defer general distributed scheduling and multi-device learning until a measured workload needs them.

**Make recovery distinct from analysis.** A portable inference snapshot holds model parameters and inference state, model description, preprocessing, step, format version and hashes. It supports CPU probes and intentional warm starts. Full recovery additionally captures optimizer and schedule state, RNG streams, counters, environment and recurrent state, history, replay, target networks and phase state as applicable. Record the parent and reset choices on warm starts. Reject incompatible restores early. Test an interrupted run against an uninterrupted run on the same stack. [Current state saves][saves] · [Parameter continuation][continuation]

**Keep outputs usable.** Preserve smoke isolation, both repo revisions and dirty flags, lock hash, resolved recipe, seed, actual device, JAX/JAXlib/Optax versions and precision settings. Provide generic progress fields with explicit units and aggregation. Update the experiment-side curve projection and checkpoint discovery. Keep verbose data under ignored artifacts and compact outputs in results. Save the true initialization and final state when requested. Stream selected snapshots to analysis with bounded memory. Keep required probes in the measured completion path. [Current projection][curves] · [Analysis rules][analysis]

**Protect remote execution.** Separate the upload worker from Ray runners. Write immutable snapshots atomically, bound outstanding uploads, drain and verify them before retention or teardown. Reconcile incremental transfers with the final B2 inventory. Report training, required durability and Git publication separately. Exercise interrupted writes, failed uploads and retries. A completed computation alone cannot certify a durable remote result. [Storage][b2] · [RunPod contract][ops]

**Remove hidden dependencies early.** The harness currently requires Ray and Torch. Learner and loss package initializers pull them in, device detection imports Torch, and resource profiles encode Ray workers. Declare direct dependencies such as NumPy and Gymnasium explicitly. Align JAX/Optax CPU and CUDA locks across consumers. Select the device before importing a recipe that may initialize JAX. Check the actual backend and execute a compiled GPU operation on GPU jobs. Vast currently checks Torch unconditionally. Pods, Serverless and Flash have separate image, version and worker checks to migrate or explicitly retire. [Packaging][pkg] · [Hardware][hardware] · [Vast][vast] · [Pods][pods] · [Serverless][serverless] · [Flash][flash]

## Delivery sequence

Land shared code and isolated fixtures in RL-Harness first, followed by small consumer changes in separate repo PRs. Keep named experiment tests and measurements in the consumer. Update package-level agent instructions, examples and tests with each new extension point.

| Milestone | Deliverable and owner | Exit criterion |
|---|---|---|
| 0 · Reference behavior | Research owners capture reference revisions, configs, outputs and known scientific edge cases. Inventory active consumers by capability. | Representative recipes, one-batch fixtures, historical lockfiles and a reproducible legacy checkout exist. |
| 1 · Runtime | Harness and infrastructure owners isolate legacy imports and dependencies, add the chunk runner, counters, seed handling, basic snapshots and JAX preflight. | A clean CPU installation runs a tiny recipe and resumes it. One CUDA smoke proves the selected device. The earlier pinned stack still reproduces its smoke. |
| 2 · Three pilots | Environment and learner owners extract fixed-layout RockSample PPO, delayed Pusher-B PPO with and without auxiliary CE, and a small controlled Wing task. Update the starter's tiny smoke to JAX. | One PPO implementation supports all three. Verify streaming and whole episodes, auxiliary composition, controlled dynamics and task-local changes. Inspect cold timings and learning behavior. Run the starter from a clean sibling checkout. |
| 3 · RL-Harness test cleanup | Library maintainers consolidate overlapping scripts, port behavioral checks and isolate tests that still require the legacy stack. Update agent guidance for adding coverage. | The JAX suite collects on a clean CPU install. Each supported behavior has a clear test home. Review removals against the behaviors they protected. |
| 4 · Research adoption | Extend controlled dynamics to further tasks. Promote GRU, MLP, transformer variants, critic-free returns, scaled PPO, probes and discrete SAC. Trial one new dated study with thin leaves. | Swap model, task and objective independently. SAC uses the same runner. Reproduce selected checkpoint analyses and exact restart, including replay. |
| 5 · Coverage and operations | Port continuous control and continuing tasks. Verify strict Wing context and Gol. Migrate supported remote backends and adapt compact results. Decide port or archive for each remaining capability. | Every active workflow has an owner, a passing JAX route and documented limits. Demonstrate a recoverable GPU interruption and verified remote completion. |
| 6 · Cutover | Maintainers switch defaults, regenerate locks, remove Ray/RLlib/Tune training code and obsolete patches, update guides and CI. | Clean install and import audit pass without Ray or Torch. Active tests and sample analysis pass. Legacy reproduction works from pinned revisions. |

After milestone 1, remote packaging and checkpoint work can proceed alongside the trainer ports. Keep milestone 2 small enough to revise the design cheaply. The Wing pilot checks the environment contract. Milestone 5 checks the full study's strict attention window and analysis requirements.

### Milestone 3 in practice

Review tests by the failure each catches. Start with the harness's top-level suite and the domain tests under `envs/`. Use the working pilots to identify which assertions protect behavior across implementations.

| Action | Examples from RL-Harness |
|---|---|
| Keep | Dependency direction, domain dynamics, analytic references, seed reproducibility, probe math and artifact integrity. Keep domain tests beside the environments. |
| Consolidate | Group [module][modulechecks] and [model composition][modelchecks] cases around step/sequence agreement, padding, memory and optional heads. Parameterize variants that share the same setup and assertion. Keep distinct gradient and masking regressions. |
| Rewrite | Turn [runner checks][runnerchecks] into collector tests for fresh episodes, bounded history and uninterrupted recurrent state. Replace [mixin order checks][losschecks] with checks for the base objective, combined terms, namespaced metrics and empty masks. |
| Retire | Remove checks that only reproduce an upstream RLlib bug or exercise a deleted Tune wrapper when that code leaves. Replace overlapping [integration scripts and cases][integrationchecks] with a small CPU run through update, save and resume. Retain distinct cases such as a partially completed PPG phase if supported. |

Keep legacy-only modules out of JAX test collection before imports run. Exercise them in the pinned environment while the old paths remain supported. At cutover, run the normal fast suite in the clean installation. Update `AGENTS.md` to have agents extend an existing test first, add a case for a specific uncovered failure and create a file only for a distinct responsibility.

**Interpreting consumer failures.** The [research suite][tests] checks exactly 18 config builders, `num_env_runners`, `train_batch_size_per_learner` and `torch_compile_learner`. Failures caused by retired fields or legacy imports are expected migration work. They can coexist with real regressions in the same file. For example, preserve the check that occupancy-control variants differ only in reward costs. Run the migrated leaves through the CLI and investigate changes to scientific behavior, seed handling, outputs or resume. Historical tests stay with their pinned stack.

### Updating agent instructions as the code lands

Several `AGENTS.md` files currently direct agents to build RLlib configs, use Tune, implement Gymnasium environments or compose Torch mixins. Update each guide in the same implementation PR that introduces its replacement. During coexistence, identify which instructions apply to each runtime. At cutover, move legacy reproduction instructions to the pinned revisions.

| Guide | When and what to update |
|---|---|
| [Repository root](../AGENTS.md) | At milestone 1, explain how to compose a JAX run with `run(context)`, preserve the division of responsibilities between repos and document the new device checks. At milestone 3, add the test consolidation rules. At cutover, refresh setup, verification and remote examples. |
| [Harness](../harness/AGENTS.md) | With the runner, describe the host and device boundary, counters, seed streams, stop conditions, snapshot types and upload lifecycle. Retire the Ray runner workarounds alongside their code. |
| [Environments](../envs/AGENTS.md) and [HMMs](../envs/hmm/AGENTS.md) | With the pilots, show how to supply matrices, override controlled dynamics and write a stateful task. Explain experimental versus established domains, the independent reset/step path and optional Gymnasium wrapper. |
| [Learners](../learners/AGENTS.md) and [losses](../losses/AGENTS.md) | With PPO, show a model with shared step and sequence parameters and a masked auxiliary term. Document optimizer ownership, device-only math and how to check composition. Extend the examples when SAC adds replay. |
| [Analysis](../analysis/AGENTS.md) | With the snapshot reader, document CPU restoration, representation and target adapters, and on-demand probe computation. Identify the reader for historical checkpoints. |
| Starter and experiment repos | In the corresponding consumer changes, align root, experiment and study instructions with the actual smoke commands, local task examples and supported checkpoint formats. Preserve study-specific timing, observation and evaluation rules. |

Before cutover, follow the updated instructions from a clean starter checkout. Run the documented smoke, change a reward locally, add an auxiliary objective and load the resulting snapshot for a probe. Cross-check the README and architecture guides against those steps. Correct stale commands and conflicting instructions where they originate.

### Compatibility policy

Keep a tagged legacy harness, matching consumer revisions, locks and recovery instructions. Move new studies first. Leave historical leaves and stored results reproducible at their recorded revisions. Use isolated legacy readers or one-time exports for selected old checkpoints. Decide whether to port or archive IQN/QR, PPG, IDAAC, optimizer variants, supervised workflows, non-HMM domains and specialized search before removal. Roll back a failing migration by selecting the pinned pair of revisions. [Starter smoke][starter] · [Current consumer tests][tests]

## How to pursue wall-clock gains

**Design around the data flow.** The experiment author should see independent components. JAX should see a single computation where those components fit together. Build the functions once, keep rollout and optimizer state on the accelerator, batch independent work, and compile across collection and learning. Pass changing values as data. Eliminate avoidable copies, per-step host synchronization and duplicate checkpoint writes. Let the two collectors use different layouts when that saves work.

**Follow the profile.** Short interactive runs may benefit most from reusing compiled functions and stable shapes. On long transformer runs, inspect memory traffic, attention caches, repeated sequence forwards and optimizer work. For large sweeps, try batching independent seeds when memory allows. If analysis or storage dominates, reuse snapshots across probes and overlap bounded transfers with training. Keep the simpler implementation when specialization buys little.

**Report what happened.** Choose measurements that answer the question at hand. A researcher iterating on a new model experiences compilation and startup. Someone launching a study waits for the last seed, required probes and durable results. When comparing implementations, match the workload and hardware where practical, disclose differences in actual steps, precision, batch size and evaluation work, and synchronize asynchronous JAX work at timing boundaries. Measure a fused run separately from any profiling that inserts extra synchronization.

**Judge the rewrite on preserved behavior and ease of experimentation.** Compare scripted trajectories, one-batch updates, learning curves and probes. Investigate discrepancies in light of precision and seed variability. Demonstrate that a compatible task, encoder, auxiliary objective or algorithm plugs in without edits to unrelated components. The observed speedup is an outcome of that engineering work. RockSample illustrates the upside on one workload.

## Source index

Reviewed [RL-Harness at a267508][hroot], a research fork at `508d703e` and [the starter at a2b5a9d][sroot]. The following paths are relative to the reviewed research fork at that revision. They identify examples and archived evidence. The shared library must work for any fork.

### RockSample measurements and training

- `experiments/rocksample_jax_2026_10/results/benchmark_2026-10-01_rtx4090.jsonl`
- `experiments/rocksample_jax_2026_10/benchmark.py`
- `experiments/rocksample_jax_2026_10/ppo.py`
- `experiments/rocksample_jax_2026_10/meta.py`
- `experiments/rocksample_jax_2026_10/sweep.py`

### History studies and related trainers

- `experiments/belief_quotient_history_jax_2026_11`
- `experiments/belief_quotient_history_jax_2026_11/reinforce.py`
- `experiments/belief_quotient_history_jax_2026_11/models.py`
- `experiments/belief_quotient_history_jax_2026_11/training.py`
- `experiments/belief_quotient_emission_asymmetry_eps02_jax_temp15_ppo_2026_11`
- `experiments/belief_quotient_persistent_nuisance_eps02_jax_temp15_ppo_2026_11/ppo.py`
- `experiments/belief_quotient_persistent_nuisance_eps02_jax_temp15_sac_2026_11/sac.py`
- `experiments/belief_quotient_history_jax_lumped_cont6b_2026_11/AGENTS.md`

### Experiment composition and checks

- `experiments/mess3_belief_geometry_2026_07/next_token_aux_0p1/experiment.py`
- `experiments/pusher_b_jax_2026_10/ppo.py`
- `AGENTS.md`
- `experiments/AGENTS.md`
- `tests/test_experiments.py`
- `experiments/storage/training_curves.py`

[bench]: #rocksample-measurements-and-training
[benchcode]: #rocksample-measurements-and-training
[rock]: #rocksample-measurements-and-training
[meta]: #rocksample-measurements-and-training
[saves]: #rocksample-measurements-and-training
[ladder]: #history-studies-and-related-trainers
[history]: #history-studies-and-related-trainers
[models]: #history-studies-and-related-trainers
[writer]: #history-studies-and-related-trainers
[cohort]: #history-studies-and-related-trainers
[ppo]: #history-studies-and-related-trainers
[sac]: #history-studies-and-related-trainers
[continuation]: #history-studies-and-related-trainers
[aux]: #experiment-composition-and-checks
[pusher]: #experiment-composition-and-checks
[wing]: #experiment-composition-and-checks
[gol]: #experiment-composition-and-checks
[tests]: #experiment-composition-and-checks
[curves]: #experiment-composition-and-checks
[hroot]: https://github.com/Al-does/RL-Harness/tree/a267508fdeb523e95b3ef3fc42119102540bbe38
[arch]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/docs/generic_harness_refactor.md
[cli]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/harness/cli.py
[composition]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/learners/AGENTS.md
[artifacts]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/harness/artifacts.py
[deps]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/tests/test_architecture.py
[modulechecks]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/tests/test_rlmodules.py
[modelchecks]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/tests/test_model_composition.py
[runnerchecks]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/tests/test_env_runners.py
[losschecks]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/tests/test_loss_composition.py
[integrationchecks]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/tests/test_integration.py
[envguide]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/envs/hmm/AGENTS.md
[multi]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/docs/multi_repo.md
[runners]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/harness/AGENTS.md
[execution]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/harness/runners.py
[envrunner]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/harness/env_runners.py
[transformer]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/learners/models/transformer.py
[readers]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/analysis/checkpoints.py
[ppg]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/learners/ppg.py
[idaac]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/learners/idaac.py
[jaxenv]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/envs/hmm/jax_env.py
[continuous]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/envs/mess3/tasks/occupancy_control.py
[seeds]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/docs/seed_streams.md
[analysis]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/analysis/AGENTS.md
[b2]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/harness/storage/b2.py
[ops]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/docs/runpod_execution.md
[pkg]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/pyproject.toml
[hardware]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/harness/hardware.py
[vast]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/devops/vast/bootstrap.sh#L176-L206
[pods]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/devops/runpod/pods/container_entrypoint.py
[serverless]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/devops/serverless/handler.py
[flash]: https://github.com/Al-does/RL-Harness/blob/a267508fdeb523e95b3ef3fc42119102540bbe38/devops/flash/worker.py
[sroot]: https://github.com/Al-does/rl-experiments/tree/a2b5a9d0d7b5a585daf5fe29fe4ef71289e77a08
[starter]: https://github.com/Al-does/rl-experiments/blob/a2b5a9d0d7b5a585daf5fe29fe4ef71289e77a08/experiments/example_study/smoke/experiment.py
