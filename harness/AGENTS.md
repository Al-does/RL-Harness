# `harness/` — generic execution mechanics

The harness runs experiments without knowing their scientific content.

## Contract

An experiment module exposes `run(context)`. The harness loads that module,
constructs an immutable `RunContext`, and invokes the function.

`RunContext` may contain only shared runtime concerns:

- experiment, results, and artifacts directories;
- `seed` (default `42`) or an explicit Tune-controlled seed policy;
- unique run ID;
- smoke mode;
- resume source;
- operational hardware/resource selection.

Do not add algorithm hyperparameters, model choices, environment behavior,
analysis settings, phases, gates, or arm metadata to `RunContext`.

## Responsibilities

- thin CLI and experiment-module loading;
- runtime directory creation;
- JAX device preflight or legacy Ray/Torch hardware setup;
- optional Tune and direct-Algorithm helpers;
- public checkpoint and resume operations;
- compact provenance manifests;
- generic result and artifact discovery;
- cleanup and generic post-run hooks.

The harness must never import a named experiment, MESS3, or a specific
Learner/loss.

## JAX lifecycle

Compose pure functions in the experiment and pass them to the host loop.

```python
from harness.jax_runner import run_jax

def run(context):
    return run_jax(
        context,
        init=init,                  # typed JAX key -> state
        update=update,              # state -> (state, dict[str, scalar])
        env_steps_per_update=batch,
        target_env_steps=budget,
        chunk_size=8,               # maximum updates per device call
        checkpoint_steps=save_at,   # absolute environment steps
        model_snapshot=lambda state: state.params,
        metadata=settings,
    )
```

Keep all changing values in a fixed-shape array pytree, including optimizer,
environment, memory and schedule state. Derive independent streams from the
root key seeded by `context.seed` using stable purpose IDs with
`jax.random.fold_in`. Carry the training keys in state. Give evaluation its
own stream so changing checkpoint cadence cannot perturb training.

The harness JITs a bounded scan and transfers a chunk of scalar metrics at a
time. It records one row per real update, with exact Python integer lifetime
`updates` and `env_steps`. These names and `recorded_at` are reserved.
Keep device schedule arithmetic safe for long runs. The host stops at the
first whole update meeting the budget. Several thresholds crossed by that
update share one checkpoint. The result exposes `state`, `updates`,
`env_steps` and ordered `checkpoints`, starting with initialization or the
resume source and ending at the actual final step.

Each checkpoint is published by directory rename under the run's ignored
`checkpoints/`. Pass a checkpoint directory to `--resume-from` with the same
seed, steps per update and JSON recipe metadata. Include compatibility-sensitive
settings such as model, preprocessing and optimizer choices there. Initialization
supplies the expected pytree structure, shapes and dtypes on restore. The
budget is absolute and may be extended. Use a fresh run directory for outputs.

Use `harness.jax_checkpoints.read_checkpoint_metadata(path)` for progress,
thresholds and settings. Supplying `model_snapshot` also writes a model-only
projection. For CPU probes, use `load_model_snapshot(path, template)` from
the same module on the CPU backend with a matching inference pytree. It
reads only `metadata.json` and `model.bin`. Full recovery needs `state.bin`.
The CLI handles configured artifact uploads at run end. Pass
`--upload-artifacts` for incremental JAX checkpoint uploads and use
`harness.storage.b2.download_jax_checkpoint` to recover an interrupted run.
See [artifact storage](../docs/artifact_storage.md#recovering-an-interrupted-jax-run).

Keep the upload worker and its pending futures in `harness.checkpoint_uploads`.
JAX, Tune and direct Algorithm runs use that same queue. Drain it before the
final artifact pass. Keep the JAX CLI and storage paths importable without
`harness.runners`, Ray or Torch.

Verify with `JAX_PLATFORMS=cpu uv run --locked pytest -q tests/test_jax_runner.py`.

## Legacy Ray lifecycle

Historical Tune recipes delegate execution, sweeps, stopping, checkpoint
retention, failure handling and trial metadata to Tune. `run(context)` also
supports direct RLlib, supervised, offline and custom workflows.

### Where the training loop lives

For a Tune run, the harness constructs a `Tuner` and calls `fit()`. RLlib's
`Algorithm` is the Tune Trainable, so Tune repeatedly invokes its training
iteration; repository code does not also call `algo.train()`.

For a direct RLlib run, a generic helper in `harness/runners.py` builds the
configured Algorithm and owns the ordinary loop:

```python
algo = config.build_algo()
try:
    while True:
        result = algo.train()
        record_result(context, result)
        if should_stop(result):
            return result
finally:
    algo.stop()
```

The experiment supplies the `AlgorithmConfig` and scientific stopping
condition. The harness owns iteration mechanics, cleanup, generic result
recording, manifests, and configured checkpoints. Do not copy the ordinary
`while algo.train()` loop into every experiment.

Use documented Ray/RLlib APIs. Avoid private paths such as
`algo.learner_group._learner`. Framework subclassing is appropriate only when
configuration, callbacks, connectors, or public composition cannot express
the behavior.

## Provenance and storage

An experiment source file describes intent; a run manifest records execution.
Record experiment-repo commit/dirty state, library commit/dirty/version,
lock/framework versions, command, runtime overrides, resolved seed, run ID,
timestamps, status, and hardware.

`results/` contains compact tracked outputs:

- `run_manifest.json`, `tune_summary.json`, B2 index files;
- optional experiment summaries and study-level digests.

Per-iteration metrics are written to ignored `artifacts/metrics.jsonl`. Experiment
repos decide which compact projections (for example `training_curves.jsonl`) belong
in `results/` for Git and agents.

`artifacts/` contains ignored trial trees, checkpoints, weights, verbose metrics,
raw data, and logs. Do not partially track checkpoint directories.

Remote artifact upload to Backblaze B2 is optional. When `B2_*` environment
variables are configured, the harness uploads ignored `artifacts/` trees at
run end and records URIs in `results/`. See `docs/artifact_storage.md`.

## Prohibited generic features

- experiment phases or approval gates;
- global experiment/arm registries;
- hard-coded metric namespaces;
- environment-specific argument rewriting;
- supervised target inference from action-space shape;
- scientific CLI override dictionaries;
- old Blueprint or checkpoint compatibility shims.

## Continuing-task sampling

`harness.env_runners.ContinuingSingleAgentEnvRunner` is an explicit opt-in via
`AlgorithmConfig.env_runners(env_runner_cls=..., batch_mode="truncate_episodes")`
for single-agent tasks that never terminate or truncate. RLlib 2.56 retains
ongoing episode chunks for eventual completed-episode metrics, including large
recurrent state outputs. This runner clears only those metrics references after
every sample (also on exceptions), independent of `get_metrics()` polling.
Returned batches, active episode lookback, model/connector state, and sampling
counters are unchanged. Do not use it for finite or naturally terminating tasks:
completed-episode metrics and callbacks needing previous chunks are unsupported;
episode-count sampling, complete-episode batch mode, and observed episode endings
raise errors instead of hanging or silently reporting partial returns. Selection
is not inferred from any environment's config keys.

Verify with `uv run --locked --extra legacy pytest -q tests/legacy/test_env_runners.py tests/test_architecture.py`.
The tests reproduce upstream retention, check recurrent-array reclamation across
repeated samples with/without metrics polling, and preserve standard finite-task
metrics. Recheck this private-cache workaround when upgrading the pinned Ray.

## Finite complete-episode sampling

RLlib 2.56's default `SingleAgentEnvRunner` reapplies its fixed worker seed on
every episode-count sample call, replaying finite stochastic trajectories.
Recipes using `batch_mode="complete_episodes"` must opt into
`harness.env_runners.FreshEpisodeSingleAgentEnvRunner`. It seeds the vector
environment only on the first reset after construction, then advances the same
RNG stream with unseeded resets. Do not use it with truncated batches. Recheck
the private reset-hook workaround when upgrading the pinned Ray.
