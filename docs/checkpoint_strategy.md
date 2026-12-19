# Checkpoint strategy for longitudinal analysis

## The problem

MESS3 analyses need more than a final trained policy:

- **N-init** measures probe geometry before any optimization.
- **Training curves** show when representation geometry appears relative to
  reward learning.
- **Null brackets** compare trained representations with initialization and
  trained-on-noise baselines.

## JAX checkpoint schedule

Choose a schedule in the recipe. The host loop saves initialization and
the final state. For early-training resolution with logarithmic storage,
pass absolute environment-step thresholds to `run_jax`. For example,
to capture the first eight powers of two in update units, set
`checkpoint_steps=[batch * 2**i for i in range(8)]`, where `batch` is the
number of environment steps per update. Thresholds reached by the same
update share a checkpoint. Use the recorded step for plots.

Each checkpoint includes full state for recovery. Also pass a
`model_snapshot` projection for fast offline analysis. Read the
[host loop guide](../harness/AGENTS.md#jax-lifecycle) for templates and
resume semantics. Measure bytes per checkpoint, available disk and
`jax_timing.checkpoint_seconds` before choosing a denser schedule.

## Remote analysis

Pass `--upload-artifacts` to publish checkpoints as training proceeds.
Verify [B2 durability](artifact_storage.md#recovering-an-interrupted-jax-run)
and publication of the compact results before teardown. Run probes on the
box before it exits or restore the snapshots later for offline analysis.
Keep probe curves and findings in `results/` and raw arrays in `artifacts/`.
