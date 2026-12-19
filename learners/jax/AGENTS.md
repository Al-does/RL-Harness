# JAX learner performance

Build the learner once per configuration. Pass the same bound `update` to
shape validation and to `run_jax`. PPO and SAC use `jax.jit(inline=True)` so
JAX can reuse the validation trace and inline the update into the runner's
scan. Direct calls also JIT. Use `jax.disable_jit()` for eager debugging.

Keep seeds, counters and changing hyperparameters in array state. Closing
over a seed or rebuilding a function inside a loop can force new traces.
Keep the full state resumable, including optimizer slots, replay, rollout
memory and random keys.

For performance changes, time fresh CLI processes across several seeds.
Record time to the first metrics row and total wall time. Use `jax_timing`
in the run manifest to separate first chunk, subsequent chunks and checkpoint
costs. Learner construction and shape checks can precede the runner timer.
Compare per-update metrics excluding timestamps and check initial, intermediate
and final state against the baseline, including a resume.

For repeated local launches with matching shapes, JAX can reuse compiled
executables across processes. Set these once in the launching shell before
the sweep. Use a private, trusted directory outside the artifact tree.

```sh
JAX_COMPILATION_CACHE_DIR=$(mktemp -d)
export JAX_COMPILATION_CACHE_DIR
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
```

The zero threshold also caches short initialization kernels. Include the
empty-cache run in sweep timings and report it separately from warm runs.
