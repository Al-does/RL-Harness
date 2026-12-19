# RunPod image size and cold-start reduction

## Current layering

Pods image (`devops/runpod/pods/Dockerfile`):

1. Digest-pinned Python 3.13 and uv, Git, OpenSSH and tini.
2. B2 and MLflow clients for the runner.
3. The entrypoint and results publisher. At startup, the runner checks out
   both projects and installs the locked `jax-cuda` group into the experiment
   virtual environment.

JAX Serverless image (`devops/serverless/Dockerfile.jax`):

1. Digest-pinned Python and uv with a separate locked worker SDK environment.
2. Preinstalled CUDA 13 wheels from the experiment fork's `uv.lock`.
3. Handler, GPU probe and durability/publication helpers. The two editable
   projects are installed offline at startup. See the [build instructions](../../serverless/README.md#build-a-jax-cuda-13-worker).

## What dominates cold start

- Serverless pulls CUDA 13 wheels in the dependency layer. Pods and Flash
  download the locked training environment at startup.
- Provider image pull/extract happens while job status remains `IN_QUEUE`, which
  previously looked like capacity queueing.
- Recreating a disposable endpoint on every retry forced a fresh pull.

## Structural reductions (implemented)

1. **Preflight before pull** — nonexistent SHAs, over-capacity resource
   contracts, and undigested/private images fail without creating endpoints.
2. **Endpoint reuse** — `--reuse-endpoint` and optional retain-on-retryable-
   failure avoid repeating 12–25 minute pulls for safe retries.
3. **Flashboot kept on** — already required in endpoint policy.
4. **Copy handler and entrypoint last** so code edits reuse dependency layers.
5. **Clone exact SHAs** at bootstrap for both experiment and harness source.
6. **Automatic Serverless to Pods fallback** uses a separate JAX Pod image.
   Pass `--fallback pods --pod-image "$POD_IMAGE"` for retryable failures.

## Further options (not enabled by default)

- Split analysis-only deps (matplotlib/scipy) into an optional overlay image for
  training-only workers.
- Maintain a warm `workers.min=1` pool only for short validation windows; keep
  default `workers.min=0` for spend safety.
- Publish a CPU-smoke image for preflight integration tests (never for CUDA
  training).
