# RunPod phased execution model

RunPod Pods (`devops/runpod/pods/`), image-backed Serverless
(`devops/serverless/`), and no-user-image Flash (`devops/flash/`) share one
execution model. The model exists so agents cannot spend long periods
provisioning machines only to discover deterministic input, resource, or
publication errors.

## Phases and independent statuses

Every job reports these phases:

| Phase | Meaning |
|-------|---------|
| `PREFLIGHT` | Resolve/verify refs, image, resources, and cost plan |
| `PROVISIONING` | Create or reuse endpoint/Pod; capacity vs image-init |
| `BOOTSTRAP` | Clone exact SHAs, install sources, validate runtime |
| `TRAINING` | Run the experiment command |
| `ANALYSIS` | Optional offline analysis hooks |
| `DURABLE_UPLOAD` | Verified B2 upload of artifacts + compact results |
| `RESULTS_PUBLICATION` | Best-effort Git overlay onto `results` |
| `CLEANUP` | Delete endpoint/Pod; retain billing metadata |

**Workload success** means experiment execution succeeded **and** durable upload
was verified. Results-branch publication is reported separately
(`publication_status`) and never flips workload success.

## Preflight (before any spend)

1. Resolve refs with `git rev-parse` when they are not already full SHAs.
2. Verify both exact SHAs via the GitHub Commits API (fail closed on 404).
3. Require digest-pinned images and probe anonymous GHCR pullability.
4. Derive the single-process resource contract from the hardware profile and
   `--smoke`. The default GPU profile is `cuda4090`.
5. Reject jobs whose total GPU/CPU demand exceeds endpoint capacity.
6. Print the resource and cost plan (dry-run stops here).

Serverless uses a [locked CUDA 13 image](../devops/serverless/README.md#build-a-jax-cuda-13-worker).
Flash verifies a source fingerprint and uses a managed Python 3.12 launcher.
Pods require a public JAX Pod image supplied with `--image`.

All three workers sync the experiment's locked `jax-cuda` group and run a
compiled JAX GPU probe before training. The experiment lock must include
the sibling library and its storage extra for B2 uploads. Use
`--runtime jax --hardware cuda4090 --upload-artifacts` in the training command.

## Durability

`harness.storage.b2.upload_run_artifacts` uploads:

- the full `artifacts/` tree (checkpoints, metrics, logs)
- the compact `results/` tree (JSON, plots, manifests, provenance)

A canonical `durability_manifest.json` (key returned as
`canonical_manifest_key`) lists every object with SHA-256 and size. The worker
also retains `remote_artifacts.json` for artifact retrieval.

## Results publication

Publication uses a clean worktree rooted at the current `results` tip:

1. Collect only the compact result bundle from the experiment checkout.
2. Overlay those files onto a fresh results-branch worktree.
3. Commit and push; never rebase experiment history onto `results`.
4. Retry only genuine non-fast-forward concurrent updates.
5. Deterministic content conflicts fail immediately.
6. Failures are warnings with a recoverable local/remote bundle.

## JAX training evidence

Serverless and Flash require a completed run manifest with GPU execution and
positive update and environment step counts matching the requested budget.
The artifact index must include nonempty `metrics.jsonl` and the final
`checkpoints/step_<12-digit-step>/{state.bin,metadata.json}`. The handler
reports the completed update count as `training_iteration`.

For recovery, see [interrupted JAX runs](artifact_storage.md#recovering-an-interrupted-jax-run).
Historical worker code is available at the `legacy-rllib` tag.

## Provisioning UX and fallback

- Launcher progress distinguishes **capacity queueing** from **image
  initialization** even when the provider still reports `IN_QUEUE`.
- `--reuse-endpoint` submits to a healthy endpoint without recreating it.
- `--keep-endpoint-on-retryable-failure` retains an endpoint after queue timeout.
- `--fallback pods --pod-image "$POD_IMAGE"` selects a separate, digest-pinned
  Pod image for automatic handoff after Serverless
  queue/image-init/provisioning failures.
- Deterministic preflight failures never create endpoints.
- All failure paths delete endpoints unless explicitly retained, and keep enough
  state for billing reconciliation.

Flash endpoints intentionally remain reusable after successful jobs. Their
minimum worker count is always zero, so reuse does not reserve an idle GPU.
Deploy with maximum one for one-machine/sequential work, or an explicit larger
maximum for bounded parallel submissions. Explicitly destroy the endpoint when
finished; deleting the Flash app alone is not sufficient.

Flash `up` combines provider polling with redacted worker-log snapshots. It
prints a periodic heartbeat containing provider status, current phase, elapsed
time, last-progress age, and worker counts. Training workers emit their own
heartbeat while the experiment subprocess runs. A configurable no-progress
deadline cancels an unobservable `IN_PROGRESS` job. Submission metadata is
persisted locally so `status` and `watch` can recover interrupted monitoring.

## Image cold-start (structural)

The JAX image caches experiment dependencies independently of recipe code.
Pods and Flash install the experiment dependencies at startup.
See `devops/runpod/execution/image_coldstart.md`.
