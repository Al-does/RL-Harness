# RunPod Serverless backend

This backend runs exactly one asynchronous experiment job on a disposable
queue-based **RunPod Serverless** endpoint. It shares the phased execution model
in `devops/runpod/execution/` with RunPod Pods (`devops/runpod/pods/`). See
`docs/runpod_execution.md` for phases, preflight, durability, publication, and
fallback semantics. It remains independent from Vast (`devops/vast`).

Authoritative references:

- [REST API v2 Serverless endpoints](https://docs.runpod.io/api-reference-v2/serverless/create-a-serverless-endpoint)
- [v1 compatibility endpoint update](https://docs.runpod.io/api-reference/endpoints/POST/endpoints/endpointId/update)
- [queue operations and execution policies](https://docs.runpod.io/serverless/endpoints/send-requests)
- [handler progress and worker refresh](https://docs.runpod.io/serverless/workers/handler-functions)
- [Serverless billing v2](https://docs.runpod.io/api-reference-v2/billing/get-serverless-billing-history)
- [Serverless pricing](https://docs.runpod.io/serverless/pricing)

## Safety model

`up` runs **preflight before any spend**: resolve SHAs, verify both commits on
GitHub, probe image pullability, compute a declarative resource contract, and
reject over-capacity jobs (for example 1.8 GPU trials on a 1-GPU endpoint).
Dry-run prints the full resource/cost plan and creates nothing.

By default every launch creates a new endpoint named `rlh-serverless-*`,
submits exactly one `/run` job, and blocks while polling through a terminal
state. `--reuse-endpoint` and `--keep-endpoint-on-retryable-failure` allow
safe retries without repeating a full image pull. `--fallback pods` hands off
to the Pods backend after retryable queue/image-init/provisioning failures.

`up` owns the lifecycle: its `finally` path cancels when appropriate and deletes
the endpoint unless explicitly retained for retry. Launcher success means
**workload success** (training + verified durable upload, including
`canonical_manifest_key`). Git results publication is reported separately and
never flips workload success. `status` is crash recovery and delayed-billing
settlement, not the normal job monitor.

Policy is fixed to one GPU from the configured ordered pools, one GPU per worker,
`min=0`, `max=1`, a five-second idle timeout, and positive provider execution
and TTL limits no longer than seven days. The create response must echo and
prove the requested image digest, GPU policy, worker bounds, idle timeout,
execution timeout, and FlashBoot before the job is submitted. The current v2
`CreateEndpointRequest` omits CUDA placement controls, so `up` then makes the
narrowly scoped v1 compatibility call
`POST /v1/endpoints/{endpointId}/update` with
`allowedCudaVersions=["13.0"]` and `minCudaVersion="13.0"`. Its response must
prove both exact values before job submission; omission or contradiction causes
endpoint deletion without a job. Dry run prints this request but does not call
either API. The worker image and both repositories are immutable
digests/commit SHAs.

Placement prefers `ADA_24` (RTX 4090 class) and falls back to `AMPERE_24`
(L4/A5000/RTX 3090 class). Both provide 24 GB; the Ampere fallback may train
more slowly. `cuda4090` is the Ray resource-layout name, not an exact model pin.

The TTL reserves the requested queue window, a startup allowance, and the full
execution limit. `up` cancels an `IN_QUEUE` job at `--queue-timeout` and
enforces the endpoint wall deadline; provider TTL is an independent backstop.

Endpoint deletion terminates workers and cancels queued/in-progress jobs.
`reap` uses each tracked endpoint's recorded lifecycle deadline. For untracked
managed endpoints it uses the default execution, queue, and startup allowance,
and discovers them by name prefix even when local state is missing.

`--max-price` gates the current conservative GPU rate constant.
`--max-estimated-cost` gates a clearly labeled **estimated spend ceiling** that
assumes the sole worker can be billed continuously for the entire provider TTL
plus idle time. This covers sequential cold starts/retries while preserving the
one-worker-at-any-instant policy, and includes container disk plus a 20% fee
reserve. It is not a provider-enforced hard dollar cap. Actual endpoint billing
can post after deletion and is collected from `GET /v2/billing/serverless`.

Cancellation may kill a worker without running Python `finally` blocks.
With `--upload-artifacts`, the JAX runner queues each scheduled checkpoint for
B2 publication during training. Choose checkpoint steps in the recipe.
Only completed uploads survive loss of the ephemeral worker.

## Build a JAX CUDA 13 worker

Use clean sibling checkouts at the two commits to be launched. Run from the
harness root with BuildKit and the experiment fork at `../rl-experiments`.
The experiment's Python 3.13 lock must include the editable `../rl-harness`,
`rl-harness[storage]` for B2, and a `jax-cuda` group with `jax[cuda13]`.
Both projects use setuptools for their editable builds.

```bash
EXPERIMENT_SHA=$(git -C ../rl-experiments rev-parse HEAD)
HARNESS_SHA=$(git rev-parse HEAD)
TAG=rlh-serverless-jax:${HARNESS_SHA:0:12}-${EXPERIMENT_SHA:0:12}
docker buildx build --load --platform linux/amd64 \
  --build-context experiment=../rl-experiments \
  -f devops/serverless/Dockerfile.jax -t "$TAG" .
docker run --rm --network none --entrypoint /opt/jax/bin/python "$TAG" \
  -c 'from importlib.metadata import version; print(version("jax"), version("jax-cuda13-plugin"))'
```

The image pins Python and uv by digest. It installs the RunPod SDK, MLflow
and B2 client separately from the experiment environment. The build mounts
the two project manifests and the experiment lock to preinstall third-party
wheels with `uv sync --locked --no-default-groups --group jax-cuda`.
At startup the handler checks out the requested SHAs and syncs the editable
projects offline against that lock. Recipe edits can reuse the same image.
Rebuild for changed dependencies, handler code or baked execution helpers.
The SDK dependency pins and their regeneration command live in
`worker-requirements.txt`.

For deployment, push the verified tag to a public registry, resolve its
Linux/amd64 image manifest digest and verify anonymous pull. Set `IMAGE` to the
resulting `ghcr.io/OWNER/rl-harness-runpod-serverless-jax@sha256:…`.
The local build has no published JAX digest. The first GPU validation
requires a supervised smoke job and hash-verified retrieval after cleanup.

## Legacy worker image

The Serverless Dockerfile derives from the digest-pinned Pods image, preserving
Python 3.13, Ray 2.56.0, Torch 2.12.1, Gymnasium 1.2.2, and CUDA 13. It adds the
latest compatible RunPod worker SDK only inside the image.

```bash
docker build -f devops/serverless/Dockerfile \
  -t ghcr.io/OWNER/rl-harness-runpod-serverless:DATE .
docker push ghcr.io/OWNER/rl-harness-runpod-serverless:DATE
# Resolve the registry's manifest digest, then use:
IMAGE=ghcr.io/OWNER/rl-harness-runpod-serverless@sha256:...
```

`--image` is required until the published GHCR package is made public in its
package settings; GHCR packages default to private even for public repositories.
The CLI accepts only digest-pinned references and never stores registry
credentials in RunPod.

Use this published digest with legacy recipes and their matching revisions:

```text
ghcr.io/al-does/rl-harness-runpod-serverless@sha256:6497d446f14046c581e188fbb60bea4253684b6d5a72655e9a8265967bdcfcab
```

## Configure secrets

Set `RUNPOD_API_KEY`, `GH_TOKEN`, `B2_BUCKET`, `B2_ENDPOINT`,
`B2_APPLICATION_KEY_ID`, and `B2_APPLICATION_KEY` in the process environment or
Cursor Runtime Secrets; `B2_PREFIX` is optional. `up` refuses to proceed without
`--forward-b2` and complete B2 configuration.

The account `RUNPOD_API_KEY` is used only by the local stdlib client and is
never sent to the endpoint. `GH_TOKEN` and mandatory B2 values are endpoint
environment variables. Job input contains no secrets. The worker uses
`GH_TOKEN` only for exact-SHA checkouts and strips it from the experiment
subprocess; B2 credentials remain because the harness needs them.

The command is parsed with `shlex`, sent as an argument list, restricted to
`rl-harness experiments.*.experiment`, and executed without a shell. It must
contain one `--upload-artifacts` and one `--run-id` equal to `--run-name`.
Pinned experiment and library code remains trusted code and is the security
boundary: it can execute Python and access the B2 credentials intentionally
available to the experiment.

## Dry run, then launch

For JAX use the public JAX image digest and full 40-character commit SHAs.
`--experiment-repo` resolves the fork's origin. From inside the experiment
checkout the launcher discovers it automatically. An explicit
`--experiment-repo-url https://github.com/OWNER/REPO.git` takes precedence.

```bash
uv run python -m devops.serverless.provision up \
  --experiment-repo ../rl-experiments \
  --experiment-ref "$EXPERIMENT_SHA" \
  --library-ref "$HARNESS_SHA" \
  --image "$IMAGE" \
  --run-name serverless-smoke \
  --run "rl-harness experiments.study.condition.experiment --runtime jax --hardware cuda4090 --smoke --upload-artifacts --run-id serverless-smoke" \
  --max-age 1 --queue-timeout 30 --ttl 1.75 \
  --max-price 1.25 --max-estimated-cost 2.75 \
  --forward-b2 --dry-run
```

Check the fork URL, runtime, SHAs, image, resource plan and full-TTL estimate.
For legacy jobs use the legacy digest and omit `--runtime jax`.
Repeat the identical command without `--dry-run`
and add `--yes`. The command does not detach; wait for verified completion and
endpoint cleanup:

```bash
uv run python -m devops.serverless.provision up ... --yes
```

`--self-destruct` only requests a compact results push to the results branch.
For JAX jobs that request a push, Git accepts `experiments/` or a subdirectory
outside `artifacts/`. Use a run-specific `--results-dir` because B2 uploads the
entire selected directory.
For other custom paths, omit `--self-destruct` and retrieve results from B2.
The worker writes `serverless_result.json` before that push. It validates
`run_manifest.json` and `remote_artifacts.json`: completion, nonempty hashed
uploads, a checkpoint-like artifact, and positive `training_iteration` are
mandatory. For JAX the handler reports the completed update count as
`training_iteration`. The JAX worker runs the harness's compiled CUDA probe
in a short-lived process and restricts the training backend to CUDA. It checks
the run's GPU evidence, absolute budget, step count, uploaded metrics and
final checkpoint state and metadata. The launcher requires the CUDA 13 and
JAX versions, experiment lock SHA-256 and canonical durability key. Use
that key with `retrieve --manifest-key` to verify both artifacts and results.

Legacy training evidence may come from harness `progress.jsonl` or an
uploaded Ray Tune `runtime.artifacts_dir/tune/**/result.json`; Tune evidence is
accepted only when the artifacts directory remains inside the experiment
checkout and the result file appears in the remote artifact manifest. It
uploads both the remote manifest and the compact result under
`<artifact-prefix>/metadata/`, and uploads finalized MLflow data. Any
successful-path MLflow upload failure fails the job. Failed polling retains and
prints only bounded, redacted provider error/output and worker ID fields before
endpoint deletion. The worker never invokes Pod termination; endpoint cleanup
belongs to `up`.

## Observe and clean up

```bash
# Recover an interrupted launcher and collect/settle posted actual billing
uv run python -m devops.serverless.provision status

# Redacted endpoint, worker, health, and tracked job metadata
uv run python -m devops.serverless.provision inspect ENDPOINT_ID

# Logs exist only while a worker is active
uv run python -m devops.serverless.provision logs ENDPOINT_ID --tail 100

# Cancel and delete now
uv run python -m devops.serverless.provision destroy \
  --id ENDPOINT_ID --yes

# Delete managed endpoints beyond their recorded/default lifecycle deadline
uv run python -m devops.serverless.provision reap --yes
```

Billing aggregation is delayed. `up` reports any immediately visible amount as
provisional. Run `status` later: it records revision history and retains state
until the configured post-deletion settlement delay has elapsed and two
successive polls report an identical total. Revisions are stored in gitignored
`cost_history.json` with GPU/CPU/disk/fee components.

## Retrieve durable artifacts

The harness `--upload-artifacts` flow writes `remote_artifacts.json` with B2
keys, sizes, and SHA-256 hashes. The worker also uploads that manifest to the
deterministic key returned in the terminal output. Retrieve and verify every
file using a local copy:

```bash
uv run python -m devops.serverless.provision retrieve \
  --manifest experiments/.../results/RUN_ID/remote_artifacts.json \
  --destination artifacts/recovered/RUN_ID
```

Or use `--manifest-key <artifact-prefix>/metadata/remote_artifacts.json` and
optionally `--bucket BUCKET`. Credentials are read from the environment and
never printed.
