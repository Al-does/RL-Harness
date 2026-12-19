# Backblaze B2 artifact storage

Large experiment outputs live under ignored `artifacts/<run-id>/` trees:
checkpoints, Tune trial directories, `.pt` weights, raw payloads, and logs.
Compact findings stay in tracked `results/<run-id>/`.

When B2 credentials are configured, the harness uploads the entire
`artifacts/<run-id>/` tree at the end of a run (success or failure), records
URIs in `results/<run-id>/`, and leaves the local files in place.

Checkpoints also upload incrementally: directories saved through
`save_algorithm_checkpoint` and Tune-managed checkpoints are pushed to the
run's B2 prefix right after saving, so long runs keep durable checkpoints even
if the machine dies mid-run. Uploads run on a single background worker, so
training normally overlaps B2 network work. Tune waits for the previous upload
at the next checkpoint boundary before it may retire that checkpoint.
Per-checkpoint uploads write no manifests and never abort training; the
end-of-run upload remains the backstop that records `durability_manifest.json`.
Pass `upload=False` to opt a specific direct save out. Throwaway `--smoke` runs
skip checkpoint upload by default.

## What you need to do in Backblaze

1. Sign in to [Backblaze B2](https://www.backblaze.com/b2/cloud-storage.html).
2. Create a **private** bucket (recommended). Note the bucket name.
3. Open **Application Keys** and create a key scoped to that bucket with
   **Read and Write** access.
4. Copy the **keyID** and **applicationKey** immediately; the secret is shown
   once.
5. Find your bucket's **S3 Endpoint** on the bucket details page. It looks
   like `https://s3.us-west-004.backblazeb2.com`.

Keep the bucket private. Share objects with time-limited pre-signed URLs when
you need to hand checkpoints to collaborators or analysis tools.

## Install the upload dependency

The harness uses `boto3` against B2's S3-compatible API. Install it in the
environment that runs experiments:

```bash
# In rl-harness (library development)
uv sync --extra storage

# In rl-experiments (recommended default)
uv sync --extra storage
```

The personal experiment repo depends on `rl-harness[storage]` so a normal
`uv sync` there pulls in `boto3`.

## Configure credentials

### Cursor Cloud Agents

Add these as **Runtime Secrets** in **Cursor Dashboard → Cloud Agents →
Secrets** (scope them to your saved environment if you use one):

| Secret name | Type |
|-------------|------|
| `B2_BUCKET` | Environment Variable |
| `B2_ENDPOINT` | Environment Variable |
| `B2_APPLICATION_KEY_ID` | Runtime Secret |
| `B2_APPLICATION_KEY` | Runtime Secret |
| `B2_PREFIX` | Environment Variable *(optional)* |

### Local Mac (recommended)

Use the interactive setup script from your experiment repo:

```bash
cd /path/to/your/rl-experiments
./scripts/setup_b2_env.sh
```

That writes `~/.rl_harness_b2_env` with mode `600`. Both local `rl-harness`
runs and `devops.vast.provision` read that file automatically — you do not need
to export the vars manually each time.

Run experiments with secrets loaded:

```bash
./scripts/run_harness.sh experiments.mess3_belief_geometry_2026_07.reward_only.experiment --smoke
```

Rent vast boxes with the same credentials forwarded to the remote container
(durable teardown is automatic when `--run` is set):

```bash
./scripts/run_vast.sh up -n 1 \
  --run "rl-harness experiments.mess3_belief_geometry_2026_07.reward_only.experiment --seed 0 --smoke" \
  --yes
```

Optional: load secrets into your current shell only:

```bash
source scripts/load_env.sh
```

Optional: keep a repo-local override in `.env.local` (gitignored). Copy
`.env.local.example` as a starting point. `scripts/load_env.sh` sources
`~/.rl_harness_b2_env` first, then `.env.local`.

Optional: add this to `~/.zshrc` if you want every terminal session to inherit
the vars:

```bash
[ -f "$HOME/.rl_harness_b2_env" ] && set -a && source "$HOME/.rl_harness_b2_env" && set +a
```

`./scripts/setup_b2_env.sh` offers this by default (press `n` to opt out). To
install or remove it later:

```bash
./scripts/b2_shell_autoload.sh install   # add to ~/.zshrc
./scripts/b2_shell_autoload.sh remove    # remove managed block
./scripts/setup_b2_env.sh --shell-autoload-only
./scripts/setup_b2_env.sh --no-shell-autoload
```

### Manual environment variables

Export these wherever you run `rl-harness` if you prefer not to use the secrets
file:

| Variable | Example | Purpose |
|----------|---------|---------|
| `B2_BUCKET` | `alex-rl-artifacts` | Target bucket |
| `B2_ENDPOINT` | `s3.us-west-004.backblazeb2.com` | S3-compatible endpoint (`https://` optional) |
| `B2_APPLICATION_KEY_ID` | `004…` | Application key ID |
| `B2_APPLICATION_KEY` | `K004…` | Application key secret |
| `B2_PREFIX` | `prod` | Optional root prefix inside the bucket |

The harness also accepts standard AWS-style names as fallbacks:
`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.

Override the secrets file location with `RL_HARNESS_B2_ENV_FILE` if needed.

Backblaze shows the S3 endpoint without a scheme; paste it as-is. The harness
and setup script prepend `https://` automatically when it is missing.

For vast.ai boxes, required-durability self-destruct runs automatically
preflight and forward the same `B2_*` variables into the remote container
before training starts. Vast persists create-time env in control-plane
metadata, so use `--durability compact-only` only when that exposure and
checkpoint loss have been deliberately weighed. Upload happens inside
`rl-harness` before the self-destruct step pushes compact `results/` to Git, so
URIs land in `run_manifest.json` on the results branch.

Treat the application key as a secret. Do not commit it.

## Object layout

Each run uploads under a stable prefix derived from the experiment path and
run id:

```text
{B2_PREFIX}/{experiment_path_relative_to_repo}/{run_id}/{artifact_relative_path}
```

Example:

```text
prod/experiments/mess3_belief_geometry_2026_07/reward_only/20260718T205806Z-1028e338/tune/PPO_.../checkpoint_000001/...
```

## What gets recorded locally

During training the harness appends flattened scalar metrics to ignored
`artifacts/<run-id>/metrics.jsonl`. Experiment repos may project compact curves
into Git-tracked `results/` (see the experiment repo's storage conventions).

After upload, the harness writes:

- `results/<run-id>/remote_artifacts.json` — full per-file URIs, sizes, and
  SHA-256 digests for uploaded artifacts.
- `results/<run-id>/run_manifest.json` — compact `remote_artifacts` summary
  pointing at the manifest file plus aggregate counts.

Legacy runs may still contain verbose `results/<run-id>/progress.jsonl`.

Example manifest summary:

```json
"remote_artifacts": {
  "backend": "b2-s3",
  "bucket": "alex-rl-artifacts",
  "endpoint": "https://s3.us-west-004.backblazeb2.com",
  "prefix": "prod/experiments/study/condition/20260718T120000Z-deadbeef",
  "base_uri": "s3://alex-rl-artifacts/prod/experiments/study/condition/20260718T120000Z-deadbeef/",
  "status": "completed",
  "file_count": 42,
  "total_bytes": 987654321,
  "manifest_file": "remote_artifacts.json"
}
```

Upload failures do not fail the scientific run. The manifest records
`status: "failed"` and an error message instead.

## CLI behavior

By default, upload runs automatically when all required B2 variables are set.

```bash
uv run rl-harness experiments.study.condition.experiment

# Force upload (errors if B2 is not configured)
uv run rl-harness experiments.study.condition.experiment --upload-artifacts

# Skip upload even when B2 is configured
uv run rl-harness experiments.study.condition.experiment --no-upload-artifacts
```

For RLlib the CLI policy applies to incremental and final uploads. A direct
`save_algorithm_checkpoint(..., upload=True)` or `upload=False` overrides the
policy for that save.

## Recovering an interrupted JAX run

Pass `--upload-artifacts` to publish each completed `run_jax` checkpoint
during training. This sets `context.upload_artifacts=True`, as does
`--smoke --publish-smoke`. Credentials alone enable only the final upload
for ordinary JAX runs. Use a unique run ID for each attempt.

One worker uploads the saved files while training continues. The next
checkpoint waits for the previous transfer. Each actual step gets one
directory, even when it crosses several thresholds. The worker uploads
`metadata.json` last, after `state.bin` and any `model.bin`. The CLI's final
upload retries failed transfers and includes files with matching remote
sizes and SHA-256 metadata in both manifests without resending them.

After an interruption, select a step with a published `metadata.json` under
the old run prefix. Supply its full directory key within the configured
bucket, including any `B2_PREFIX`, and a fresh local path outside the new
run's artifact tree.

```python
from pathlib import Path
from harness.storage.b2 import download_jax_checkpoint

checkpoint = download_jax_checkpoint(
    "prod/experiments/study/condition/old-run/checkpoints/step_000000032768",
    Path("artifacts/recovered/old-run/step_000000032768"),
)
```

The helper verifies the metadata's SHA-256 object header, step and declared
payload checksums before publishing the local directory. It works before
the final run manifests exist. Retry a failed download at the same path or
choose an earlier complete step. Pass the returned path to `--resume-from`
with the original seed and recipe settings. The new budget is absolute.

## Downloading a checkpoint later

Use any S3 client pointed at the same endpoint and credentials:

```bash
export AWS_ACCESS_KEY_ID="$B2_APPLICATION_KEY_ID"
export AWS_SECRET_ACCESS_KEY="$B2_APPLICATION_KEY"
aws s3 cp \
  --endpoint-url "$B2_ENDPOINT" \
  "s3://alex-rl-artifacts/prod/experiments/.../checkpoints/module_state_final.pt" \
  ./module_state_final.pt
```

Or read `remote_artifacts.json` from the tracked results folder and copy the
`uri` field for the file you need.

## Lifecycle and cost notes

- B2 charges for stored bytes and download bandwidth; uploads are free.
- Consider a bucket lifecycle rule to expire old smoke-test prefixes if you
  upload `--smoke` runs during development.
- Git still tracks only compact `results/`; `artifacts/` remains ignored locally
  even after upload.
