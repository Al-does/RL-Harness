# Repository architecture

This repository is the shared **rl-harness** library. Personal experiment
recipes live in separate researcher repos (forks of
`rl-experiments`) that editable-depend on a sibling checkout of this
library. Read `docs/generic_harness_refactor.md` before making structural
changes, and `docs/multi_repo.md` for the two-repo workflow.

## Ownership

- `harness/`: execution mechanics, runtime context, artifacts, hardware, and
  thin CLIs. It must not know any named experiment or environment.
- `learners/`: reusable models, collectors and algorithm updates.
- `losses/`: reusable objective primitives and cooperative Learner extensions.
- `analysis/`: reusable checkpoint, rollout, probe, metric, and plotting tools.
- `envs/`: reusable JAX simulators, Gymnasium adapters and domain logic.
- `devops/`: infrastructure and remote execution mechanics.

Dependencies flow from experiment repos into this library, never the reverse.
Do not add an `experiments/` package here.

## Experiment contract

Every runnable experiment leaf (in a personal experiment repo) has exactly one
`experiment.py` and exposes:

```python
def run(context):
    ...
```

The experiment file owns all scientific choices: algorithm, environment
config, model, Learner, losses, hyperparameters, budget, seed policy, search
space, and analysis wiring.

Do not recreate `Blueprint`, arm registries, phase schemas, or a parallel
configuration hierarchy. Compose fresh callables in the recipe. For legacy
RLlib runs, build fresh `AlgorithmConfig` objects directly.

The default runtime seed is `42`. Runtime seed, smoke, resume, and hardware
controls may come from the CLI and must be recorded. Avoid arbitrary CLI
overrides for scientific hyperparameters; edit or create an experiment recipe.

## Choosing where new code belongs

Use this order:

1. Configure an existing harness, model, loss, environment,
   or analysis component.
2. Implement a missing reusable underlying concept in this library (PR here).
3. Keep only the small task adapter in the researcher's experiment repo.
4. Keep truly idiosyncratic code in the experiment repo and promote it after
   reuse demonstrates a stable abstraction.

Prefer ordinary Python, validated component configs and pure functions.
For legacy recipes use `nn.Module` composition, callbacks and documented
RLlib extension points. Use mixins only for cooperative framework hooks.

## JAX runtime

Optimize for the time from a new recipe to its first checked result and for
the total time of a multi-seed study. Preserve historical scientific behavior
through the recorded pair of revisions and lockfile. Drive new abstractions
from an actual experiment that needs them.

Choose the nearest contract before extending the library:

- [Environment state and transitions](envs/AGENTS.md) and
  [collection, model memory and updates](learners/AGENTS.md)
- [Objectives, masks and training-only heads](losses/AGENTS.md)
- [Runtime, checkpointing and recovery](harness/AGENTS.md) and
  [offline probes](analysis/AGENTS.md)

### Implementation

- Default to JAX for new recipes and library development. Use `--runtime jax`
  to preflight CPU or CUDA before recipe import even in mixed environments.
  Keep Ray and Torch out of JAX import paths. With both installed, omitting
  the flag preserves legacy startup. Run `uv sync --locked` to remove extras.
- Use explicit keys and array state. Batch environments and compile the
  rollout and update together. Keep host IO and metric conversion outside
  the compiled computation.
- Prototype novel tasks in the experiment repo. Promote proven environments
  and reusable components with domain tests. Established benchmarks can
  start in this library.

## Runtime and artifacts

- Use Ray/RLlib/Tune lifecycle tools only for legacy recipes (`legacy` extra).
- Research gates and phase ordering are never harness requirements.
- Compact findings live in the experiment repo under `results/`.
- Put checkpoints, `.pt` files, Tune trial trees, raw rollouts, and large logs
  under ignored `artifacts/` in the experiment repo.
- Ephemeral GPU machines upload ignored artifact trees to Backblaze B2 before
  teardown when `B2_*` credentials are configured. They must also produce
  required compact results before teardown.
- For legacy runs use public RLlib checkpoint APIs and avoid private component
  attributes.
- Run manifests record both Git commits and the installed library version.
  For reproduction, use the recorded revisions and the experiment lockfile.
  See `docs/multi_repo.md` for release tags.

## Analysis

Generic analysis accepts adapters for model representations and task targets.
It must not inspect private environment fields or assume MESS3 beliefs,
tokens, state counts, or result paths.

Compute probe activations on demand. Do not add them to replay or rollout
storage unless the experiment explicitly requires exact training-time data.

## Performance and tests

- Measure cold wall time and steady-state training on matched devices, shapes,
  seeds and actual steps. Include analysis and durable storage when reporting
  time to a finished study. Inspect `jax_timing` in the manifest for first
  chunk, subsequent chunks and checkpoint costs. Synchronize at timing
  boundaries and check the outputs against the same workload.

- Keep forward, loss, and other hot-path operations on-device. Do not add
  `.cpu()`, `.numpy()`, or scalar synchronization to training paths.
- Generic tests use inline fixtures rather than named experiments.
- Put suites that require RLlib in `tests/legacy/`. Keep shared behavior
  in the base suite so a clean JAX install exercises it too.
- Environment tests cover environment/domain behavior.
- Experiment smoke tests live in the researcher's experiment repo.
- Extend the existing suite for a specific uncovered failure. Start a new test
  file only for a distinct responsibility. Exercise changed extension points
  in isolation and in one integration path for the relevant runtime.

## Cursor Cloud specific instructions

Cloud agent VMs are CPU-only Ubuntu machines. Use them for code changes, fast
tests, and smoke runs. Full GPU training belongs on Vast via `devops/vast/`, on
on-demand Community Cloud RunPod Pods via `devops/runpod/pods/`, or on
queue-based RunPod Serverless via `devops/serverless/`. Serverless workers are
ephemeral and do not support SSH; use worker logs and job progress/output.
Use RunPod Pods interactive mode for shells and profiling. Read the matching
`runpod-provisioning`, `runpod-serverless`, or `runpod-flash` skill before
operating a backend, and `docs/runpod_execution.md` for the shared execution model
(preflight, durability, publication, and Serverless→Pods fallback).
After submitting any paid remote job, the agent remains responsible for it:
monitor status and logs through verified durable success and cleanup or a
diagnosed terminal failure. If monitoring is interrupted, use the backend's
recovery/status command before ending the task; never silently hand off a
nonterminal job.

Setup, standard commands, and architecture are documented in `README.md`.
Notes below are only the non-obvious gotchas for this environment.

- Dependencies are managed by `uv` (see `README.md`). The startup update
  script runs `uv sync --locked` (also configured in
  `.cursor/environment.json`). Run everything through `uv run ...` or activate
  `.venv` first; `uv` provisions the locked interpreter and dependencies into
  `.venv`. Flash workers use the supported Python 3.12 managed runtime.
- No linter is configured. `pytest` is the automated gate. The fast suite
  (`uv run --locked pytest -q -m "not slow"`) is the library gate. Named experiment
  recipes and their tests live in personal experiment repos.
- This is a batch CLI harness, not a service: there is no web server, DB, or
  daemon to start. "Running the app" means invoking a leaf experiment via
  `rl-harness` from an experiment repo that depends on this library.
- For RLlib/Tune recipes, Ray is started in-process by the harness and shut
  down at the end; no external Ray cluster is needed and CPU is fine for
  `--smoke`.
- Local smoke runs write under the experiment leaf's ignored
  `.smoke/<run-id>/{results,artifacts}/`.

### Verify changes

Run these before opening a PR to this library:

```bash
# Fast unit, architecture, and integration tests.
uv run --locked pytest -q -m "not slow"

# Check base-install collection and execution when changing runtime dependencies.
uv run --isolated --locked --no-dev --with pytest pytest -q -m "not slow"

# Legacy tests can import Ray before the CLI sets this flag. Keep Tune
# workers on the driver's locked interpreter, including the legacy extra.
RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run --locked --extra legacy pytest -q -m "not slow"
```

If you also changed a personal experiment recipe, smoke it from that repo:

```bash
cd ../rl-experiments
uv run --locked rl-harness \
  experiments.example_study.smoke.experiment \
  --runtime jax --smoke --hardware cpu --no-upload-artifacts
```

### Environment variables and secrets

Cloud agents do **not** read secrets from your laptop's shell or from `.env`
files in the repo. Values you add in **Cursor Dashboard → Cloud Agents →
Secrets** are injected into the cloud VM as normal environment variables when
an agent starts (and during the `install` step in `.cursor/environment.json`).

If you already created `GH_TOKEN`, `VAST_API_KEY`, `RUNPOD_API_KEY`, or similar
entries there, the agent sees them the same way as `echo $GH_TOKEN` in a local
terminal — no extra wiring in this repository is required.

Cursor supports three secret types on the dashboard:

- **Environment Variable** — visible to the agent in chat and tool output; use
  for non-sensitive config (public URLs, feature flags).
- **Runtime Secret** — still exported as an env var, but redacted as
  `[REDACTED]` in transcripts, commits, and most agent-visible output; use for
  API keys and tokens.
- **Build Secret** — only available during Docker image build (for private
  package registries); not passed to the running agent.

Secrets can be workspace-wide or scoped to a specific saved environment. If an
agent cannot see a variable you expect, confirm you are on the same Cursor
account/team, that the secret name matches exactly, and restart the agent after
adding it.

For this repo, dashboard secrets are **optional** for most tasks. Add them only
when an agent session needs to:

- `GH_TOKEN` — clone/push experiment results from Vast, RunPod Pods, or
  Serverless.
- `VAST_API_KEY` — rent remote GPU boxes from a cloud agent session.
- `RUNPOD_API_KEY` — create, inspect, bill, and terminate RunPod Pods or
  Serverless endpoints.

Typical code changes and `pytest` runs do not need these secrets.
