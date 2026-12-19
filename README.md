# RL Harness

Shared reinforcement learning library for reproducible experiment composition.

Vast resolves the experiment clone URL from your fork's `origin` when launched
inside your experiment checkout (or with `--experiment-repo PATH`). Override it
with `--experiment-repo-url URL`; outside a checkout also specify `--branch`.
It preflights both clone refs before searching offers, including on `--dry-run`.
Vast publishes results to the launch branch (or `--results-branch`), unlike
RunPod Pods' default `results` branch.

- Rapid, reviewable contribution from coding agents (package-level `AGENTS.md`
  files keep generic code generic).
- Provenance for every run (experiment-repo commit, library commit, seed,
  hardware, lockfile).
- Optional vast.ai tooling for cheap parallel GPU runs.

Personal experiment recipes do **not** live here. **Entry point for
researchers:** fork
[`rl-experiments`](https://github.com/Al-does/rl-experiments), clone your fork,
run `./scripts/bootstrap_local.sh` (clones this library beside it). See
[docs/multi_repo.md](docs/multi_repo.md).

## Setup (library development)

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```bash
uv sync --locked
uv run --locked pytest -q -m "not slow"
```

Development uses JAX, Optax and pytest. Use `uv sync --locked --no-dev` to
omit pytest or add `--extra jax-cuda` on a CUDA 13 host.

Plain `uv run` can retain packages from a previous install. Use an exact
sync when switching environments, or `uv run --isolated --locked` for a
clean invocation.

## Run an experiment

From your personal experiment repo (after `uv sync` there):

```bash
uv run --locked rl-harness \
  experiments.example_study.smoke.experiment \
  --runtime jax --smoke --hardware cpu --no-upload-artifacts
```

The CLI imports a dotted module path; the experiment package must be installed
in that environment (the personal repo packages `experiments*`).

The CLI preflights JAX on the requested device before importing the recipe.
The explicit `--runtime jax` flag is optional.

Runtime-only options include `--seed`, `--smoke`, `--resume-from`,
`--hardware-profile`, and output-directory overrides. Scientific
hyperparameters live in the recipe.

Ordinary runs write compact records under the experiment leaf's
`results/<run-id>/` and large data under ignored `artifacts/<run-id>/`.
Local smoke runs use `.smoke/<run-id>/{results,artifacts}/`.
Optional Backblaze B2 upload can mirror `artifacts/` and record URIs in
`results/`; see [docs/artifact_storage.md](docs/artifact_storage.md).

## Architecture

- `harness/` — runtime context, device preflight, compiled update chunks,
  metrics, recoverable checkpoints, provenance and the CLI.
- `learners/jax/` — streaming and whole-episode collectors, MLP, GRU and
  transformer policies, PPO and discrete SAC with Optax.
- `losses/jax/` — categorical policies, PPO and SAC objectives and masked auxiliary losses.
- `analysis/` — generic checkpoint, rollout, probe, metric, and plot tools.
- `envs/` — pure JAX simulators, Gymnasium adapters and domain logic.
- `devops/` — remote execution and infrastructure mechanics.

Dependencies point from experiment repos into this library. Generic packages
never import named experiments.

Compose the environment, model and learner in the experiment. Both `make_ppo`
and `make_sac` expose `init`, `update` and `env_steps_per_update` for the
[host loop](harness/AGENTS.md#jax-lifecycle). Other algorithms can supply
those directly. For mixed episode lengths, use streaming PPO or opt in to
streaming [discrete SAC](learners/AGENTS.md#discrete-sac). The
[critic-free GRU](learners/AGENTS.md#full-episode-gru-and-critic-free-updates)
and default SAC collector use complete, synchronized
episodes. See the [model contract](learners/AGENTS.md) and
[environment contract](envs/AGENTS.md) for extension points.

## Historical runs

For Ray, RLlib, Tune and PyTorch recipes, use the recorded revisions or
the matching `legacy-rllib` tags in [separate checkouts](docs/multi_repo.md#choosing-a-harness-revision).
The [archived guide](https://github.com/Al-does/RL-Harness/blob/legacy-rllib/README.md#legacy-rllib-recipes)
covers historical learners, setup and tests.

## Analysis

For belief-geometry analysis, start with the [workflow and tool guide](analysis/README.md).
The [belief-geometry skill](.devin/skills/belief-geometry/SKILL.md) is a terse agent
entry point. Detailed metric conventions remain in the
[probe package guide](analysis/probes/README.md).

## Contribute a reusable change

```bash
git checkout -b alex/my-change
# edit learners/, losses/, harness/, …
uv run --locked pytest -q -m "not slow"
git push -u origin HEAD
gh pr create
```

Idiosyncratic science stays in the experiment repo until reuse proves an
abstraction worth promoting here.

## Included domains

Reusable finite-HMM mechanics and the Gymnasium environment live under
`envs/hmm/`. MESS3 supplies probability models and wrappers under `envs/mess3/`.
Concrete MESS3 study recipes belong in your experiment repo (a fork of
`rl-experiments`).

`envs/cassandra_machine/` implements Anthony Cassandra's canonical
four-component machine-maintenance POMDP with original observation symbols and
optional full-belief and component-marginal observations. See its package
README for the model semantics and source references.

`envs/rocksample/` implements configurable RockSample POMDP instances with
canonical evaluation layouts and held-out randomized training layouts.
