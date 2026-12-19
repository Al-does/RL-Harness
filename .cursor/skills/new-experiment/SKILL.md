---
name: new-experiment
description: Plans, implements, smoke-tests, and runs a new experiment in a personal experiment repo against the shared rl-harness library. Use when adding an experiment recipe, a new study or condition, experiment-specific analysis, or reusable functionality discovered while executing an experiment.
---

# New experiment

Use this workflow when creating or running an experiment. The experiment repo is
the composition root; do not make the shared library know about named studies.
See `docs/multi_repo.md`.

## 1. Read and inspect before coding

Read, in order:

1. Library `AGENTS.md` and `docs/multi_repo.md`
2. `docs/generic_harness_overview.md`
3. Experiment-repo `experiments/AGENTS.md`
4. The `AGENTS.md` for every generic package you may change
5. `docs/checkpoint_strategy.md` if training state or longitudinal analysis matters

Then:

- inspect `git status` and preserve existing changes;
- inspect one structurally similar experiment, but do not copy its domain
  assumptions;
- search existing JAX, harness, environment, model, loss, and
  analysis components before inventing another abstraction;
- identify the smallest smoke test that exercises the real extension points.

## 2. Specify the scientific recipe first

Before implementation, write down:

- hypothesis and primary comparison;
- environment, observation/action semantics, and reward;
- algorithm, model, Learner, and objectives;
- controls and baselines;
- seed policy and independent evaluation streams;
- training budget and stopping metric;
- success/failure metrics and analysis;
- required checkpoints and compact outputs;
- smoke budget;
- intended hardware and whether artifacts must survive a remote box.

Ask the user when one of these choices is material and unspecified. Do not hide
scientific decisions behind defaults merely to make the code run.

## 3. Decide where each piece belongs

Use this priority order:

1. Configure an existing framework or repository component.
2. If a reusable underlying concept is missing, add it to its generic package.
3. Keep the small task adapter in the environment domain or experiment family.
4. Keep one-off behavior in the experiment. Promote it only after reuse reveals
   a stable abstraction.

Ownership (two repos — never mix them in one commit):

| Concern | Repository | Location |
|---|---|---|
| Complete recipe, budget, seed policy, condition-specific classes/adapters | personal experiment repo | `experiments/` |
| JAX simulation, Gymnasium adapters, validated env config, domain solvers/targets | `rl-harness` | `envs/` |
| Reusable model, encoder, head, collector or learner update | `rl-harness` | `learners/` |
| Reusable JAX objective or auxiliary head | `rl-harness` | `losses/` |
| Generic checkpoint, rollout, probe, metric, aggregation, plotting operation | `rl-harness` | `analysis/` |
| Runtime context, artifacts, hardware, device preflight, generic runners, CLI | `rl-harness` | `harness/` |
| Remote execution and infrastructure | `rl-harness` | `devops/` |

Dependencies point from the experiment repo into `rl-harness`, never backward.
A change that touches both trees needs **two commits** (one per repo) and,
for library work, a PR to `Al-does/RL-Harness`.

### Escalate changes into the shared library

The default edit scope for this skill is the personal experiment repo's
`experiments/` tree. Before changing the sibling `rl-harness` library
(`envs/`, `learners/`, `losses/`, `analysis/`, `harness/`, `tests/`, `docs/`,
or `devops/`), stop and flag the user down.
Explain:

- the exact folder and files that would change;
- why configuration or an experiment-local adapter is insufficient;
- why the proposed behavior is genuinely reusable;
- which generic contracts and tests the change could affect.

Wait for explicit approval before crossing the boundary. A `harness/` change is
the highest escalation because it affects runtime behavior for every
experiment. Never modify `harness/` merely to make one recipe convenient; call
out the architectural impact and obtain explicit confirmation first.

## 4. Create the experiment leaf

Use a valid importable package:

```text
experiments/<study_name>/
  __init__.py
  shared.py                 # only stable family-level repetition
  <condition_name>/
    __init__.py
    experiment.py           # exactly one
    analyze.py              # optional local workflow
    findings.md             # optional durable interpretation
    results/                # generated compact outputs
    artifacts/              # generated, ignored
```

Every runnable leaf exposes:

```python
def run(context):
    ...
```

`experiment.py` owns the complete scientific recipe: fresh configuration,
environment, model/Learner composition, objectives, hyperparameters, budget,
seed policy, stopping condition, and analysis wiring.

Do not create a registry, Blueprint replacement, phase schema, or parallel
configuration hierarchy. `shared.py` may remove repetition but must not become
a hidden arm registry or mutable global recipe.

## 5. Use `RunContext` correctly

`RunContext` is immutable operational input:

- `experiment_dir`
- `results_dir`
- `artifacts_dir`
- `seed` (default `42`)
- `run_id`
- `smoke`
- `resume_from`
- `hardware`

Do not add scientific hyperparameters to it. Put scientific choices in
`experiment.py`.

Use `context.seed` directly. Never write `context.seed or 42`: seed `0` is
valid. If `None` is unsupported, reject it explicitly.

## 6. Compose JAX training in `run(context)`

Start with the JAX contracts in `envs/AGENTS.md`, `learners/AGENTS.md`
and `harness/AGENTS.md`. Choose the simulator, model, objective and budget
in the recipe. Pass the resulting learner's `init`, `update` and
`env_steps_per_update` to `harness.jax_runner.run_jax`. Carry explicit keys
and fixed-shape arrays through the compiled rollout and update. Keep host
IO outside the update. Record compatibility-sensitive settings in metadata
and select the checkpoint steps and model snapshot the analysis requires.

For a historical run, use the recorded pair of revisions or matching
`legacy-rllib` tags with their lockfile and instructions.

## 7. Results, artifacts, and checkpoints

Write:

- compact JSON/CSV summaries, findings, tables, and figures to
  `context.results_dir`;
- JAX state and model snapshots, raw rollouts, event files, and
  large logs to `context.artifacts_dir`.

Use `RunArtifacts` for standard paths and records. For JAX, check initial,
intermediate and final checkpoints and test resume with the same seed and
recipe metadata. Use `harness.jax_checkpoints` for recovery and model reads.

See `docs/checkpoint_strategy.md` for longitudinal analysis. Choose
absolute environment-step thresholds in the recipe. Use the actual steps
recorded in each checkpoint for plots.

Remote artifacts are ephemeral. A self-destructing run must produce every
required compact result before teardown.

## 8. Analysis boundaries

Generic analysis receives callables/adapters for:

- representation extraction;
- target extraction from public environment `info` or accessors;
- action semantics;
- report-independent metrics.

Keep task labels, thresholds, state meanings, comparisons, and figure
composition in the experiment. Never read private environment fields such as
`_s`, `_filter`, or `_obs_token`.

Compute probe activations on demand. Do not add them to training rollout or
replay storage unless exact training-time activations are scientifically
required.

## 9. Verify before a real run

At minimum:

1. Import the experiment normally (from the experiment repo).
2. Verify initialization, update shapes and finite metrics.
3. Assert seed/resource/smoke settings.
4. If you changed `rl-harness`, run focused library tests with inline fixtures.
5. Run one real smoke path through the actual extension point.
6. If you changed `rl-harness`, also run the library fast suite.

Typical commands (note the cwd):

```bash
# Experiment smoke — from the personal experiment repo
cd /path/to/rl-experiments   # or your fork
uv run --locked rl-harness experiments.<study>.<condition>.experiment \
  --runtime jax --smoke --hardware-profile cpu --no-upload-artifacts

# Library gate — only when rl-harness changed; from the library checkout
cd /path/to/rl-harness
uv run --locked pytest -q -m "not slow"
```

Do not launch a full research run as a test.

For remote GPUs, read `.cursor/skills/vast-provisioning/SKILL.md` in the
library checkout. The Vast `--run` command executes inside the activated,
pre-synced `.venv` on the box; do **not** prefix that remote command with
`uv run` (local Mac provisioning still uses `uv run --group devops ...`).

Check the final run manifest, step count, checkpoint metadata and compact
results. For remote work verify publication, durability and teardown.

## Common gotchas

- Do not import a named experiment or environment from `harness/`.
- Do not put a trainer, result path, algorithm, phase, or gate in `envs/`.
- Do not add arbitrary scientific CLI flags; edit or create a recipe.
- Do not create every model × head × loss × algorithm combination in
  `learners/`; keep one-off leaf compositions in `experiment.py`.
- Keep forward/loss hot paths on-device: no `.cpu()`, `.numpy()`, or `.item()`.
  Offline analysis and checkpoint serialization may transfer to CPU.
- Domain target extraction does not belong in a generic loss.
- Generic tests use inline fixtures. Named experiment execution belongs in
  experiment smoke/integration tests.
- Pass a full JAX checkpoint directory to `--resume-from` and write the
  continuation to a new run directory.
- Full checkpoints and raw rollouts never belong under tracked `results/`.
- A remote self-destruct discards ignored artifacts; analyze before teardown.
- Avoid `sys.path` mutation. Install/import the project normally.
- Repository paths may contain spaces; quote paths in shell commands.
