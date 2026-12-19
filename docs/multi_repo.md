# Multi-repo workflow

## Entry point

Colleagues start at
[`rl-experiments`](https://github.com/Al-does/rl-experiments):

1. **Fork** it (keeps the name `rl-experiments` — no rename).
2. Clone their fork.
3. Run `./scripts/bootstrap_local.sh` — clones
   [`rl-harness`](https://github.com/Al-does/RL-Harness) beside it if needed
   and editable-installs the library.
4. Replace the example study with their science.

The shared library is this repository (`rl-harness`). Personal science stays on
each researcher's fork of `rl-experiments`.

## Repos

| Repo | Role |
|---|---|
| [`rl-experiments`](https://github.com/Al-does/rl-experiments) | **Headline entry point** — fork this |
| [`RL-Harness`](https://github.com/Al-does/RL-Harness) | Shared library — PRs for reusable code |
| Personal forks / repos (e.g. `rl-experiments`) | Ongoing science histories |

## Default local layout

```text
parent/
  rl-harness/        # shared library (cloned by bootstrap if missing)
  rl-experiments/    # your fork
```

Experiment repos declare an editable path dependency:

```toml
[tool.uv.sources]
rl-harness = { path = "../rl-harness", editable = true }
```

## Choosing a harness revision

Use `main` or a feature branch for development. For a repeatable run, pin
both repositories. The editable dependency loads the sibling checkout, so
`uv.lock` alone cannot select a harness commit. Run manifests record both
commits, dirty flags and the installed library version. Commit local changes
before recording a run you intend to reproduce.

Use a separate pair of sibling checkouts for historical studies. Select
the exact recorded revisions when available. The last combined JAX and
RLlib stack is tagged `legacy-rllib` in the library, starter and research
repos. From a clean research checkout with the historical dependency group:

```bash
git fetch origin tag legacy-rllib
git -C ../rl-harness fetch origin tag legacy-rllib
git switch --detach legacy-rllib
git -C ../rl-harness switch --detach legacy-rllib
uv sync --locked --group legacy
uv run --locked --group legacy rl-harness MODULE --runtime legacy --smoke --hardware cpu --no-upload-artifacts
```

Replace `MODULE` with a historical recipe. For other checkouts follow
the installation instructions at the selected experiment revision. For
remote reproduction use its launcher and pass the library commit from
`git -C ../rl-harness rev-parse 'legacy-rllib^{commit}'` to `--library-commit`.

## Releases

Commit freely between releases. During 0.x, bump the minor version for a
new runtime or breaking API change and the patch version for compatible
fixes. Update the package version in `pyproject.toml` and run `uv lock` in
the harness and each adopting experiment repo. Once the release revision
lands on `main`, create an annotated `vX.Y.Z` tag on that commit. Keep
published tags fixed so prior studies retain their reference point.

## Who commits where

| Change | Repository | Action |
|---|---|---|
| `experiment.py`, findings, compact results | your fork of `rl-experiments` | push to your fork (not a science PR upstream) |
| `harness/`, `learners/`, `losses/`, `envs/`, `analysis/`, `devops/` | `rl-harness` | branch + PR |
| Improvements to the starter itself | upstream `rl-experiments` | optional small PR |

A change that touches library + science requires **two commits** (one per repo).

## Why fork (not rename / not “Use this template”)

- Fork keeps the folder and repo name `rl-experiments` for everyone.
- No “clone then rename my-jane-experiments” step.
- Science stays on the researcher’s GitHub account; library contributions still
  go to `rl-harness` via normal PRs.

## vast.ai

Run provisioning from your fork: its `origin` supplies the experiment clone URL.
Use `--experiment-repo PATH` to select a checkout, or override the URL with
`--experiment-repo-url URL` (and supply `--branch` outside a checkout).
Vast publishes to the launch branch or `--results-branch`, unlike RunPod Pods'
default `results` branch.

Boxes clone the experiment fork (results push target) and this library as
siblings, then `uv sync` in the experiment repo. Point provisioning at *your*
fork’s URL. See `devops/vast/README.md`.
