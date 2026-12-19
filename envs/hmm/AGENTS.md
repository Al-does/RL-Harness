# `envs/hmm/` — stable generic finite-HMM machinery

This package is shared infrastructure. It owns validated HMM data, exact
belief updates, simulation, history, observations, diagnostics, and the
Gymnasium lifecycle. Domain and experiment semantics do not belong here.

## Gymnasium and RLlib extension path

- For a new action/reward objective, add one file under
  `envs/<domain>/tasks/<task_name>.py`.
- Keep action interpretation, controlled dynamics, reward calculation, and
  task-local state together in that file.
- Reuse an existing domain model factory. If genuinely new probability data is
  required, add a domain model factory rather than changing `HMMModel`.
- Select the model and task from the experiment using primitive import-path
  configuration; do not add a registry.
- The normal change should touch the task, its tests, and the experiment
  recipe—not `envs/hmm/`.

```python
class MyTask:
    requires_belief = False

    def __init__(self, *, model, ...):
        self.action_space = ...
        self.action_observation_space = ...

    def reset(self) -> None: ...

    def resolve_action(self, action, state, model) -> ActionDecision:
        return ActionDecision(
            requested_action=...,
            executed_action=...,
            transition_matrix=...,
        )

    def reward(self, event, decision) -> tuple[float, dict[str, float]]: ...

    def encode_action(self, executed_action) -> np.ndarray: ...
```

## Protect the generic boundary

- Do not add task-name branches, modes, one-off config fields, domain rewards,
  domain transition rules, or experiment assumptions to `HMMEnv`.
- Do not change generic behavior merely to make one experiment shorter.
- Keep RLlib config values primitive and serializable; tasks are loaded via
  `package.module:Class`.
- Read `docs/env_architecture.md` before changing this package.

## Pure-JAX path

`jax_env.py` supports discrete edge emissions, a single visible token,
delay 0/1 and fixed episode length. Keep JAX imports local to JAX modules.
Use `JaxHMMEnv.from_model(model, episode_length=128, reward_fn=score, delay=1)`
for passive token guessing. The pure `score(action, raw_token_before)` sees
the pending token. Reset takes a neutral edge. Delay one hides its token
behind an all-zero observation and reveals it after the first action.
Delay zero always exposes the newest token.

For control, bind an `HMMModel` and `EdgeTask` directly. A recipe can supply
its own probabilities and task state. This example stores a previous guess
and scores it on the next decision.

```python
import jax.numpy as jnp
import numpy as np
from envs.hmm import HMMModel
from envs.hmm.jax_env import EdgeTask, JaxControlledHMMEnv

# Joint probability of token and destination for each source.
edges = np.array([[[0.6, 0.1], [0.0, 0.3]], [[0.1, 0.2], [0.2, 0.5]]])
model = HMMModel(
    initial_distribution=[0.5, 0.5],
    transition_matrix=edges.sum(axis=0),
    emission_matrix=edges.sum(axis=2).T,
    edge_transition_matrices=edges,
)

def score(event, previous):
    return previous == event.state_after, event.executed_action

task = EdgeTask(
    num_actions=2,
    kernels=np.stack([edges, edges[:, :, ::-1]]),
    reset=lambda key: jnp.int32(-1),
    reward=score,
    action_features=np.eye(2),
)
env = JaxControlledHMMEnv(model, task, episode_length=128)
```

Each table row indexed by action and source must sum to one over token
and destination. The simulator validates static tables before compilation.
Alternatively supply a pure `kernels(executed_action)` function returning
a normalized JAX array of shape (tokens, states, states). Use
`resolve_action(requested_action, task_state)` to remap actions before
kernel selection. Task callbacks receive a zero-based step, requested and
executed actions, and the raw tokens and latent states before and after
the edge. Return a scalar reward and a task pytree matching reset.
Only the visible token and optional executed-action features enter `obs`.
Enable `track_belief=True` for the exact decision-time posterior in
`state.belief`. With delay one, `pending_posterior` includes the hidden
token and is privileged simulator state.

`envs.wing.jax_env.make_wing_env` binds one to three independent factors
with precomputed joint kernels. Choose `strength`, `reward_state` and
`rewarded_factors` separately. For a local variant use
`dataclasses.replace(wing_task(model), kernels=my_table)` or replace
`reward` and `reset`. The neutral reset always uses the model kernel.
Check changes with `uv run --extra jax pytest -q envs/hmm/tests envs/wing/tests`.

Bug fixes belong at the layer where the defect actually lives. Fix generic HMM
code when its contract or implementation is wrong, even if one experiment
revealed the bug. Promote a new generic capability only when it is
domain-independent, has a clear contract, and is covered by generic tests.
