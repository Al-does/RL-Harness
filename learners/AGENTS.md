# `learners/` — reusable JAX models, collectors and algorithms

## Functional JAX training

`learners.jax` contains pure models, collectors, returns, PPO and discrete SAC.
An experiment supplies a bound single-environment `reset(key)` and
`step(key, state, action)` returning the pre-reset observation. For example,
given a vector observation and discrete actions:

```python
import jax
from learners.jax import MLPActorCritic, PPOConfig, make_ppo

model = MLPActorCritic(obs_dim=8, num_actions=3)
config = PPOConfig(num_envs=32, num_steps=16, num_minibatches=4)
ppo = make_ppo(env, model, config)
state = ppo.init(jax.random.key(42))
state, metrics = ppo.update(state)
```

The update uses `jax.jit`. Pass `ppo.update` directly to `jax.lax.scan`
for chunks. See [JAX performance](jax/AGENTS.md) for timing and cache setup.

Each update reports its own counts. The host runner accumulates totals.
Divide `episode_return_sum` by `episodes` for a pooled mean. With no completions,
the per-update mean is zero. `state.params` holds the inference parameters.
Save the entire state for continuation.

Use `collection="episodes"` only for synchronized episodes that always end
exactly at `num_steps`. Choose `bootstrap_truncations=False` when time caps
are finite-horizon ends. Streaming resets individual rows and reconstructs
memory from `model.lookback` raw observations after every update. A model's
`step` and causal `sequence` must agree across resets, padding and updates.
Streaming models may supply `rebuild_memory(params, history, lengths)` to
replay right-aligned history in parallel. Only the last `lengths[i]` rows
belong to the current episode. The banded `TransformerActorCritic` retains
`n_layers * context_len` raw observations for this purpose.
See `jax/models.py` for the structural protocol. Keep privileged targets out
of both model inputs. See `losses/AGENTS.md` for auxiliary heads.

Keep collection, updates and objective math on device. Keep runtime and
domain imports outside these packages. Test with inline environments.

### Full-episode GRU and critic-free updates

`GRUActorCritic` uses unbounded history (`lookback=None`). Collect synchronized
complete episodes. Each minibatch replays them from zero memory with current
parameters and differentiates through the entire episode. For ordinary PPO,
keep the default scalar value head. For Monte Carlo policy gradients, omit the
head and select the critic-free objective explicitly.

```python
from learners.jax import GRUActorCritic, PPOConfig, make_ppo

model = GRUActorCritic(obs_dim=8, num_actions=3, hidden_size=64,
                       n_layers=2, with_value=False)
config = PPOConfig(num_envs=32, num_steps=env.episode_length,
                   collection="episodes", critic_free=True,
                   num_epochs=1, num_minibatches=1)
ppo = make_ppo(env, model, config)
```

`MLPActorCritic` and `TransformerActorCritic` also accept `with_value=False`.
Policy-only models return `ModelOutput.value=None` and omit value parameters.
Both termination and truncation end Monte Carlo reward-to-go. With
`normalize_advantages=True`, the full batch of valid returns is standardized
before shuffling episodes. GAE, bootstrapping and value settings are unused.
One full-batch step gives the REINFORCE gradient plus the selected entropy
bonus. Later minibatches use the clipped surrogate. Likelihood ratios include
the configured exploration mixture. Critic-free entropy is measured on the
tempered policy before mixing. Pass an explicit Optax optimizer to replace
the default gradient clipping and Adam chain.

For CPU probes, pass `model_snapshot=lambda state: state.params` to `run_jax`.
On the CPU backend, recover decision-time embeddings on demand.

```python
from harness.jax_checkpoints import load_model_snapshot
from learners.jax import evaluate_sequence

params = load_model_snapshot(path, model.init(jax.random.key(0)))
features = evaluate_sequence(model, params, obs, episode_ids).features
```

GRU features have shape [batch, time, hidden_size]. Widths above one use
LayerNorm. A single unit exposes its raw hidden state to preserve the signal.
Start each history at reset and change episode IDs at boundaries. Online
`model.step` returns the same features and updated batch-leading memory.

## Discrete SAC

Use `make_sac(env, actor, critic, config)` for synchronized complete episodes
that always end exactly at `num_steps`. For early endings, mixed episode
lengths or continuing tasks, opt in from the recipe with
`make_sac(env, actor, critic, config, collection="streaming")`. Record the
collection mode with the config in runner metadata.
Set `with_value=False` on shared models. Actor logits parameterize the policy
and each independent critic predicts one scaled Q per action. The actor lives
in `state.params`. Take a full runner checkpoint to resume with replay, both
critics, targets, optimizers, temperature and PRNG state.

`SACConfig` counts replay capacity and minibatches in rows. Each update
collects `num_envs` rows of `num_steps` real transitions, then runs
`gradient_steps` updates on `batch_size` rows sampled with replacement.
Set `target_entropy` in nats to learn
alpha from a positive initial value. Omit it for fixed alpha, including zero.
Keep the sampling distribution's temperature separate from this coefficient.
If replay memory dominates, pass paired pure `pack_replay` and `unpack_replay`
functions that round-trip the batch-leading `SACBatch` (episodes) or
`SACWindow` (streaming). Preserve the pre-reset observations and bootstrap
mask.

Each streaming row is a fixed window that can span multiple resets.
The actor and critics need bounded `lookback`. Replay stores a prefix of
raw observations covering the longer lookback, with episode IDs for both
prefix and decisions. Only decisions enter the losses. Unfinished episodes
continue across updates with actor memory rebuilt under the new weights.
`state.rollout` holds the live environments, history and partial returns,
and `state.learner` holds the SAC state including replay. Use `state.params`
for an actor snapshot in either mode.

Streaming always bootstraps live window cuts and stops on true termination.
Set `bootstrap_truncations=True` for time limits. This stores pre-reset
`next_obs` for each transition and, for models with memory, evaluates a
target sequence of up to twice the window length plus history. With the
default finite-horizon treatment, only the last successor needs storage
unless an active auxiliary objective needs per-decision targets.

Pass `auxiliary=(head,)` to train actor-side objectives on replayed decisions.
The actor and heads share one optimizer. The critics and temperature use
their own SAC losses. See `losses/AGENTS.md` for replay target fields.

## Component boundaries

Keep reusable model configuration and algorithm updates here. Put objective
math in `losses/jax/`. The experiment supplies dimensions, task-specific
target extraction and the combination of model, optimizer and objectives.

Compute probe activations on demand from a model snapshot. Keep training
rollouts and replay focused on the inputs needed for updates. Test model
and loss composition with small inline fixtures.
