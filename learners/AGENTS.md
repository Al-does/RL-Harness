# `learners/` — reusable JAX learners, RLModules and PyTorch components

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

## Legacy RLlib layout

```
learners/
├── models/         RLModule subclasses (the neural nets RLlib calls).
├── components/     Reusable nn.Modules with no RLlib coupling (encoders, heads).
├── optimizer.py    Configurable torch optimizer factory + Learner mixin.
└── {algo}.py       Optional stable algorithm integrations when reuse warrants one.
```

Companion folder: **`losses/`** holds algorithm-agnostic Learner-side loss
mixins. See `losses/AGENTS.md` for their contract.

## The composition contract

The design goal for this folder is that **adding a new auxiliary head or
objective must not touch an unrelated base class or model**. An experiment
composes existing pieces in its own `experiment.py`:

```
experiment.py
  ├── model     : (BaseModel + HeadMixinA + HeadMixinB, model_config={...})
  ├── learner   : (BaseAlgoLearner + LossMixinA + LossMixinB, learner_config={...})
  └── AlgorithmConfig with namespaced hyperparameters
```

Rules that follow:

- Nothing in `learners/` may know MESS3-specific facts (alphabet size,
  observation layout, belief semantics, etc.). Dimensions and scientific
  choices come from experiment config; task adapters stay with their domain or
  experiment.
- No shared module-level constants leak experiment specifics
  (e.g. `AUX_LOGITS`, `N_AUX_CLASSES`). Each mixin owns its own namespaced
  strings.
- Loss math never lives in `learners/{algo}.py`. `learners/{algo}.py` contains
  only reusable algorithm integration or stable composed leaves.
- One-experiment leaf compositions belong in that experiment's
  `experiment.py`. Do not build every model × head × loss × algorithm
  combination in this package.

## RLModule side

Two kinds of building block:

- **`components/*`** — `nn.Module`s that own parameters (encoders, heads).
  Zero RLlib coupling; pure PyTorch. Reusable across models.
- **`models/*`** — `TorchRLModule` subclasses. A concrete model composes one
  encoder + head mixins. A base model provides ONLY policy + value heads.

### Head mixin contract

A head mixin (e.g. a `NextTokenAuxHead` for next-step classification):

1. Override `setup()`: call `super().setup()` FIRST, then build head parameters
   under an attribute name qualified by the mixin namespace
   (e.g. `self.next_token_aux_head`).
2. Override `_forward_train()`: call `super()._forward_train()` FIRST, then
   write outputs into the returned dict under a namespaced key
   (`out["next_token_aux/logits"] = ...`).
3. Read hyperparameters from `self.model_config` under a namespaced sub-dict:
   ```python
   cfg = self.model_config.get("next_token_aux", {})
   ```
4. Do NOT touch `_forward()` (rollout path) unless the head must run at
   inference. Aux heads typically only run in training.

Leaf model classes are the composition:

```python
class TransformerWithNextTokenAux(NextTokenAuxHead, TransformerBase):
    pass
```

`TransformerBase` should provide policy + value heads only. Aux heads are
added by mixin at the leaf, not baked in at the base.

Reusable compositions may live here when they have independent meaning.
Otherwise define the leaf in `experiment.py` so it remains importable to Ray
workers without creating a combinatorial shared API.

## Learner side

Reusable Learner leaves may live in `learners/{algo}.py` and read as:

```python
# learners/ppo.py
from losses.next_token import NextTokenAuxLossMixin
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner

class PPOWithNextTokenAux(NextTokenAuxLossMixin, PPOTorchLearner):
    pass
```

Mixins come BEFORE the base class. One-experiment combinations stay in
`experiment.py`. All loss-mixin contract details live in `losses/AGENTS.md`.

Primary objective replacements are algorithm integrations, not auxiliary loss
mixins. For example, PPO's implicit and fixed-quantile value options compose
`IQNValueMixin` or `QRValueMixin` with a compatible actor-critic model and
select the matching PPO Learner, while the recipe sets `vf_loss_coeff=0.0`.
Their pure quantile-Huber math remains in `losses/`; PPO target and metric
wiring live in `learners/ppo_iqn.py` and `learners/ppo_qr.py`. A full
IQN-DQN or QR-DQN would require its own Q module, target-network behavior, and
Learner integration rather than reusing these PPO leaves.

## Optimizer configuration

RLlib's default `TorchLearner` hardcodes `torch.optim.Adam`. To choose
another optimizer, compose `ConfigurableOptimizerMixin` from
`learners.optimizer` (exported as `learners.ConfigurableOptimizerMixin`) and
set namespaced keys on `learner_config_dict`:

```python
from learners import ConfigurableOptimizerMixin
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner

class ExperimentLearner(ConfigurableOptimizerMixin, PPOTorchLearner):
    pass

# ...
.learners(
    learner_class=ExperimentLearner,
    learner_config_dict={
        "optimizer/type": "adamw",  # adam | adamw | sgd | rmsprop | muon | class | factory
        "optimizer/kwargs": {"weight_decay": 0.01},
    },
)
.training(lr=3e-4, ...)
```

Notes:

- The mixin overrides `configure_optimizers_for_module` and does **not** call
  `super()` (calling it would register a second Adam). Put loss mixins first,
  then this mixin, then the algorithm Learner.
- Learning rate still comes from `.training(lr=...)` (fixed value or RLlib
  schedule) via `register_optimizer(..., lr_or_lr_schedule=config.lr)`.
- `optimizer/type="muon"` registers Muon for 2D weights and AdamW for non-2D
  params (biases, norms). Optional `optimizer/aux_kwargs` configures that AdamW
  group. `build_torch_optimizer(..., name_or_cls="muon")` only accepts 2D
  params; prefer the mixin for full modules.
- For other non-RLlib loops, call
  `build_torch_optimizer(params, name_or_cls=..., kwargs=...)`.
- Changing optimizer type mid-run can break checkpoint restore; keep the same
  optimizer family when resuming.

## Configuration flow

Two channels carry per-experiment hyperparameters:

- **Model side**: `RLModuleSpec(module_class=..., model_config={...})` becomes
  `self.model_config` inside every RLModule (including in mixins' `setup`).
- **Learner side**: `.training(learner_config_dict={...})` becomes
  `config.learner_config_dict` inside every Learner (including in loss mixins'
  `compute_loss_for_module`).

Both are plain dicts. Namespace each mixin's keys with a `<mixin>/<field>` or
sub-dict prefix so multiple mixins never collide:

```python
model_config = {
    "encoder": {"d_model": 96, "n_layers": 3, "n_heads": 4},
    "next_token_aux": {"num_classes": 3, "hidden": 128},
}
learner_config_dict = {
    "next_token_aux/lambda": 0.1,
    "reward_aux/lambda":     0.05,
}
```

The experiment writes these dictionaries directly into its fresh
`AlgorithmConfig`; there is no Blueprint schema.

## Component configuration

Typed dataclasses are useful when they validate one reusable component, such
as transformer dimensions. They are not a replacement experiment schema.

Expose broadly useful choices through component config when they naturally
belong to the component. For example, an MLP encoder may accept activation and
normalization choices. Do not add fields for one experiment's observation
meaning, result paths, or training phase.

## Representation access

Do not store probe activations in rollout or replay data by default. Analysis
loads a model and computes representations on demand. Initially, an experiment
supplies a small extraction callable using a model's natural API (for example,
`encode_step`). Do not add a generic named-representation protocol until
multiple incompatible models demonstrate the need.

## Verification expectations

Test reusable components with inline fixtures rather than named experiments.
When changing an RLlib extension point, cover the isolated composition and one
representative RLlib integration. Keep `Columns.EMBEDDINGS` and all forward
and loss tensors device-native and transient.
