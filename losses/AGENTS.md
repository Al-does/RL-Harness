# `losses/` — reusable JAX objectives and auxiliary heads

## Functional JAX losses

`losses.jax` supplies pure categorical policy math, masked PPO and
`AuxiliaryLoss` hooks. An experiment can select extra fields from a batched
step output for use only during training. For example, given a classifier
target aligned with the decision but revealed on the next row:

```python
from learners.jax import make_ppo
from losses.jax import linear_classifier

def target(rows):
    return rows.diagnostics, ~(rows.terminated | rows.truncated)

head = linear_classifier("predict", 0.1, feature_dim, num_classes, target)
ppo = make_ppo(env, model, config, auxiliary=(head,),
               diagnostics=lambda step: step.pending_label)
```

Targets and boolean masks align with action rows [batch, time]. Supply
finite inputs to the loss even on masked rows. For other objectives, pass
`AuxiliaryLoss(name, weight, init, predict, target, loss)`. Each active
namespace owns its parameters and returns one scalar loss per row for masked
reduction. Empty masks contribute zero. Zero-weight terms skip initialization
and evaluation. Heads share the model's sequence forward pass and can use
`jax.lax.stop_gradient` inside `predict` to isolate encoder gradients.
Test multiple heads, masks and zero-weight equivalence with inline fixtures.

For critic-free updates use `clipped_policy_loss` with discounted returns.
The likelihood ratio uses the sampling distribution. Pass separate
`entropy_log_probs` to measure entropy before uniform exploration.

`losses.jax.sac` computes exact categorical expectations. Use unscaled Q
values for `actor_loss` and `critic_targets`. Only `critic_loss` compares
network outputs with targets multiplied by `q_scale`. Shift successor values
after encoding the entire causal history. For streaming windows, supply
`successor_indices` and a per-transition `bootstrap` mask to `critic_targets`.
Include the pre-reset observation in the ending episode's history when
bootstrapping truncations. Use only action rows for regression and entropy.

Pass `auxiliary=(head,)` to `make_sac` to train a head and actor jointly on
replayed decisions. Targets receive `obs`, `action`, `reward`, `valid` and
`next_obs` aligned to each action, including the last observation before a
reset. Keep `final_obs` for whole episodes or every `next_obs` for streaming
when packing replay. Only decision rows count toward the loss. The actor
optimizer receives `(actor_params, aux_params)` with active heads. Include
head settings in the run metadata. Full checkpoints retain the heads and
optimizer slots while `state.params` remains the inference policy.
