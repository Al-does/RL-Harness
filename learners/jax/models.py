"""Batched policy inference and causal sequence evaluation with shared parameters."""

from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple, Protocol

import jax
import jax.numpy as jnp


class ModelOutput(NamedTuple):
    logits: jax.Array
    value: jax.Array
    features: Any = None  # Training-only head inputs. Never stored in the trajectory.


class ActorCritic(Protocol):
    """One parameter tree, two evaluation paths.

    Step consumes [B,...] observations and batch-leading memory leaves.
    Optional sequence consumes [B,L,...] observations and int32 [B,L] episode IDs
    (-1 for left padding). Return logits [...,A] and scalar values [...] for
    every input position. Mask earlier episodes and padding in causal models.

    For streaming, lookback is the number of *raw previous observations*
    sufficient to reconstruct step memory under new parameters. Include the
    full receptive field across layers. Full-episode models start fresh.
    """

    @property
    def lookback(self) -> int: ...

    def init(self, key: jax.Array) -> Any: ...

    def initial_memory(self, batch_size: int) -> Any: ...

    def step(
        self, params: Any, memory: Any, obs: jax.Array
    ) -> tuple[ModelOutput, Any]: ...


def select_rows(mask, yes, no):
    """Select batch-leading leaves of environment state or model memory."""

    def select(x, y):
        shape = mask.shape + (1,) * (x.ndim - mask.ndim)
        return jnp.where(mask.reshape(shape), x, y)

    return jax.tree.map(select, yes, no)


def evaluate_sequence(model: ActorCritic, params, obs, episode_id):
    """Use a parallel forward when provided, otherwise scan the step function."""
    sequence = getattr(model, "sequence", None)
    if sequence is not None:
        return sequence(params, obs, episode_id)

    empty = model.initial_memory(obs.shape[0])
    starts = jnp.concatenate(
        (
            jnp.ones_like(episode_id[:, :1], dtype=bool),
            episode_id[:, 1:] != episode_id[:, :-1],
        ),
        axis=1,
    )

    def advance(memory, inputs):
        row, reset = inputs

        memory = select_rows(reset, empty, memory)
        output, memory = model.step(params, memory, row)
        return memory, output

    _, outputs = jax.lax.scan(advance, empty, (obs.swapaxes(0, 1), starts.T))
    return jax.tree.map(lambda x: x.swapaxes(0, 1), outputs)


@dataclass(frozen=True)
class MLPActorCritic:
    """Shared tanh encoder with categorical policy and scalar value heads."""

    obs_dim: int
    num_actions: int
    hidden_sizes: tuple[int, ...] = (64, 64)
    lookback: ClassVar[int] = 0

    def __post_init__(self):
        if min(self.obs_dim, self.num_actions, *self.hidden_sizes) <= 0:
            raise ValueError("MLP dimensions must be positive")

    def init(self, key):
        def dense(layer_key, inputs, outputs, scale):
            weights = jax.nn.initializers.orthogonal(scale)(
                layer_key, (inputs, outputs), jnp.float32
            )
            return weights, jnp.zeros(outputs, jnp.float32)

        keys = jax.random.split(key, len(self.hidden_sizes) + 2)
        widths = (self.obs_dim, *self.hidden_sizes)
        return {
            "encoder": tuple(
                dense(keys[i], widths[i], width, 2**0.5)
                for i, width in enumerate(self.hidden_sizes)
            ),
            "policy": dense(keys[-2], widths[-1], self.num_actions, 0.01),
            "value": dense(keys[-1], widths[-1], 1, 1.0),
        }

    def initial_memory(self, batch_size):
        return ()

    def step(self, params, memory, obs):
        return self._forward(params, obs), memory

    def sequence(self, params, obs, episode_id):
        return self._forward(params, obs)

    def _forward(self, params, obs):
        if obs.shape[-1] != self.obs_dim:
            raise ValueError(
                f"Expected observation width {self.obs_dim}, got {obs.shape}"
            )
        x = obs.astype(jnp.float32)
        for weights, bias in params["encoder"]:
            x = jnp.tanh(x @ weights + bias)
        policy_w, policy_b = params["policy"]
        value_w, value_b = params["value"]
        return ModelOutput(x @ policy_w + policy_b, (x @ value_w + value_b)[..., 0], x)
