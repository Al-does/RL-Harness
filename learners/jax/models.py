"""Batched policy inference and causal sequence evaluation with shared parameters."""

import math
from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple, Protocol

import jax
import jax.numpy as jnp


class ModelOutput(NamedTuple):
    logits: jax.Array
    value: jax.Array | None  # None for a policy without a critic.
    features: Any = None  # Training-only head inputs. Never stored in the trajectory.


class ActorCritic(Protocol):
    """One parameter tree, two evaluation paths.

    Step consumes [B,...] observations and batch-leading memory leaves.
    Optional sequence consumes [B,L,...] observations and int32 [B,L] episode IDs
    (-1 for left padding). Return logits [...,A] and scalar values [...] for
    every input position (value=None for policy-only models). Mask earlier
    episodes and padding in causal models.

    For streaming, lookback is the number of *raw previous observations*
    sufficient to reconstruct step memory under new parameters. Include the
    full receptive field across layers. Use None for unbounded history,
    which requires full episodes.
    """

    @property
    def lookback(self) -> int | None: ...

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


def _linear(key: jax.Array, fan_in: int, fan_out: int) -> dict[str, jax.Array]:
    bound = 1.0 / math.sqrt(fan_in)
    w_key, b_key = jax.random.split(key)
    return {
        "w": jax.random.uniform(w_key, (fan_in, fan_out), minval=-bound, maxval=bound),
        "b": jax.random.uniform(b_key, (fan_out,), minval=-bound, maxval=bound),
    }


def _dense(p, x):
    return x @ p["w"] + p["b"]


def _layer_norm_params(width: int) -> dict[str, jax.Array]:
    return {"scale": jnp.ones(width), "bias": jnp.zeros(width)}


def _layer_norm(p, x, eps: float = 1e-5):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + eps) * p["scale"] + p["bias"]


def heads(params: dict, embedding: jax.Array) -> tuple[jax.Array, jax.Array | None]:
    logits = _dense(params["policy"], embedding)
    value = _dense(params["value"], embedding)[..., 0] if "value" in params else None
    return logits, value


@dataclass(frozen=True)
class MLPActorCritic:
    """Shared tanh encoder with categorical policy and scalar value heads."""

    obs_dim: int
    num_actions: int
    hidden_sizes: tuple[int, ...] = (64, 64)
    with_value: bool = True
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
        params = {
            "encoder": tuple(
                dense(keys[i], widths[i], width, 2**0.5)
                for i, width in enumerate(self.hidden_sizes)
            ),
            "policy": dense(keys[-2], widths[-1], self.num_actions, 0.01),
        }
        if self.with_value:
            params["value"] = dense(keys[-1], widths[-1], 1, 1.0)
        return params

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
        value = None
        if self.with_value:
            value_w, value_b = params["value"]
            value = (x @ value_w + value_b)[..., 0]
        return ModelOutput(x @ policy_w + policy_b, value, x)
