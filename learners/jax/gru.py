"""Stacked GRU with full-episode backpropagation through time."""

from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp

from .models import ModelOutput, _dense, _layer_norm, _layer_norm_params, _linear, heads


@dataclass(frozen=True)
class GRUActorCritic:
    """Project observations into a stack of reset-after GRU cells.

    Memory is [batch, layers, hidden_size]. The shared evaluate_sequence
    scan replays the episode from zero under the current parameters.
    Features are the final hidden state, normalized for widths above one.
    """

    obs_dim: int
    num_actions: int
    hidden_size: int
    n_layers: int = 1
    with_value: bool = True
    lookback: ClassVar[None] = None

    def __post_init__(self):
        sizes = self.obs_dim, self.num_actions, self.hidden_size, self.n_layers
        if any(not isinstance(n, int) or n < 1 for n in sizes):
            raise ValueError("GRU dimensions must be positive integers")

    def init(self, key):
        width = self.hidden_size
        keys = jax.random.split(key, 3 + 2 * self.n_layers)
        params = {
            "input": _linear(keys[0], self.obs_dim, width),
            "policy": _linear(keys[1], width, self.num_actions),
            "blocks": tuple(
                (
                    _linear(keys[3 + 2 * layer], width, 3 * width),
                    _linear(keys[4 + 2 * layer], width, 3 * width),
                )
                for layer in range(self.n_layers)
            ),
        }
        if width > 1:
            params["final_norm"] = _layer_norm_params(width)
        if self.with_value:
            params["value"] = _linear(keys[2], width, 1)
        return params

    def initial_memory(self, batch_size):
        return jnp.zeros((batch_size, self.n_layers, self.hidden_size))

    def step(self, params, memory, obs):
        if obs.ndim != 2 or obs.shape[1] != self.obs_dim:
            raise ValueError(
                f"Expected observations [B,{self.obs_dim}], got {obs.shape}"
            )
        if memory.shape != (obs.shape[0], self.n_layers, self.hidden_size):
            raise ValueError("Expected GRU memory [batch, layers, hidden_size]")
        x = _dense(params["input"], obs)
        states = []
        for layer, (inputs, recurrent) in enumerate(params["blocks"]):
            previous = memory[:, layer]
            i_r, i_z, i_n = jnp.split(_dense(inputs, x), 3, axis=-1)
            h_r, h_z, h_n = jnp.split(_dense(recurrent, previous), 3, axis=-1)
            reset = jax.nn.sigmoid(i_r + h_r)
            update = jax.nn.sigmoid(i_z + h_z)
            candidate = jnp.tanh(i_n + reset * h_n)
            x = (1 - update) * candidate + update * previous
            states.append(x)
        # Centering a single activation would erase the entire recurrent signal.
        features = _layer_norm(params["final_norm"], x) if self.hidden_size > 1 else x
        output = ModelOutput(*heads(params, features), features)
        return output, jnp.stack(states, axis=1)
