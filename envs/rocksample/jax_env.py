"""Pure-JAX RockSample with the same dynamics and observation as ``envs.rocksample``.

Only the fixed-layout training setting (``randomize_train_layout=False``) is
implemented. All functions are jittable and vmappable over environments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from envs.rocksample.env import RockSampleConfig
from envs.rocksample.model import (
    BAD_ROCK_REWARD,
    EXIT_REWARD,
    GOOD_ROCK_REWARD,
    Action,
    InstanceDefinition,
    Observation,
    instance_definition,
)

NUM_BASE_ACTIONS = len(Action)
NUM_SYMBOLS = len(Observation)


class EnvState(NamedTuple):
    rover: jax.Array  # (2,) int32
    qualities: jax.Array  # (k,) bool
    symbol: jax.Array  # () int32
    previous_action: jax.Array  # () int32, -1 after reset
    step: jax.Array  # () int32


class StepOutput(NamedTuple):
    obs: jax.Array
    state: EnvState
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    illegal: jax.Array


@dataclass(frozen=True)
class JaxRockSampleEnv:
    """Fixed rock positions, with fresh independent rock qualities per reset."""

    instance: InstanceDefinition
    episode_length: int = 100

    def __post_init__(self) -> None:
        if type(self.episode_length) is not int or self.episode_length <= 0:
            raise ValueError("episode_length must be a positive integer")

    @classmethod
    def from_instance(
        cls,
        n: int = 5,
        k: int = 7,
        *,
        episode_length: int = 100,
        layout_seed: int = 0,
    ) -> JaxRockSampleEnv:
        config = RockSampleConfig(
            n=n, k=k, episode_length=episode_length, eval_layout_seed=layout_seed
        )
        instance = instance_definition(
            config.n, config.k, layout_seed=config.eval_layout_seed
        )
        return cls(instance, config.episode_length)

    @property
    def num_actions(self) -> int:
        return NUM_BASE_ACTIONS + self.instance.k

    @property
    def obs_dim(self) -> int:
        return 2 + 2 * self.instance.k + NUM_SYMBOLS + self.num_actions

    def observation(self, state: EnvState) -> jax.Array:
        scale = float(self.instance.n - 1)
        rocks = jnp.asarray(self.instance.rocks, dtype=jnp.float32).reshape(-1) / scale
        action = jax.nn.one_hot(state.previous_action, self.num_actions)
        return jnp.concatenate(
            [
                state.rover.astype(jnp.float32) / scale,
                rocks,
                jax.nn.one_hot(state.symbol, NUM_SYMBOLS),
                action,
            ]
        ).astype(jnp.float32)

    def reset(self, key: jax.Array) -> tuple[jax.Array, EnvState]:
        state = EnvState(
            rover=jnp.asarray(self.instance.start, dtype=jnp.int32),
            qualities=jax.random.bernoulli(key, 0.5, (self.instance.k,)),
            symbol=jnp.int32(Observation.NONE),
            previous_action=jnp.int32(-1),
            step=jnp.int32(0),
        )
        return self.observation(state), state

    def step(
        self,
        key: jax.Array,
        state: EnvState,
        action: jax.Array,
    ) -> StepOutput:
        n = self.instance.n
        rocks = jnp.asarray(self.instance.rocks, dtype=jnp.int32)
        x, y = state.rover[0], state.rover[1]
        action = jnp.asarray(action, jnp.int32)

        north = action == Action.NORTH
        south = action == Action.SOUTH
        east = action == Action.EAST
        west = action == Action.WEST
        sample = action == Action.SAMPLE
        check = action >= NUM_BASE_ACTIONS

        at_rock = jnp.all(rocks == state.rover[None, :], axis=1)
        on_rock = jnp.any(at_rock)
        good_here = jnp.any(at_rock & state.qualities)

        exits = east & (x == n - 1)
        illegal = (
            (north & (y == n - 1))
            | (south & (y == 0))
            | (west & (x == 0))
            | (sample & ~on_rock)
        )
        dx = east.astype(jnp.int32) - west
        dy = north.astype(jnp.int32) - south
        rover = jnp.clip(jnp.stack([x + dx, y + dy]), 0, n - 1)

        sampled = sample & on_rock
        reward = jnp.where(exits, EXIT_REWARD, 0.0) + jnp.where(
            sampled,
            jnp.where(good_here, GOOD_ROCK_REWARD, BAD_ROCK_REWARD),
            0.0,
        )
        qualities = state.qualities & ~(sample & at_rock)

        checked = jnp.clip(action - NUM_BASE_ACTIONS, 0, self.instance.k - 1)
        offset = (state.rover - rocks[checked]).astype(jnp.float32)
        distance = jnp.sqrt(jnp.sum(offset**2))
        efficiency = 2.0 ** (-distance / self.instance.sensor_half_efficiency_distance)
        correct = jax.random.uniform(key) < (1.0 + efficiency) / 2.0
        reports_good = state.qualities[checked] == correct
        symbol = jnp.where(
            check,
            jnp.where(reports_good, Observation.GOOD, Observation.BAD),
            Observation.NONE,
        ).astype(jnp.int32)

        count = state.step + 1
        terminated = exits
        truncated = (count >= self.episode_length) & ~terminated
        next_state = EnvState(
            rover=rover.astype(jnp.int32),
            qualities=qualities,
            symbol=symbol,
            previous_action=action,
            step=count,
        )
        return StepOutput(
            self.observation(next_state),
            next_state,
            reward.astype(jnp.float32),
            terminated,
            truncated,
            illegal,
        )
