"""Single-environment Gymnasium adapter for interactive use outside JAX training."""

import gymnasium as gym
import jax
import numpy as np


class JaxGymEnv(gym.Env):
    """Wrap a bound reset/step pair with discrete actions and flat observations.

    The default observation space matches the unit-interval features of the
    shared environments. Pass a custom space for other feature ranges.
    The current device state is available as ``state`` for diagnostics.
    """

    def __init__(self, env, *, observation_space: gym.spaces.Box | None = None):
        self.action_space = gym.spaces.Discrete(env.num_actions)
        if observation_space is None:
            observation_space = gym.spaces.Box(0.0, 1.0, (env.obs_dim,), np.float32)
        self.observation_space = observation_space
        self._reset = jax.jit(env.reset)
        self._step = jax.jit(env.step)
        self.state = None
        self._needs_reset = True

    def _key(self):
        return jax.random.key(self.np_random.integers(2**32, dtype=np.uint32))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs, self.state = self._reset(self._key())
        self._needs_reset = False
        return np.asarray(obs), {}

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("call reset before stepping")
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action}")
        out = self._step(self._key(), self.state, np.int32(action))
        self.state = out.state
        terminated, truncated = bool(out.terminated), bool(out.truncated)
        self._needs_reset = terminated or truncated
        return np.asarray(out.obs), float(out.reward), terminated, truncated, {}
