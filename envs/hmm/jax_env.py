"""Pure-JAX edge-emitting HMMs with passive or controlled dynamics.

`JaxControlledHMMEnv` binds a model and an `EdgeTask`. The original
`JaxHMMEnv` covers the case where actions never change hidden dynamics (for
example next-token guessing): token observation depth 1, no action or reward
features, no token scrambling, fixed episode length, delay 0 or 1. The task's
reward is a pure ``reward_fn(action, raw_token_before)`` supplied by the
experiment. Semantics match ``HMMEnv``:

- ``reset`` samples ``s0`` from the initial distribution and the first edge
  ``(x0, s1)``. With ``delay=1`` the first observation is all zeros (BOS);
  with ``delay=0`` it is ``one_hot(x0)``.
- ``step(action)`` scores ``action`` with ``reward_fn`` against the pending
  raw token ``raw_token_before``, samples the next edge, and returns the newly visible
  token: ``raw_token_before`` for ``delay=1``, the new token for ``delay=0``.
- Episode caps are truncations (``terminated`` is always False).

All functions are pure in a PRNG key and vmap/jit cleanly. ``sample_tokens``
and ``predictive_distributions`` give the matching passive token stream and
its exact Bayesian next-token distributions for supervised training.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from envs.hmm.model import HMMModel


def _sample_edge(key, edges, source):
    """Joint draw in token-major, destination-minor order."""
    n_states = edges.shape[-1]
    probabilities = edges[:, source, :].reshape(-1)
    index = jax.random.categorical(key, jnp.log(probabilities)).astype(jnp.int32)
    return index // n_states, index % n_states


def _initial_edge(key, prior, edges):
    state_key, edge_key = jax.random.split(key)
    source = jax.random.categorical(state_key, jnp.log(prior)).astype(jnp.int32)
    return _sample_edge(edge_key, edges, source)


class EnvState(NamedTuple):
    hidden_state: jax.Array  # () int32, state after the pending edge
    raw_token: jax.Array  # () int32, pending token the next action scores
    step: jax.Array  # () int32


class StepOutput(NamedTuple):
    obs: jax.Array
    state: EnvState
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    final_obs: jax.Array  # observation before autoreset (== obs otherwise)
    raw_token_before: jax.Array


@dataclass(frozen=True, eq=False)
class JaxHMMEnv:
    """Static description of an action-independent edge-emitting HMM env."""

    initial_distribution: jax.Array  # (S,)
    edge_transition_matrices: jax.Array  # (K, S, S): token, source, dest
    episode_length: int
    reward_fn: Callable[[jax.Array, jax.Array], jax.Array]
    delay: int = 1

    def __post_init__(self) -> None:
        if self.delay not in (0, 1):
            raise ValueError("delay must be 0 or 1")
        if self.episode_length <= 0:
            raise ValueError("episode_length must be positive")
        if self.edge_transition_matrices.ndim != 3:
            raise ValueError("edge_transition_matrices must be (K, S, S)")

    @classmethod
    def from_model(
        cls,
        model: HMMModel,
        *,
        episode_length: int,
        reward_fn: Callable[[jax.Array, jax.Array], jax.Array],
        delay: int = 1,
    ) -> JaxHMMEnv:
        if model.edge_transition_matrices is None:
            raise ValueError("JaxHMMEnv requires an edge-emitting HMMModel")
        return cls(
            initial_distribution=jnp.asarray(
                model.initial_distribution, jnp.float32
            ),
            edge_transition_matrices=jnp.asarray(
                model.edge_transition_matrices, jnp.float32
            ),
            episode_length=int(episode_length),
            reward_fn=reward_fn,
            delay=int(delay),
        )

    @property
    def n_tokens(self) -> int:
        return int(self.edge_transition_matrices.shape[0])

    @property
    def n_states(self) -> int:
        return int(self.edge_transition_matrices.shape[1])

    @property
    def obs_dim(self) -> int:
        return self.n_tokens

    @property
    def num_actions(self) -> int:
        return self.n_tokens

    # -- dynamics ---------------------------------------------------------

    def _one_hot(self, token: jax.Array) -> jax.Array:
        return jax.nn.one_hot(token, self.n_tokens, dtype=jnp.float32)

    def reset(self, key: jax.Array) -> tuple[jax.Array, EnvState]:
        token, s1 = _initial_edge(
            key, self.initial_distribution, self.edge_transition_matrices
        )
        obs = (
            jnp.zeros(self.n_tokens, jnp.float32)
            if self.delay == 1
            else self._one_hot(token)
        )
        return obs, EnvState(s1, token, jnp.int32(0))

    def step(
        self, key: jax.Array, state: EnvState, action: jax.Array
    ) -> StepOutput:
        raw_token_before = state.raw_token
        reward = jnp.asarray(
            self.reward_fn(action, raw_token_before), jnp.float32
        )
        token, next_state = _sample_edge(
            key, self.edge_transition_matrices, state.hidden_state
        )
        visible = raw_token_before if self.delay == 1 else token
        obs = self._one_hot(visible)
        step = state.step + 1
        truncated = step >= self.episode_length
        return StepOutput(
            obs=obs,
            state=EnvState(next_state, token, step),
            reward=reward,
            terminated=jnp.bool_(False),
            truncated=truncated,
            final_obs=obs,
            raw_token_before=raw_token_before,
        )

    def step_autoreset(
        self, key: jax.Array, state: EnvState, action: jax.Array
    ) -> StepOutput:
        step_key, reset_key = jax.random.split(key)
        out = self.step(step_key, state, action)
        reset_obs, reset_state = self.reset(reset_key)
        done = out.truncated
        return out._replace(
            obs=jnp.where(done, reset_obs, out.obs),
            state=jax.tree.map(
                lambda fresh, cont: jnp.where(done, fresh, cont),
                reset_state,
                out.state,
            ),
        )

    # -- passive token stream ---------------------------------------------

    def sample_tokens(
        self, key: jax.Array, batch_size: int, length: int
    ) -> jax.Array:
        """Raw token streams ``x_0 .. x_{length-1}``, shape ``(batch, length)``.

        Same law as the ``raw_token_before`` sequence of one episode.
        """

        def one(sequence_key):
            state_key, edge_key = jax.random.split(sequence_key)
            s0 = jax.random.categorical(
                state_key, jnp.log(self.initial_distribution)
            ).astype(jnp.int32)

            def body(state, step_key):
                token, next_state = _sample_edge(
                    step_key, self.edge_transition_matrices, state
                )
                return next_state, token

            _, tokens = jax.lax.scan(
                body, s0, jax.random.split(edge_key, length)
            )
            return tokens

        return jax.vmap(one)(jax.random.split(key, batch_size))

    def predictive_distributions(self, tokens: jax.Array) -> jax.Array:
        """Exact ``P(x_t | x_<t)`` for ``tokens`` (..., L); shape (..., L, K)."""

        edges = self.edge_transition_matrices
        token_given_state = edges.sum(-1).T  # (S, K)

        def one(sequence):
            def body(belief, token):
                predictive = belief @ token_given_state
                belief = belief @ edges[token]
                return belief / belief.sum(), predictive

            _, predictive = jax.lax.scan(
                body, self.initial_distribution, sequence
            )
            return predictive

        flat = tokens.reshape(-1, tokens.shape[-1])
        return jax.vmap(one)(flat).reshape(*tokens.shape, self.n_tokens)


class EdgeEvent(NamedTuple):
    """One completed edge. Step is the zero-based decision index."""

    step: jax.Array
    requested_action: jax.Array
    executed_action: jax.Array
    state_before: jax.Array
    state_after: jax.Array
    raw_token_before: jax.Array
    raw_token_after: jax.Array


@dataclass(frozen=True, eq=False)
class EdgeTask:
    """Consumer-supplied rules for a discrete controlled edge model.

    Supply a table (action, token, source, destination) or a pure function
    returning a normalized kernel (token, source, destination) for an
    executed action. Optional action features are indexed by executed action.
    Reset returns a fixed-shape pytree. Reward returns (scalar, new pytree).
    """

    num_actions: int
    kernels: np.ndarray | jax.Array | Callable[[jax.Array], jax.Array]
    reward: Callable[[EdgeEvent, Any], tuple[jax.Array, Any]]
    reset: Callable[[jax.Array], Any] = lambda key: ()
    resolve_action: Callable[[jax.Array, Any], jax.Array] = lambda action, memory: action
    action_features: np.ndarray | jax.Array | None = None


class ControlledState(NamedTuple):
    hidden_state: jax.Array
    raw_token: jax.Array
    step: jax.Array
    task_state: Any
    belief: jax.Array | None
    pending_posterior: jax.Array | None


class ControlledStepOutput(NamedTuple):
    obs: jax.Array
    state: ControlledState
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    raw_token_before: jax.Array
    executed_action: jax.Array


class JaxControlledHMMEnv:
    """Bind a neutral reset model and discrete task once before tracing.

    The observation is the visible token one-hot followed by optional
    previous-action features. With delay one, reset hides the first token
    and each step reveals the preceding token. Optional belief diagnostics
    condition on visible tokens and executed actions only.
    """

    def __init__(
        self,
        model: HMMModel,
        task: EdgeTask,
        *,
        episode_length: int,
        delay: int = 0,
        track_belief: bool = False,
    ) -> None:
        if model.edge_transition_matrices is None:
            raise ValueError("controlled dynamics require an edge-emitting model")
        if delay not in (0, 1):
            raise ValueError("delay must be 0 or 1")
        if type(episode_length) is not int or episode_length <= 0:
            raise ValueError("episode_length must be a positive integer")
        if type(task.num_actions) is not int or task.num_actions <= 0:
            raise ValueError("num_actions must be a positive integer")
        self.task = task
        self.delay = delay
        self.episode_length = episode_length
        self.track_belief = track_belief
        self.num_actions = task.num_actions
        self.n_tokens = model.n_tokens
        self.n_states = model.n_states
        self.initial_distribution = jnp.asarray(model.initial_distribution, jnp.float32)
        self.edge_transition_matrices = jnp.asarray(
            model.edge_transition_matrices, jnp.float32
        )
        shape = self.edge_transition_matrices.shape
        if callable(task.kernels):
            if jax.eval_shape(task.kernels, jnp.int32(0)).shape != shape:
                raise ValueError(f"kernel function must return shape {shape}")
            self._kernels = task.kernels
        else:
            kernels = np.asarray(task.kernels)
            if kernels.shape != (task.num_actions, *shape):
                raise ValueError(f"kernels must have shape {(task.num_actions, *shape)}")
            if not np.isfinite(kernels).all() or (kernels < 0).any():
                raise ValueError("kernels must be finite and non-negative")
            if not np.allclose(kernels.sum(axis=(1, 3)), 1.0):
                raise ValueError("kernels must sum to one for each action and source")
            self._kernels = jnp.asarray(kernels, jnp.float32)

        self.obs_dim = model.n_tokens
        self.action_features = None
        if task.action_features is not None:
            features = jnp.asarray(task.action_features, jnp.float32)
            if features.ndim != 2 or features.shape[0] != task.num_actions:
                raise ValueError("action_features must have shape (num_actions, width)")
            self.action_features = features
            self.obs_dim += features.shape[1]

    def kernel(self, executed_action: jax.Array) -> jax.Array:
        """Return the joint edge kernel for one executed action."""
        if callable(self._kernels):
            return jnp.asarray(self._kernels(executed_action), jnp.float32)
        return self._kernels[executed_action]

    def _observation(self, token, action=None):
        obs = jax.nn.one_hot(token, self.n_tokens, dtype=jnp.float32)
        if self.action_features is None:
            return obs
        features = (
            jnp.zeros(self.action_features.shape[1], jnp.float32)
            if action is None else self.action_features[action]
        )
        return jnp.concatenate((obs, features))

    def _filter(self, prior, edges, token):
        if not self.track_belief:
            return None, None
        joint = prior @ edges[token]
        posterior = joint / joint.sum()
        if self.delay == 1:
            # Save the conditional for when this token is revealed next step.
            # Only the unconditional arrival belief is available now.
            return prior @ edges.sum(axis=0), posterior
        return posterior, None

    def reset(self, key: jax.Array) -> tuple[jax.Array, ControlledState]:
        edge_key, task_key = jax.random.split(key)
        edges = self.edge_transition_matrices
        token, dest = _initial_edge(edge_key, self.initial_distribution, edges)
        belief, pending = self._filter(self.initial_distribution, edges, token)
        state = ControlledState(
            dest, token, jnp.int32(0), self.task.reset(task_key), belief, pending
        )
        return self._observation(-1 if self.delay else token), state

    def step(
        self, key: jax.Array, state: ControlledState, action: jax.Array
    ) -> ControlledStepOutput:
        action = jnp.asarray(action, jnp.int32)
        executed = self.task.resolve_action(action, state.task_state)
        edges = self.kernel(executed)
        token, dest = _sample_edge(key, edges, state.hidden_state)
        event = EdgeEvent(
            state.step, action, executed, state.hidden_state, dest, state.raw_token, token
        )
        reward, memory = self.task.reward(event, state.task_state)
        prior = state.pending_posterior if self.delay else state.belief
        belief, pending = self._filter(prior, edges, token)
        step = state.step + 1
        return ControlledStepOutput(
            obs=self._observation(state.raw_token if self.delay else token, executed),
            state=ControlledState(dest, token, step, memory, belief, pending),
            reward=jnp.asarray(reward, jnp.float32),
            terminated=jnp.bool_(False),
            truncated=step >= self.episode_length,
            raw_token_before=state.raw_token,
            executed_action=executed,
        )
