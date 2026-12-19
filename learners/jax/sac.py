"""Discrete SAC with independent networks and on-device whole-episode replay."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from losses.jax import Categorical
from losses.jax.sac import actor_loss, alpha_loss, critic_loss, critic_targets

from .collection import collect_episodes
from .models import ActorCritic, evaluate_sequence


@dataclass(frozen=True)
class SACConfig:
    """Collect num_envs episodes then sample batch_size episodes per gradient step.

    replay_capacity counts episodes. Sampling starts after the first collection
    and is uniform with replacement. The replayed / collected transition ratio
    is gradient_steps * batch_size / num_envs.

    alpha is fixed unless target_entropy (in nats) is supplied, in which case
    alpha initializes the learned temperature. A critic predicts q_scale * Q.
    """

    num_envs: int
    num_steps: int
    replay_capacity: int
    batch_size: int
    gradient_steps: int
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.0
    target_entropy: float | None = None
    q_scale: float = 1.0
    bootstrap_truncations: bool = False

    def __post_init__(self):
        counts = (
            self.num_envs,
            self.num_steps,
            self.replay_capacity,
            self.batch_size,
            self.gradient_steps,
        )
        if any(type(n) is not int or n < 1 for n in counts):
            raise ValueError(
                "Collection, replay and gradient counts must be positive integers"
            )
        if self.replay_capacity < self.num_envs:
            raise ValueError("replay_capacity must hold at least one collection")
        if not 0 <= self.gamma <= 1 or not 0 < self.tau <= 1:
            raise ValueError("Expected gamma in [0, 1] and tau in (0, 1]")
        if not math.isfinite(self.q_scale) or self.q_scale <= 0:
            raise ValueError("q_scale must be finite and positive")
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        if self.target_entropy is not None:
            if self.alpha == 0:
                raise ValueError("Learning alpha requires positive initial alpha")
            if not math.isfinite(self.target_entropy) or self.target_entropy < 0:
                raise ValueError("target_entropy must be finite and nonnegative")


class SACBatch(NamedTuple):
    """Raw [B,T,...] action-time data. No stale encoder state or policy scores.

    With time-limit bootstrapping, final_obs is [B,...] before reset and
    bootstrap is [B], true only for truncations without termination.
    """

    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    final_obs: jax.Array | None = None
    bootstrap: jax.Array | None = None


class EpisodeReplay(NamedTuple):
    """A ring of aligned episode-major arrays, including packed representations."""

    data: Any
    position: jax.Array
    size: jax.Array

    def insert(self, episodes):
        count = jax.tree.leaves(episodes)[0].shape[0]
        capacity = jax.tree.leaves(self.data)[0].shape[0]
        if count > capacity:
            raise ValueError("Episode batch exceeds replay capacity")
        indices = (self.position + jnp.arange(count, dtype=jnp.int32)) % capacity
        data = jax.tree.map(
            lambda x, new: x.at[indices].set(new, unique_indices=True),
            self.data,
            episodes,
        )
        return EpisodeReplay(
            data,
            (self.position + count) % capacity,
            jnp.minimum(self.size + count, capacity),
        )

    def sample(self, key, batch_size):
        indices = jax.random.randint(key, (batch_size,), 0, self.size, dtype=jnp.int32)
        return jax.tree.map(lambda x: x[indices], self.data)


class SACState(NamedTuple):
    params: Any  # actor, suitable for an inference snapshot
    critics: tuple[Any, Any]
    targets: tuple[Any, Any]
    actor_opt: optax.OptState
    critic_opt: optax.OptState
    log_alpha: jax.Array | None
    alpha_opt: optax.OptState | None
    replay: EpisodeReplay
    key: jax.Array


@dataclass(frozen=True)
class SAC:
    init: Callable[[jax.Array], SACState]
    update: Callable
    env_steps_per_update: int


def _apply(optimizer, params, opt_state, grads):
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state


def _outputs(model, params, obs):
    ids = jnp.zeros(obs.shape[:2], jnp.int32)
    output = evaluate_sequence(model, params, obs, ids)
    if output.logits.shape[:-1] != ids.shape:
        raise ValueError("Expected sequence output [batch, time, actions]")
    return output.logits.astype(jnp.float32)


def make_sac(
    env,
    actor: ActorCritic,
    critic: ActorCritic,
    config: SACConfig,
    *,
    distribution: Categorical = Categorical(),
    actor_optimizer: optax.GradientTransformation | None = None,
    critic_optimizer: optax.GradientTransformation | None = None,
    alpha_optimizer: optax.GradientTransformation | None = None,
    pack_replay: Callable[[SACBatch], Any] | None = None,
    unpack_replay: Callable[[Any], SACBatch] | None = None,
) -> SAC:
    """Bind a fixed-length episode environment and causal models for run_jax.

    Every row must end exactly at num_steps, as for collect_episodes. Each
    sampled episode starts from empty memory under the current weights. Only
    the actor's logits go through distribution. Each independent critic uses
    its logits as per-action predictions. Scalar value heads are unused.
    The critic optimizer receives a tuple of two parameter trees. Optimizers
    default to Adam(3e-4). Optional pack_replay/unpack_replay functions encode
    and reconstruct SACBatch on device, preserving the leading episode axis.
    """
    if (pack_replay is None) != (unpack_replay is None):
        raise ValueError("Supply pack_replay and unpack_replay together")
    if actor_optimizer is None:
        actor_optimizer = optax.adam(3e-4)
    if critic_optimizer is None:
        critic_optimizer = optax.adam(3e-4)
    learn_alpha = config.target_entropy is not None
    if learn_alpha and alpha_optimizer is None:
        alpha_optimizer = optax.adam(3e-4)

    def collect(params, key):
        rows = collect_episodes(
            env,
            actor,
            params,
            key,
            config.num_envs,
            config.num_steps,
            distribution=distribution,
            bootstrap_truncations=False,  # SAC bootstraps from target Qs at replay time.
        )
        batch = SACBatch(rows.obs, rows.action, rows.reward.astype(jnp.float32))
        if config.bootstrap_truncations:
            batch = batch._replace(
                final_obs=rows.next_obs[:, -1],
                bootstrap=rows.truncated[:, -1] & ~rows.terminated[:, -1],
            )
        episodes = batch if pack_replay is None else pack_replay(batch)
        returns = batch.reward.sum(axis=1)
        return episodes, {
            "episodes": jnp.int32(config.num_envs),
            "episode_return_sum": returns.sum(),
            "episode_return_mean": returns.mean(),
            "reward_mean": batch.reward.mean(),
        }

    def init(key):
        params = actor.init(jax.random.fold_in(key, 0))
        critics = tuple(critic.init(jax.random.fold_in(key, i)) for i in (1, 2))
        log_alpha = alpha_opt = None
        if learn_alpha:
            log_alpha = jnp.log(jnp.float32(config.alpha))
            alpha_opt = alpha_optimizer.init(log_alpha)

        def allocate(leaf):
            if leaf.shape[:1] != (config.num_envs,):
                raise ValueError("Replay leaves must have a leading episode axis")
            return jnp.zeros((config.replay_capacity, *leaf.shape[1:]), leaf.dtype)

        spec, _ = jax.eval_shape(collect, params, key)
        replay = EpisodeReplay(jax.tree.map(allocate, spec), jnp.int32(0), jnp.int32(0))
        return SACState(
            params,
            critics,
            jax.tree.map(jnp.copy, critics),
            actor_optimizer.init(params),
            critic_optimizer.init(critics),
            log_alpha,
            alpha_opt,
            replay,
            jax.random.fold_in(key, 3),
        )

    def policy(params, obs):
        return distribution.log_probs(_outputs(actor, params, obs))

    def q_values(critics, obs):
        return tuple(_outputs(critic, p, obs) / config.q_scale for p in critics)

    def regression(critics, batch, targets):
        predictions = tuple(_outputs(critic, p, batch.obs) for p in critics)
        return critic_loss(*predictions, batch.action, targets, q_scale=config.q_scale)

    def objective(params, obs, qs, alpha):
        return actor_loss(policy(params, obs), *qs, alpha)

    def gradient_step(state, key):
        batch = state.replay.sample(key, config.batch_size)
        if unpack_replay is not None:
            batch = unpack_replay(batch)
            if batch.action.shape != (config.batch_size, config.num_steps):
                raise ValueError("Unpacked replay must preserve batch and time axes")
        log_alpha, alpha_opt = state.log_alpha, state.alpha_opt
        alpha = jnp.exp(log_alpha) if learn_alpha else jnp.float32(config.alpha)
        # Evaluate the entire causal prefix, including the pre-reset observation
        # only for time-limit bootstraps. Never shift the input history itself.
        obs = batch.obs
        if config.bootstrap_truncations:
            obs = jnp.concatenate((obs, batch.final_obs[:, None]), axis=1)
        targets = critic_targets(
            batch.reward,
            policy(state.params, obs),
            *q_values(state.targets, obs),
            gamma=config.gamma,
            alpha=alpha,
            bootstrap=batch.bootstrap,
        )
        loss, grads = jax.value_and_grad(regression)(state.critics, batch, targets)
        critics, critic_opt = _apply(
            critic_optimizer, state.critics, state.critic_opt, grads
        )

        (_, metrics), grads = jax.value_and_grad(objective, has_aux=True)(
            state.params, batch.obs, q_values(critics, batch.obs), alpha
        )
        params, actor_opt = _apply(
            actor_optimizer, state.params, state.actor_opt, grads
        )
        metrics.update(critic_loss=loss, alpha=alpha)
        if learn_alpha:
            loss, grad = jax.value_and_grad(alpha_loss)(
                log_alpha, metrics["policy_entropy"], config.target_entropy
            )
            log_alpha, alpha_opt = _apply(alpha_optimizer, log_alpha, alpha_opt, grad)
            metrics["alpha_loss"] = loss
        return state._replace(
            params=params,
            actor_opt=actor_opt,
            critics=critics,
            critic_opt=critic_opt,
            targets=optax.incremental_update(critics, state.targets, config.tau),
            log_alpha=log_alpha,
            alpha_opt=alpha_opt,
        ), metrics

    def update(state: SACState, _=None):
        key, collect_key, sample_key = jax.random.split(state.key, 3)
        episodes, metrics = collect(state.params, collect_key)
        replay = state.replay.insert(episodes)
        state, stats = jax.lax.scan(
            gradient_step,
            state._replace(replay=replay, key=key),
            jax.random.split(sample_key, config.gradient_steps),
        )
        metrics.update(jax.tree.map(jnp.mean, stats))
        metrics.update(
            replay_size=replay.size, gradient_updates=jnp.int32(config.gradient_steps)
        )
        return state, metrics

    jax.eval_shape(lambda: update(init(jax.random.key(0))))
    return SAC(init, update, config.num_envs * config.num_steps)
