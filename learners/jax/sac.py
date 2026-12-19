"""Discrete SAC with on-device replay of whole episodes or streaming windows."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from losses.jax import AuxiliaryLoss, Categorical
from losses.jax.auxiliary import active_terms, init_heads
from losses.jax.sac import actor_loss, alpha_loss, critic_loss, critic_targets

from .collection import (
    History,
    Rollout,
    collect_episodes,
    collect_streaming,
    initial_rollout,
)
from .models import ActorCritic, evaluate_sequence


@dataclass(frozen=True)
class SACConfig:
    """Collect num_envs rows then sample batch_size rows per gradient step.

    replay_capacity counts rows of num_steps transitions (episodes or windows).
    Sampling starts after the first collection and is uniform with replacement.
    The replayed / collected transition ratio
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

    @property
    def next_obs(self):
        """Reconstruct aligned auxiliary targets without storing every successor."""
        if self.final_obs is None:
            raise ValueError("SAC auxiliary replay requires final_obs")
        return jnp.concatenate((self.obs[:, 1:], self.final_obs[:, None]), axis=1)

    @property
    def valid(self):
        return jnp.ones_like(self.action, dtype=jnp.bool_)


class SACWindow(NamedTuple):
    """A batch of contiguous [B,T] decisions with a separate raw history prefix.

    bootstrap selects transitions with a nonzero continuation discount. next_obs
    holds pre-reset observations [B,T,...] for auxiliary heads or time limits. Else
    only the last successor [B,1,...] is needed in addition to the action rows.
    """

    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    episode_id: jax.Array
    history: History
    next_obs: jax.Array
    bootstrap: jax.Array

    @property
    def valid(self):
        return jnp.ones_like(self.action, dtype=jnp.bool_)


class EpisodeReplay(NamedTuple):
    """A ring of aligned episodes or windows, including packed representations."""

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


class AuxiliaryActorState(NamedTuple):
    """Training-only heads and joint optimizer slots for an augmented actor."""

    aux_params: dict[str, Any]
    opt_state: optax.OptState


class SACState(NamedTuple):
    params: Any  # actor, suitable for an inference snapshot
    critics: tuple[Any, Any]
    targets: tuple[Any, Any]
    actor_opt: optax.OptState | AuxiliaryActorState
    critic_opt: optax.OptState
    log_alpha: jax.Array | None
    alpha_opt: optax.OptState | None
    replay: EpisodeReplay
    key: jax.Array


class StreamingSACState(NamedTuple):
    """Keep the rollout alongside the same learner used by whole episodes."""

    learner: SACState
    rollout: Rollout

    @property
    def params(self):
        return self.learner.params


@dataclass(frozen=True)
class SAC:
    init: Callable[[jax.Array], SACState | StreamingSACState]
    update: Callable
    env_steps_per_update: int


def _apply(optimizer, params, opt_state, grads):
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state


def _evaluate(model, params, sequence):
    output = evaluate_sequence(model, params, sequence.obs, sequence.episode_id)
    if output.logits.shape[:-1] != sequence.episode_id.shape:
        raise ValueError("Expected sequence output [batch, time, actions]")
    return output


def _outputs(model, params, sequence):
    return _evaluate(model, params, sequence).logits.astype(jnp.float32)


def _append(prefix: History, rows: History) -> History:
    return jax.tree.map(lambda x, y: jnp.concatenate((x, y), axis=1), prefix, rows)


def _successors(batch: SACWindow, decisions: History) -> tuple[History, jax.Array]:
    """Build a causal target sequence and locate each transition's successor."""
    batch_size, steps = batch.action.shape
    times = jnp.broadcast_to(jnp.arange(steps), (batch_size, steps))
    prefix = batch.history.obs.shape[1]
    if batch.next_obs.shape[1] == 1:
        # Internal resets have zero discount. A window cut can still bootstrap.
        final = History(batch.next_obs, batch.episode_id[:, -1:])
        return _append(decisions, final), prefix + times + 1
    if not prefix:
        # Memoryless models can evaluate pre-reset observations directly.
        return History(batch.next_obs, batch.episode_id), times

    # Insert a slot between the last decision of each episode and the reset.
    # Adjacent decisions within an episode share a successor/input slot.
    # At most 2T positions are needed, even for one-step episodes.
    ids = batch.episode_id
    positions = times + (ids - ids[:, :1])
    rows = jnp.arange(batch_size)[:, None]

    def interleave(current, following, padding):
        shape = (batch_size, 2 * steps, *current.shape[2:])
        slots = jnp.full(shape, padding, current.dtype)
        slots = slots.at[rows, positions].set(current)
        return slots.at[rows, positions + 1].set(following)

    sequence = History(
        interleave(batch.obs, batch.next_obs, 0), interleave(ids, ids, -1)
    )
    return _append(batch.history, sequence), prefix + positions + 1


def make_sac(
    env,
    actor: ActorCritic,
    critic: ActorCritic,
    config: SACConfig,
    *,
    collection: Literal["episodes", "streaming"] = "episodes",
    auxiliary: Sequence[AuxiliaryLoss] = (),
    distribution: Categorical = Categorical(),
    actor_optimizer: optax.GradientTransformation | None = None,
    critic_optimizer: optax.GradientTransformation | None = None,
    alpha_optimizer: optax.GradientTransformation | None = None,
    pack_replay: Callable[[SACBatch | SACWindow], Any] | None = None,
    unpack_replay: Callable[[Any], SACBatch | SACWindow] | None = None,
) -> SAC:
    """Bind an environment and causal models for run_jax.

    By default every episode must end exactly at num_steps. Use streaming
    for variable lengths with bounded-lookback models. Each window replays
    its raw prefix under the current weights and respects individual resets. Only
    the actor's logits go through distribution. Each independent critic uses
    its logits as per-action predictions. Scalar value heads are unused.
    The critic optimizer receives a tuple of two parameter trees. Optimizers
    default to Adam(3e-4). Optional pack_replay/unpack_replay functions encode
    and reconstruct SACBatch or SACWindow on device, preserving the leading axis.
    Active auxiliary heads train with the actor on replayed decision features.
    Their target callbacks receive the sampled batch including pre-reset next_obs.
    With active terms the actor optimizer receives (actor_params, aux_params).
    """
    terms = active_terms(auxiliary)
    if collection not in ("episodes", "streaming"):
        raise ValueError("collection must be 'streaming' or 'episodes'")
    streaming = collection == "streaming"
    if streaming:
        for model in (actor, critic):
            if type(model.lookback) is not int or model.lookback < 0:
                raise ValueError("Streaming SAC requires bounded nonnegative lookback")
    if (pack_replay is None) != (unpack_replay is None):
        raise ValueError("Supply pack_replay and unpack_replay together")
    if actor_optimizer is None:
        actor_optimizer = optax.adam(3e-4)
    if critic_optimizer is None:
        critic_optimizer = optax.adam(3e-4)
    learn_alpha = config.target_entropy is not None
    if learn_alpha and alpha_optimizer is None:
        alpha_optimizer = optax.adam(3e-4)

    def collect_window(params, key, rollout):
        end, rows = collect_streaming(
            env,
            actor,
            params,
            rollout,
            key,
            config.num_steps,
            distribution=distribution,
            bootstrap_truncations=False,
        )
        done = rows.terminated | rows.truncated
        batch = SACWindow(
            rows.obs,
            rows.action,
            rows.reward.astype(jnp.float32),
            rows.episode_id,
            rollout.history,
            rows.next_obs
            if config.bootstrap_truncations or terms
            else rows.next_obs[:, -1:],
            ~rows.terminated if config.bootstrap_truncations else ~done,
        )
        count = done.sum()
        total = rows.episode_return.sum()
        return batch, end, {
            "episodes": count,
            "episode_return_sum": total,
            "episode_return_mean": total / jnp.maximum(count, 1),
            "reward_mean": batch.reward.mean(),
        }

    def collect_fixed(params, key, rollout):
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
        if config.bootstrap_truncations or terms:
            batch = batch._replace(final_obs=rows.next_obs[:, -1])
        if config.bootstrap_truncations:
            batch = batch._replace(
                bootstrap=rows.truncated[:, -1] & ~rows.terminated[:, -1]
            )
        returns = batch.reward.sum(axis=1)
        return batch, rollout, {
            "episodes": jnp.int32(config.num_envs),
            "episode_return_sum": returns.sum(),
            "episode_return_mean": returns.mean(),
            "reward_mean": batch.reward.mean(),
        }

    def collect(params, key, rollout):
        collector = collect_window if streaming else collect_fixed
        batch, rollout, metrics = collector(params, key, rollout)
        data = batch if pack_replay is None else pack_replay(batch)
        return data, rollout, metrics

    def init(key):
        params = actor.init(jax.random.fold_in(key, 0))
        critics = tuple(critic.init(jax.random.fold_in(key, i)) for i in (1, 2))
        log_alpha = alpha_opt = None
        if learn_alpha:
            log_alpha = jnp.log(jnp.float32(config.alpha))
            alpha_opt = alpha_optimizer.init(log_alpha)

        def allocate(leaf):
            if leaf.shape[:1] != (config.num_envs,):
                raise ValueError("Replay leaves must have a leading collection axis")
            return jnp.zeros((config.replay_capacity, *leaf.shape[1:]), leaf.dtype)

        rollout = None
        if streaming:
            rollout = initial_rollout(
                env, actor, jax.random.fold_in(key, 4), config.num_envs,
                history_length=max(actor.lookback, critic.lookback),
            )
        spec, _, _ = jax.eval_shape(collect, params, key, rollout)
        replay = EpisodeReplay(jax.tree.map(allocate, spec), jnp.int32(0), jnp.int32(0))
        if terms:
            heads = init_heads(terms, jax.random.fold_in(key, 5))
            actor_opt = AuxiliaryActorState(heads, actor_optimizer.init((params, heads)))
        else:
            actor_opt = actor_optimizer.init(params)
        learner = SACState(
            params,
            critics,
            jax.tree.map(jnp.copy, critics),
            actor_opt,
            critic_optimizer.init(critics),
            log_alpha,
            alpha_opt,
            replay,
            jax.random.fold_in(key, 3),
        )
        return StreamingSACState(learner, rollout) if streaming else learner

    def action_logits(model, params, decisions):
        return _outputs(model, params, decisions)[:, -config.num_steps :]

    def regression(critics, decisions, actions, targets):
        predictions = tuple(action_logits(critic, p, decisions) for p in critics)
        return critic_loss(*predictions, actions, targets, q_scale=config.q_scale)

    def objective(trainable, decisions, batch, qs, alpha):
        if not terms:
            logits = action_logits(actor, trainable, decisions)
            return actor_loss(distribution.log_probs(logits), *qs, alpha)
        params, heads = trainable
        output = _evaluate(actor, params, decisions)
        # Prefix rows supply context, never labels or policy gradients of their own.
        output = jax.tree.map(lambda x: x[:, -config.num_steps :], output)
        log_probs = distribution.log_probs(output.logits.astype(jnp.float32))
        total, metrics = actor_loss(log_probs, *qs, alpha)
        for term in terms:
            contribution, stats = term.evaluate(heads[term.name], output, batch)
            total = total + contribution
            metrics.update(stats)
        return total, metrics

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
        if streaming:
            decisions = _append(batch.history, History(batch.obs, batch.episode_id))
            if terms and batch.next_obs.shape != batch.obs.shape:
                raise ValueError("SAC auxiliary replay requires every pre-reset next_obs")
            target_batch = batch
            if terms and not config.bootstrap_truncations:
                target_batch = batch._replace(next_obs=batch.next_obs[:, -1:])
            sequence, indices = _successors(target_batch, decisions)
        else:
            decisions = History(batch.obs, jnp.zeros_like(batch.action, jnp.int32))
            sequence, indices = decisions, None
            if config.bootstrap_truncations:
                final = History(batch.final_obs[:, None], decisions.episode_id[:, :1])
                sequence = _append(decisions, final)
        target_qs = tuple(
            _outputs(critic, p, sequence) / config.q_scale for p in state.targets
        )
        targets = critic_targets(
            batch.reward,
            distribution.log_probs(_outputs(actor, state.params, sequence)),
            *target_qs,
            gamma=config.gamma,
            alpha=alpha,
            bootstrap=batch.bootstrap,
            successor_indices=indices,
        )
        loss, grads = jax.value_and_grad(regression)(
            state.critics, decisions, batch.action, targets
        )
        critics, critic_opt = _apply(
            critic_optimizer, state.critics, state.critic_opt, grads
        )

        qs = tuple(action_logits(critic, p, decisions) / config.q_scale for p in critics)
        trainable, actor_opt = state.params, state.actor_opt
        if terms:
            trainable = (state.params, actor_opt.aux_params)
            actor_opt = actor_opt.opt_state
        (_, metrics), grads = jax.value_and_grad(objective, has_aux=True)(
            trainable, decisions, batch, qs, alpha
        )
        params, actor_opt = _apply(actor_optimizer, trainable, actor_opt, grads)
        if terms:
            params, heads = params
            actor_opt = AuxiliaryActorState(heads, actor_opt)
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

    # Reuse the validation trace when the runner stages its update scan.
    @jax.jit(inline=True)
    def update(state, _=None):
        rollout = None
        if streaming:
            state, rollout = state
        key, collect_key, sample_key = jax.random.split(state.key, 3)
        data, rollout, metrics = collect(state.params, collect_key, rollout)
        replay = state.replay.insert(data)
        state, stats = jax.lax.scan(
            gradient_step,
            state._replace(replay=replay, key=key),
            jax.random.split(sample_key, config.gradient_steps),
        )
        metrics.update(jax.tree.map(jnp.mean, stats))
        metrics.update(
            replay_size=replay.size, gradient_updates=jnp.int32(config.gradient_steps)
        )
        if streaming:
            state = StreamingSACState(state, rollout)
        return state, metrics

    jax.eval_shape(lambda: update(init(jax.random.key(0))))
    return SAC(init, update, config.num_envs * config.num_steps)
