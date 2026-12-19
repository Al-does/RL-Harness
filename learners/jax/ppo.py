"""Composable categorical PPO. Compile a single update or scan many together."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple
from zlib import crc32

import jax
import jax.numpy as jnp
import optax

from losses.jax import (
    AuxiliaryLoss,
    Categorical,
    clipped_policy_loss,
    masked_mean,
    ppo_loss,
)

from .collection import (
    History,
    Rollout,
    Trajectory,
    collect_episodes,
    collect_streaming,
    initial_rollout,
)
from .models import ActorCritic, evaluate_sequence
from .returns import discounted_returns, gae


@dataclass(frozen=True)
class PPOConfig:
    """One update collects num_envs sequences and shuffles them intact.

    critic_free requires complete episodes and a model without a value head.
    It uses Monte Carlo returns, ignoring GAE, bootstrap and value settings.
    """

    num_envs: int
    num_steps: int
    collection: Literal["streaming", "episodes"] = "streaming"
    num_epochs: int = 4
    num_minibatches: int = 1
    gamma: float = 0.99
    gae_lambda: float = 0.95
    bootstrap_truncations: bool = True
    normalize_advantages: bool = True
    clip_param: float = 0.2
    vf_coeff: float = 0.5
    vf_clip: float = 10.0
    entropy_coeff: float = 0.01
    learning_rate: float = 3e-4
    max_grad_norm: float = 0.5
    critic_free: bool = False

    def __post_init__(self):
        if self.collection not in ("streaming", "episodes"):
            raise ValueError("collection must be 'streaming' or 'episodes'")
        if self.critic_free and self.collection != "episodes":
            raise ValueError("critic_free requires complete episodes")
        sizes = self.num_envs, self.num_steps, self.num_epochs, self.num_minibatches
        if any(not isinstance(n, int) or n < 1 for n in sizes):
            raise ValueError("Rollout and optimizer counts must be positive integers")
        if self.num_envs % self.num_minibatches:
            raise ValueError("num_envs must be divisible by num_minibatches")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be in [0, 1]")
        for name in ("clip_param", "learning_rate", "max_grad_norm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not self.vf_clip > 0:
            raise ValueError("vf_clip must be positive")
        for name in ("vf_coeff", "entropy_coeff"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

    @property
    def batch_size(self):
        return self.num_envs * self.num_steps


class PPOState(NamedTuple):
    params: Any
    aux_params: dict[str, Any]
    opt_state: optax.OptState
    rollout: Rollout | None
    key: jax.Array


@dataclass(frozen=True)
class PPO:
    init: Callable[[jax.Array], PPOState]
    update: Callable
    env_steps_per_update: int


class _Batch(NamedTuple):
    trajectory: Trajectory
    history: History | None
    advantages: jax.Array
    targets: jax.Array | None


def _prepare_batch(config, trajectory, history):
    if (trajectory.value is None) != config.critic_free:
        raise ValueError("step must return value=None exactly when critic_free=True")
    if config.critic_free:
        advantages = discounted_returns(
            trajectory.reward,
            trajectory.terminated,
            trajectory.truncated,
            gamma=config.gamma,
            valid=trajectory.valid,
        )
        targets = None
    else:
        advantages, targets = gae(
            trajectory.reward,
            trajectory.value,
            trajectory.next_value,
            trajectory.terminated,
            trajectory.truncated,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            bootstrap_truncations=config.bootstrap_truncations,
            valid=trajectory.valid,
        )
    if config.normalize_advantages:
        centered = advantages - masked_mean(advantages, trajectory.valid)
        std = jnp.sqrt(masked_mean(centered**2, trajectory.valid))
        advantages = jnp.where(trajectory.valid, centered / jnp.maximum(std, 1e-4), 0)
    return _Batch(trajectory, history, advantages, targets)


def _sequence(model, params, batch):
    obs = batch.trajectory.obs
    ids = batch.trajectory.episode_id
    prefix = batch.history
    if prefix is not None:
        obs = jnp.concatenate((prefix.obs, obs), axis=1)
        ids = jnp.concatenate((prefix.episode_id, ids), axis=1)
    output = evaluate_sequence(model, params, obs, ids)
    if (output.value is None) != (batch.trajectory.value is None):
        raise ValueError("sequence and step must agree on the presence of a value head")
    if output.value is not None and output.value.shape != ids.shape:
        raise ValueError("sequence must return value [B,L] or None")
    if output.logits.shape[:-1] != ids.shape:
        raise ValueError("sequence must return logits [B,L,A] for all inputs")
    if prefix is not None:
        output = jax.tree.map(lambda x: x[:, model.lookback :], output)
    return output


def _optimize(optimizer, loss, params, opt_state, batch, config, key):
    loss_and_grad = jax.value_and_grad(loss, has_aux=True)

    def minibatch(carry, indices):
        params, opt_state = carry
        selected = jax.tree.map(lambda x: x[indices], batch)
        (_, metrics), grads = loss_and_grad(params, selected)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        return (optax.apply_updates(params, updates), opt_state), metrics

    def epoch(carry, epoch_key):
        order = jax.random.permutation(epoch_key, config.num_envs)
        return jax.lax.scan(minibatch, carry, order.reshape(config.num_minibatches, -1))

    (params, opt_state), metrics = jax.lax.scan(
        epoch, (params, opt_state), jax.random.split(key, config.num_epochs)
    )
    return params, opt_state, metrics


def make_ppo(
    env,
    model: ActorCritic,
    config: PPOConfig,
    *,
    optimizer: optax.GradientTransformation | None = None,
    auxiliary: Sequence[AuxiliaryLoss] = (),
    diagnostics: Callable | None = None,
    distribution: Categorical = Categorical(),
) -> PPO:
    """Bind pure components and shape-check an update before compilation.

    The optional optimizer replaces the entire clip + Adam chain and receives
    (model_params, {name: head_params}). Use an Optax schedule for per-gradient
    learning rates. diagnostics(batched_step_output) selects extra trajectory
    fields for target adapters. Metrics and counts describe one update.
    """
    if model.lookback is not None and (
        not isinstance(model.lookback, int) or model.lookback < 0
    ):
        raise ValueError("model.lookback must be a nonnegative integer or None")
    terms = tuple(term for term in auxiliary if term.weight)
    if len({term.name for term in terms}) != len(terms):
        raise ValueError("Active auxiliary namespaces must be unique")
    if optimizer is None:
        optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.learning_rate),
        )
    streaming = config.collection == "streaming"
    collect_options = dict(
        distribution=distribution,
        bootstrap_truncations=config.bootstrap_truncations and config.gamma != 0,
        diagnostics=diagnostics if terms else None,
    )

    def init(key):
        key, model_key, reset_key, aux_key = jax.random.split(key, 4)
        params = model.init(model_key)
        aux_params = {
            term.name: term.init(jax.random.fold_in(aux_key, crc32(term.name.encode())))
            for term in terms
        }
        rollout = (
            initial_rollout(env, model, reset_key, config.num_envs)
            if streaming
            else None
        )
        return PPOState(
            params, aux_params, optimizer.init((params, aux_params)), rollout, key
        )

    def loss(trainable, batch):
        params, aux_params = trainable
        trajectory = batch.trajectory
        output = _sequence(model, params, batch)
        objective = dict(
            log_probs=distribution.log_probs(output.logits),
            actions=trajectory.action,
            old_log_prob=trajectory.log_prob,
            advantages=batch.advantages,
            valid=trajectory.valid,
            clip_param=config.clip_param,
            entropy_coeff=config.entropy_coeff,
        )
        if config.critic_free:
            entropy_logs = (
                distribution.policy_log_probs(output.logits)
                if distribution.epsilon
                else None
            )
            total, metrics = clipped_policy_loss(
                **objective, entropy_log_probs=entropy_logs
            )
        else:
            total, metrics = ppo_loss(
                **objective,
                values=output.value.astype(jnp.float32),
                targets=batch.targets,
                vf_coeff=config.vf_coeff,
                vf_clip=config.vf_clip,
            )
        for term in terms:
            contribution, stats = term.evaluate(
                aux_params[term.name], output, trajectory
            )
            total = total + contribution
            metrics.update(stats)
        metrics["loss"] = total
        return total, metrics

    def update(state: PPOState, _=None):
        key, collect_key, shuffle_key = jax.random.split(state.key, 3)
        if streaming:
            rollout, trajectory = collect_streaming(
                env,
                model,
                state.params,
                state.rollout,
                collect_key,
                config.num_steps,
                **collect_options,
            )
            history = state.rollout.history if model.lookback else None
        else:
            trajectory = collect_episodes(
                env,
                model,
                state.params,
                collect_key,
                config.num_envs,
                config.num_steps,
                **collect_options,
            )
            rollout = history = None
        batch = _prepare_batch(config, trajectory, history)
        (params, aux_params), opt_state, stats = _optimize(
            optimizer,
            loss,
            (state.params, state.aux_params),
            state.opt_state,
            batch,
            config,
            shuffle_key,
        )
        metrics = jax.tree.map(jnp.mean, stats)
        for term in terms:
            # Each epoch visits the same rows, possibly with different groupings.
            name = term.name
            counts = stats[f"{name}/count"]
            losses = stats[f"{name}/loss"]
            metrics[f"{name}/count"] = counts[0].sum()
            metrics[f"{name}/loss"] = (counts * losses).sum() / jnp.maximum(
                counts.sum(), 1
            )
        finished = trajectory.valid & (trajectory.terminated | trajectory.truncated)
        metrics.update(
            gradient_updates=jnp.int32(config.num_epochs * config.num_minibatches),
            episodes=finished.sum(),
            episode_return_sum=jnp.where(finished, trajectory.episode_return, 0).sum(),
            episode_return_mean=masked_mean(trajectory.episode_return, finished),
            reward_mean=masked_mean(trajectory.reward, trajectory.valid),
        )
        return PPOState(params, aux_params, opt_state, rollout, key), metrics

    jax.eval_shape(lambda: update(init(jax.random.key(0))))
    return PPO(init, update, config.batch_size)
