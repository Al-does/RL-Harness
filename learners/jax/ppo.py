"""Composable categorical PPO. Compile a single update or scan many together."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple
from zlib import crc32

import jax
import jax.numpy as jnp
import optax

from losses.jax import AuxiliaryLoss, Categorical, masked_mean, ppo_loss

from .collection import (
    History,
    Rollout,
    Trajectory,
    collect_episodes,
    collect_streaming,
    initial_rollout,
)
from .models import ActorCritic, evaluate_sequence
from .returns import gae


@dataclass(frozen=True)
class PPOConfig:
    """One update collects num_envs sequences and shuffles them intact."""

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

    def __post_init__(self):
        if self.collection not in ("streaming", "episodes"):
            raise ValueError("collection must be 'streaming' or 'episodes'")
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
    targets: jax.Array


def _prepare_batch(config, trajectory, history):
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
        advantages = centered / jnp.maximum(std, 1e-4)
    return _Batch(trajectory, history, advantages, targets)


def _sequence(model, params, batch):
    obs = batch.trajectory.obs
    ids = batch.trajectory.episode_id
    prefix = batch.history
    if prefix is not None:
        obs = jnp.concatenate((prefix.obs, obs), axis=1)
        ids = jnp.concatenate((prefix.episode_id, ids), axis=1)
    output = evaluate_sequence(model, params, obs, ids)
    if output.value.shape != ids.shape or output.logits.shape[:-1] != ids.shape:
        raise ValueError(
            "sequence must return value [B,L] and logits [B,L,A] for all inputs"
        )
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
    if not isinstance(model.lookback, int) or model.lookback < 0:
        raise ValueError("model.lookback must be a nonnegative integer")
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
        total, metrics = ppo_loss(
            distribution.log_probs(output.logits),
            output.value.astype(jnp.float32),
            trajectory.action,
            trajectory.log_prob,
            batch.advantages,
            batch.targets,
            trajectory.valid,
            clip_param=config.clip_param,
            vf_coeff=config.vf_coeff,
            vf_clip=config.vf_clip,
            entropy_coeff=config.entropy_coeff,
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
        finished = trajectory.terminated | trajectory.truncated
        metrics.update(
            env_steps=jnp.int32(config.batch_size),
            gradient_updates=jnp.int32(config.num_epochs * config.num_minibatches),
            episodes=finished.sum(),
            episode_return_sum=trajectory.episode_return.sum(),
            episode_return_mean=masked_mean(trajectory.episode_return, finished),
            reward_mean=trajectory.reward.mean(),
        )
        return PPOState(params, aux_params, opt_state, rollout, key), metrics

    jax.eval_shape(
        lambda key: update(init(key)), jax.ShapeDtypeStruct((2,), jnp.uint32)
    )
    return PPO(init, update, config.batch_size)
