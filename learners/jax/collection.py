"""On-device categorical rollouts for streaming and fixed-horizon environments."""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from losses.jax import Categorical

from .models import ActorCritic, select_rows


class History(NamedTuple):
    obs: jax.Array
    episode_id: jax.Array


class Rollout(NamedTuple):
    """State at an update boundary, independent of the policy parameters."""

    obs: jax.Array
    env_state: Any
    episode_return: jax.Array
    episode_id: jax.Array
    history: History


class Trajectory(NamedTuple):
    """Batch-major rows aligned with action time. next_obs always precedes reset."""

    obs: jax.Array
    episode_id: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array | None
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    next_obs: jax.Array
    next_value: jax.Array | None
    episode_return: jax.Array  # zero unless this transition ended the episode
    valid: jax.Array
    diagnostics: Any


def _reset(env, key, batch_size):
    return jax.vmap(env.reset)(jax.random.split(key, batch_size))


def initial_rollout(
    env, model: ActorCritic, key, num_envs: int, *, history_length: int | None = None
) -> Rollout:
    """Optionally retain more history for other models trained on the rollout."""
    if model.lookback is None:
        raise ValueError("Models with unbounded history require complete episodes")
    if history_length is None:
        history_length = model.lookback
    if history_length < model.lookback:
        raise ValueError("History must cover model.lookback")
    obs, state = _reset(env, key, num_envs)
    shape = (num_envs, history_length)
    history = History(
        jnp.zeros(shape + obs.shape[1:], obs.dtype), jnp.full(shape, -1, jnp.int32)
    )
    return Rollout(
        obs,
        state,
        jnp.zeros(num_envs, jnp.float32),
        jnp.zeros(num_envs, jnp.int32),
        history,
    )


def _rebuild_memory(model, params, rollout, empty):
    """Only replay raw observations of the unfinished episode, with current weights."""
    if model.lookback == 0:
        return empty
    history = jax.tree.map(lambda x: x[:, -model.lookback :], rollout.history)
    rebuild = getattr(model, "rebuild_memory", None)
    if rebuild is not None:
        current = history.episode_id == rollout.episode_id[:, None]
        return rebuild(params, history.obs, current.sum(axis=1, dtype=jnp.int32))

    def advance(memory, row):
        _, updated = model.step(params, memory, row.obs)
        return select_rows(row.episode_id == rollout.episode_id, updated, empty), None

    time_major = jax.tree.map(lambda x: x.swapaxes(0, 1), history)
    return jax.lax.scan(advance, empty, time_major)[0]


def _transition(env, model, params, distribution, diagnostics, obs, state, memory, key):
    action_key, env_key = jax.random.split(key)
    output, memory = model.step(params, memory, obs)
    shape = (obs.shape[0],)
    value = None if output.value is None else output.value.astype(jnp.float32)
    if value is not None and value.shape != shape:
        raise ValueError("step must return value [B] or None")
    if output.logits.shape[:-1] != shape:
        raise ValueError("step must return logits [B,A]")
    if output.logits.shape[-1] != getattr(env, "num_actions", output.logits.shape[-1]):
        raise ValueError("Policy action count must match env.num_actions")
    action, score = distribution.sample(action_key, output.logits)
    out = jax.vmap(env.step)(jax.random.split(env_key, obs.shape[0]), state, action)
    if (
        out.reward.shape != shape
        or out.terminated.shape != shape
        or out.truncated.shape != shape
    ):
        raise ValueError(
            "Expected scalar reward, terminated and truncated per environment"
        )
    if out.terminated.dtype != jnp.bool_ or out.truncated.dtype != jnp.bool_:
        raise ValueError("Expected boolean terminated and truncated")
    extra = () if diagnostics is None else diagnostics(out)
    return out, memory, action, score, value, extra


def _batch_major(rows, last_value):
    rows = jax.tree.map(lambda x: x.swapaxes(0, 1), rows)
    if rows.value is None:
        return rows
    following = jnp.concatenate((rows.value[:, 1:], last_value[:, None]), axis=1)
    next_value = jnp.where(rows.truncated, rows.next_value, following)
    return rows._replace(next_value=jnp.where(rows.terminated, 0, next_value))


def collect_streaming(
    env,
    model: ActorCritic,
    params,
    rollout: Rollout,
    key,
    num_steps: int,
    *,
    distribution=Categorical(),
    bootstrap_truncations=True,
    diagnostics=None,
) -> tuple[Rollout, Trajectory]:
    """Reset finished rows and keep all unfinished trajectories across calls.

    Policy-only models omit value and next_value, as in collect_episodes.
    """
    batch_size = rollout.obs.shape[0]
    empty = model.initial_memory(batch_size)
    if not model.lookback and jax.tree.leaves(empty):
        raise ValueError("Streaming models with memory require positive lookback")
    memory = _rebuild_memory(model, params, rollout, empty)

    def step(carry, step_key):
        obs, state, memory, episode_id, returns = carry
        sample_key, reset_key = jax.random.split(step_key)
        out, memory, action, score, value, extra = _transition(
            env,
            model,
            params,
            distribution,
            diagnostics,
            obs,
            state,
            memory,
            sample_key,
        )
        done = out.terminated | out.truncated
        total = returns + out.reward.astype(jnp.float32)
        bootstrap = None if value is None else jnp.zeros_like(value)
        if value is not None and bootstrap_truncations:
            bootstrap = jax.lax.cond(
                jnp.any(out.truncated & ~out.terminated),
                lambda: model.step(params, memory, out.obs)[0].value.astype(
                    jnp.float32
                ),
                lambda: bootstrap,
            )
        row = Trajectory(
            obs,
            episode_id,
            action,
            score,
            value,
            out.reward,
            out.terminated,
            out.truncated,
            out.obs,
            bootstrap,
            jnp.where(done, total, 0),
            jnp.ones_like(done),
            extra,
        )
        current = (out.obs, out.state)
        next_obs, next_state = jax.lax.cond(
            jnp.any(done),
            lambda: select_rows(done, _reset(env, reset_key, batch_size), current),
            lambda: current,
        )
        return (
            next_obs,
            next_state,
            select_rows(done, empty, memory),
            episode_id + done.astype(jnp.int32),
            jnp.where(done, 0, total),
        ), row

    start = (
        rollout.obs,
        rollout.env_state,
        memory,
        rollout.episode_id,
        rollout.episode_return,
    )
    end, rows = jax.lax.scan(step, start, jax.random.split(key, num_steps))
    obs, state, memory, episode_id, returns = end
    last_value = None
    if rows.value is not None:
        last_value = model.step(params, memory, obs)[0].value.astype(jnp.float32)
    trajectory = _batch_major(rows, last_value)
    history = rollout.history
    history_length = history.obs.shape[1]
    if history_length:
        history = jax.tree.map(
            lambda prev, new: jnp.concatenate((prev, new), axis=1)[
                :, -history_length :
            ],
            history,
            History(trajectory.obs, trajectory.episode_id),
        )
    return Rollout(obs, state, returns, episode_id, history), trajectory


def collect_episodes(
    env,
    model: ActorCritic,
    params,
    key,
    num_envs: int,
    num_steps: int,
    *,
    distribution=Categorical(),
    bootstrap_truncations=True,
    diagnostics=None,
) -> Trajectory:
    """One synchronized fixed-length episode per row.

    Requires every episode to end exactly at num_steps. Use streaming for
    early exits or continuing environments. No per-step reset or cache clears.
    Policy-only models omit value and next_value, including truncation bootstrap.
    """
    if getattr(env, "episode_length", num_steps) != num_steps:
        raise ValueError("Whole-episode num_steps must equal env.episode_length")
    reset_key, scan_key = jax.random.split(key)
    obs, state = _reset(env, reset_key, num_envs)
    memory = model.initial_memory(num_envs)

    def step(carry, step_key):
        obs, state, memory = carry
        out, memory, action, score, value, extra = _transition(
            env, model, params, distribution, diagnostics, obs, state, memory, step_key
        )
        row = Trajectory(
            obs,
            jnp.zeros_like(action),
            action,
            score,
            value,
            out.reward,
            out.terminated,
            out.truncated,
            out.obs,
            None if value is None else jnp.zeros_like(value),
            jnp.zeros(num_envs, jnp.float32),
            jnp.ones_like(out.terminated),
            extra,
        )
        return (out.obs, out.state, memory), row

    (obs, _, memory), rows = jax.lax.scan(
        step, (obs, state, memory), jax.random.split(scan_key, num_steps)
    )
    rows = rows._replace(
        episode_return=rows.episode_return.at[-1].set(rows.reward.sum(0))
    )
    if rows.value is None:
        return _batch_major(rows, None)
    final = jnp.zeros(num_envs, jnp.float32)
    if bootstrap_truncations:
        final = jax.lax.cond(
            jnp.any(rows.truncated[-1] & ~rows.terminated[-1]),
            lambda: model.step(params, memory, obs)[0].value.astype(jnp.float32),
            lambda: final,
        )
    rows = rows._replace(next_value=rows.next_value.at[-1].set(final))
    return _batch_major(rows, final)
