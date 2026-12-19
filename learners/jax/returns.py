"""Batch-major trajectory returns with explicit bootstrap and trace masks."""

import jax
import jax.numpy as jnp


def _discounted_sum(rows, trace, discount):
    def backward(running, inputs):
        current, keep = inputs
        total = current + discount * jnp.where(keep, running, 0)
        return total, total

    _, totals = jax.lax.scan(
        backward, jnp.zeros_like(rows[:, 0]), (rows.T, trace.T), reverse=True
    )
    return totals.T


def discounted_returns(reward, terminated, truncated, *, gamma, valid=None):
    """Monte Carlo reward-to-go on [B,T] complete episodes.

    Both kinds of episode end include the current reward and cut the trace.
    Invalid rows return zero and also cut the trace.
    """
    if valid is None:
        valid = jnp.ones_like(terminated)
    reward = reward.astype(jnp.result_type(reward, jnp.float32))
    trace = valid & ~(terminated | truncated)
    return _discounted_sum(jnp.where(valid, reward, 0), trace, gamma)


def gae(
    reward,
    value,
    next_value,
    terminated,
    truncated,
    *,
    gamma,
    gae_lambda,
    bootstrap_truncations=True,
    valid=None,
):
    """Compute [B,T] advantages and value targets.

    next_value uses the final observation *before* reset. A truncation may
    bootstrap but always cuts the trace. Termination takes precedence. At the
    last valid row, bootstrap ongoing trajectories and end the reverse scan.
    """
    if valid is None:
        valid = jnp.ones_like(terminated)
    bootstrap = valid & ~terminated
    if not bootstrap_truncations:
        bootstrap = bootstrap & ~truncated
    trace = valid & ~(terminated | truncated)
    delta = reward + gamma * jnp.where(bootstrap, next_value, 0) - value
    delta = jnp.where(valid, delta, 0)

    advantages = _discounted_sum(delta, trace, gamma * gae_lambda)
    return advantages, jnp.where(valid, advantages + value, 0)
