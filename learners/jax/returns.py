"""Batch-major trajectory returns with explicit bootstrap and trace masks."""

import jax
import jax.numpy as jnp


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

    def backward(running, inputs):
        residual, keep = inputs
        advantage = residual + gamma * gae_lambda * jnp.where(keep, running, 0)
        return advantage, advantage

    _, advantages = jax.lax.scan(
        backward, jnp.zeros_like(delta[:, 0]), (delta.T, trace.T), reverse=True
    )
    return advantages.T, jnp.where(valid, advantages.T + value, 0)
