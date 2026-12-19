"""Categorical sampling scores and masked PPO objective on device arrays."""

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp


def masked_mean(values, mask):
    """Average over valid rows. An empty selection contributes zero."""
    if values.shape != mask.shape or mask.dtype != jnp.bool_:
        raise ValueError("Expected one boolean mask entry per scalar loss")
    return jnp.where(mask, values, 0).sum() / jnp.maximum(mask.sum(), 1)


@dataclass(frozen=True)
class Categorical:
    """Use the same temperature and uniform exploration mixture in both paths."""

    temperature: float = 1.0
    epsilon: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")

    def log_probs(self, logits):
        scaled = logits.astype(jnp.float32) / self.temperature
        if self.epsilon == 0:
            return jax.nn.log_softmax(scaled)
        uniform = self.epsilon / scaled.shape[-1]
        return jnp.log((1 - self.epsilon) * jax.nn.softmax(scaled) + uniform)

    def sample(self, key, logits):
        scores = self.log_probs(logits)
        action = jax.random.categorical(key, scores).astype(jnp.int32)
        return action, action_log_prob(scores, action)


def action_log_prob(log_probs, actions):
    return jnp.take_along_axis(log_probs, actions[..., None], axis=-1)[..., 0]


def ppo_loss(
    log_probs,
    values,
    actions,
    old_log_prob,
    advantages,
    targets,
    valid,
    *,
    clip_param,
    vf_coeff,
    vf_clip,
    entropy_coeff,
):
    """Clipped surrogate, capped squared value error and distribution entropy."""
    log_ratio = action_log_prob(log_probs, actions) - old_log_prob
    ratio = jnp.exp(log_ratio)
    clipped = jnp.clip(ratio, 1.0 - clip_param, 1.0 + clip_param)
    surrogate = jnp.minimum(ratio * advantages, clipped * advantages)
    policy_loss = -masked_mean(surrogate, valid)
    value_loss = masked_mean(jnp.minimum(jnp.square(values - targets), vf_clip), valid)
    finite_logs = jnp.where(jnp.isneginf(log_probs), 0.0, log_probs)
    entropy = masked_mean(-(jnp.exp(log_probs) * finite_logs).sum(-1), valid)
    total = policy_loss + vf_coeff * value_loss - entropy_coeff * entropy
    return total, {
        "policy_loss": policy_loss,
        "vf_loss": value_loss,
        "entropy": entropy,
        "approx_kl": masked_mean(ratio - 1.0 - log_ratio, valid),
        "clip_fraction": masked_mean(ratio != clipped, valid),
    }
