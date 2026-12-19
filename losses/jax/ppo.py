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

    def policy_log_probs(self, logits):
        """Tempered policy before uniform exploration."""
        return jax.nn.log_softmax(logits.astype(jnp.float32) / self.temperature)

    def log_probs(self, logits):
        if self.epsilon == 0:
            return self.policy_log_probs(logits)
        scaled = logits.astype(jnp.float32) / self.temperature
        uniform = self.epsilon / scaled.shape[-1]
        return jnp.log((1 - self.epsilon) * jax.nn.softmax(scaled) + uniform)

    def sample(self, key, logits):
        scores = self.log_probs(logits)
        action = jax.random.categorical(key, scores).astype(jnp.int32)
        return action, action_log_prob(scores, action)


def action_log_prob(log_probs, actions):
    return jnp.take_along_axis(log_probs, actions[..., None], axis=-1)[..., 0]


def clipped_policy_loss(
    log_probs,
    actions,
    old_log_prob,
    advantages,
    valid,
    *,
    clip_param,
    entropy_coeff,
    entropy_log_probs=None,
):
    """Masked clipped surrogate with optional separate entropy distribution.

    Both likelihoods must include the same exploration mixture. Pass
    entropy_log_probs to regularize the policy before exploration.
    """
    log_ratio = jnp.where(valid, action_log_prob(log_probs, actions) - old_log_prob, 0)
    ratio = jnp.exp(log_ratio)
    clipped = jnp.clip(ratio, 1.0 - clip_param, 1.0 + clip_param)
    advantages = jnp.where(valid, advantages, 0)
    surrogate = jnp.minimum(ratio * advantages, clipped * advantages)
    policy_loss = -masked_mean(surrogate, valid)
    if entropy_log_probs is None:
        entropy_log_probs = log_probs
    logs = jnp.where(valid[..., None], entropy_log_probs, 0)
    finite_logs = jnp.where(jnp.isneginf(logs), 0.0, logs)
    entropy = masked_mean(-(jnp.exp(logs) * finite_logs).sum(-1), valid)
    return policy_loss - entropy_coeff * entropy, {
        "policy_loss": policy_loss,
        "entropy": entropy,
        "approx_kl": masked_mean(ratio - 1.0 - log_ratio, valid),
        "clip_fraction": masked_mean(ratio != clipped, valid),
    }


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
    policy, metrics = clipped_policy_loss(
        log_probs,
        actions,
        old_log_prob,
        advantages,
        valid,
        clip_param=clip_param,
        entropy_coeff=entropy_coeff,
    )
    value_loss = masked_mean(jnp.minimum(jnp.square(values - targets), vf_clip), valid)
    metrics["vf_loss"] = value_loss
    return policy + vf_coeff * value_loss, metrics
