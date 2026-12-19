"""Exact discrete soft actor-critic objectives for categorical policies."""

import jax
import jax.numpy as jnp


def _policy_values(log_probs, q1, q2):
    if log_probs.shape != q1.shape or q1.shape != q2.shape:
        raise ValueError(
            "Policy and both critics must agree on batch, time and actions"
        )
    probs = jnp.exp(log_probs)
    finite_logs = jnp.where(jnp.isneginf(log_probs), 0.0, log_probs)
    entropy = -(probs * finite_logs).sum(-1)
    expected_q = (probs * jnp.minimum(q1, q2)).sum(-1)
    return expected_q, entropy


def critic_targets(
    reward, log_probs, target_q1, target_q2, *, gamma, alpha, bootstrap=None
):
    """One-step soft targets for complete, synchronized episodes.

    For [B,T] rewards, predictions start at the first action observation.
    Supply either [B,T,A] predictions for a finite horizon, or [B,T+1,A]
    including the final pre-reset observation and a [B] boolean bootstrap mask.
    All Q values here are in return units.
    """
    expected_q, entropy = _policy_values(log_probs, target_q1, target_q2)
    values = expected_q + alpha * entropy
    if bootstrap is None:
        values = jnp.concatenate((values, jnp.zeros_like(reward[:, :1])), axis=1)
    else:
        if bootstrap.shape != reward.shape[:1] or bootstrap.dtype != jnp.bool_:
            raise ValueError("Expected one boolean bootstrap flag per episode")
        values = values.at[:, -1].set(jnp.where(bootstrap, values[:, -1], 0))
    if values[:, 1:].shape != reward.shape:
        raise ValueError("Expected one successor value per reward")
    return jax.lax.stop_gradient(reward + gamma * values[:, 1:])


def critic_loss(prediction1, prediction2, action, targets, *, q_scale=1.0):
    """Summed twin MSE in network units, where each head predicts q_scale * Q."""
    if prediction1.shape != prediction2.shape or prediction1.shape[:-1] != action.shape:
        raise ValueError("Expected two sets of action values per decision")
    if action.shape != targets.shape:
        raise ValueError("Expected one target per action")
    scaled = q_scale * jax.lax.stop_gradient(targets)

    def mse(prediction):
        chosen = jnp.take_along_axis(prediction, action[..., None], axis=-1)[..., 0]
        return jnp.mean(jnp.square(chosen - scaled))

    return mse(prediction1) + mse(prediction2)


def actor_loss(log_probs, q1, q2, alpha):
    """Optimize only the policy against the updated, unscaled online critics."""
    q1, q2, alpha = jax.lax.stop_gradient((q1, q2, alpha))
    expected_q, entropy = _policy_values(log_probs, q1, q2)
    loss = -(expected_q + alpha * entropy).mean()
    return loss, {
        "actor_loss": loss,
        "policy_entropy": entropy.mean(),
        "mean_q": jnp.minimum(q1, q2).mean(),
        "mean_policy_q": expected_q.mean(),
    }


def alpha_loss(log_alpha, entropy, target_entropy):
    """Minimizing raises alpha when mean policy entropy is below target (nats)."""
    return log_alpha * jax.lax.stop_gradient(entropy - target_entropy)
