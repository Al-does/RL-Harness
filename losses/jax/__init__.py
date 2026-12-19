"""Pure JAX objectives for categorical policies and auxiliary heads."""

from .auxiliary import AuxiliaryLoss, linear_classifier
from .ppo import Categorical, action_log_prob, clipped_policy_loss, masked_mean, ppo_loss

__all__ = [
    "AuxiliaryLoss",
    "Categorical",
    "action_log_prob",
    "clipped_policy_loss",
    "linear_classifier",
    "masked_mean",
    "ppo_loss",
]
