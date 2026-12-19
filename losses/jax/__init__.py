"""Pure JAX objectives for categorical policies and auxiliary heads."""

from .auxiliary import AuxiliaryLoss, linear_classifier
from .ppo import Categorical, action_log_prob, masked_mean, ppo_loss

__all__ = [
    "AuxiliaryLoss",
    "Categorical",
    "action_log_prob",
    "linear_classifier",
    "masked_mean",
    "ppo_loss",
]
