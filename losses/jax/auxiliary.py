"""Composable training-only heads with recipe-supplied targets and masks."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from zlib import crc32

import jax
import jax.numpy as jnp
import optax

from .ppo import masked_mean


@dataclass(frozen=True)
class AuxiliaryLoss:
    """One objective with independently initialized, namespaced parameters.

    init(key) -> head params (use () for a parameter-free term).
    predict(head params, model output) -> predictions.
    target(trajectory) -> (targets, boolean mask [B,T]).
    loss(predictions, targets) -> per-row losses [B,T].
    """

    name: str
    weight: float
    init: Callable
    predict: Callable
    target: Callable
    loss: Callable

    def __post_init__(self):
        if not self.name.strip() or "/" in self.name:
            raise ValueError("Each auxiliary name must be a nonempty namespace")
        if not math.isfinite(self.weight):
            raise ValueError("Auxiliary weight must be finite")
        if self.weight and not all(
            map(callable, (self.init, self.predict, self.target, self.loss))
        ):
            raise ValueError(
                f"{self.name} requires init, predict, target and loss callables"
            )

    def evaluate(self, params, output, trajectory):
        targets, mask = self.target(trajectory)
        if mask.shape != trajectory.valid.shape or mask.dtype != jnp.bool_:
            raise ValueError(f"{self.name} target mask must be boolean [batch, time]")
        valid = mask & trajectory.valid
        predictions = self.predict(params, output)
        losses = self.loss(predictions, targets)
        mean = masked_mean(losses, valid)
        return self.weight * mean, {
            f"{self.name}/loss": mean,
            f"{self.name}/count": valid.sum(),
        }


def active_terms(auxiliary):
    terms = tuple(term for term in auxiliary if term.weight)
    if len({term.name for term in terms}) != len(terms):
        raise ValueError("Active auxiliary namespaces must be unique")
    return terms


def init_heads(terms, key):
    """Keep each head's initialization independent of the other active terms."""
    return {
        term.name: term.init(jax.random.fold_in(key, crc32(term.name.encode())))
        for term in terms
    }


def linear_classifier(name, weight, feature_dim, num_classes, target):
    """Attach a linear softmax head to output.features at learning time."""
    if min(feature_dim, num_classes) < 1:
        raise ValueError("Classifier dimensions must be positive")

    def init(key):
        kernel = jax.nn.initializers.glorot_uniform()(key, (feature_dim, num_classes))
        return kernel, jnp.zeros(num_classes, jnp.float32)

    def predict(params, output):
        if output.features is None or output.features.shape[-1] != feature_dim:
            raise ValueError(f"{name} requires model features of width {feature_dim}")
        kernel, bias = params
        return output.features @ kernel + bias

    return AuxiliaryLoss(
        name,
        weight,
        init,
        predict,
        target,
        optax.softmax_cross_entropy_with_integer_labels,
    )
