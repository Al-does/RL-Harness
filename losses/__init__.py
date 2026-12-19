"""Composable objective primitives and optional RLlib loss mixins."""

from importlib import import_module

__all__ = [
    "NextTokenAuxLossMixin",
    "masked_classification_metrics",
    "quantile_huber_loss",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(name)
    module = "quantile_huber" if name == "quantile_huber_loss" else "next_token"
    return getattr(import_module(f".{module}", __name__), name)
