"""Composable models, neural components and learner extensions."""

from importlib import import_module

# Resolve the historical package-level API only for callers using RLlib.
_LEGACY_EXPORTS = {
    "ConfigurableOptimizerMixin": ("optimizer", "ConfigurableOptimizerMixin"),
    "HUBER_KAPPA_KEY": ("ppo_iqn", "HUBER_KAPPA_KEY"),
    "IDAAC": ("idaac", "IDAAC"),
    "IDAACConfig": ("idaac", "IDAACConfig"),
    "IDAACTorchLearner": ("idaac", "IDAACTorchLearner"),
    "IQNPPOTorchLearner": ("ppo_iqn", "IQNPPOTorchLearner"),
    "LOSS_COEFFICIENT_KEY": ("ppo_iqn", "LOSS_COEFFICIENT_KEY"),
    "PPG": ("ppg", "PPG"),
    "PPGConfig": ("ppg", "PPGConfig"),
    "PPGTorchLearner": ("ppg", "PPGTorchLearner"),
    "QR_HUBER_KAPPA_KEY": ("ppo_qr", "HUBER_KAPPA_KEY"),
    "QR_LOSS_COEFFICIENT_KEY": ("ppo_qr", "LOSS_COEFFICIENT_KEY"),
    "QRPPOTorchLearner": ("ppo_qr", "QRPPOTorchLearner"),
    "build_torch_optimizer": ("optimizer", "build_torch_optimizer"),
}
__all__ = list(_LEGACY_EXPORTS)


def __getattr__(name: str):
    if name not in _LEGACY_EXPORTS:
        raise AttributeError(name)
    module, attribute = _LEGACY_EXPORTS[name]
    return getattr(import_module(f".{module}", __name__), attribute)
