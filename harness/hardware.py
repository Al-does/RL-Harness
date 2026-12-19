"""Operational hardware profiles and device preflight."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Infrastructure settings that do not change an experiment's science."""

    name: str
    learner_device: str


PROFILES = {
    "cuda4090": HardwareProfile("cuda4090", "cuda"),
    "cpu": HardwareProfile("cpu", "cpu"),
}


def detect_profile() -> str:
    """Select a profile for contexts built outside the CLI."""
    import jax

    return "cuda4090" if jax.default_backend() == "gpu" else "cpu"


def preflight_jax(profile: str):
    """Select and exercise the requested device before importing a recipe."""
    import jax
    import jax.numpy as jnp

    backend = None
    if profile == "cpu":
        # Avoid GPU allocation even on a workstation with both backends.
        jax.config.update("jax_platforms", "cpu")
        backend = "cpu"
    elif profile != "auto":
        if PROFILES[profile].learner_device != "cuda":
            raise ValueError(f"JAX requires a CPU or CUDA profile, got {profile!r}")
        backend = "cuda"

    try:
        device = jax.local_devices(backend=backend)[0]
    except RuntimeError as error:
        if backend != "cuda":
            raise
        raise RuntimeError(
            f"{profile} requested a GPU but JAX could not initialize CUDA. "
            "Check the CUDA driver and the jax-cuda extra."
        ) from error
    if device.platform not in {"cpu", "gpu"}:
        raise RuntimeError(f"Unsupported JAX platform: {device.platform}")
    with jax.default_device(device):
        probe = jax.jit(lambda x: x + 1)(jnp.int32(1))
        probe.block_until_ready()
        if probe.device != device:
            raise RuntimeError(f"JAX preflight ran on {probe.device}, expected {device}")
    return device
