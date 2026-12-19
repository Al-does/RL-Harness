"""Exercise CUDA in the locked training interpreter, then release its GPU memory."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

from harness.cli import build_parser
from harness.hardware import preflight_jax


def parse_jax_options(argv: list[str]) -> argparse.Namespace:
    """Apply the training CLI's aliases and abbreviations before renting or running."""
    try:
        options = build_parser().parse_args(argv)
    except SystemExit as error:
        raise ValueError("invalid JAX training command") from error
    if options.hardware_profile not in {"auto", "cuda4090"}:
        raise ValueError("Serverless JAX requires --hardware cuda4090 or auto")
    if options.upload_artifacts is not True:
        raise ValueError("Serverless JAX requires --upload-artifacts")
    return options


def probe(argv: list[str]) -> dict[str, str]:
    options = parse_jax_options(argv)
    device = preflight_jax("cuda4090")
    cuda_version = version("nvidia-cuda-runtime")
    if device.platform != "gpu" or not cuda_version.startswith("13."):
        raise RuntimeError("Serverless JAX requires a CUDA 13 GPU")
    metadata = {
        "runtime": "jax",
        "gpu_name": device.device_kind,
        "cuda_version": cuda_version,
        "jax_version": version("jax"),
        "jaxlib_version": version("jaxlib"),
        "jax_cuda_plugin_version": version("jax-cuda13-plugin"),
        "optax_version": version("optax"),
        "gymnasium_version": version("gymnasium"),
        "python_version": platform.python_version(),
        "lock_sha256": hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest(),
    }
    # Relative overrides use the training process's working directory.
    if options.results_dir is not None:
        metadata["results_dir"] = str(options.results_dir.absolute())
    return metadata


if __name__ == "__main__":
    print(json.dumps(probe(sys.argv[1:])))
