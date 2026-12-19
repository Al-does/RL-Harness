"""Exercise CUDA in the locked training interpreter, then release its GPU memory."""

from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

from harness.hardware import preflight_jax


def probe() -> dict[str, str]:
    device = preflight_jax("cuda4090")
    cuda_version = version("nvidia-cuda-runtime")
    if device.platform != "gpu" or not cuda_version.startswith("13."):
        raise RuntimeError("Serverless JAX requires a CUDA 13 GPU")
    return {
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


if __name__ == "__main__":
    print(json.dumps(probe()))
