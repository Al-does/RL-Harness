"""Keep legacy-only suites out of collection in a base JAX installation."""

from importlib.util import find_spec


torch_installed = find_spec("torch") is not None
ray = find_spec("ray")
collect_ignore = []
if not torch_installed:
    collect_ignore.append("test_optimizer.py")
if not torch_installed or ray is None or ray.origin is None:
    collect_ignore.append("legacy")
