"""Keep legacy-only suites out of collection in a base JAX installation."""

from importlib.util import find_spec


torch_installed = find_spec("torch") is not None
ray = find_spec("ray")
collect_ignore = []
if not torch_installed:
    collect_ignore.append("test_optimizer.py")
if not torch_installed or ray is None or ray.origin is None:
    collect_ignore.extend([
        "test_env_runners.py",
        "test_gru_residual_mlp.py",
        "test_idaac.py",
        "test_integration.py",
        "test_iqn.py",
        "test_loss_composition.py",
        "test_model_composition.py",
        "test_ppg.py",
        "test_qr_value.py",
        "test_rlmodules.py",
    ])
