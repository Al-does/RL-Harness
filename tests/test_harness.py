"""Contract tests for the generic experiment harness."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from harness.artifacts import (
    RunArtifacts,
    finish_run_manifest,
    record_result,
    start_run_manifest,
)
from harness.cli import execute_experiment, load_experiment, make_run_context
from harness.context import RunContext
from harness.hardware import detect_profile
from harness.seeding import (
    child_seed_sequence,
    named_seed_sequences,
    seed_sequence_to_int,
)


def make_context(tmp_path: Path, **overrides) -> RunContext:
    values = {
        "experiment_dir": tmp_path / "experiment",
        "results_dir": tmp_path / "experiment" / "results" / "run",
        "artifacts_dir": tmp_path / "experiment" / "artifacts" / "run",
        "run_id": "run",
    }
    values.update(overrides)
    return RunContext(**values)


def test_run_context_defaults_to_seed_42_and_is_immutable(tmp_path):
    context = make_context(tmp_path)

    assert context.seed == 42
    with pytest.raises(FrozenInstanceError):
        context.seed = 7
    with pytest.raises(ValueError, match="distinct"):
        make_context(
            tmp_path,
            results_dir=tmp_path / "same",
            artifacts_dir=tmp_path / "same",
        )


def test_detect_profile_uses_single_gpu_safe_cuda_layout(monkeypatch):
    monkeypatch.setattr("jax.default_backend", lambda: "gpu")
    assert detect_profile() == "cuda4090"


def test_named_seed_streams_are_stable_distinct_and_accept_zero():
    keys = {
        "probe_train": (0,),
        "probe_test": (1,),
    }
    reordered_keys = {
        "probe_test": (1,),
        "probe_train": (0,),
    }

    first = named_seed_sequences(0, keys)
    second = named_seed_sequences(0, keys)
    reordered = named_seed_sequences(0, reordered_keys)
    first_values = {
        name: np.random.default_rng(stream).integers(2**31, size=8)
        for name, stream in first.items()
    }
    second_values = {
        name: np.random.default_rng(stream).integers(2**31, size=8)
        for name, stream in second.items()
    }
    reordered_values = {
        name: np.random.default_rng(stream).integers(2**31, size=8)
        for name, stream in reordered.items()
    }

    np.testing.assert_array_equal(
        first_values["probe_train"],
        second_values["probe_train"],
    )
    np.testing.assert_array_equal(
        first_values["probe_test"],
        second_values["probe_test"],
    )
    np.testing.assert_array_equal(
        first_values["probe_train"],
        reordered_values["probe_train"],
    )
    assert not np.array_equal(
        first_values["probe_train"],
        first_values["probe_test"],
    )
    assert seed_sequence_to_int(child_seed_sequence(0, (0, 3))) == (
        seed_sequence_to_int(child_seed_sequence(0, (0, 3)))
    )
    assert seed_sequence_to_int(child_seed_sequence(0, (0, 3))) != (
        seed_sequence_to_int(child_seed_sequence(0, (1, 3)))
    )


def test_results_artifacts_manifest_and_metrics_remain_separate(tmp_path):
    source = tmp_path / "experiment" / "experiment.py"
    source.parent.mkdir()
    source.write_text("def run(context):\n    return None\n")
    context = make_context(tmp_path)

    manifest = start_run_manifest(
        context,
        experiment_module="example.experiment",
        experiment_file=source,
        command=["rl-harness", "example.experiment"],
        runtime_overrides={"seed": 42},
    )
    record_result(
        context,
        {
            "training_iteration": 1,
            "env_runners": {"episode_return_mean": 2.5},
            "histogram": [1, 2, 3],
        },
    )
    completed = finish_run_manifest(context, status="completed")

    paths = RunArtifacts.from_context(context)
    assert paths.manifest_path.parent == context.results_dir
    assert paths.checkpoints_dir.is_relative_to(context.artifacts_dir)
    assert not context.results_dir.is_relative_to(context.artifacts_dir)
    assert not context.artifacts_dir.is_relative_to(context.results_dir)
    assert manifest["runtime"]["seed"] == 42
    assert manifest["experiment"]["source_sha256"]
    assert manifest["schema_version"] == 2
    assert "library" in manifest["git"]
    assert manifest["git"]["library"]["package"] == "rl-harness"
    assert completed["status"] == "completed"
    progress = json.loads(
        paths.metrics_path.read_text().splitlines()[0]
    )
    assert progress["training_iteration"] == 1
    assert progress["env_runners/episode_return_mean"] == 2.5
    assert "histogram" not in progress


def test_jax_cuda_profile_queries_cuda_when_cpu_is_default(monkeypatch):
    import jax
    from harness.hardware import preflight_jax

    cpu = jax.local_devices(backend="cpu")[0]

    def devices(*, backend):
        if backend == "cuda":
            raise RuntimeError("CUDA unavailable")
        return [cpu]

    monkeypatch.setattr(jax, "local_devices", devices)
    with pytest.raises(RuntimeError, match="could not initialize CUDA"):
        preflight_jax("cuda4090")


def test_jax_cli_selects_device_before_loading_recipe_without_legacy_imports(tmp_path):
    package = tmp_path / "sample_study"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "experiment.py").write_text(
        "import sys\n"
        "import jax, learners, losses\n"
        "assert jax.config.jax_default_device.platform == 'cpu'\n"
        "def run(context):\n"
        "    assert context.hardware.name == 'cpu'\n"
        "    assert 'torch' not in sys.modules and 'ray' not in sys.modules\n"
    )
    subprocess.run(
        [
            sys.executable, "-m", "harness.cli", "sample_study.experiment",
            "--hardware", "cpu", "--smoke", "--run-id", "cpu",
        ],
        cwd=tmp_path,
        check=True,
    )
    manifest = json.loads(
        (package / ".smoke/cpu/results/run_manifest.json").read_text()
    )
    assert manifest["status"] == "completed"
    assert manifest["runtime"]["overrides"]["runtime"] == "jax"
    assert manifest["hardware"]["jax_backend"] == "cpu"
    assert all(manifest["framework_versions"][name] for name in ("jax", "jaxlib", "optax"))


def test_cli_loads_leaf_and_records_success(tmp_path, monkeypatch):
    package = tmp_path / "sample_study" / "condition"
    package.mkdir(parents=True)
    (tmp_path / "sample_study" / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "experiment.py").write_text(
        "def run(context):\n"
        "    (context.results_dir / 'summary.json').write_text('{}')\n"
        "    return context.seed\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    experiment = load_experiment("sample_study.condition.experiment")
    context = make_run_context(
        experiment,
        run_id="test-run",
        hardware_profile="cpu",
    )
    result = execute_experiment(experiment, context, command=["test"])

    assert result == 42
    assert context.results_dir == package / "results" / "test-run"
    assert context.artifacts_dir == package / "artifacts" / "test-run"
    manifest = json.loads(
        (context.results_dir / "run_manifest.json").read_text()
    )
    assert manifest["status"] == "completed"


def test_smoke_context_uses_ignored_output_root(tmp_path, monkeypatch):
    package = tmp_path / "smoke_study" / "condition"
    package.mkdir(parents=True)
    (tmp_path / "smoke_study" / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "experiment.py").write_text("def run(context):\n    return None\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    experiment = load_experiment("smoke_study.condition.experiment")
    context = make_run_context(
        experiment,
        run_id="smoke-run",
        smoke=True,
        hardware_profile="cpu",
    )

    assert context.results_dir == package / ".smoke" / "smoke-run" / "results"
    assert context.artifacts_dir == package / ".smoke" / "smoke-run" / "artifacts"


def test_publish_smoke_context_uses_normal_durable_paths(
    tmp_path,
    monkeypatch,
):
    package = tmp_path / "publish_smoke_study" / "condition"
    package.mkdir(parents=True)
    (tmp_path / "publish_smoke_study" / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "experiment.py").write_text("def run(context):\n    return None\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    experiment = load_experiment("publish_smoke_study.condition.experiment")

    context = make_run_context(
        experiment,
        run_id="live-smoke",
        smoke=True,
        publish_smoke=True,
        hardware_profile="cpu",
    )

    assert context.results_dir == package / "results" / "live-smoke"
    assert context.artifacts_dir == package / "artifacts" / "live-smoke"
    assert context.publish_smoke is True


def test_publish_smoke_execution_forces_artifact_upload(
    tmp_path,
    monkeypatch,
):
    package = tmp_path / "publish_execution_study" / "condition"
    package.mkdir(parents=True)
    (tmp_path / "publish_execution_study" / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "experiment.py").write_text(
        "def run(context):\n    return {'ok': True}\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    experiment = load_experiment(
        "publish_execution_study.condition.experiment"
    )
    context = make_run_context(
        experiment,
        run_id="live-smoke",
        smoke=True,
        publish_smoke=True,
        hardware_profile="cpu",
    )
    uploads = []
    observed_policies = []
    experiment = SimpleNamespace(
        module_name=experiment.module_name,
        file=experiment.file,
        run=lambda context: observed_policies.append(
            context.upload_artifacts
        ),
    )
    monkeypatch.setattr(
        "harness.cli.maybe_upload_run_artifacts",
        lambda context, *, upload, experiment_module: uploads.append(upload),
    )

    execute_experiment(experiment, context)

    assert uploads == [True]
    assert observed_policies == [True]


def test_execution_propagates_disabled_upload_policy(
    tmp_path,
    monkeypatch,
):
    source = tmp_path / "disabled_upload" / "experiment.py"
    source.parent.mkdir(parents=True)
    source.write_text("def run(context):\n    return None\n")
    context = make_context(tmp_path)
    policies = []
    experiment = SimpleNamespace(
        module_name="disabled_upload.experiment",
        file=source,
        run=lambda context: policies.append(context.upload_artifacts),
    )
    monkeypatch.setattr(
        "harness.cli.maybe_upload_run_artifacts",
        lambda context, *, upload, experiment_module: None,
    )

    execute_experiment(
        experiment,
        context,
        upload_artifacts=False,
    )

    assert policies == [False]


def test_publish_smoke_execution_rejects_disabled_upload(
    tmp_path,
    monkeypatch,
):
    package = tmp_path / "publish_execution_disabled" / "condition"
    package.mkdir(parents=True)
    (tmp_path / "publish_execution_disabled" / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "experiment.py").write_text("def run(context):\n    return None\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    experiment = load_experiment(
        "publish_execution_disabled.condition.experiment"
    )
    context = make_run_context(
        experiment,
        run_id="live-smoke",
        smoke=True,
        publish_smoke=True,
        hardware_profile="cpu",
    )

    with pytest.raises(ValueError, match="require artifact upload"):
        execute_experiment(
            experiment,
            context,
            upload_artifacts=False,
        )


def test_publish_smoke_requires_smoke_mode(tmp_path):
    experiment = SimpleNamespace(directory=tmp_path)

    with pytest.raises(ValueError, match="requires smoke=True"):
        make_run_context(
            experiment,
            publish_smoke=True,
            hardware_profile="cpu",
        )


def test_packages_import_outside_repository_root(tmp_path):
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import analysis, envs, harness, learners, losses; "
            "import importlib.util as u; "
            "assert u.find_spec('experiments') is None",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
