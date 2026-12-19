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
from harness.runners import (
    build_tuner,
    run_algorithm,
    run_tune,
    save_algorithm_checkpoint,
    wait_for_pending_checkpoint_uploads,
)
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
    pytest.importorskip("torch")
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)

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


class FakeAlgorithm:
    def __init__(self, results):
        self.results = iter(results)
        self.stopped = False
        self.saved_paths = []

    def train(self):
        return next(self.results)

    def stop(self):
        self.stopped = True

    def save_to_path(self, path):
        self.saved_paths.append(Path(path))
        return str(path)


class FakeConfig:
    algo_class = object

    def __init__(self, algorithm=None, param_space=None):
        self.algorithm = algorithm
        self.param_space = param_space or {"seed": 42}

    def build_algo(self):
        return self.algorithm

    def to_dict(self):
        return dict(self.param_space)


def test_direct_runner_stops_records_and_cleans_up(tmp_path):
    algorithm = FakeAlgorithm(
        [{"training_iteration": 1}, {"training_iteration": 2}]
    )
    records = []
    context = make_context(tmp_path, upload_artifacts=False)

    final = run_algorithm(
        FakeConfig(algorithm),
        context,
        should_stop=lambda result: result["training_iteration"] >= 2,
        recorder=lambda ctx, result: records.append((ctx, result)),
        checkpoint_interval=2,
        checkpoint_at_end=True,
    )

    assert final["training_iteration"] == 2
    assert [result["training_iteration"] for _, result in records] == [1, 2]
    assert algorithm.stopped
    assert algorithm.saved_paths == [
        context.artifacts_dir / "checkpoints" / "iteration_000002"
    ]


def test_direct_runner_stops_algorithm_when_stopping_check_raises(tmp_path):
    algorithm = FakeAlgorithm([{"training_iteration": 1}])

    with pytest.raises(RuntimeError, match="bad stop"):
        run_algorithm(
            FakeConfig(algorithm),
            make_context(tmp_path),
            should_stop=lambda result: (_ for _ in ()).throw(
                RuntimeError("bad stop")
            ),
            recorder=lambda context, result: None,
        )

    assert algorithm.stopped


def _configure_b2(monkeypatch, calls):
    import harness.storage

    monkeypatch.setattr(harness.storage, "is_b2_configured", lambda: True)
    monkeypatch.setattr(
        harness.storage,
        "upload_artifact_directory",
        lambda context, path: calls.append(path)
        or {"file_count": 0, "total_bytes": 0, "base_uri": "s3://b/p/"},
    )


def test_save_algorithm_checkpoint_uploads_when_b2_configured(
    tmp_path, monkeypatch
):
    calls = []
    _configure_b2(monkeypatch, calls)
    context = make_context(tmp_path)
    algorithm = FakeAlgorithm([])

    saved = save_algorithm_checkpoint(
        algorithm, context, label="iteration_000001"
    )
    wait_for_pending_checkpoint_uploads()

    assert calls == [saved]
    assert saved == context.artifacts_dir / "checkpoints" / "iteration_000001"


def test_save_algorithm_checkpoint_skips_upload_when_b2_missing(
    tmp_path, monkeypatch
):
    import harness.storage

    calls = []
    monkeypatch.setattr(harness.storage, "is_b2_configured", lambda: False)
    monkeypatch.setattr(
        harness.storage,
        "upload_artifact_directory",
        lambda context, path: calls.append(path),
    )
    save_algorithm_checkpoint(
        FakeAlgorithm([]), make_context(tmp_path), label="ckpt"
    )

    assert calls == []


def test_save_algorithm_checkpoint_honors_upload_opt_out(
    tmp_path, monkeypatch
):
    calls = []
    _configure_b2(monkeypatch, calls)
    context = make_context(tmp_path)

    save_algorithm_checkpoint(
        FakeAlgorithm([]), context, label="ckpt", upload=False
    )
    wait_for_pending_checkpoint_uploads()

    assert calls == []


def test_save_algorithm_checkpoint_honors_run_upload_policy(
    tmp_path, monkeypatch
):
    calls = []
    _configure_b2(monkeypatch, calls)

    save_algorithm_checkpoint(
        FakeAlgorithm([]),
        make_context(tmp_path, upload_artifacts=False),
        label="disabled",
    )
    save_algorithm_checkpoint(
        FakeAlgorithm([]),
        make_context(
            tmp_path,
            upload_artifacts=True,
            smoke=True,
        ),
        label="enabled",
    )
    wait_for_pending_checkpoint_uploads()

    assert [path.name for path in calls] == ["enabled"]


def test_run_level_upload_request_requires_b2(tmp_path, monkeypatch):
    import harness.storage

    monkeypatch.setattr(harness.storage, "is_b2_configured", lambda: False)

    with pytest.raises(RuntimeError, match="B2 is not configured"):
        save_algorithm_checkpoint(
            FakeAlgorithm([]),
            make_context(tmp_path, upload_artifacts=True),
            label="ckpt",
        )


def test_save_algorithm_checkpoint_skips_throwaway_smoke(
    tmp_path, monkeypatch
):
    calls = []
    _configure_b2(monkeypatch, calls)
    context = make_context(tmp_path, smoke=True)

    save_algorithm_checkpoint(FakeAlgorithm([]), context, label="ckpt")
    save_algorithm_checkpoint(
        FakeAlgorithm([]), context, label="ckpt2", upload=True
    )
    wait_for_pending_checkpoint_uploads()

    assert [path.name for path in calls] == ["ckpt2"]


def test_save_algorithm_checkpoint_upload_failure_keeps_training(
    tmp_path, monkeypatch
):
    import harness.storage

    monkeypatch.setattr(harness.storage, "is_b2_configured", lambda: True)
    monkeypatch.setattr(
        harness.storage,
        "upload_artifact_directory",
        lambda context, path: (_ for _ in ()).throw(RuntimeError("b2 down")),
    )

    saved = save_algorithm_checkpoint(
        FakeAlgorithm([]), make_context(tmp_path), label="ckpt"
    )
    wait_for_pending_checkpoint_uploads()

    assert saved.name == "ckpt"


def test_save_algorithm_checkpoint_explicit_upload_requires_b2(
    tmp_path, monkeypatch
):
    import harness.storage

    monkeypatch.setattr(harness.storage, "is_b2_configured", lambda: False)

    with pytest.raises(RuntimeError, match="B2 is not configured"):
        save_algorithm_checkpoint(
            FakeAlgorithm([]),
            make_context(tmp_path),
            label="ckpt",
            upload=True,
        )


def test_save_algorithm_checkpoint_supports_custom_root(
    tmp_path, monkeypatch
):
    calls = []
    _configure_b2(monkeypatch, calls)
    context = make_context(tmp_path)
    root = context.artifacts_dir / "step_checkpoints"

    saved = save_algorithm_checkpoint(
        FakeAlgorithm([]), context, label="steps_025000000", root=root
    )
    wait_for_pending_checkpoint_uploads()

    assert saved == root / "steps_025000000"
    assert calls == [saved]


def test_tune_single_trial_construction_uses_artifact_storage(
    tmp_path, monkeypatch
):
    tune = pytest.importorskip("ray.tune")

    captured = {}

    class CapturingTuner:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(tune, "Tuner", CapturingTuner)
    context = make_context(tmp_path)
    config = FakeConfig(param_space={"seed": 42})

    tuner = build_tuner(
        config,
        context,
        stop={"training_iteration": 1},
    )

    assert isinstance(tuner, CapturingTuner)
    assert captured["trainable"] is object
    assert captured["param_space"] == {"seed": 42}
    assert captured["tune_config"] is None
    assert captured["run_config"].storage_path == str(context.artifacts_dir)
    assert captured["run_config"].name == "tune"
    assert len(captured["run_config"].callbacks) == 1


def test_tune_checkpoint_callback_uploads_and_preserves_callbacks(
    tmp_path, monkeypatch
):
    tune = pytest.importorskip("ray.tune")

    captured = {}
    uploads = []
    existing_callback = tune.Callback()
    _configure_b2(monkeypatch, uploads)

    class CapturingTuner:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(tune, "Tuner", CapturingTuner)
    context = make_context(tmp_path)
    checkpoint_dir = (
        context.artifacts_dir / "tune" / "trial" / "checkpoint_000001"
    )
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "weights").write_bytes(b"weights")

    build_tuner(
        FakeConfig(),
        context,
        stop={"training_iteration": 1},
        run_config_kwargs={"callbacks": [existing_callback]},
    )
    callbacks = captured["run_config"].callbacks
    callbacks[-1].on_checkpoint(
        iteration=1,
        trials=[],
        trial=SimpleNamespace(),
        checkpoint=tune.Checkpoint.from_directory(checkpoint_dir),
    )
    wait_for_pending_checkpoint_uploads()

    assert callbacks[0] is existing_callback
    assert uploads == [checkpoint_dir]


def test_tune_checkpoint_callback_drains_previous_upload_before_queueing(
    tmp_path, monkeypatch
):
    tune = pytest.importorskip("ray.tune")

    captured = {}
    events = []

    class CapturingTuner:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(tune, "Tuner", CapturingTuner)
    monkeypatch.setattr(
        "harness.runners.wait_for_pending_checkpoint_uploads",
        lambda: events.append("wait"),
    )
    monkeypatch.setattr(
        "harness.runners._upload_checkpoint",
        lambda context, path, upload: events.append(f"upload:{path.name}"),
    )
    context = make_context(tmp_path)
    checkpoint_dir = (
        context.artifacts_dir / "tune" / "trial" / "checkpoint_000002"
    )
    checkpoint_dir.mkdir(parents=True)

    build_tuner(
        FakeConfig(),
        context,
        stop={"training_iteration": 2},
    )
    captured["run_config"].callbacks[-1].on_checkpoint(
        iteration=2,
        trials=[],
        trial=SimpleNamespace(),
        checkpoint=tune.Checkpoint.from_directory(checkpoint_dir),
    )

    assert events == ["wait", "upload:checkpoint_000002"]


def test_tune_checkpoint_callback_tolerates_upload_failure(
    tmp_path, monkeypatch
):
    tune = pytest.importorskip("ray.tune")

    captured = {}

    class CapturingTuner:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(tune, "Tuner", CapturingTuner)
    monkeypatch.setattr("harness.storage.is_b2_configured", lambda: True)
    monkeypatch.setattr(
        "harness.storage.upload_artifact_directory",
        lambda context, path: (_ for _ in ()).throw(RuntimeError("b2 down")),
    )
    context = make_context(tmp_path)
    checkpoint_dir = (
        context.artifacts_dir / "tune" / "trial" / "checkpoint_000001"
    )
    checkpoint_dir.mkdir(parents=True)

    build_tuner(
        FakeConfig(),
        context,
        stop={"training_iteration": 1},
    )
    captured["run_config"].callbacks[-1].on_checkpoint(
        iteration=1,
        trials=[],
        trial=SimpleNamespace(),
        checkpoint=tune.Checkpoint.from_directory(checkpoint_dir),
    )
    wait_for_pending_checkpoint_uploads()


def test_tune_checkpoint_callback_honors_disabled_run_policy(
    tmp_path, monkeypatch
):
    tune = pytest.importorskip("ray.tune")

    captured = {}
    uploads = []
    _configure_b2(monkeypatch, uploads)

    class CapturingTuner:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(tune, "Tuner", CapturingTuner)
    context = make_context(tmp_path, upload_artifacts=False)
    checkpoint_dir = (
        context.artifacts_dir / "tune" / "trial" / "checkpoint_000001"
    )
    checkpoint_dir.mkdir(parents=True)

    build_tuner(
        FakeConfig(),
        context,
        stop={"training_iteration": 1},
    )
    captured["run_config"].callbacks[-1].on_checkpoint(
        iteration=1,
        trials=[],
        trial=SimpleNamespace(),
        checkpoint=tune.Checkpoint.from_directory(checkpoint_dir),
    )
    wait_for_pending_checkpoint_uploads()

    assert uploads == []




def test_tune_runner_writes_compact_trial_summary(tmp_path, monkeypatch):
    checkpoint = SimpleNamespace(path="/tmp/checkpoint")
    history = SimpleNamespace(
        iterrows=lambda: [
            (
                0,
                SimpleNamespace(
                    to_dict=lambda: {
                        "training_iteration": 1,
                        "episode_return_mean": 2.5,
                        "config/large/tree": True,
                    }
                ),
            ),
            (
                1,
                SimpleNamespace(
                    to_dict=lambda: {
                        "training_iteration": 2,
                        "episode_return_mean": float("nan"),
                    }
                ),
            ),
        ]
    )
    result = SimpleNamespace(
        metrics={
            "trial_id": "trial-1",
            "training_iteration": 1,
            "config": {"large": {"tree": True}},
        },
        metrics_dataframe=history,
        checkpoint=checkpoint,
        config={"seed": 7},
        path="/tmp/trial",
        error=None,
    )
    tuner = SimpleNamespace(fit=lambda: [result])
    monkeypatch.setattr(
        "harness.runners.build_tuner",
        lambda *args, **kwargs: tuner,
    )
    context = make_context(tmp_path)

    returned = run_tune(
        FakeConfig(),
        context,
        stop={"training_iteration": 1},
    )

    assert returned == [result]
    summary = json.loads(
        (context.results_dir / "tune_summary.json").read_text()
    )
    assert summary["trials"][0]["resolved_seed"] == 7
    assert "config/large/tree" not in summary["trials"][0]["metrics"]
    progress = [
        json.loads(line)
        for line in (context.artifacts_dir / "metrics.jsonl")
        .read_text()
        .splitlines()
    ]
    assert [row["training_iteration"] for row in progress] == [1, 2]
    assert {row["trial_id"] for row in progress} == {"trial-1"}
    assert progress[-1].get("env_runners/episode_return_mean") is None
    assert all("config/large/tree" not in row for row in progress)
    assert context.artifacts_dir.joinpath("metrics.jsonl").is_file()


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


@pytest.mark.parametrize(
    "installed, expected",
    [
        ({}, "jax"),
        ({"ray": "ray.py"}, "jax"),
        ({"ray": None, "torch": "torch.py"}, "jax"),
        ({"ray": "ray.py", "torch": "torch.py"}, "legacy"),
    ],
)
def test_cli_default_requires_both_legacy_packages(monkeypatch, installed, expected):
    from harness import cli

    specs = {name: SimpleNamespace(origin=origin) for name, origin in installed.items()}
    monkeypatch.setattr(cli.importlib.util, "find_spec", specs.get)
    monkeypatch.setattr(cli, "_launch", lambda args: args.runtime)
    assert cli.main(["sample.experiment"]) == expected


def test_cli_explains_missing_legacy_dependencies(monkeypatch):
    from harness import cli

    def missing_ray(module_name):
        raise ModuleNotFoundError(name="ray")

    monkeypatch.setattr(cli, "load_experiment", missing_ray)
    with pytest.raises(ModuleNotFoundError, match=r"rl-harness\[legacy\]"):
        cli.main(["sample.experiment", "--runtime", "legacy"])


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
            "--runtime", "jax", "--hardware", "cpu", "--smoke", "--run-id", "cpu",
        ],
        cwd=tmp_path,
        check=True,
    )
    manifest = json.loads(
        (package / ".smoke/cpu/results/run_manifest.json").read_text()
    )
    assert manifest["status"] == "completed"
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
