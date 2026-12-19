"""Tests for optional Backblaze B2 artifact upload."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from harness.artifacts import maybe_upload_run_artifacts, start_run_manifest
from harness.cli import LoadedExperiment, execute_experiment
from harness.context import RunContext
from harness.jax_runner import run_jax
from harness.runners import wait_for_pending_checkpoint_uploads
from harness.storage.b2 import (
    B2StorageConfig,
    B2_ENV_KEYS,
    REMOTE_ARTIFACTS_FILENAME,
    b2_env_for_remote,
    download_jax_checkpoint,
    is_b2_configured,
    load_b2_settings,
    parse_env_file,
    upload_artifact_directory,
    upload_run_artifacts,
)


@pytest.fixture
def isolated_b2_env(monkeypatch, tmp_path):
    """Ignore developer ~/.rl_harness_b2_env during tests."""
    monkeypatch.setenv("RL_HARNESS_B2_ENV_FILE", str(tmp_path / "missing-b2.env"))
    for key in (*B2_ENV_KEYS, "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.delenv(key, raising=False)


def make_context(tmp_path: Path, **overrides) -> RunContext:
    values = {
        "experiment_dir": tmp_path / "experiments" / "study" / "condition",
        "results_dir": tmp_path / "experiments" / "study" / "condition" / "results" / "run",
        "artifacts_dir": tmp_path / "experiments" / "study" / "condition" / "artifacts" / "run",
        "run_id": "run",
    }
    values.update(overrides)
    return RunContext(**values)


def test_is_b2_configured_reads_env(isolated_b2_env, monkeypatch):
    monkeypatch.delenv("B2_BUCKET", raising=False)
    assert is_b2_configured() is False

    monkeypatch.setenv("B2_BUCKET", "bucket")
    monkeypatch.setenv("B2_ENDPOINT", "https://s3.us-west-004.backblazeb2.com")
    monkeypatch.setenv("B2_APPLICATION_KEY_ID", "key-id")
    monkeypatch.setenv("B2_APPLICATION_KEY", "secret")
    assert is_b2_configured() is True


def test_upload_run_artifacts_writes_manifest_and_uploads(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    experiment_dir = repo / "experiments" / "study" / "condition"
    results_dir = experiment_dir / "results" / "run-id"
    artifacts_dir = experiment_dir / "artifacts" / "run-id"
    checkpoint = artifacts_dir / "checkpoints" / "module_state_final.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    context = make_context(
        tmp_path,
        experiment_dir=experiment_dir,
        results_dir=results_dir,
        artifacts_dir=artifacts_dir,
        run_id="run-id",
    )

    client = MagicMock()
    monkeypatch.setattr(
        "harness.storage.b2.B2StorageConfig.s3_client",
        lambda self: client,
    )

    config = B2StorageConfig(
        bucket="alex-rl-artifacts",
        endpoint="https://s3.us-west-004.backblazeb2.com",
        access_key_id="key-id",
        secret_access_key="secret",
        prefix="dev",
    )
    summary = upload_run_artifacts(
        context,
        config=config,
        experiment_module="experiments.study.condition.experiment",
        client=client,
    )

    uploaded_keys = [call.args[2] for call in client.upload_file.call_args_list]
    assert (
        "dev/experiments/study/condition/run-id/checkpoints/module_state_final.pt"
        in uploaded_keys
    )
    assert (
        "dev/experiments/study/condition/run-id/metadata/durability_manifest.json"
        in uploaded_keys
    )
    assert summary["status"] == "completed"
    assert summary["file_count"] == 1
    assert summary["manifest_file"] == REMOTE_ARTIFACTS_FILENAME
    assert summary["canonical_manifest_key"].endswith(
        "metadata/durability_manifest.json"
    )

    remote_manifest = json.loads(
        (results_dir / REMOTE_ARTIFACTS_FILENAME).read_text()
    )
    assert remote_manifest["files"][0]["uri"].startswith("s3://alex-rl-artifacts/")
    assert remote_manifest["files"][0]["sha256"]
    assert (results_dir / "durability_manifest.json").is_file()


def test_upload_artifact_directory_uploads_under_run_prefix(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    experiment_dir = repo / "experiments" / "study" / "condition"
    artifacts_dir = experiment_dir / "artifacts" / "run-id"
    step_dir = artifacts_dir / "step_checkpoints" / "steps_002000000"
    step_dir.mkdir(parents=True)
    (step_dir / "rllib_checkpoint.json").write_text("{}")
    (step_dir / "weights.pt").write_bytes(b"weights")
    context = make_context(
        tmp_path,
        experiment_dir=experiment_dir,
        results_dir=experiment_dir / "results" / "run-id",
        artifacts_dir=artifacts_dir,
        run_id="run-id",
    )

    client = MagicMock()
    config = B2StorageConfig(
        bucket="alex-rl-artifacts",
        endpoint="https://s3.us-west-004.backblazeb2.com",
        access_key_id="key-id",
        secret_access_key="secret",
        prefix="dev",
    )
    summary = upload_artifact_directory(
        context,
        step_dir,
        config=config,
        experiment_module="experiments.study.condition.experiment",
        client=client,
    )

    uploaded_keys = [call.args[2] for call in client.upload_file.call_args_list]
    assert sorted(uploaded_keys) == [
        "dev/experiments/study/condition/run-id/"
        "step_checkpoints/steps_002000000/rllib_checkpoint.json",
        "dev/experiments/study/condition/run-id/"
        "step_checkpoints/steps_002000000/weights.pt",
    ]
    assert summary["file_count"] == 2
    assert summary["directory"] == "steps_002000000"
    assert summary["files"][0]["sha256"]
    # Incremental uploads write no manifest files.
    assert not (
        experiment_dir / "results" / "run-id" / REMOTE_ARTIFACTS_FILENAME
    ).exists()


def test_upload_artifact_directory_rejects_paths_outside_artifacts(
    tmp_path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    experiment_dir = repo / "experiments" / "study" / "condition"
    artifacts_dir = experiment_dir / "artifacts" / "run-id"
    outside = experiment_dir / "results" / "run-id"
    outside.mkdir(parents=True)
    context = make_context(
        tmp_path,
        experiment_dir=experiment_dir,
        results_dir=outside,
        artifacts_dir=artifacts_dir,
        run_id="run-id",
    )
    config = B2StorageConfig(
        bucket="bucket",
        endpoint="https://s3.us-west-004.backblazeb2.com",
        access_key_id="key-id",
        secret_access_key="secret",
    )
    with pytest.raises(ValueError, match="not under this run's artifacts"):
        upload_artifact_directory(context, outside, config=config)


def test_maybe_upload_run_artifacts_skips_when_not_configured(
    isolated_b2_env, tmp_path, monkeypatch
):
    monkeypatch.delenv("B2_BUCKET", raising=False)
    context = make_context(tmp_path)
    source = context.experiment_dir / "experiment.py"
    source.parent.mkdir(parents=True)
    source.write_text("def run(context):\n    return None\n")
    start_run_manifest(
        context,
        experiment_module="experiments.study.condition.experiment",
        experiment_file=source,
    )

    assert maybe_upload_run_artifacts(context) is None
    manifest = json.loads((context.results_dir / "run_manifest.json").read_text())
    assert "remote_artifacts" not in manifest


def test_maybe_upload_run_artifacts_honors_context_policy(
    isolated_b2_env, tmp_path, monkeypatch
):
    monkeypatch.setenv("B2_BUCKET", "bucket")
    monkeypatch.setenv("B2_ENDPOINT", "https://s3.us-west-004.backblazeb2.com")
    monkeypatch.setenv("B2_APPLICATION_KEY_ID", "key-id")
    monkeypatch.setenv("B2_APPLICATION_KEY", "secret")
    context = make_context(tmp_path, upload_artifacts=False)
    monkeypatch.setattr(
        "harness.storage.b2.upload_run_artifacts",
        lambda *args, **kwargs: pytest.fail("upload should be disabled"),
    )

    assert maybe_upload_run_artifacts(context) is None


def test_maybe_upload_run_artifacts_records_manifest_summary(
    isolated_b2_env, tmp_path, monkeypatch
):
    monkeypatch.setenv("B2_BUCKET", "bucket")
    monkeypatch.setenv("B2_ENDPOINT", "https://s3.us-west-004.backblazeb2.com")
    monkeypatch.setenv("B2_APPLICATION_KEY_ID", "key-id")
    monkeypatch.setenv("B2_APPLICATION_KEY", "secret")

    context = make_context(tmp_path)
    source = context.experiment_dir / "experiment.py"
    source.parent.mkdir(parents=True)
    source.write_text("def run(context):\n    return None\n")
    start_run_manifest(
        context,
        experiment_module="experiments.study.condition.experiment",
        experiment_file=source,
    )

    monkeypatch.setattr(
        "harness.storage.b2.upload_run_artifacts",
        lambda *args, **kwargs: {
            "backend": "b2-s3",
            "bucket": "bucket",
            "endpoint": "https://s3.us-west-004.backblazeb2.com",
            "prefix": "experiments/study/condition/run",
            "base_uri": "s3://bucket/experiments/study/condition/run/",
            "status": "completed",
            "started_at": "t0",
            "uploaded_at": "t1",
            "file_count": 1,
            "total_bytes": 7,
            "manifest_file": REMOTE_ARTIFACTS_FILENAME,
        },
    )

    summary = maybe_upload_run_artifacts(context)
    assert summary is not None
    manifest = json.loads((context.results_dir / "run_manifest.json").read_text())
    assert manifest["remote_artifacts"]["base_uri"].startswith("s3://bucket/")


def test_maybe_upload_run_artifacts_requires_config_when_forced(
    isolated_b2_env, tmp_path
):
    context = make_context(tmp_path)
    with pytest.raises(RuntimeError, match="not configured"):
        maybe_upload_run_artifacts(context, upload=True)


def test_parse_env_file_reads_exported_values(tmp_path):
    path = tmp_path / "b2.env"
    path.write_text(
        "\n".join(
            [
                "# comment",
                'export B2_BUCKET="my-bucket"',
                "export B2_ENDPOINT=https://s3.us-west-004.backblazeb2.com",
                "export B2_APPLICATION_KEY_ID=004abc",
                "export B2_APPLICATION_KEY=K004secret",
                "export B2_PREFIX=dev",
            ]
        )
    )
    values = parse_env_file(path)
    assert values["B2_BUCKET"] == "my-bucket"
    assert values["B2_PREFIX"] == "dev"


def test_b2_storage_config_normalizes_endpoint_without_scheme():
    config = B2StorageConfig.from_settings(
        {
            "B2_BUCKET": "bucket",
            "B2_ENDPOINT": "s3.us-west-004.backblazeb2.com",
            "B2_APPLICATION_KEY_ID": "key-id",
            "B2_APPLICATION_KEY": "secret",
        }
    )
    assert config is not None
    assert config.endpoint == "https://s3.us-west-004.backblazeb2.com"


def test_load_b2_settings_normalizes_endpoint_from_secrets_file(
    isolated_b2_env, tmp_path, monkeypatch
):
    env_file = tmp_path / "b2.env"
    env_file.write_text(
        "\n".join(
            [
                "export B2_BUCKET=bucket",
                "export B2_ENDPOINT=s3.us-west-004.backblazeb2.com",
                "export B2_APPLICATION_KEY_ID=key-id",
                "export B2_APPLICATION_KEY=secret",
            ]
        )
    )
    monkeypatch.setenv("RL_HARNESS_B2_ENV_FILE", str(env_file))

    settings = load_b2_settings()
    assert settings["B2_ENDPOINT"] == "https://s3.us-west-004.backblazeb2.com"
    assert b2_env_for_remote()["B2_ENDPOINT"] == (
        "https://s3.us-west-004.backblazeb2.com"
    )


def test_b2_env_for_remote_requires_all_required_keys(isolated_b2_env, monkeypatch):
    monkeypatch.delenv("B2_BUCKET", raising=False)
    monkeypatch.delenv("B2_ENDPOINT", raising=False)
    monkeypatch.delenv("B2_APPLICATION_KEY_ID", raising=False)
    monkeypatch.delenv("B2_APPLICATION_KEY", raising=False)
    assert b2_env_for_remote() == {}

    monkeypatch.setenv("B2_BUCKET", "bucket")
    monkeypatch.setenv("B2_ENDPOINT", "https://s3.us-west-004.backblazeb2.com")
    monkeypatch.setenv("B2_APPLICATION_KEY_ID", "key-id")
    monkeypatch.setenv("B2_APPLICATION_KEY", "secret")
    monkeypatch.setenv("B2_PREFIX", "alex")
    assert b2_env_for_remote() == {
        "B2_BUCKET": "bucket",
        "B2_ENDPOINT": "https://s3.us-west-004.backblazeb2.com",
        "B2_APPLICATION_KEY_ID": "key-id",
        "B2_APPLICATION_KEY": "secret",
        "B2_PREFIX": "alex",
    }


class FakeStore:
    def __init__(self):
        self.objects = {}
        self.metadata = {}
        self.uploads = []
        self.fail_key = None

    def upload_file(self, path, bucket, key, *, ExtraArgs=None):
        if key == self.fail_key:
            raise OSError("interrupted upload")
        self.objects[key] = Path(path).read_bytes()
        self.metadata[key] = (ExtraArgs or {}).get("Metadata", {})
        self.uploads.append(key)

    def head_object(self, *, Bucket, Key):
        return {"ContentLength": len(self.objects[Key]), "Metadata": self.metadata[Key]}

    def get_object(self, *, Bucket, Key):
        return {"Body": BytesIO(self.objects[Key]), "Metadata": self.metadata[Key]}

    def download_file(self, bucket, key, path):
        Path(path).write_bytes(self.objects[key])


@pytest.fixture
def store(isolated_b2_env, monkeypatch):
    store = FakeStore()
    config = B2StorageConfig("bucket", "https://example.invalid", "id", "key", "dev")
    monkeypatch.setattr(B2StorageConfig, "from_env", classmethod(lambda cls: config))
    monkeypatch.setattr(B2StorageConfig, "s3_client", lambda self: store)
    yield store
    wait_for_pending_checkpoint_uploads()


@pytest.mark.parametrize("policy, smoke", [(None, True), (None, False), (False, False)])
def test_jax_incremental_upload_requires_explicit_opt_in(tmp_path, store, policy, smoke):
    run_jax(
        make_context(tmp_path, upload_artifacts=policy, smoke=smoke),
        init=lambda key: key,
        update=lambda key: (key, {}),
        env_steps_per_update=1,
        target_env_steps=0,
    )
    wait_for_pending_checkpoint_uploads()
    assert store.uploads == []


def test_jax_default_final_upload_is_recoverable(tmp_path, store):
    context = make_context(tmp_path)
    result = run_jax(
        context,
        init=lambda key: key,
        update=lambda key: (key, {}),
        env_steps_per_update=1,
        target_env_steps=1,
    )
    assert store.uploads == []
    assert maybe_upload_run_artifacts(context)["status"] == "completed"
    prefix = "dev/condition/run/checkpoints/step_000000000001"
    recovered = download_jax_checkpoint(prefix, tmp_path / "resume")
    original = result.checkpoints[-1]
    assert (recovered / "state.bin").read_bytes() == (original / "state.bin").read_bytes()


def test_jax_retry_repairs_only_stale_objects(tmp_path, store):
    context = make_context(tmp_path, upload_artifacts=True)
    run_jax(
        context,
        init=lambda key: key,
        update=lambda key: (key, {}),
        env_steps_per_update=1,
        target_env_steps=0,
    )
    wait_for_pending_checkpoint_uploads()
    prefix = "dev/condition/run/checkpoints/step_000000000000"
    state = f"{prefix}/state.bin"
    metadata = f"{prefix}/metadata.json"
    assert store.uploads == [state, metadata]
    store.metadata[metadata].clear()
    with pytest.raises(ValueError, match="checksum"):
        download_jax_checkpoint(prefix, tmp_path / "resume")
    store.fail_key = metadata
    assert maybe_upload_run_artifacts(context)["status"] == "failed"
    store.fail_key = None
    assert maybe_upload_run_artifacts(context)["status"] == "completed"
    assert store.uploads.count(state) == 1
    assert store.uploads.count(metadata) == 2
    download_jax_checkpoint(prefix, tmp_path / "resume")


def test_interrupted_jax_run_recovers_only_verified_checkpoints(tmp_path, store):
    import jax.numpy as jnp

    def project(state):
        if int(state) == 2:
            raise InterruptedError
        return state

    context = make_context(tmp_path, upload_artifacts=True)
    kwargs = dict(
        init=lambda key: jnp.array(0),
        update=lambda state: (state + 1, {}),
        target_env_steps=8,
        env_steps_per_update=4,
        checkpoint_steps=(1, 2, 4),
    )
    with pytest.raises(InterruptedError):
        run_jax(context, **kwargs, model_snapshot=project)
    wait_for_pending_checkpoint_uploads()
    root = "dev/condition/run/checkpoints"
    assert store.uploads == [
        f"{root}/step_{step:012d}/{name}"
        for step in (0, 4)
        for name in ("model.bin", "state.bin", "metadata.json")
    ]

    prefix = f"{root}/step_000000000004"
    destination = tmp_path / "cache" / "resume"
    for name in ("metadata.json", "state.bin", "model.bin"):
        key = f"{prefix}/{name}"
        original = store.objects.pop(key)
        with pytest.raises(KeyError):
            download_jax_checkpoint(prefix, destination)
        store.objects[key] = bytes(len(original))
        with pytest.raises(ValueError, match="(?i)checksum"):
            download_jax_checkpoint(prefix, destination)
        assert list(destination.parent.iterdir()) == []
        store.objects[key] = original

    recovered = download_jax_checkpoint(prefix, destination)
    with pytest.raises(FileExistsError):
        download_jax_checkpoint(prefix, destination)
    result = run_jax(make_context(tmp_path / "fresh", resume_from=recovered), **kwargs)
    assert int(result.state) == result.updates == 2
    assert result.checkpoints[0] == recovered
    assert len(result.checkpoints) == 2


def test_jax_finalization_retries_partial_upload_and_indexes_reused_files(tmp_path, store):
    context = make_context(tmp_path, smoke=True, publish_smoke=True)
    prefix = "dev/experiments/study/experiment/run/checkpoints/step_000000000000"
    store.fail_key = f"{prefix}/state.bin"

    def run(context):
        run_jax(
            context,
            init=lambda key: key,
            update=lambda key: (key, {}),
            target_env_steps=0,
            env_steps_per_update=1,
            model_snapshot=lambda key: key,
        )
        wait_for_pending_checkpoint_uploads()
        assert store.uploads == [f"{prefix}/model.bin"]
        store.fail_key = None

    module = ModuleType("experiments.study.experiment")
    experiment = LoadedExperiment(
        module.__name__, module, context.experiment_dir / "experiment.py", run
    )
    execute_experiment(experiment, context, runtime_overrides={"runtime": "jax"})
    keys = [key for key in store.uploads if "/checkpoints/" in key]
    names = ("model.bin", "state.bin", "metadata.json")
    assert keys == [f"{prefix}/{name}" for name in names]
    results = context.results_dir
    manifest = json.loads((results / "durability_manifest.json").read_text())
    assert manifest == json.loads((results / REMOTE_ARTIFACTS_FILENAME).read_text())
    artifacts = [row for row in manifest["files"] if row["kind"] == "artifact"]
    assert [row["key"] for row in artifacts] == keys
    run_manifest = json.loads((results / "run_manifest.json").read_text())
    assert run_manifest["remote_artifacts"]["status"] == "completed"
    download_jax_checkpoint(prefix, tmp_path / "retry")
