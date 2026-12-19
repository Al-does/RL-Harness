"""Backblaze B2 artifact storage via the S3-compatible API."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from harness.context import RunContext

REMOTE_ARTIFACTS_FILENAME = "remote_artifacts.json"
CANONICAL_MANIFEST_FILENAME = "durability_manifest.json"
B2_ENV_KEYS = (
    "B2_BUCKET",
    "B2_ENDPOINT",
    "B2_APPLICATION_KEY_ID",
    "B2_APPLICATION_KEY",
    "B2_PREFIX",
)
DEFAULT_B2_ENV_FILE = Path("~/.rl_harness_b2_env")
_JAX_CHECKPOINT_FILE = re.compile(
    r"checkpoints/step_[0-9]{12,}/(state\.bin|model\.bin|metadata\.json)"
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repository_root(start: Path) -> Path | None:
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _object_prefix(
    context: RunContext,
    *,
    base_prefix: str,
    experiment_module: str | None,
) -> str:
    """Build a stable, hierarchical object key prefix for one run."""
    segments: list[str] = []
    if base_prefix:
        segments.append(base_prefix.strip("/"))
    repository = _repository_root(context.experiment_dir)
    if repository is not None:
        try:
            relative = context.experiment_dir.resolve().relative_to(
                repository.resolve()
            )
            segments.append(relative.as_posix())
        except ValueError:
            segments.append(context.experiment_dir.name)
    elif experiment_module:
        segments.append(experiment_module.replace(".", "/"))
    else:
        segments.append(context.experiment_dir.name)
    segments.append(context.run_id)
    return "/".join(segment for segment in segments if segment)


def _iter_artifact_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    files = [path for path in root.rglob("*") if path.is_file()]
    files.sort()
    return files


def normalize_b2_endpoint(endpoint: str) -> str:
    """Ensure B2 S3 endpoints include a scheme (Backblaze omits https:// in UI)."""
    normalized = endpoint.strip()
    if not normalized.startswith(("http://", "https://")):
        normalized = f"https://{normalized}"
    return normalized


def b2_env_file_path() -> Path:
    return Path(
        os.environ.get("RL_HARNESS_B2_ENV_FILE", str(DEFAULT_B2_ENV_FILE))
    ).expanduser()


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a shell-style KEY=VALUE secrets file."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :]
        if "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        value = value.strip()
        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in {"'", '"'}
        ):
            value = value[1:-1]
        if key in B2_ENV_KEYS:
            values[key] = value
    return values


def load_b2_settings(
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Load B2 settings from ``~/.rl_harness_b2_env`` plus process env."""
    settings = parse_env_file(b2_env_file_path())
    source = dict(environ) if environ is not None else dict(os.environ)
    for key in B2_ENV_KEYS:
        value = source.get(key)
        if value:
            settings[key] = value
    access_key_id = settings.get("B2_APPLICATION_KEY_ID") or source.get(
        "AWS_ACCESS_KEY_ID"
    )
    secret_access_key = settings.get("B2_APPLICATION_KEY") or source.get(
        "AWS_SECRET_ACCESS_KEY"
    )
    if access_key_id:
        settings["B2_APPLICATION_KEY_ID"] = access_key_id
    if secret_access_key:
        settings["B2_APPLICATION_KEY"] = secret_access_key
    if settings.get("B2_ENDPOINT"):
        settings["B2_ENDPOINT"] = normalize_b2_endpoint(settings["B2_ENDPOINT"])
    return settings


def b2_env_for_remote(
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return B2 env vars to inject onto remote training boxes."""
    settings = load_b2_settings(environ)
    required = (
        "B2_BUCKET",
        "B2_ENDPOINT",
        "B2_APPLICATION_KEY_ID",
        "B2_APPLICATION_KEY",
    )
    if not all(settings.get(key) for key in required):
        return {}
    return {key: settings[key] for key in B2_ENV_KEYS if settings.get(key)}


@dataclass(frozen=True, slots=True)
class B2StorageConfig:
    """Credentials and bucket settings for B2's S3-compatible endpoint."""

    bucket: str
    endpoint: str
    access_key_id: str
    secret_access_key: str
    prefix: str = ""

    @classmethod
    def from_settings(
        cls,
        settings: Mapping[str, str] | None = None,
    ) -> B2StorageConfig | None:
        resolved = load_b2_settings() if settings is None else dict(settings)
        bucket = resolved.get("B2_BUCKET")
        endpoint = resolved.get("B2_ENDPOINT")
        access_key_id = resolved.get("B2_APPLICATION_KEY_ID")
        secret_access_key = resolved.get("B2_APPLICATION_KEY")
        if not all([bucket, endpoint, access_key_id, secret_access_key]):
            return None
        return cls(
            bucket=bucket,
            endpoint=normalize_b2_endpoint(endpoint),
            access_key_id=access_key_id,
            secret_access_key=secret_access_key,
            prefix=resolved.get("B2_PREFIX", "").strip("/"),
        )

    @classmethod
    def from_env(cls) -> B2StorageConfig | None:
        return cls.from_settings()

    def s3_client(self):
        try:
            import boto3
            from botocore.config import Config
        except ImportError as error:
            raise RuntimeError(
                "boto3 is required for artifact upload; install with "
                "`uv sync --extra storage` in rl-harness or add boto3 to your "
                "experiment environment."
            ) from error
        return boto3.client(
            "s3",
            endpoint_url=self.endpoint,
            aws_access_key_id=self.access_key_id,
            aws_secret_access_key=self.secret_access_key,
            config=Config(signature_version="s3v4"),
        )


def is_b2_configured() -> bool:
    return B2StorageConfig.from_env() is not None


def download_jax_checkpoint(
    prefix: str,
    destination: Path,
    *,
    config: B2StorageConfig | None = None,
    client: Any | None = None,
) -> Path:
    """Fetch one published JAX step into a fresh directory for --resume-from.

    Pass the full object key prefix including the step directory. A run may
    have been interrupted before either final manifest was written.
    """
    from harness.jax_checkpoints import read_checkpoint_metadata

    resolved = config or B2StorageConfig.from_env()
    if resolved is None:
        raise RuntimeError("B2 checkpoint download is not configured")
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    prefix = prefix.rstrip("/")
    s3 = client or resolved.s3_client()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".downloading-") as staging:
        directory = Path(staging)
        response = s3.get_object(Bucket=resolved.bucket, Key=f"{prefix}/metadata.json")
        with closing(response["Body"]) as body:
            raw = body.read()
        if hashlib.sha256(raw).hexdigest() != response.get("Metadata", {}).get("sha256"):
            raise ValueError("Missing or mismatched checksum for metadata.json")
        (directory / "metadata.json").write_bytes(raw)
        info = read_checkpoint_metadata(directory)
        if not prefix.endswith(f"/checkpoints/step_{info['env_steps']:012d}"):
            raise ValueError("Checkpoint progress does not match the requested step")
        # Never use remote metadata to construct arbitrary filenames.
        payloads = ("state", "model") if "model" in info else ("state",)
        for name in payloads:
            path = directory / f"{name}.bin"
            s3.download_file(resolved.bucket, f"{prefix}/{path.name}", str(path))
            if _file_sha256(path) != info[name]["sha256"]:
                raise ValueError(f"Checksum mismatch for {path.name}")
        directory.rename(destination)
    return destination


def _already_uploaded(client: Any, bucket: str, row: dict[str, Any]) -> bool:
    """Reuse only a matching object at this exact destination on finalization."""
    try:
        head = client.head_object(Bucket=bucket, Key=row["key"])
    except Exception:
        # A missing object or unavailable HEAD must fall back to a normal PUT.
        return False
    return (
        head.get("ContentLength") == row["size_bytes"]
        and head.get("Metadata", {}).get("sha256") == row["sha256"]
    )


def _upload_files(
    paths: list[Path],
    *,
    source_root: Path,
    key_prefix: str,
    config: B2StorageConfig,
    client: Any,
    kind: str | None = None,
    relative_path_prefix: str = "",
    jax_checkpoints: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    root = source_root.resolve()
    files: list[dict[str, Any]] = []
    total_bytes = 0
    incremental = kind is None
    if jax_checkpoints:
        # Publish metadata last in each directory, including on final retries.
        paths.sort(key=lambda path: (path.parent, path.name == "metadata.json"))
    for path in paths:
        relative_path = path.resolve().relative_to(root).as_posix()
        key = f"{key_prefix}/{relative_path}"
        size_bytes = path.stat().st_size
        checkpoint = jax_checkpoints and _JAX_CHECKPOINT_FILE.fullmatch(relative_path)
        if checkpoint and incremental and path.suffix == ".bin":
            # The JAX writer already hashed these immutable bytes during save.
            # Finalization independently hashes all files for its manifest.
            info = json.loads((path.parent / "metadata.json").read_text())
            digest = info[path.stem]["sha256"]
        else:
            digest = _file_sha256(path)
        row: dict[str, Any] = {
            "relative_path": f"{relative_path_prefix}{relative_path}",
            "key": key,
            "uri": f"s3://{config.bucket}/{key}",
            "sha256": digest,
            "size_bytes": size_bytes,
        }
        if kind is not None:
            row["kind"] = kind
        if not checkpoint:
            client.upload_file(str(path), config.bucket, key)
        elif incremental or not _already_uploaded(client, config.bucket, row):
            client.upload_file(
                str(path),
                config.bucket,
                key,
                ExtraArgs={"Metadata": {"sha256": digest}},
            )
        files.append(row)
        total_bytes += size_bytes
    return files, total_bytes


def upload_artifact_directory(
    context: RunContext,
    directory: Path,
    *,
    config: B2StorageConfig | None = None,
    experiment_module: str | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Upload one directory under ``artifacts/`` to B2 immediately.

    Incremental counterpart to :func:`upload_run_artifacts`: files land at the
    same keys they would occupy in the end-of-run upload, so a checkpoint saved
    mid-run becomes durable without waiting for training to finish. Writes no
    manifests; the end-of-run upload still records the canonical manifest.
    """
    resolved = config or B2StorageConfig.from_env()
    if resolved is None:
        raise RuntimeError(
            "B2 artifact upload is not configured. Set B2_BUCKET, B2_ENDPOINT, "
            "B2_APPLICATION_KEY_ID, and B2_APPLICATION_KEY."
        )
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"artifact directory not found: {root}")
    artifacts_root = Path(context.artifacts_dir).resolve()
    try:
        root.resolve().relative_to(artifacts_root)
    except ValueError as error:
        raise ValueError(
            f"{root} is not under this run's artifacts dir {artifacts_root}"
        ) from error

    prefix = _object_prefix(
        context,
        base_prefix=resolved.prefix,
        experiment_module=experiment_module,
    )
    s3 = client or resolved.s3_client()
    files, total_bytes = _upload_files(
        _iter_artifact_files(root),
        source_root=artifacts_root,
        key_prefix=prefix,
        config=resolved,
        client=s3,
        jax_checkpoints=context.upload_artifacts is True,
    )
    return {
        "backend": "b2-s3",
        "bucket": resolved.bucket,
        "endpoint": resolved.endpoint,
        "prefix": prefix,
        "base_uri": f"s3://{resolved.bucket}/{prefix}/",
        "directory": root.name,
        "uploaded_at": _utc_now(),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }


def upload_run_artifacts(
    context: RunContext,
    *,
    config: B2StorageConfig | None = None,
    experiment_module: str | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Upload artifacts plus compact results/plots/manifests to B2.

    Returns a compact summary for ``run_manifest.json`` and writes both the
    legacy ``remote_artifacts.json`` and canonical ``durability_manifest.json``.
    """
    resolved = config or B2StorageConfig.from_env()
    if resolved is None:
        raise RuntimeError(
            "B2 artifact upload is not configured. Set B2_BUCKET, B2_ENDPOINT, "
            "B2_APPLICATION_KEY_ID, and B2_APPLICATION_KEY."
        )

    prefix = _object_prefix(
        context,
        base_prefix=resolved.prefix,
        experiment_module=experiment_module,
    )
    base_uri = f"s3://{resolved.bucket}/{prefix}/"
    started_at = _utc_now()
    s3 = client or resolved.s3_client()
    files, total_bytes = _upload_files(
        _iter_artifact_files(context.artifacts_dir),
        source_root=context.artifacts_dir,
        key_prefix=prefix,
        config=resolved,
        client=s3,
        kind="artifact",
        # Final uploads must be recoverable even without incremental publication.
        jax_checkpoints=True,
    )

    # Upload compact results (JSON, plots, manifests, provenance) under a
    # dedicated prefix so they remain durable even if Git publication fails.
    compact_prefix = f"{prefix}/compact-results"
    result_paths = [
        path
        for path in _iter_artifact_files(context.results_dir)
        if path.relative_to(context.results_dir).as_posix()
        not in {
            REMOTE_ARTIFACTS_FILENAME,
            CANONICAL_MANIFEST_FILENAME,
        }
    ]
    result_files, result_bytes = _upload_files(
        result_paths,
        source_root=context.results_dir,
        key_prefix=compact_prefix,
        config=resolved,
        client=s3,
        kind="compact_result",
        relative_path_prefix="results/",
    )
    files.extend(result_files)
    total_bytes += result_bytes

    finished_at = _utc_now()
    canonical_key = f"{prefix}/metadata/{CANONICAL_MANIFEST_FILENAME}"
    payload: dict[str, Any] = {
        "backend": "b2-s3",
        "bucket": resolved.bucket,
        "endpoint": resolved.endpoint,
        "prefix": prefix,
        "base_uri": base_uri,
        "status": "completed",
        "started_at": started_at,
        "uploaded_at": finished_at,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
        "canonical_manifest_key": canonical_key,
        "kinds": sorted({str(row.get("kind") or "artifact") for row in files}),
    }
    context.results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = context.results_dir / REMOTE_ARTIFACTS_FILENAME
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    canonical_path = context.results_dir / CANONICAL_MANIFEST_FILENAME
    canonical_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    s3.upload_file(str(canonical_path), resolved.bucket, canonical_key)
    s3.upload_file(
        str(manifest_path),
        resolved.bucket,
        f"{prefix}/metadata/{REMOTE_ARTIFACTS_FILENAME}",
    )
    return {
        "backend": payload["backend"],
        "bucket": payload["bucket"],
        "endpoint": payload["endpoint"],
        "prefix": payload["prefix"],
        "base_uri": payload["base_uri"],
        "status": payload["status"],
        "started_at": payload["started_at"],
        "uploaded_at": payload["uploaded_at"],
        "file_count": payload["file_count"],
        "total_bytes": payload["total_bytes"],
        "manifest_file": REMOTE_ARTIFACTS_FILENAME,
        "canonical_manifest_key": canonical_key,
        "canonical_manifest_file": CANONICAL_MANIFEST_FILENAME,
    }
