"""Shared background checkpoint publication for JAX and legacy runs."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from harness.context import RunContext

_CHECKPOINT_UPLOAD_WORKER: ThreadPoolExecutor | None = None
_PENDING_CHECKPOINT_UPLOADS: list[Future] = []


def _checkpoint_upload_worker() -> ThreadPoolExecutor:
    global _CHECKPOINT_UPLOAD_WORKER
    if _CHECKPOINT_UPLOAD_WORKER is None:
        _CHECKPOINT_UPLOAD_WORKER = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="checkpoint-upload"
        )
    return _CHECKPOINT_UPLOAD_WORKER


def _report_checkpoint_upload(path: Path, future: Future) -> None:
    try:
        summary = future.result()
    except Exception as error:  # noqa: BLE001 - upload must not kill training
        print(f"[checkpoint-upload] FAILED {path.name}: {error}", flush=True)
        return
    print(
        f"[checkpoint-upload] {path.name}: {summary['file_count']} files "
        f"({summary['total_bytes']} bytes) -> {summary['base_uri']}",
        flush=True,
    )


def wait_for_pending_checkpoint_uploads() -> None:
    """Block until queued checkpoint uploads finish.

    Called before the end-of-run artifact upload and usable by tests.
    Upload errors are already logged by the reporting callback, so this
    never raises.
    """
    pending = list(_PENDING_CHECKPOINT_UPLOADS)
    _PENDING_CHECKPOINT_UPLOADS.clear()
    for future in pending:
        try:
            future.result()
        except Exception:  # already logged by _report_checkpoint_upload
            pass


def _checkpoint_upload_policy(
    context: RunContext, upload: bool | None
) -> bool | None:
    if upload is not None:
        return upload
    if context.upload_artifacts is not None:
        return context.upload_artifacts
    if context.smoke and not context.publish_smoke:
        return False
    return None


def queue_checkpoint_upload(
    context: RunContext,
    path: Path,
    *,
    upload: bool | None,
    experiment_module: str | None = None,
) -> None:
    """Queue a best-effort B2 upload of a freshly saved checkpoint.

    The upload runs on a single background worker, so training never waits
    on B2. Failures are logged and never abort training; the end-of-run
    ``maybe_upload_run_artifacts`` pass remains the durability backstop.
    """
    from harness.storage import is_b2_configured, upload_artifact_directory

    policy = _checkpoint_upload_policy(context, upload)
    configured = is_b2_configured()
    if policy is False or (policy is None and not configured):
        return
    if not configured:
        raise RuntimeError(
            "checkpoint upload was requested but B2 is not configured. "
            "Set B2_BUCKET, B2_ENDPOINT, B2_APPLICATION_KEY_ID, and "
            "B2_APPLICATION_KEY."
        )
    _PENDING_CHECKPOINT_UPLOADS[:] = [
        future
        for future in _PENDING_CHECKPOINT_UPLOADS
        if not future.done()
    ]
    options = {"experiment_module": experiment_module} if experiment_module else {}
    future = _checkpoint_upload_worker().submit(
        upload_artifact_directory, context, path, **options
    )
    _PENDING_CHECKPOINT_UPLOADS.append(future)
    future.add_done_callback(
        lambda done: _report_checkpoint_upload(path, done)
    )


def queue_jax_checkpoint(
    context: RunContext, path: Path, *, experiment_module: str | None
) -> None:
    """Overlap one immutable checkpoint upload with subsequent JAX updates."""
    if context.upload_artifacts is not True:
        return
    wait_for_pending_checkpoint_uploads()
    queue_checkpoint_upload(context, path, upload=None, experiment_module=experiment_module)
