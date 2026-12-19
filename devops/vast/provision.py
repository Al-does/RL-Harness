"""vast.ai provisioning CLI — find, rank, rent, bootstrap, and connect to boxes.

Clones the personal experiment repo + this library on each box.

    uv run --group devops python -m devops.vast.provision up -n 2 --dry-run
    uv run --group devops python -m devops.vast.provision up -n 1 \
        --run "rl-harness experiments.mess3_belief_geometry_2026_07.reward_only.experiment --seed 0 --smoke" --yes
    uv run --group devops python -m devops.vast.provision status
    uv run --group devops python -m devops.vast.provision inspect <instance-id>
    uv run --group devops python -m devops.vast.provision destroy --id <instance-id>

See devops/vast/README.md for the full flag reference and cost/teardown notes.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import contextlib
import fcntl
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

from .config import CONFIG, VastConfig
from .quarantine import active_exclusions, record_failure
from .redaction import redact_instance_metadata, redact_sensitive
from .scoring import RankedOffer, build_query, rank_offers
from harness.storage.b2 import b2_env_for_remote
from devops.git_targets import experiment_checkout, resolve_target, remote_ref_sha, verify_push_permission

_HERE = Path(__file__).resolve().parent
BOOTSTRAP_PATH = _HERE / "bootstrap.sh"


def check_local_ssh(cfg: VastConfig) -> Optional[str]:
    """Return an error message if this host cannot SSH into rented boxes.

    Fail before ``create_instance`` so a missing OpenSSH client or keypair does
    not leave billed, unreachable vast.ai instances behind.
    """
    if shutil.which("ssh") is None:
        return (
            "Local `ssh` client not found. Install OpenSSH before renting "
            "(Linux/Cursor Cloud: `apt-get install -y openssh-client`). "
            "Refusing to create instances that cannot be probed for readiness."
        )
    pubkey_path = Path(cfg.SSH_KEY_PATH).expanduser()
    identity = pubkey_path.with_suffix("") if pubkey_path.suffix == ".pub" else pubkey_path
    if not pubkey_path.exists() or not identity.exists():
        return (
            f"SSH keypair not found at {identity} (+ .pub). Generate one with:\n"
            f"  ssh-keygen -t rsa -b 4096 -N '' -f {identity}\n"
            "Refusing to create instances that cannot accept your key."
        )
    return None


# ---------------------------------------------------------------------------
# state.json (gitignored record of rented boxes)
# ---------------------------------------------------------------------------

def _state_lock_path(cfg: VastConfig) -> Path:
    return cfg.STATE_PATH.with_name(f"{cfg.STATE_PATH.name}.lock")


@contextlib.contextmanager
def _state_lock(cfg: VastConfig):
    """Exclusive lock for state.json read-modify-write (safe across processes)."""
    cfg.STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_path = _state_lock_path(cfg)
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _read_state_file(cfg: VastConfig) -> dict:
    if cfg.STATE_PATH.exists():
        try:
            return json.loads(cfg.STATE_PATH.read_text())
        except json.JSONDecodeError:
            pass
    return {"instances": []}


def _write_state_file(cfg: VastConfig, state: dict) -> None:
    cfg.STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state, indent=2)
    tmp_path = cfg.STATE_PATH.with_suffix(".tmp")
    tmp_path.write_text(payload)
    tmp_path.replace(cfg.STATE_PATH)


def load_state(cfg: VastConfig) -> dict:
    with _state_lock(cfg):
        return _read_state_file(cfg)


def save_state(cfg: VastConfig, state: dict) -> None:
    with _state_lock(cfg):
        _write_state_file(cfg, state)


def mutate_state(cfg: VastConfig, mutator: Callable[[dict], None]) -> None:
    """Load, mutate, and save state.json under an exclusive file lock."""
    with _state_lock(cfg):
        state = _read_state_file(cfg)
        mutator(state)
        _write_state_file(cfg, state)


def _record(state: dict, entry: dict) -> None:
    state["instances"] = [i for i in state.get("instances", []) if i.get("id") != entry["id"]]
    state["instances"].append(entry)


def _unrecord(state: dict, instance_id: int) -> None:
    """Drop an instance id from local state (after a failed-readiness destroy)."""
    state["instances"] = [
        entry for entry in state.get("instances", [])
        if entry.get("id") != instance_id
    ]


def record_instance(cfg: VastConfig, entry: dict) -> None:
    mutate_state(cfg, lambda state: _record(state, entry))


def unrecord_instance(cfg: VastConfig, instance_id: int) -> None:
    mutate_state(cfg, lambda state: _unrecord(state, instance_id))


def _remove_instances(state: dict, instance_ids: set[int]) -> None:
    state["instances"] = [
        entry for entry in state.get("instances", [])
        if entry.get("id") not in instance_ids
    ]


# ---------------------------------------------------------------------------
# ref + token + onstart helpers
# ---------------------------------------------------------------------------

def _git_head(repo: Path) -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


_HEX_GIT_REF = re.compile(r"^[0-9a-f]{7,40}$", re.I)


def _expand_git_ref(repo: Path, ref: str, log=print) -> str:
    """Expand abbreviated commit SHAs for shallow ``git fetch origin <ref>``."""
    if not _HEX_GIT_REF.match(ref):
        return ref
    if len(ref) == 40:
        return ref.lower()
    completed = subprocess.run(
        ["git", "rev-parse", "--verify", ref],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        log(
            f"WARNING: could not expand git ref {ref!r} in {repo}; "
            "passing through unchanged (bootstrap fetch may fail)."
        )
        return ref
    full = completed.stdout.strip()
    if full != ref:
        log(f"  expanded ref {ref} -> {full}")
    return full


def resolve_self_destruct(args) -> bool:
    """Return whether the box should push compact results and self-destruct.

    Durable teardown is the default whenever ``--run`` is set: push compact
    ``results/`` to GitHub, upload ``artifacts/`` to B2, then destroy only
    after both transfers succeed. Pass ``--no-self-destruct`` to keep the box
    running for interactive debugging.
    """
    if getattr(args, "no_self_destruct", False):
        return False
    if getattr(args, "self_destruct", False):
        return True
    return bool(getattr(args, "run", None))


def resolve_experiment_repo(args, cfg: VastConfig) -> Path:
    """Directory used to resolve the experiment git ref for the box."""
    explicit = getattr(args, "experiment_repo", None)
    if explicit:
        return Path(explicit).expanduser().resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "experiments").is_dir() and (cwd / "pyproject.toml").is_file():
        return cwd
    return cwd


def resolve_library_repo(args, cfg: VastConfig) -> Path:
    """Directory used to expand library commit SHAs locally."""
    library_root = _HERE.parents[1]
    if (library_root / "devops" / "vast").is_dir():
        return library_root
    return Path.cwd().resolve()


def resolve_ref(args, cfg: VastConfig, log=print) -> str:
    """Experiment-repo ref to clone: --commit > --branch > local experiment HEAD."""
    experiment_repo = resolve_experiment_repo(args, cfg)
    if args.commit:
        ref = args.commit
    elif args.branch:
        ref = args.branch
    else:
        sha = _git_head(experiment_repo)
        if not sha:
            raise ValueError(f"Cannot read experiment HEAD from {experiment_repo}; use --experiment-repo PATH or --branch")
        ref = sha
    if ref == "HEAD":
        sha = _git_head(experiment_repo)
        if not sha:
            raise ValueError("Cannot resolve HEAD; use --experiment-repo PATH or --branch")
        return sha
    return _expand_git_ref(experiment_repo, ref, log)


def resolve_library_ref(args, cfg: VastConfig, log=print) -> str:
    """Library ref to clone: --library-commit/--library-branch > config default."""
    library_commit = getattr(args, "library_commit", None)
    if library_commit:
        ref = library_commit
    else:
        library_branch = getattr(args, "library_branch", None)
        ref = library_branch if library_branch else cfg.LIBRARY_DEFAULT_REF
    return _expand_git_ref(resolve_library_repo(args, cfg), ref, log)


def valid_publish_branch(branch: str) -> bool:
    """Return whether a result destination is a branch, not a commit SHA."""

    if re.fullmatch(r"[0-9a-fA-F]{40}", branch):
        return False
    checked = subprocess.run(
        ["git", "check-ref-format", "--branch", branch],
        capture_output=True,
        text=True,
    )
    return checked.returncode == 0


def resolve_github_token(args) -> Optional[str]:
    """Token resolution: --github-token > GH_TOKEN env > `gh auth token`."""
    if getattr(args, "github_token", None):
        return args.github_token
    import os

    if os.environ.get("GH_TOKEN"):
        return os.environ["GH_TOKEN"]
    try:
        tok = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
        if tok.returncode == 0 and tok.stdout.strip():
            return tok.stdout.strip()
    except FileNotFoundError:
        pass
    return None


def build_onstart(cfg: VastConfig) -> str:
    """Inline bootstrap.sh (base64) into a compact onstart command.

    Inlining (vs. curling from the repo) means the box does not need the ref to
    be fetchable before it has cloned — the setup script travels with the create
    call, fully unattended.
    """
    raw = BOOTSTRAP_PATH.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    # tee to container stdout as well as the file so `vastai logs <id>` shows
    # bootstrap progress even when SSH is not (yet) reachable.
    return (
        f"echo {b64} | base64 -d > /root/bootstrap.sh && "
        "bash /root/bootstrap.sh 2>&1 | tee /root/bootstrap.log"
    )


def build_env(
    cfg: VastConfig,
    ref: str,
    run_cmd: Optional[str],
    self_destruct: bool,
    instance_label: str,
    run_name: str,
    results_branch: str,
    github_token: Optional[str],
    api_key: Optional[str],
    teardown_on_error: bool = False,
    max_age_s: float = 0.0,
    library_ref: str | None = None,
    forward_b2: bool = False,
    durability_mode: str = "required",
) -> dict:
    resolved_library_ref = library_ref or cfg.LIBRARY_DEFAULT_REF
    experiment_name = cfg.EXPERIMENT_REPO_URL.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    env = {
        "VAST_EXPERIMENT_REPO_URL": cfg.EXPERIMENT_REPO_URL,
        "VAST_EXPERIMENT_REPO_SLUG": cfg.EXPERIMENT_REPO_SLUG,
        "VAST_EXPERIMENT_GIT_REF": ref,
        "VAST_EXPERIMENT_DIR": f"/root/work/{experiment_name}",
        "VAST_LIBRARY_REPO_URL": cfg.LIBRARY_REPO_URL,
        "VAST_LIBRARY_GIT_REF": resolved_library_ref,
        # Legacy aliases for older bootstrap snippets / debugging.
        "VAST_REPO_URL": cfg.EXPERIMENT_REPO_URL,
        "VAST_REPO_SLUG": cfg.EXPERIMENT_REPO_SLUG,
        "VAST_GIT_REF": ref,
        "VAST_INSTANCE_LABEL": instance_label,
        "VAST_UV_SYNC_TIMEOUT_S": str(int(cfg.UV_SYNC_TIMEOUT_S)),
        "VAST_UV_SYNC_STALL_S": str(int(cfg.UV_SYNC_STALL_S)),
        "GIT_USER_NAME": cfg.GIT_USER_NAME,
        "GIT_USER_EMAIL": cfg.GIT_USER_EMAIL,
    }
    if cfg.UV_SYNC_GROUPS:
        env["VAST_UV_SYNC_GROUPS"] = ",".join(cfg.UV_SYNC_GROUPS)
    if run_cmd:
        env["VAST_RUN_CMD"] = run_cmd
    # Max-age watchdog: needs the API key on the box to REST-destroy itself. This
    # is independent of self-destruct (a box with no --run and no --self-destruct
    # still gets a hard lifetime cap). The key is visible to the host — same
    # tradeoff already accepted for self-destruct boxes.
    if max_age_s and max_age_s > 0:
        env["VAST_MAX_AGE_S"] = str(int(max_age_s))
        if api_key:
            env["VAST_API_KEY"] = api_key
    if github_token:
        # Private experiment repos need a token for the initial sparse clone,
        # and for per-job compact result pushes from seed queues.
        env["GH_TOKEN"] = github_token
    publish_branch = results_branch or ref
    env["VAST_PUBLISH_BRANCH"] = publish_branch
    # Legacy alias retained for older experiment scripts.
    env["VAST_RESULTS_BRANCH"] = publish_branch
    if self_destruct:
        env.update({
            "VAST_SELF_DESTRUCT": "1",
            "VAST_RUN_NAME": run_name,
            "VAST_DURABILITY_MODE": durability_mode,
        })
        if teardown_on_error:
            env["VAST_TEARDOWN_ON_ERROR"] = "1"
        if api_key:
            env["VAST_API_KEY"] = api_key
    # B2 credentials persist in Vast control-plane metadata (extra_env). Only
    # inject them when the operator explicitly requests artifact upload.
    if forward_b2:
        env.update(b2_env_for_remote())
    return env


# ---------------------------------------------------------------------------
# display
# ---------------------------------------------------------------------------

def print_offer_table(picked: list[RankedOffer], offer_type: str, log=print) -> None:
    if not picked:
        log("No offers passed the gates. Relax --max-price / regions or retry later.")
        return
    log("")
    log(f"  {'#':<3}{'offer_id':<11}{'$/hr':<8}{'region':<8}{'reliab':<8}"
        f"{'cpu':<7}{'cuda':<7}{'inet↓':<9}{'machine':<10}")
    log("  " + "-" * 79)
    for i, r in enumerate(picked, 1):
        o = r.offer
        log(f"  {i:<3}{r.id:<11}{r.price:<8.3f}{(r.region or '?'):<8}"
            f"{float(o.get('reliability2') or 0):<8.3f}"
            f"{float(o.get('cpu_cores_effective') or 0):<7.1f}"
            f"{float(o.get('cuda_max_good') or 0):<7.1f}"
            f"{float(o.get('inet_down') or 0):<9.1f}"
            f"{str(o.get('machine_id')):<10}")
    total = sum(r.price for r in picked)
    log("")
    log(f"  {len(picked)} box(es), ~${total:.3f}/hr total ({offer_type}).")


# ---------------------------------------------------------------------------
# readiness (SSH sentinel poll)
# ---------------------------------------------------------------------------

class LockMismatchError(RuntimeError):
    """All offers would install the same incompatible revisions."""


def wait_for_ready_ssh(
    host: str, port: int, identity: Path, cfg: VastConfig, log=print,
    *, instance_id: Optional[int] = None, vast_client=None,
) -> bool:
    """Poll over SSH until /root/.vast_ready exists (env fully installed)."""
    base = [
        "ssh", "-o", "StrictHostKeyChecking=accept-new",
        "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=10",
        "-o", "LogLevel=ERROR", "-i", str(identity), "-p", str(port), f"root@{host}",
    ]
    deadline = time.time() + cfg.READY_TIMEOUT_S
    announced = False
    stamped = instance_id is None
    while time.time() < deadline:
        if not stamped:
            stamp = subprocess.run(
                base + [f"sh -c 'echo {instance_id} > /root/vast_instance_id'"],
                capture_output=True, text=True,
            )
            stamped = stamp.returncode == 0
        failed = subprocess.run(base + ["test -f /root/.vast_bootstrap_failed"],
                                capture_output=True, text=True)
        if failed.returncode == 0:
            reason = subprocess.run(base + ["cat /root/.vast_bootstrap_failed"],
                                    capture_output=True, text=True).stdout.strip()
            log(f"  bootstrap FAILED on {host}: {reason}")
            if reason.startswith("LOCK_MISMATCH:"):
                raise LockMismatchError(reason)
            return False
        ready = subprocess.run(base + ["test -f /root/.vast_ready"],
                               capture_output=True, text=True)
        if ready.returncode == 0:
            if not stamped:
                log("  warning: could not write /root/vast_instance_id via SSH")
            log(f"  {host}:{port} env ready")
            return True
        if instance_id is not None and vast_client is not None:
            try:
                logs = vast_client.v.logs(int(instance_id), tail=200)
            except Exception:
                logs = ""
            if "ERROR: LOCK_MISMATCH:" in logs:
                raise LockMismatchError("Check the experiment lock and harness revision")
            if "env ready -> /root/.vast_ready" in logs or "bootstrap complete" in logs:
                if not stamped:
                    log("  warning: could not write /root/vast_instance_id via SSH")
                log(f"  {host}:{port} env ready (bootstrap log)")
                return True
        if not announced:
            log(f"  {host}:{port} reachable; waiting for uv sync to finish...")
            announced = True
        time.sleep(cfg.POLL_INTERVAL_S)
    log(f"  {host}:{port} not ready after {cfg.READY_TIMEOUT_S:.0f}s")
    return False


# ---------------------------------------------------------------------------
# subcommands
# ---------------------------------------------------------------------------

def cmd_up(args, cfg: VastConfig) -> int:
    from .terminals import BoxConn, open_terminals, ssh_alias_for_instance, write_ssh_config
    from .vast_client import VastClient, VastClientError, resolve_api_key

    log = print
    if getattr(args, "gpu", None):
        cfg = dataclasses.replace(cfg, GPU_NAME=args.gpu)
        log(f"  gpu model:     {cfg.GPU_NAME}")
    offer_type = "interruptible" if args.mode == "interruptible" else "ondemand"
    disk = float(args.disk or cfg.DISK_GB)
    image = args.image or cfg.IMAGE
    explicit_regions = bool(args.regions)
    regions = [r.strip() for r in args.regions.split(",")] if args.regions else list(cfg.HOME_REGIONS)
    durability_mode = getattr(args, "durability", "required")
    self_destruct = resolve_self_destruct(args)
    publish_branch = args.results_branch or args.branch
    if self_destruct:
        if not publish_branch:
            log(
                "--self-destruct requires --branch or --results-branch; "
                "refusing to publish results to a detached commit SHA."
            )
            return 2
        if not valid_publish_branch(publish_branch):
            log(
                f"invalid results publication branch {publish_branch!r}; "
                "pass a valid --results-branch."
            )
            return 2
    forward_b2 = bool(getattr(args, "forward_b2", False))
    if self_destruct and args.run and durability_mode == "required":
        forward_b2 = True
        if not b2_env_for_remote():
            log(
                "durability mode 'required' needs B2 credentials before "
                "renting. Configure B2_* or pass --durability compact-only "
                "to explicitly accept checkpoint loss."
            )
            return 2
        command = shlex.split(args.run)
        if (
            command
            and Path(command[0]).name == "rl-harness"
            and "--smoke" in command
            and "--publish-smoke" not in command
        ):
            log(
                "required-durability rl-harness smoke runs need "
                "--publish-smoke so compact outputs and artifacts use durable "
                "paths."
            )
            return 2
    # A self-destruct box needs this before it is rented; otherwise its completed
    # results can never be pushed back to the experiment repository.
    github_token = resolve_github_token(args)
    if self_destruct and not github_token:
        log(
            "durable teardown requires a GitHub token with experiment-repo push "
            "access (--github-token / GH_TOKEN / `gh auth token`); refusing "
            "to rent. Pass --no-self-destruct to skip Git publication."
        )
        return 2
    if self_destruct and args.run and not getattr(args, "self_destruct", False):
        log(
            "durable teardown enabled by default for --run: compact results/ -> "
            "GitHub, artifacts/ -> B2, destroy after verified transfer "
            "(pass --no-self-destruct to keep the box running)"
        )
    if args.offer_id is not None and args.count != 1:
        log("--offer-id selects one offer and requires --count 1.")
        return 2
    if args.machine_id is not None and args.count != 1:
        log("--machine-id selects one host and requires --count 1.")
        return 2
    if args.offer_id is not None and args.machine_id is not None:
        log("Use only one of --offer-id or --machine-id.")
        return 2

    try:
        checkout = experiment_checkout(getattr(args, "experiment_repo", None))
        experiment = resolve_target(
            getattr(args, "experiment_repo_url", None), checkout,
        )
        library = resolve_target(
            getattr(args, "library_repo_url", None),
            resolve_library_repo(args, cfg), default=cfg.LIBRARY_REPO_URL,
        )
        cfg = dataclasses.replace(
            cfg, EXPERIMENT_REPO_URL=experiment.url,
            EXPERIMENT_REPO_SLUG=experiment.url.removeprefix(
                "https://github.com/"
            ).removesuffix(".git"),
            LIBRARY_REPO_URL=library.url,
        )
        if not args.branch and not args.commit and checkout is None:
            raise ValueError(
                "No experiment HEAD; use --experiment-repo PATH or "
                "--branch with --experiment-repo-url URL"
            )
        ref = resolve_ref(args, cfg, log)
        library_ref = resolve_library_ref(args, cfg)
        uses_head = (
            (not args.branch and not args.commit)
            or (args.commit or args.branch) == "HEAD"
        )
        experiment_sha = remote_ref_sha(
            experiment.url, ref, github_token, require_contained=uses_head,
        )
        library_sha = remote_ref_sha(library.url, library_ref, github_token)
        if self_destruct:
            verify_push_permission(experiment.url, github_token)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        log(f"Clone preflight failed: {error}")
        return 2
    log("\n=== CLONE AND PUBLICATION TARGETS ===")
    log(f"Experiment: {experiment.url} | ref {ref} | SHA {experiment_sha} | "
        f"source: {experiment.source}")
    log(f"Library: {library.url} | ref {library_ref} | SHA {library_sha} | "
        f"source: {library.source}")
    reason = "--results-branch" if args.results_branch else "launch --branch"
    if self_destruct:
        log(f"Publication: {cfg.EXPERIMENT_REPO_SLUG} | "
            f"branch {publish_branch} | {reason}")
    else:
        reason = (
            "--no-self-destruct" if getattr(args, "no_self_destruct", False)
            else "no --run"
        )
        log(f"Publication: disabled ({reason})")
    log(f"B2 credentials forwarded: {'yes' if forward_b2 else 'no'}")
    log("=====================================\n")

    client = VastClient(cfg)
    api_key = client.api_key or resolve_api_key(cfg)

    excluded_machines = set(args.exclude_machine or ())
    quarantined_machines, quarantined_ips = active_exclusions(cfg)
    if quarantined_machines:
        excluded_machines |= quarantined_machines
        shown = ", ".join(str(mid) for mid in sorted(quarantined_machines))
        log(f"  quarantine: excluding machine(s) {shown}")
    if quarantined_ips:
        shown = ", ".join(sorted(quarantined_ips))
        log(f"  quarantine: excluding public IP(s) {shown}")
    query = build_query(
        cfg, disk, regions, args.max_price, machine_id=args.machine_id
    )
    log(f"searching {offer_type} offers: {query}")
    offers = client.search_offers(query, offer_type=offer_type)
    log(f"  {len(offers)} raw offer(s) returned")
    pinned = args.offer_id is not None or args.machine_id is not None
    if args.offer_id is not None:
        offers = [
            offer for offer in offers
            if int(offer.get("id") or -1) == args.offer_id
        ]
        if not offers:
            log(f"Exact offer {args.offer_id} was not returned; it may no longer be rentable.")
    if args.machine_id is not None:
        offers = [
            offer for offer in offers
            if int(offer.get("machine_id") or -1) == args.machine_id
        ]
        if not offers:
            log(f"Machine {args.machine_id} has no rentable offers right now.")
    if excluded_machines:
        excluded = ", ".join(str(machine_id) for machine_id in sorted(excluded_machines))
        log(f"  excluding machine(s): {excluded}")
    if explicit_regions:
        log(f"  requiring region(s): {', '.join(regions)}")
    # Rank a candidate *pool* larger than the request so we can fall through to
    # the next-best offer when a top pick turns out to be unavailable on-demand.
    pool_size = (
        1 if pinned else max(args.count * 6, args.count + 6)
    )
    pool = rank_offers(
        offers, cfg, disk=disk, count=pool_size,
        regions=regions, offer_type=offer_type, bid=args.bid, max_price=args.max_price,
        excluded_machine_ids=excluded_machines,
        excluded_public_ips=quarantined_ips,
        require_preferred_region=explicit_regions,
        apply_price_band=not pinned,
        log=log,
    )
    picked = pool[:args.count]
    print_offer_table(picked, offer_type, log)

    if args.dry_run:
        log("\n--dry-run: no instances rented.")
        return 0
    if not pool:
        return 1

    if not args.yes:
        resp = input(f"\nRent {len(picked)} box(es)? [y/N] ").strip().lower()
        if resp not in ("y", "yes"):
            log("aborted.")
            return 1

    ssh_err = check_local_ssh(cfg)
    if ssh_err:
        log(ssh_err)
        return 2

    publish_branch = publish_branch or ref
    run_name = args.run_name or f"run-{time.strftime('%Y%m%d-%H%M%S')}"
    if forward_b2:
        log("forwarding B2 credentials onto boxes (--forward-b2); "
            "they will appear in Vast control-plane extra_env metadata")
    else:
        log("B2 credentials not forwarded (pass --forward-b2 for artifact upload)")

    max_age_hours = cfg.MAX_AGE_HOURS if args.max_age is None else args.max_age
    max_age_s = float(max_age_hours) * 3600.0 if max_age_hours and max_age_hours > 0 else 0.0
    if max_age_s > 0:
        log(f"max-age cap: boxes self-destruct after {max_age_hours:g}h "
            "(on-box watchdog; `reap` is the local backstop)")
    else:
        log("WARNING: max-age cap disabled; boxes have no automatic lifetime limit")

    pubkey = client.ensure_ssh_key(cfg.SSH_KEY_PATH)
    onstart = build_onstart(cfg)

    identity = Path(cfg.SSH_KEY_PATH).expanduser()
    identity = identity.with_suffix("") if identity.suffix == ".pub" else identity
    offers_left = list(pool)
    failed_machines = {str(mid) for mid in excluded_machines}
    failed_public_ips: set[str] = set()
    boxes: list[BoxConn] = []
    shot = 0

    def offer_public_ip(ranked: RankedOffer) -> Optional[str]:
        ip = ranked.offer.get("public_ipaddr") or ranked.offer.get("public_ip")
        return str(ip).strip() if ip else None

    def create_one(ranked: RankedOffer) -> Optional[dict]:
        nonlocal shot
        shot += 1
        instance_label = f"rlh-{run_name}-{shot}-{uuid.uuid4().hex[:6]}"
        bid = None
        if offer_type == "interruptible":
            bid = (
                args.bid if args.bid is not None
                else round(float(ranked.offer.get("min_bid") or 0) * cfg.BID_MARGIN, 4)
            )
        env = build_env(
            cfg, ref, args.run, self_destruct, instance_label,
            run_name, publish_branch, github_token, api_key,
            teardown_on_error=args.teardown_on_error, max_age_s=max_age_s,
            library_ref=library_ref, forward_b2=forward_b2,
            durability_mode=durability_mode,
        )
        log(f"renting offer {ranked.id} (${ranked.price:.3f}/hr, {ranked.region}) "
            f"-> label {instance_label}")
        try:
            iid = client.create_instance(
                ranked.id, image=image, disk=disk, env=env, label=instance_label,
                onstart_cmd=onstart, bid=bid,
            )
        except VastClientError as e:
            log(f"  offer {ranked.id} skipped: {e}")
            return None
        entry = {
            "id": iid, "label": instance_label, "offer_id": ranked.id,
            "machine_id": ranked.machine_id, "price": ranked.price, "mode": offer_type,
            "region": ranked.region, "run_name": run_name, "ref": ref,
            "public_ip": offer_public_ip(ranked),
            "self_destruct": bool(self_destruct),
            "created_at": time.time(),
            "max_age_s": max_age_s,
        }
        client.attach_ssh_key(iid, pubkey)
        record_instance(cfg, entry)
        log(f"  created instance {iid}")
        return entry

    def connect_box(entry: dict):
        iid = entry["id"]
        log(f"waiting for instance {iid} to run...")
        readiness_client = VastClient(cfg, api_key=api_key)
        try:
            inst = readiness_client.wait_until_running(iid, log=log)
        except VastClientError as e:
            log(f"  {e}")
            return entry, False
        host, port = readiness_client.connection_info(inst, probe=True)
        entry["host"], entry["port"] = host, port
        if inst.get("public_ipaddr"):
            entry["public_ip"] = str(inst.get("public_ipaddr")).strip()
        ready = wait_for_ready_ssh(
            host, port, identity, cfg, log,
            instance_id=int(iid),
            vast_client=readiness_client,
        )
        entry["ready"] = ready
        return entry, ready

    def destroy_unready(entry: dict, reason: str, *, quarantine: bool = True) -> None:
        iid = entry["id"]
        machine = entry.get("machine_id")
        public_ip = entry.get("public_ip") or entry.get("host")
        log(f"  destroying unready instance {iid} ({reason})")
        try:
            client.destroy_instance(iid)
        except Exception as error:  # noqa: BLE001 — best-effort cleanup
            detail = redact_sensitive(error, secrets=(api_key,))
            log(f"  warning: destroy {iid} failed: {detail}")
        else:
            unrecord_instance(cfg, iid)
        if not quarantine:
            return
        log(f"  excluding machine {machine}" + (f" / ip {public_ip}" if public_ip else ""))
        if machine is not None:
            failed_machines.add(str(machine))
        host = entry.get("host")
        quarantine_ip = entry.get("public_ip")
        if not quarantine_ip and host and str(host).replace(".", "").isdigit():
            quarantine_ip = str(host)
        if quarantine_ip:
            failed_public_ips.add(str(quarantine_ip))
        record_failure(
            cfg,
            machine_id=machine,
            public_ip=quarantine_ip,
            reason=reason,
        )

    # Create a concurrent batch, wait for readiness, then replace any failed
    # hosts from the remaining ranked pool so one bad machine does not consume
    # the whole request (and keep billing after a readiness timeout).
    while len(boxes) < args.count and offers_left:
        need = args.count - len(boxes)
        batch: list[dict] = []
        while offers_left and len(batch) < need:
            ranked = offers_left.pop(0)
            if str(ranked.machine_id) in failed_machines:
                continue
            public_ip = offer_public_ip(ranked)
            if public_ip and public_ip in failed_public_ips:
                continue
            entry = create_one(ranked)
            if entry is not None:
                batch.append(entry)
        if not batch:
            break

        with ThreadPoolExecutor(max_workers=len(batch)) as executor:
            futures = {
                executor.submit(connect_box, entry): entry
                for entry in batch
            }
            for future in as_completed(futures):
                entry = futures[future]
                try:
                    entry, ready = future.result()
                except LockMismatchError as error:
                    log(f"  stopping replacement rentals: {error}")
                    offers_left.clear()
                    destroy_unready(entry, "incompatible lockfile", quarantine=False)
                    continue
                except Exception as error:  # noqa: BLE001 — isolate one host failure
                    ready = False
                    detail = redact_sensitive(error, secrets=(api_key,))
                    log(f"  readiness failed for instance {entry['id']}: {detail}")
                if ready:
                    alias = ssh_alias_for_instance(entry["id"])
                    entry["alias"] = alias
                    boxes.append(BoxConn(
                        alias=alias,
                        host=entry["host"],
                        port=int(entry["port"]),
                        instance_id=entry["id"],
                    ))
                    record_instance(cfg, entry)
                else:
                    destroy_unready(entry, "readiness timeout or bootstrap failure")

    if not boxes:
        log("No ready instances (candidate offers unavailable or failed readiness).")
        return 1
    if len(boxes) < args.count:
        log(f"note: only {len(boxes)}/{args.count} boxes became ready; "
            f"remaining offers were unavailable or failed readiness.")

    boxes.sort(key=lambda box: box.instance_id)
    # Merge into the shared vast.conf so concurrent agents keep their aliases.
    write_ssh_config(boxes, cfg, log)
    if not args.no_open:
        open_terminals(boxes, log)

    log("")
    log("=" * 70)
    log("Boxes are LIVE and BILLING. Tear them down when done:")
    log("  uv run --group devops python -m devops.vast.provision destroy --all")
    if offer_type == "interruptible":
        log("Interruptible: if outbid, boxes go to 'stopped' (disk still billed); "
            "destroy cleans them up.")
    for b in boxes:
        log(f"  {b.alias}: ssh root@{b.host} -p {b.port}   (or: ssh {b.alias})")
    log("=" * 70)
    return 0 if len(boxes) == args.count else 1


def cmd_destroy(args, cfg: VastConfig) -> int:
    from .terminals import prune_ssh_aliases, ssh_alias_for_instance
    from .vast_client import VastClient

    log = print
    state = load_state(cfg)
    tracked = list(state.get("instances", []))
    if args.id:
        targets = [i for i in tracked if str(i["id"]) in {str(x) for x in args.id}]
        # allow destroying an untracked id passed explicitly
        known = {str(i["id"]) for i in tracked}
        for x in args.id:
            if str(x) not in known:
                targets.append({"id": int(x), "label": "(untracked)"})
    elif args.all:
        targets = list(tracked)
    else:
        log("Specify --all or --id <id> [<id> ...]")
        return 1

    if not targets:
        log("Nothing to destroy.")
        return 0

    log("Will destroy:")
    for t in targets:
        log(f"  instance {t['id']} ({t.get('label', '?')})")
    if not args.yes:
        resp = input(f"Destroy {len(targets)} instance(s)? [y/N] ").strip().lower()
        if resp not in ("y", "yes"):
            log("aborted.")
            return 1

    client = VastClient(cfg)
    destroyed_ids: set[int] = set()
    destroyed_aliases: list[str] = []
    for t in targets:
        try:
            client.destroy_instance(t["id"])
            log(f"destroyed {t['id']}")
            destroyed_ids.add(t["id"])
            destroyed_aliases.append(t.get("alias") or ssh_alias_for_instance(t["id"]))
        except Exception as e:  # noqa: BLE001
            log(f"failed to destroy {t['id']}: {e}")
    if destroyed_ids:
        mutate_state(cfg, lambda state: _remove_instances(state, destroyed_ids))
    if destroyed_aliases:
        prune_ssh_aliases(destroyed_aliases, cfg, log)
    return 0


def cmd_reap(args, cfg: VastConfig) -> int:
    """Local backstop for the on-box watchdog: destroy tracked boxes older than
    the max-age cap. Cron/loop this so a box whose on-box timer never fired (e.g.
    a stopped interruptible box, or a crashed bootstrap) still gets freed.
    """
    from .terminals import prune_ssh_aliases, ssh_alias_for_instance
    from .vast_client import VastClient

    log = print
    default_hours = cfg.MAX_AGE_HOURS if args.max_age is None else args.max_age
    state = load_state(cfg)
    tracked = state.get("instances", [])
    now = time.time()

    stale: list[dict] = []
    for t in tracked:
        created = t.get("created_at")
        if not created:
            continue  # can't age a box we didn't timestamp; leave it be
        # Prefer the per-box cap recorded at creation; fall back to the CLI/config.
        cap_s = t.get("max_age_s") or (float(default_hours) * 3600.0 if default_hours else 0.0)
        if cap_s and cap_s > 0 and (now - created) > cap_s:
            t["_age_h"] = (now - created) / 3600.0
            stale.append(t)

    if not stale:
        log(f"No tracked boxes exceed the max-age cap ({default_hours:g}h).")
        return 0

    log("Will reap (older than cap):")
    for t in stale:
        log(f"  instance {t['id']} ({t.get('label', '?')}) — age {t['_age_h']:.1f}h")
    if not args.yes:
        resp = input(f"Destroy {len(stale)} stale box(es)? [y/N] ").strip().lower()
        if resp not in ("y", "yes"):
            log("aborted.")
            return 1

    client = VastClient(cfg)
    reaped_ids: set[int] = set()
    destroyed_aliases: list[str] = []
    for t in stale:
        try:
            client.destroy_instance(t["id"])
            log(f"reaped {t['id']} (age {t['_age_h']:.1f}h)")
            reaped_ids.add(t["id"])
            destroyed_aliases.append(t.get("alias") or ssh_alias_for_instance(t["id"]))
        except Exception as e:  # noqa: BLE001
            log(f"failed to reap {t['id']}: {e}")
    if reaped_ids:
        mutate_state(cfg, lambda state: _remove_instances(state, reaped_ids))
    if destroyed_aliases:
        prune_ssh_aliases(destroyed_aliases, cfg, log)
    return 0


def cmd_status(args, cfg: VastConfig) -> int:
    from .terminals import ssh_alias_for_instance
    from .vast_client import VastClient

    log = print
    state = load_state(cfg)
    tracked = state.get("instances", [])
    if not tracked:
        log("No tracked instances (state.json is empty).")
        return 0
    client = VastClient(cfg)
    log(f"  {'id':<10}{'alias':<18}{'label':<28}{'status':<12}{'$/hr':<8}{'ssh'}")
    log("  " + "-" * 92)
    for t in tracked:
        inst = None
        try:
            inst = client.show_instance(t["id"])
        except Exception:  # noqa: BLE001
            pass
        status = (inst or {}).get("actual_status", "gone")
        host, port = VastClient.connection_info(inst) if inst else (t.get("host"), t.get("port"))
        ssh = f"ssh root@{host} -p {port}" if host else "-"
        alias = t.get("alias") or ssh_alias_for_instance(t["id"])
        log(f"  {str(t['id']):<10}{alias:<18}{t.get('label', '?')[:27]:<28}{str(status):<12}"
            f"{float(t.get('price') or 0):<8.3f}{ssh}")
    return 0


def cmd_inspect(args, cfg: VastConfig) -> int:
    """Print redacted instance metadata (never dump raw extra_env secrets)."""
    from .vast_client import VastClient

    log = print
    client = VastClient(cfg)
    try:
        inst = client.show_instance(args.id)
    except Exception as error:  # noqa: BLE001
        log(f"inspect failed: {error}")
        return 1
    if not inst:
        log(f"instance {args.id} not found")
        return 1
    safe = redact_instance_metadata(inst)
    log(json.dumps(safe, indent=2, default=str, sort_keys=True))
    log("")
    log("Note: secret-bearing env values are redacted. Do not run "
        "`vastai show instance --raw` in agent transcripts.")
    return 0


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m devops.vast.provision",
        description="Find, rank, rent, bootstrap, and connect to vast.ai RTX 4090 boxes.",
    )
    sub = p.add_subparsers(dest="command")

    up = sub.add_parser("up", help="search, rank, and rent boxes (default command)")
    up.add_argument("-n", "--count", type=int, default=1, help="number of boxes")
    up.add_argument("--mode", choices=["ondemand", "interruptible"], default="ondemand")
    up.add_argument("--bid", type=float, default=None,
                    help="interruptible bid $/hr (default: auto = min_bid * margin)")
    up.add_argument("--disk", type=float, default=None, help="disk GB (default: config)")
    up.add_argument("--image", default=None, help="docker image (default: config)")
    up.add_argument("--gpu", default=None, metavar="NAME",
                    help="GPU model to rent (default: config RTX_4090). "
                         "Use the vast offer name with underscores or spaces, "
                         "e.g. RTX_5090, RTX_5080, H100_PCIE, H200_NVL")
    up.add_argument("--branch", default=None,
                    help="experiment-repo branch to clone on the box")
    up.add_argument("--commit", default=None,
                    help="experiment-repo commit sha to clone on the box")
    up.add_argument("--experiment-repo-url", default=None, metavar="URL",
                    help="experiment clone URL (default: experiment checkout origin)")
    up.add_argument("--library-repo-url", default=None, metavar="URL",
                    help="library clone URL (default: library checkout origin, then config)")
    up.add_argument("--experiment-repo", default=None, metavar="PATH",
                    help="local experiment repo used to resolve HEAD "
                         "(default: cwd if it looks like an experiment repo)")
    up.add_argument("--library-branch", default=None,
                    help="rl-harness branch to clone on the box (default: main)")
    up.add_argument("--library-commit", default=None,
                    help="rl-harness commit sha to clone on the box")
    up.add_argument("--run", default=None, metavar="CMD",
                    help="command to run in tmux inside the activated, pre-synced environment")
    up.add_argument("--max-price", type=float, default=None, help="hard cap on $/hr")
    up.add_argument("--regions", default=None,
                    help="comma-separated country codes to require, e.g. US,CA "
                         "(hard filter when set; default HOME_REGIONS is tiebreak-only)")
    up.add_argument("--offer-id", type=int, default=None,
                    help="rent one exact offer ID from the search results")
    up.add_argument("--machine-id", type=int, default=None,
                    help="rent one exact provider machine ID from the search results")
    up.add_argument("--exclude-machine", type=int, nargs="+", action="extend", default=[],
                    metavar="ID", help="exclude one or more known-bad machine IDs")
    up.add_argument("--dry-run", action="store_true", help="print ranked candidates, rent nothing")
    up.add_argument("--yes", action="store_true", help="skip the rent confirmation prompt")
    up.add_argument("--no-open", action="store_true", help="do not auto-open terminal tabs")
    # self-destruct (default on when --run is set)
    up.add_argument(
        "--self-destruct",
        action="store_true",
        help="enable push+destroy hook (default: on when --run is set)",
    )
    up.add_argument(
        "--no-self-destruct",
        action="store_true",
        help="keep the box running after the run; skip Git/B2 durable teardown",
    )
    up.add_argument("--run-name", default=None, help="per-shot results subdir + commit label")
    up.add_argument("--results-branch", default=None,
                    help="branch the box pushes results to (defaults to --branch; "
                         "required with --commit or detached HEAD)")
    up.add_argument("--github-token", default=None, help="write token (else GH_TOKEN / gh auth token)")
    up.add_argument("--teardown-on-error", action="store_true",
                    help="also push+destroy if the run raises (off by default)")
    up.add_argument("--max-age", type=float, default=None, metavar="HOURS",
                    help="wall-clock lifetime cap; box self-destructs after this "
                         "many hours (default: config MAX_AGE_HOURS; 0 disables)")
    up.add_argument("--forward-b2", action="store_true",
                    help="inject local B2_* credentials into the box env for "
                         "artifact upload (persists in Vast control-plane metadata)")
    up.add_argument(
        "--durability",
        choices=["required", "compact-only"],
        default="required",
        help=(
            "self-destruct durability contract (default: required, which "
            "preflights and forwards B2; compact-only explicitly accepts "
            "checkpoint loss)"
        ),
    )

    d = sub.add_parser("destroy", help="destroy tracked (or specified) instances")
    d.add_argument("--all", action="store_true", help="destroy all tracked instances")
    d.add_argument("--id", nargs="+", type=int, help="specific instance id(s)")
    d.add_argument("--yes", action="store_true", help="skip confirmation")

    r = sub.add_parser("reap", help="destroy tracked boxes older than the max-age cap")
    r.add_argument("--max-age", type=float, default=None, metavar="HOURS",
                   help="override the age cap in hours (default: config MAX_AGE_HOURS)")
    r.add_argument("--yes", action="store_true", help="skip confirmation")

    sub.add_parser("status", help="show status of tracked instances")

    insp = sub.add_parser(
        "inspect",
        help="show redacted instance metadata (safe for logs; never dumps secrets)",
    )
    insp.add_argument("id", type=int, help="vast instance id")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    # Line-buffer so progress is visible in real time even when piped/redirected
    # (provisioning has long waits — a silent block-buffered pipe looks hung).
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    argv = list(sys.argv[1:] if argv is None else argv)
    # `up` is the default command
    known = {"up", "destroy", "reap", "status", "inspect", "-h", "--help"}
    if not argv or argv[0] not in known:
        argv = ["up"] + argv
    args = build_parser().parse_args(argv)
    cfg = CONFIG
    if args.command == "destroy":
        return cmd_destroy(args, cfg)
    if args.command == "reap":
        return cmd_reap(args, cfg)
    if args.command == "status":
        return cmd_status(args, cfg)
    if args.command == "inspect":
        return cmd_inspect(args, cfg)
    return cmd_up(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
