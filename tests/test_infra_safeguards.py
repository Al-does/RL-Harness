import json
import os
import multiprocessing
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from devops.vast.config import VastConfig
from devops.vast.provision import (
    build_env,
    build_parser,
    check_local_ssh,
    cmd_up,
    load_state,
    record_instance,
    resolve_github_token,
    resolve_self_destruct,
    unrecord_instance,
    valid_publish_branch,
)
from devops.vast.quarantine import active_exclusions, load_quarantine, record_failure
from devops.vast.scoring import build_query, price_band_bounds, rank_offers
from devops.vast.self_destruct import (
    collect_compact_result_paths,
    destroy_self,
    push_results,
    push_results_and_destroy,
    record_durability_manifests,
    required_durability_completed,
)
from devops.vast.vast_client import VastClient, VastClientError
from harness.hardware import available_cpus, ensure_ray_initialized


def _offer(**overrides):
    offer = {
        "id": 1,
        "machine_id": 10,
        "dph_total": 0.4,
        "reliability2": 0.99,
        "verification": "verified",
        "duration": 3 * 86400,
        "disk_space": 100,
        "direct_port_count": 1,
        "cuda_max_good": 13.0,
        "gpu_name": "RTX 4090",
        "cpu_cores_effective": 12.0,
        "rentable": True,
        "geolocation": "California, US",
    }
    offer.update(overrides)
    return offer


@pytest.mark.parametrize(
    ("field", "value"),
    [("cuda_max_good", 12.8), ("cpu_cores_effective", 11.9)],
)
def test_offer_hardware_gates_reject_incompatible_hosts(field, value):
    assert not rank_offers([_offer(**{field: value})], VastConfig(), disk=30, count=1)


def test_vast_default_image_is_live_validated_pytorch_base():
    assert VastConfig().IMAGE == "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel"


def test_offer_selection_supports_machine_query_and_machine_exclusions():
    cfg = VastConfig()
    query = build_query(cfg, disk=30, machine_id=10)
    offers = [
        _offer(id=123, machine_id=10),
        _offer(id=456, machine_id=20),
    ]

    ranked = rank_offers(
        offers,
        cfg,
        disk=30,
        count=2,
        excluded_machine_ids={10},
    )

    assert "machine_id=10" in query
    assert [offer.id for offer in ranked] == [456]


def test_explicit_regions_are_hard_filtered():
    cfg = VastConfig()
    offers = [
        _offer(id=1, machine_id=10, dph_total=0.20, geolocation="Shenzhen, CN"),
        _offer(id=2, machine_id=20, dph_total=0.30, geolocation="California, US"),
    ]

    soft = rank_offers(offers, cfg, disk=30, count=2, regions=["US", "CA"])
    hard = rank_offers(
        offers,
        cfg,
        disk=30,
        count=2,
        regions=["US", "CA"],
        require_preferred_region=True,
    )

    # Soft mode keeps non-preferred regions but ranks preferred ones earlier.
    assert [offer.id for offer in soft] == [2, 1]
    assert [offer.id for offer in hard] == [2]


def test_price_band_uses_upper_inner_quartile_when_pool_is_large():
    cfg = VastConfig(PRICE_BAND_MIN_HOSTS=8)
    offers = [
        _offer(
            id=100 + i,
            machine_id=1000 + i,
            dph_total=0.20 + i * 0.04,
            reliability2=0.990,
            cpu_cores_effective=12.0,
            inet_down=100.0,
        )
        for i in range(12)
    ]
    # Best reliability inside the upper-inner band (price 0.52).
    offers[8] = _offer(
        id=108,
        machine_id=1008,
        dph_total=0.52,
        reliability2=0.999,
        cpu_cores_effective=16.0,
        inet_down=100.0,
    )
    prices = [0.20 + i * 0.04 for i in range(12)]
    lo, hi, mode = price_band_bounds(prices, cfg)
    ranked = rank_offers(offers, cfg, disk=30, count=3)

    assert mode == "upper_inner_quartile"
    assert lo <= ranked[0].price <= hi
    assert all(lo <= offer.price <= hi for offer in ranked)
    assert ranked[0].id == 108
    assert all(offer.price >= lo for offer in ranked)


def test_price_band_falls_back_on_small_pools():
    cfg = VastConfig(PRICE_BAND_MIN_HOSTS=8, PRICE_BAND_FLOOR_MULT=1.35, PRICE_BAND_FLOOR_PAD=0.15)
    offers = [
        _offer(id=1, machine_id=10, dph_total=0.20),
        _offer(id=2, machine_id=20, dph_total=0.30),
        _offer(id=3, machine_id=30, dph_total=0.80),
    ]
    lo, hi, mode = price_band_bounds([0.20, 0.30, 0.80], cfg)
    ranked = rank_offers(offers, cfg, disk=30, count=3)

    assert mode == "floor_fallback"
    assert lo == pytest.approx(0.20)
    assert hi == pytest.approx(0.35)
    assert [offer.id for offer in ranked] == [1, 2]


def test_quarantine_persists_machine_and_ip_exclusions(tmp_path):
    cfg = VastConfig(QUARANTINE_PATH=tmp_path / "quarantine.json", QUARANTINE_TTL_S=3600)
    now = 1_700_000_000.0
    record_failure(
        cfg,
        machine_id=138964,
        public_ip="137.175.76.24",
        reason="uv sync stall",
        now=now,
    )
    machines, ips = active_exclusions(cfg, now=now + 10)
    assert machines == {138964}
    assert ips == {"137.175.76.24"}
    machines, ips = active_exclusions(cfg, now=now + 4000)
    assert machines == set()
    assert ips == set()
    data = load_quarantine(cfg)
    assert "138964" in data["machines"]


def test_vast_cli_parses_exact_offer_machine_and_exclusions():
    args = build_parser().parse_args(
        ["up", "--machine-id", "10", "--exclude-machine", "20", "30"]
    )

    assert args.machine_id == 10
    assert args.exclude_machine == [20, 30]


def test_vast_client_removes_api_keys_from_sdk_errors():
    sentinel = "TEST_KEY_DO_NOT_USE"

    class FakeSDK:
        def create_instance(self, **kwargs):
            raise RuntimeError(
                "410 Gone for "
                f"https://console.vast.ai/api/v0/asks/123/?api_key={sentinel}"
            )

    client = object.__new__(VastClient)
    client.api_key = sentinel
    client.v = FakeSDK()

    with pytest.raises(VastClientError) as caught:
        client.create_instance(
            123,
            image="test",
            disk=1,
            env={},
            label="test",
            onstart_cmd="true",
        )

    assert sentinel not in str(caught.value)
    assert "api_key=<REDACTED>" in str(caught.value)
    assert caught.value.__cause__ is None


def test_self_destruct_removes_api_keys_from_errors(monkeypatch):
    sentinel = "TEST_KEY_DO_NOT_USE"
    messages = []

    def fail_urlopen(*args, **kwargs):
        raise RuntimeError(
            f"request failed for https://console.vast.ai/?api_key={sentinel}"
        )

    monkeypatch.setattr("urllib.request.urlopen", fail_urlopen)

    assert not destroy_self("123", sentinel, log=messages.append)
    assert sentinel not in "\n".join(messages)
    assert "api_key=<REDACTED>" in "\n".join(messages)


def test_bootstrap_uses_sparse_blobless_checkout():
    bootstrap = (
        Path(__file__).resolve().parents[1] / "devops" / "vast" / "bootstrap.sh"
    ).read_text()

    assert "git clone --depth 1 --filter=blob:none --sparse --no-checkout" in bootstrap
    assert "git sparse-checkout set --cone" in bootstrap
    assert " experiments " in bootstrap
    assert " results " not in bootstrap.split("git sparse-checkout set --cone", 1)[1].split(
        "|| fail", 1
    )[0]
    assert "git fetch --all" not in bootstrap


def test_bootstrap_environment_carries_runtime_safeguards():
    cfg = VastConfig(MIN_CUDA=13.0, UV_SYNC_TIMEOUT_S=900, UV_SYNC_STALL_S=480,
                     EXPERIMENT_REPO_URL="https://github.com/example/rl-experiments.git")
    env = build_env(
        cfg,
        ref="abc123",
        run_cmd=None,
        self_destruct=False,
        instance_label="test",
        run_name="test",
        results_branch="results",
        github_token=None,
        api_key=None,
    )

    assert env["VAST_UV_SYNC_TIMEOUT_S"] == "900"
    assert env["VAST_UV_SYNC_STALL_S"] == "480"
    assert env["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] == "0"
    assert env["VAST_EXPERIMENT_REPO_URL"] == cfg.EXPERIMENT_REPO_URL
    assert env["VAST_LIBRARY_REPO_URL"] == cfg.LIBRARY_REPO_URL
    assert env["VAST_LIBRARY_GIT_REF"] == cfg.LIBRARY_DEFAULT_REF
    assert env["VAST_EXPERIMENT_GIT_REF"] == "abc123"
    assert env["VAST_EXPERIMENT_DIR"] == "/root/work/rl-experiments"
    assert env["GIT_USER_NAME"] == cfg.GIT_USER_NAME
    assert env["GIT_USER_EMAIL"] == cfg.GIT_USER_EMAIL


def test_vast_resolves_and_forwards_gh_token_without_self_destruct(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "ghp_test_token")
    monkeypatch.setattr(
        "devops.vast.provision.subprocess.run",
        lambda *args, **kwargs: pytest.fail("gh CLI fallback should not run"),
    )
    assert resolve_github_token(SimpleNamespace(github_token=None)) == "ghp_test_token"

    cfg = VastConfig()
    env = build_env(
        cfg,
        ref="abc123",
        run_cmd=None,
        self_destruct=False,
        instance_label="test",
        run_name="test",
        results_branch="results",
        github_token="ghp_test_token",
        api_key=None,
    )

    assert env["GH_TOKEN"] == "ghp_test_token"
    assert env["VAST_PUBLISH_BRANCH"] == "results"
    assert env["VAST_RESULTS_BRANCH"] == "results"
    assert "VAST_SELF_DESTRUCT" not in env
    assert env["GIT_USER_NAME"] == cfg.GIT_USER_NAME
    assert env["GIT_USER_EMAIL"] == cfg.GIT_USER_EMAIL


def test_expand_git_ref_expands_short_commit_sha(tmp_path):
    from devops.vast.provision import _expand_git_ref

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "test"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / "file.txt").write_text("x\n")
    subprocess.run(["git", "add", "file.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    full = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    short = full[:7]

    expanded = _expand_git_ref(repo, short)
    assert expanded == full
    assert _expand_git_ref(repo, "main") == "main"


def test_self_destruct_refuses_to_rent_without_a_github_token(monkeypatch, capsys):
    monkeypatch.setattr("devops.vast.provision.resolve_github_token", lambda args: None)

    assert (
        cmd_up(
            _up_args(self_destruct=True, results_branch="results"),
            VastConfig(),
        )
        == 2
    )
    assert "requires a GitHub token" in capsys.readouterr().out


def test_run_defaults_to_durable_teardown_without_explicit_self_destruct(
    monkeypatch, capsys
):
    monkeypatch.setattr("devops.vast.provision.resolve_github_token", lambda args: None)

    assert (
        cmd_up(
            _up_args(
                branch="cursor/test",
                commit=None,
                run="rl-harness test.experiment",
            ),
            VastConfig(),
        )
        == 2
    )
    assert "requires a GitHub token" in capsys.readouterr().out


def test_no_self_destruct_disables_default_durable_teardown():
    assert resolve_self_destruct(
        _up_args(
            branch="cursor/test",
            commit=None,
            run="rl-harness test.experiment",
            no_self_destruct=True,
        )
    ) is False


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"run": "rl-harness test.experiment"}, True),
        ({"run": "rl-harness test.experiment", "no_self_destruct": True}, False),
        ({"run": "rl-harness test.experiment", "self_destruct": True}, True),
        ({"run": None, "self_destruct": True}, True),
        ({}, False),
    ],
)
def test_resolve_self_destruct(overrides, expected):
    assert resolve_self_destruct(_up_args(**overrides)) is expected


def test_self_destruct_refuses_detached_ref_publication(monkeypatch, capsys):
    monkeypatch.setattr(
        "devops.vast.provision.resolve_github_token",
        lambda args: "token",
    )

    assert cmd_up(_up_args(self_destruct=True), VastConfig()) == 2
    assert "requires --branch or --results-branch" in capsys.readouterr().out


def test_self_destruct_rejects_sha_publication_branch(monkeypatch, capsys):
    monkeypatch.setattr(
        "devops.vast.provision.resolve_github_token",
        lambda args: "token",
    )
    sha = "a" * 40

    assert (
        cmd_up(
            _up_args(
                self_destruct=True,
                results_branch=sha,
            ),
            VastConfig(),
        )
        == 2
    )
    assert "invalid results publication branch" in capsys.readouterr().out


@pytest.mark.parametrize(
    "branch",
    ["cursor/results", "results/seed-42", "main"],
)
def test_publication_branch_validation_accepts_branches(branch):
    assert valid_publish_branch(branch)


def test_required_durability_refuses_to_rent_without_b2(monkeypatch, capsys):
    monkeypatch.setattr(
        "devops.vast.provision.resolve_github_token",
        lambda args: "token",
    )
    monkeypatch.setattr(
        "devops.vast.provision.b2_env_for_remote",
        lambda: {},
    )

    assert (
        cmd_up(
            _up_args(
                self_destruct=True,
                branch="cursor/test",
                commit=None,
                run="rl-harness test.experiment",
            ),
            VastConfig(),
        )
        == 2
    )
    assert "needs B2 credentials" in capsys.readouterr().out


def test_required_remote_smoke_requires_publish_smoke(monkeypatch, capsys):
    monkeypatch.setattr(
        "devops.vast.provision.resolve_github_token",
        lambda args: "token",
    )
    monkeypatch.setattr(
        "devops.vast.provision.b2_env_for_remote",
        lambda: {"B2_BUCKET": "bucket"},
    )

    assert (
        cmd_up(
            _up_args(
                self_destruct=True,
                branch="cursor/test",
                commit=None,
                run="rl-harness test.experiment --smoke",
            ),
            VastConfig(),
        )
        == 2
    )
    assert "need --publish-smoke" in capsys.readouterr().out


def test_bootstrap_environment_omits_b2_settings_by_default(monkeypatch):
    cfg = VastConfig()
    monkeypatch.setenv("B2_BUCKET", "bucket")
    monkeypatch.setenv("B2_ENDPOINT", "https://s3.us-west-004.backblazeb2.com")
    monkeypatch.setenv("B2_APPLICATION_KEY_ID", "key-id")
    monkeypatch.setenv("B2_APPLICATION_KEY", "secret")
    monkeypatch.setenv("B2_PREFIX", "alex")

    env = build_env(
        cfg,
        ref="abc123",
        run_cmd=None,
        self_destruct=False,
        instance_label="test",
        run_name="test",
        results_branch="results",
        github_token=None,
        api_key=None,
    )

    assert "B2_BUCKET" not in env
    assert "B2_APPLICATION_KEY" not in env


def test_self_destruct_environment_defaults_to_required_durability():
    env = build_env(
        VastConfig(),
        ref="cursor/test",
        run_cmd="rl-harness test.experiment",
        self_destruct=True,
        instance_label="test",
        run_name="test",
        results_branch="cursor/results",
        github_token="token",
        api_key="vast-key",
    )

    assert env["VAST_DURABILITY_MODE"] == "required"


def test_bootstrap_environment_forwards_b2_settings_when_requested(monkeypatch):
    cfg = VastConfig()
    monkeypatch.setenv("B2_BUCKET", "bucket")
    monkeypatch.setenv("B2_ENDPOINT", "https://s3.us-west-004.backblazeb2.com")
    monkeypatch.setenv("B2_APPLICATION_KEY_ID", "key-id")
    monkeypatch.setenv("B2_APPLICATION_KEY", "secret")
    monkeypatch.setenv("B2_PREFIX", "alex")

    env = build_env(
        cfg,
        ref="abc123",
        run_cmd=None,
        self_destruct=False,
        instance_label="test",
        run_name="test",
        results_branch="results",
        github_token=None,
        api_key=None,
        forward_b2=True,
    )

    assert env["B2_BUCKET"] == "bucket"
    assert env["B2_PREFIX"] == "alex"
    assert env["B2_APPLICATION_KEY"] == "secret"


def test_bootstrap_environment_records_required_durability():
    env = build_env(
        VastConfig(),
        ref="cursor/test",
        run_cmd="rl-harness test.experiment",
        self_destruct=True,
        instance_label="test",
        run_name="test",
        results_branch="cursor/test",
        github_token="token",
        api_key="vast-key",
        durability_mode="required",
    )

    assert env["VAST_DURABILITY_MODE"] == "required"


def test_bootstrap_uses_token_authenticated_experiment_clone():
    bootstrap = (
        Path(__file__).resolve().parents[1] / "devops" / "vast" / "bootstrap.sh"
    ).read_text()

    assert "EXPERIMENT_CLONE_URL=" in bootstrap
    assert "x-access-token:${GH_TOKEN}@github.com/${EXPERIMENT_SLUG}.git" in bootstrap
    assert '"$EXPERIMENT_CLONE_URL"' in bootstrap


def test_bootstrap_watches_uv_sync_for_stalls():
    bootstrap = (
        Path(__file__).resolve().parents[1] / "devops" / "vast" / "bootstrap.sh"
    ).read_text()
    assert "VAST_UV_SYNC_STALL_S" in bootstrap
    assert "uv sync stalled" in bootstrap


def test_bootstrap_environment_installs_jax_cuda_by_default():
    def env_for(cfg):
        return build_env(
            cfg,
            ref="abc123",
            run_cmd=None,
            self_destruct=False,
            instance_label="test",
            run_name="test",
            results_branch="results",
            github_token=None,
            api_key=None,
        )

    assert env_for(VastConfig())["VAST_UV_SYNC_GROUPS"] == "jax-cuda"
    assert (
        env_for(VastConfig(UV_SYNC_GROUPS=("jax-cuda", "dev")))["VAST_UV_SYNC_GROUPS"]
        == "jax-cuda,dev"
    )
    assert "VAST_UV_SYNC_GROUPS" not in env_for(VastConfig(UV_SYNC_GROUPS=()))
    assert "--uv-groups" not in build_parser().format_help()


@pytest.mark.parametrize("group", ["jax cuda", "jax;rm -rf /", "--all-groups", "$(id)", ""])
def test_uv_sync_groups_reject_names_unsafe_for_the_remote_shell(group):
    with pytest.raises(ValueError, match="invalid uv dependency group"):
        VastConfig(UV_SYNC_GROUPS=(group,))


@pytest.mark.parametrize(
    ("groups", "expected"),
    [
        (None, "uv sync"),
        ("", "uv sync"),
        ("jax-cuda", "uv sync --group jax-cuda"),
        ("jax-cuda,dev", "uv sync --group jax-cuda --group dev"),
    ],
)
def test_bootstrap_turns_uv_groups_into_group_flags(groups, expected):
    bootstrap = (
        Path(__file__).resolve().parents[1] / "devops" / "vast" / "bootstrap.sh"
    ).read_text()
    assert 'uv sync "${UV_SYNC_ARGS[@]}" > >(tee -a "$UV_LOG") 2>&1 &' in bootstrap
    assert 'fail "uv sync ${UV_SYNC_ARGS[*]} failed (exit $sync_rc)"' in bootstrap
    snippet = "UV_SYNC_ARGS=()" + bootstrap.split("UV_SYNC_ARGS=()", 1)[1].split(
        "log ", 1
    )[0]
    env = {"PATH": os.environ["PATH"]}
    if groups is not None:
        env["VAST_UV_SYNC_GROUPS"] = groups
    out = subprocess.run(
        ["bash", "-uc", snippet + 'echo uv sync "${UV_SYNC_ARGS[@]}"'],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == expected


def _up_args(**overrides):
    args = dict(
        mode="ondemand",
        disk=None,
        image=None,
        regions=None,
        max_price=None,
        commit="abc123",
        branch=None,
        experiment_repo=None,
        experiment_repo_url="https://github.com/example/experiments.git",
        library_branch=None,
        library_commit=None,
        count=1,
        offer_id=None,
        machine_id=None,
        exclude_machine=[],
        dry_run=False,
        yes=True,
        self_destruct=False,
        no_self_destruct=False,
        results_branch=None,
        run_name="test",
        github_token=None,
        max_age=0,
        run=None,
        teardown_on_error=False,
        no_open=True,
        bid=None,
        forward_b2=False,
        durability="required",
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def test_multi_box_readiness_is_concurrent(tmp_path, monkeypatch):
    monkeypatch.setattr("devops.vast.provision.remote_ref_sha", lambda *a, **kw: "a" * 40)
    lock = threading.Lock()
    active = 0
    max_active = 0
    next_instance = iter((101, 102))

    class FakeClient:
        def __init__(self, cfg, api_key=None):
            self.api_key = api_key or "test-key"

        def search_offers(self, query, offer_type):
            return [
                _offer(id=1, machine_id=10),
                _offer(id=2, machine_id=20, dph_total=0.41),
            ]

        def ensure_ssh_key(self, path):
            return "ssh-rsa test"

        def create_instance(self, *args, **kwargs):
            return next(next_instance)

        def attach_ssh_key(self, *args, **kwargs):
            return None

        def destroy_instance(self, instance_id):
            raise AssertionError(f"ready box should not be destroyed: {instance_id}")

        def wait_until_running(self, instance_id, log):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            return {"id": instance_id}

        def connection_info(self, inst, probe):
            return f"host-{inst['id']}", 22

    cfg = VastConfig(
        SSH_KEY_PATH=tmp_path / "id_rsa.pub",
        SSH_CONFIG_PATH=tmp_path / "ssh" / "vast.conf",
        STATE_PATH=tmp_path / "state.json",
        QUARANTINE_PATH=tmp_path / "quarantine.json",
    )

    monkeypatch.setattr("devops.vast.vast_client.VastClient", FakeClient)
    monkeypatch.setattr("devops.vast.provision.check_local_ssh", lambda cfg: None)
    monkeypatch.setattr("devops.vast.provision.wait_for_ready_ssh", lambda *args, **kwargs: True)
    monkeypatch.setattr("devops.vast.terminals.write_ssh_config", lambda *args: None)

    assert cmd_up(_up_args(count=2), cfg) == 0
    assert max_active == 2


def test_unready_host_is_destroyed_and_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr("devops.vast.provision.remote_ref_sha", lambda *a, **kw: "a" * 40)
    created = []
    destroyed = []
    next_instance = iter((201, 202))

    class FakeClient:
        def __init__(self, cfg, api_key=None):
            self.api_key = api_key or "test-key"

        def search_offers(self, query, offer_type):
            return [
                _offer(id=1, machine_id=10, public_ipaddr="10.0.0.1"),
                _offer(id=2, machine_id=20, dph_total=0.41, public_ipaddr="10.0.0.2"),
            ]

        def ensure_ssh_key(self, path):
            return "ssh-rsa test"

        def create_instance(self, offer_id, **kwargs):
            iid = next(next_instance)
            created.append((offer_id, iid))
            return iid

        def attach_ssh_key(self, *args, **kwargs):
            return None

        def destroy_instance(self, instance_id):
            destroyed.append(instance_id)
            return {}

        def wait_until_running(self, instance_id, log):
            return {"id": instance_id, "public_ipaddr": f"10.0.0.{instance_id - 200}"}

        def connection_info(self, inst, probe):
            return f"host-{inst['id']}", 22

    cfg = VastConfig(
        SSH_KEY_PATH=tmp_path / "id_rsa.pub",
        SSH_CONFIG_PATH=tmp_path / "ssh" / "vast.conf",
        STATE_PATH=tmp_path / "state.json",
        QUARANTINE_PATH=tmp_path / "quarantine.json",
    )

    def ready_only_second(host, port, identity, cfg, log, **kwargs):
        return host == "host-202"

    monkeypatch.setattr("devops.vast.vast_client.VastClient", FakeClient)
    monkeypatch.setattr("devops.vast.provision.check_local_ssh", lambda cfg: None)
    monkeypatch.setattr("devops.vast.provision.wait_for_ready_ssh", ready_only_second)
    monkeypatch.setattr("devops.vast.terminals.write_ssh_config", lambda *args: None)

    assert cmd_up(_up_args(count=1), cfg) == 0
    assert created == [(1, 201), (2, 202)]
    assert destroyed == [201]
    state = json.loads(cfg.STATE_PATH.read_text())
    assert [entry["id"] for entry in state["instances"]] == [202]
    machines, ips = active_exclusions(cfg)
    assert 10 in machines
    assert "10.0.0.1" in ips


def test_available_cpus_uses_smallest_host_affinity_and_cgroup_limit():
    values = {
        "/sys/fs/cgroup/cpu.max": "1150000 100000",
    }

    def fake_read_text(path: Path, *args, **kwargs):
        try:
            return values[str(path)]
        except KeyError as exc:
            raise FileNotFoundError(path) from exc

    with (
        patch("harness.hardware.os.cpu_count", return_value=128),
        patch(
            "harness.hardware.os.sched_getaffinity",
            return_value=set(range(64)),
            create=True,
        ),
        patch.object(Path, "read_text", autospec=True, side_effect=fake_read_text),
    ):
        assert available_cpus() == pytest.approx(11.5)


def test_ray_cpu_pool_is_capped_to_container_quota():
    fake_ray = SimpleNamespace(is_initialized=Mock(return_value=False), init=Mock())

    with (
        patch.dict("sys.modules", {"ray": fake_ray}),
        patch("harness.hardware.available_cpus", return_value=11.5),
    ):
        ensure_ray_initialized()

    fake_ray.init.assert_called_once_with(
        num_cpus=11,
        runtime_env={"py_executable": shlex.quote(sys.executable)},
    )


def test_self_destruct_stages_only_compact_experiment_results(
    tmp_path, monkeypatch
):
    results_file = (
        tmp_path
        / "experiments"
        / "study"
        / "condition"
        / "results"
        / "run-1"
        / "summary.json"
    )
    results_file.parent.mkdir(parents=True)
    results_file.write_text("{}")
    artifacts_file = (
        tmp_path
        / "experiments"
        / "study"
        / "condition"
        / "artifacts"
        / "checkpoint"
        / "model.pt"
    )
    artifacts_file.parent.mkdir(parents=True)
    artifacts_file.write_text("blob")

    calls = []

    def fake_run(args, cwd=None):
        calls.append((args, cwd))
        if args[:3] == ["git", "diff", "--cached"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="")
        if args[:3] == ["git", "fetch", "origin"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="missing")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(
        "devops.vast.self_destruct._run",
        fake_run,
    )

    assert push_results(
        branch="cursor/test-branch",
        run_name="test",
        instance_id="1",
        repo=tmp_path,
    )
    assert [
        "git",
        "add",
        "--",
        "experiments/study/condition/results/run-1/summary.json",
    ] in [call[0] for call in calls]
    assert not any(
        "artifacts" in (call[0][-1] if call[0] else "")
        for call in calls
        if call[0][:2] == ["git", "add"]
    )


def test_compact_result_collection_excludes_gitignored_b2_indexes(tmp_path):
    import subprocess

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text(
        "experiments/**/results/**/durability_manifest.json\n"
        "experiments/**/results/**/remote_artifacts.json\n"
    )
    run_dir = (
        tmp_path
        / "experiments"
        / "study"
        / "condition"
        / "results"
        / "run"
    )
    run_dir.mkdir(parents=True)
    summary = run_dir / "summary.json"
    summary.write_text("{}")
    (run_dir / "durability_manifest.json").write_text("{}")
    (run_dir / "remote_artifacts.json").write_text("{}")

    assert collect_compact_result_paths(tmp_path) == [summary]


def test_compact_result_collection_excludes_ephemeral_smoke_outputs(tmp_path):
    durable = (
        tmp_path
        / "experiments"
        / "study"
        / "condition"
        / "results"
        / "run"
        / "summary.json"
    )
    ephemeral = (
        tmp_path
        / "experiments"
        / "study"
        / "condition"
        / ".smoke"
        / "run"
        / "results"
        / "summary.json"
    )
    durable.parent.mkdir(parents=True)
    ephemeral.parent.mkdir(parents=True)
    durable.write_text("{}")
    ephemeral.write_text("{}")

    assert collect_compact_result_paths(tmp_path) == [durable]


def test_self_destruct_pushes_to_launch_branch_with_merge_not_rebase(
    tmp_path, monkeypatch
):
    results_file = (
        tmp_path
        / "experiments"
        / "study"
        / "condition"
        / "results"
        / "run-1"
        / "summary.json"
    )
    results_file.parent.mkdir(parents=True)
    results_file.write_text("{}")

    calls = []

    def fake_run(args, cwd=None):
        calls.append((args, cwd))
        if args[:3] == ["git", "diff", "--cached"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="")
        if args[:3] == ["git", "fetch", "origin"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="missing")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(
        "devops.vast.self_destruct._run",
        fake_run,
    )

    assert push_results(
        branch="cursor/test-branch",
        run_name="test",
        instance_id="1",
        repo=tmp_path,
    )
    assert (
        ["git", "push", "origin", "HEAD:refs/heads/cursor/test-branch"],
        tmp_path,
    ) in calls
    assert not any(call[0][:2] == ["git", "rebase"] for call in calls)


def test_failed_results_push_preserves_box_for_recovery(tmp_path, monkeypatch):
    messages = []
    destroyed = []
    monkeypatch.setattr(
        "devops.vast.self_destruct.push_results",
        lambda **kwargs: False,
    )
    monkeypatch.setattr(
        "devops.vast.self_destruct._resolve_and_destroy",
        lambda **kwargs: destroyed.append(kwargs),
    )

    push_results_and_destroy(
        branch="results",
        run_name="test",
        instance_id="1",
        api_key="vast-test-key",
        repo=tmp_path,
        log=messages.append,
    )

    assert destroyed == []
    assert any("preserving box for recovery" in message for message in messages)


def test_successful_results_push_destroys_box(tmp_path, monkeypatch):
    destroyed = []
    monkeypatch.setenv("VAST_DURABILITY_MODE", "compact-only")
    monkeypatch.setattr(
        "devops.vast.self_destruct.push_results",
        lambda **kwargs: True,
    )
    monkeypatch.setattr(
        "devops.vast.self_destruct._resolve_and_destroy",
        lambda **kwargs: destroyed.append(kwargs),
    )

    push_results_and_destroy(
        branch="results",
        run_name="test",
        instance_id="1",
        api_key="vast-test-key",
        repo=tmp_path,
    )

    assert len(destroyed) == 1
    assert destroyed[0]["instance_id"] == "1"


@pytest.mark.parametrize("durability_mode", [None, "", "typo"])
def test_missing_or_invalid_durability_mode_preserves_box(
    tmp_path,
    monkeypatch,
    durability_mode,
):
    destroyed = []
    messages = []
    if durability_mode is None:
        monkeypatch.delenv("VAST_DURABILITY_MODE", raising=False)
    else:
        monkeypatch.setenv("VAST_DURABILITY_MODE", durability_mode)
    monkeypatch.setattr(
        "devops.vast.self_destruct.required_durability_completed",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(
        "devops.vast.self_destruct.push_results",
        lambda **kwargs: True,
    )
    monkeypatch.setattr(
        "devops.vast.self_destruct._resolve_and_destroy",
        lambda **kwargs: destroyed.append(kwargs),
    )

    push_results_and_destroy(
        branch="results",
        run_name="test",
        instance_id="1",
        api_key="vast-test-key",
        repo=tmp_path,
        log=messages.append,
    )

    assert destroyed == []
    assert any("preserving box" in message for message in messages)


def test_required_durability_preserves_box_when_upload_is_unverified(
    tmp_path,
    monkeypatch,
):
    destroyed = []
    messages = []
    monkeypatch.setenv("VAST_DURABILITY_MODE", "required")
    monkeypatch.setattr(
        "devops.vast.self_destruct.required_durability_completed",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(
        "devops.vast.self_destruct.push_results",
        lambda **kwargs: True,
    )
    monkeypatch.setattr(
        "devops.vast.self_destruct._resolve_and_destroy",
        lambda **kwargs: destroyed.append(kwargs),
    )

    push_results_and_destroy(
        branch="results",
        run_name="test",
        instance_id="1",
        api_key="vast-test-key",
        repo=tmp_path,
        log=messages.append,
    )

    assert destroyed == []
    assert any("durability was not verified" in message for message in messages)


def test_required_durability_accepts_terminal_uploaded_manifest(tmp_path):
    subprocess.run(
        ["git", "init", "-b", "main"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    run = (
        tmp_path
        / "experiments"
        / "study"
        / "condition"
        / "results"
        / "run-1"
    )
    run.mkdir(parents=True)
    (run / "run_manifest.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "remote_artifacts": {"status": "completed"},
            }
        )
    )
    (run / "remote_artifacts.json").write_text(
        json.dumps({"status": "completed"})
    )

    assert required_durability_completed(tmp_path)


def test_required_durability_uses_registry_after_push_each(
    tmp_path,
    monkeypatch,
):
    subprocess.run(
        ["git", "init", "-b", "main"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    run = (
        tmp_path
        / "experiments"
        / "study"
        / "condition"
        / "results"
        / "run-1"
    )
    run.mkdir(parents=True)
    manifest = run / "run_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "completed",
                "remote_artifacts": {"status": "completed"},
            }
        )
    )
    (run / "remote_artifacts.json").write_text(
        json.dumps({"status": "completed"})
    )
    subprocess.run(
        ["git", "add", "."],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "seed push"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    registry = tmp_path / ".vast_durability_manifests.json"
    monkeypatch.setattr(
        "devops.vast.self_destruct.DURABILITY_REGISTRY",
        registry,
    )
    record_durability_manifests(tmp_path, [manifest])

    assert required_durability_completed(tmp_path)


def test_push_results_records_only_manifests_changed_by_current_run(
    tmp_path,
    monkeypatch,
):
    current = tmp_path / "experiments/study/results/current/run_manifest.json"
    old = tmp_path / "experiments/study/results/old/run_manifest.json"
    current.parent.mkdir(parents=True)
    old.parent.mkdir(parents=True)
    current.write_text("{}")
    old.write_text("{}")
    recorded = []

    monkeypatch.setattr(
        "devops.vast.self_destruct.collect_compact_result_paths",
        lambda repo: [current, old],
    )
    monkeypatch.setattr(
        "devops.vast.self_destruct.pending_run_manifests",
        lambda repo: [current],
    )
    monkeypatch.setattr(
        "devops.vast.self_destruct.record_durability_manifests",
        lambda repo, paths, log=print: recorded.extend(paths),
    )

    def fake_run(args, cwd=None):
        if args[:4] == ["git", "diff", "--cached", "--quiet"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="")
        if args[:3] == ["git", "fetch", "origin"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="missing")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("devops.vast.self_destruct._run", fake_run)

    assert push_results(repo=tmp_path, branch="results")
    assert recorded == [current]


def test_self_destruct_defaults_to_experiment_repo_env(tmp_path, monkeypatch):
    repo = tmp_path / "experiment"
    results_file = repo / "experiments" / "study" / "results" / "run" / "summary.json"
    results_file.parent.mkdir(parents=True)
    results_file.write_text("{}")
    (repo / "pyproject.toml").write_text("")
    calls = []

    def fake_run(args, cwd=None):
        calls.append(cwd)
        if args[:3] == ["git", "diff", "--cached"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="")
        if args[:3] == ["git", "fetch", "origin"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="missing")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("devops.vast.self_destruct._run", fake_run)
    monkeypatch.setenv("VAST_EXPERIMENT_DIR", str(repo))

    assert push_results(branch="results", run_name="test", instance_id="1")
    assert calls[0] == repo


def test_ssh_config_merges_instance_aliases_without_clobbering(tmp_path):
    from devops.vast.terminals import BoxConn, prune_ssh_aliases, write_ssh_config

    cfg = VastConfig(
        SSH_KEY_PATH=tmp_path / "id_rsa.pub",
        SSH_CONFIG_PATH=tmp_path / "ssh" / "vast.conf",
    )
    (tmp_path / "id_rsa.pub").write_text("ssh-rsa AAAA test\n")
    existing = BoxConn(
        alias="vast-111",
        host="1.1.1.1",
        port=1111,
        instance_id=111,
    )
    write_ssh_config([existing], cfg, log=lambda *_: None)
    write_ssh_config(
        [
            BoxConn(
                alias="vast-222",
                host="2.2.2.2",
                port=2222,
                instance_id=222,
            )
        ],
        cfg,
        log=lambda *_: None,
    )
    text = cfg.SSH_CONFIG_PATH.read_text()
    assert "Host vast-111" in text
    assert "HostName 1.1.1.1" in text
    assert "Host vast-222" in text
    assert "HostName 2.2.2.2" in text

    prune_ssh_aliases(["vast-222"], cfg, log=lambda *_: None)
    text = cfg.SSH_CONFIG_PATH.read_text()
    assert "Host vast-111" in text
    assert "Host vast-222" not in text


def test_cmd_up_uses_instance_id_ssh_aliases(tmp_path, monkeypatch):
    monkeypatch.setattr("devops.vast.provision.remote_ref_sha", lambda *a, **kw: "a" * 40)
    next_instance = iter((303,))
    written = []

    class FakeClient:
        def __init__(self, cfg, api_key=None):
            self.api_key = api_key or "test-key"

        def search_offers(self, query, offer_type):
            return [_offer(id=3, machine_id=30)]

        def ensure_ssh_key(self, path):
            return "ssh-rsa test"

        def create_instance(self, *args, **kwargs):
            return next(next_instance)

        def attach_ssh_key(self, *args, **kwargs):
            return None

        def wait_until_running(self, instance_id, log):
            return {"id": instance_id}

        def connection_info(self, inst, probe):
            return f"host-{inst['id']}", 22

    cfg = VastConfig(
        SSH_KEY_PATH=tmp_path / "id_rsa.pub",
        SSH_CONFIG_PATH=tmp_path / "ssh" / "vast.conf",
        STATE_PATH=tmp_path / "state.json",
        QUARANTINE_PATH=tmp_path / "quarantine.json",
    )

    monkeypatch.setattr("devops.vast.vast_client.VastClient", FakeClient)
    monkeypatch.setattr("devops.vast.provision.check_local_ssh", lambda cfg: None)
    monkeypatch.setattr(
        "devops.vast.provision.wait_for_ready_ssh", lambda *args, **kwargs: True
    )
    monkeypatch.setattr(
        "devops.vast.terminals.write_ssh_config",
        lambda boxes, *args, **kwargs: written.append([b.alias for b in boxes]),
    )

    assert cmd_up(_up_args(count=1), cfg) == 0
    assert written == [["vast-303"]]
    state = json.loads(cfg.STATE_PATH.read_text())
    assert state["instances"][0]["alias"] == "vast-303"


def test_check_local_ssh_requires_client_and_keypair(tmp_path, monkeypatch):
    cfg = VastConfig(SSH_KEY_PATH=tmp_path / "id_rsa.pub")
    monkeypatch.setattr("devops.vast.provision.shutil.which", lambda name: None)
    assert "ssh` client not found" in (check_local_ssh(cfg) or "")

    monkeypatch.setattr("devops.vast.provision.shutil.which", lambda name: "/usr/bin/ssh")
    assert "SSH keypair not found" in (check_local_ssh(cfg) or "")

    (tmp_path / "id_rsa").write_text("private\n")
    (tmp_path / "id_rsa.pub").write_text("ssh-rsa AAAA test\n")
    assert check_local_ssh(cfg) is None


def test_redact_instance_metadata_hides_control_plane_secrets():
    from devops.vast.redaction import redact_instance_metadata

    safe = redact_instance_metadata(
        {
            "id": 9,
            "actual_status": "running",
            "extra_env": {
                "VAST_GIT_REF": "abc",
                "GH_TOKEN": "ghp_should_hide",
                "VAST_API_KEY": "vast_should_hide",
                "B2_APPLICATION_KEY": "b2_should_hide",
                "B2_BUCKET": "bucket",
            },
        }
    )
    env = safe["extra_env"]
    assert env["VAST_GIT_REF"] == "abc"
    assert env["B2_BUCKET"] == "bucket"
    assert env["GH_TOKEN"] == "<REDACTED>"
    assert env["VAST_API_KEY"] == "<REDACTED>"
    assert env["B2_APPLICATION_KEY"] == "<REDACTED>"
    assert "ghp_should_hide" not in json.dumps(safe)


def _record_instance_worker(state_path: str, instance_id: int) -> None:
    cfg = VastConfig(STATE_PATH=Path(state_path))
    record_instance(cfg, {"id": instance_id, "label": f"box-{instance_id}"})


def test_concurrent_record_instance_from_processes(tmp_path):
    cfg = VastConfig(STATE_PATH=tmp_path / "state.json")
    state_path = str(cfg.STATE_PATH)
    workers = [
        multiprocessing.Process(
            target=_record_instance_worker,
            args=(state_path, instance_id),
        )
        for instance_id in (101, 202)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=10)
        assert worker.exitcode == 0

    ids = {entry["id"] for entry in load_state(cfg)["instances"]}
    assert ids == {101, 202}


def test_concurrent_record_instance_from_threads(tmp_path):
    cfg = VastConfig(STATE_PATH=tmp_path / "state.json")
    barrier = threading.Barrier(2)

    def worker(instance_id: int) -> None:
        barrier.wait(timeout=5)
        record_instance(cfg, {"id": instance_id, "label": f"box-{instance_id}"})

    threads = [threading.Thread(target=worker, args=(instance_id,)) for instance_id in (301, 302)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    ids = {entry["id"] for entry in load_state(cfg)["instances"]}
    assert ids == {301, 302}


def test_record_instance_replaces_same_id_and_unrecord_removes(tmp_path):
    cfg = VastConfig(STATE_PATH=tmp_path / "state.json")
    record_instance(cfg, {"id": 401, "label": "first", "ready": False})
    record_instance(cfg, {"id": 401, "label": "second", "ready": True})

    state = load_state(cfg)
    assert len(state["instances"]) == 1
    assert state["instances"][0]["label"] == "second"
    assert state["instances"][0]["ready"] is True

    unrecord_instance(cfg, 401)
    assert load_state(cfg)["instances"] == []
