import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.tcs_async_rl.archive_layout import archive_paths, upload_view
from experiments.tcs_async_rl.hf_artifacts import fetch_remote_files, verify_files
from experiments.tcs_async_rl.rl_archive import artifact_entries, upload_run
from experiments.tcs_async_rl.watch_rl import finish


def fixture_files(directory):
    name = "rollout_data/completed_samples/answer.generated.json.gz"
    original = directory / name
    original.parent.mkdir(parents=True)
    original.write_bytes(b"original sampled proof bytes")
    (directory / "archive-layout.json").write_text(json.dumps({
        "schema_version": 1,
        "scheme": "filename_sha256_prefix_2",
        "sharded_directories": ["rollout_data/completed_samples"],
    }))
    return name, original


def test_uploaded_view_preserves_originals_and_maps_only_the_selected_directory(tmp_path):
    name, original = fixture_files(tmp_path)
    (tmp_path / "summary.json").write_text("{}")
    entries = artifact_entries(tmp_path)
    target = entries[name]["archive_path"]
    assert target.startswith("rollout_data/completed_samples_sharded/")
    assert archive_paths(tmp_path, ["summary.json"])["summary.json"] == "summary.json"
    with upload_view(tmp_path, entries) as view:
        assert view.name == tmp_path.name
        assert not (view / name).exists()
        assert (view / target).stat().st_ino == original.stat().st_ino
        assert (view / target).read_bytes() == original.read_bytes()
    assert original.read_bytes() == b"original sampled proof bytes"
    assert not view.exists()


def test_immutable_verification_uses_pinned_remote_path_and_rejects_wrong_bytes(tmp_path):
    name, original = fixture_files(tmp_path)
    entry = artifact_entries(tmp_path)[name]
    remote_path = "miles/test/" + entry["archive_path"]
    remote = SimpleNamespace(path=remote_path, size=entry["bytes"],
                             lfs=SimpleNamespace(sha256=entry["sha256"]))
    assert verify_files(tmp_path, {name: entry}, [remote], prefix="miles/test/")[0]["path"] == remote_path
    remote.lfs.sha256 = "0" * 64
    with pytest.raises(ValueError, match="SHA256 differs"):
        verify_files(tmp_path, {name: entry}, [remote], prefix="miles/test/")
    assert hashlib.sha256(original.read_bytes()).hexdigest() == entry["sha256"]


def test_legacy_receipts_and_unconfigured_runs_keep_their_paths(tmp_path):
    path = tmp_path / "answer.json"
    path.write_bytes(b"proof")
    entry = artifact_entries(tmp_path)[path.name]
    assert "archive_path" not in entry
    remote = SimpleNamespace(path="miles/test/answer.json", size=5,
                             lfs=SimpleNamespace(sha256=entry["sha256"]))
    assert verify_files(tmp_path, {path.name: entry}, [remote], prefix="miles/test/")


def test_upload_failure_cleans_only_temporary_view(tmp_path):
    name, original = fixture_files(tmp_path)

    def fail(argv, **kwargs):
        view = Path(argv[-1])
        target = artifact_entries(tmp_path)[name]["archive_path"]
        assert (view / target).read_bytes() == original.read_bytes()
        raise TimeoutError("transport failure")

    with pytest.raises(TimeoutError):
        upload_run(tmp_path, invoke=fail)
    assert original.exists()
    assert not list((tmp_path / ".cache").glob("archive-view-*"))


def test_path_escape_and_collision_fail_before_upload(tmp_path):
    fixture_files(tmp_path)
    with pytest.raises(ValueError, match="escaped"):
        archive_paths(tmp_path, ["../outside"])
    name = "rollout_data/completed_samples/answer.generated.json.gz"
    mapped = archive_paths(tmp_path, [name])[name]
    with pytest.raises(ValueError, match="collision"):
        archive_paths(tmp_path, [name, mapped])


def test_archive_failure_does_not_delay_terminal_metric_closure(tmp_path, monkeypatch):
    import experiments.tcs_async_rl.auto_rl as auto_rl
    import experiments.tcs_async_rl.watch_rl as watch_rl

    config = {"host_python": "python", "wandb_metrics_source": "native_vm", "incremental_archive": True}
    order = []
    monkeypatch.setattr(watch_rl, "load_configs", lambda _: (config, {}))
    monkeypatch.setattr(auto_rl, "remote", lambda _: None)
    monkeypatch.setattr(watch_rl, "sync_outputs", lambda *args, **kwargs: 10)
    monkeypatch.setattr(watch_rl, "consumed_rollouts", lambda *args, **kwargs: [])
    monkeypatch.setattr(watch_rl, "sync_native_wandb", lambda *args: order.append("metrics") or {})

    def failed_archive(*args):
        order.append("archive")
        raise RuntimeError("Hub directory limit")

    monkeypatch.setattr(watch_rl, "archive_chunks", failed_archive)
    with pytest.raises(RuntimeError, match="directory limit"):
        finish(job_id="123", config_path=tmp_path / "config.json", directory=tmp_path,
               remote_directory=Path("/remote"), checkout=Path("/checkout"),
               scheduler={"state": "COMPLETED"}, state_repo=tmp_path)
    assert order == ["metrics", "archive"]


def test_large_immutable_metadata_uses_one_tree_listing_and_honors_rate_limit():
    calls, delays = [], []

    class RateLimit(Exception):
        response = SimpleNamespace(status_code=429, headers={"Retry-After": "28"})

    def listing(repo, **kwargs):
        calls.append((repo, kwargs))
        if len(calls) == 1:
            raise RateLimit()
        return [SimpleNamespace(path=f"miles/run/{i}") for i in range(600)]

    api = SimpleNamespace(list_repo_tree=listing)
    paths = [f"miles/run/{i}" for i in range(513)]
    items = fetch_remote_files(api, "owner/repo", "a" * 40, paths, prefix="miles/run", sleep=delays.append)
    assert len(items) == 513 and delays == [28]
    assert all(call[1]["revision"] == "a" * 40 and call[1]["recursive"] for call in calls)
