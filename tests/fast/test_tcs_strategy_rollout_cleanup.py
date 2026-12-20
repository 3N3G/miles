import pytest

from experiments.tcs_async_rl.strategy_rollout_archive import NAME, stage
from experiments.tcs_async_rl.strategy_rollout_cleanup import remove_verified, verify_sources


def test_scope_and_failed_checks(tmp_path):
    folder = tmp_path / "old" / "rollout_data"
    folder.mkdir(parents=True)
    first = folder / "rollout-0.pt"
    second = folder / "rollout-0.jsonl.gz"
    protected = folder / "checkpoint.pt"
    for p in (first, second, protected):
        p.write_bytes(b"data")
    runs = {"old": (2, 8)}
    evidence = stage(tmp_path, runs)
    records = verify_sources(tmp_path, evidence, runs=runs)
    first.write_bytes(b"oops")
    with pytest.raises(ValueError, match="restore"):
        verify_sources(tmp_path, evidence, runs=runs)
    with pytest.raises(ValueError, match="changed"):
        remove_verified(tmp_path, records)
    assert second.exists() and first.exists()
    first.write_bytes(b"data")
    extra = tmp_path / "extra"
    extra.hardlink_to(first)
    with pytest.raises(ValueError, match="two owned"):
        verify_sources(tmp_path, evidence, runs=runs)
    extra.unlink()
    remove_verified(tmp_path, verify_sources(tmp_path, evidence, runs=runs))
    assert not any((tmp_path / NAME / "closed" / k).exists() for k in evidence)
    assert list(folder.iterdir()) == [protected]
    assert protected.read_bytes() == b"data"


def test_extension_recheck_cannot_cross_archive_or_follow_checkpoint_paths(tmp_path):
    from experiments.tcs_async_rl.strategy_rollout_archive import EXTENSION

    source = tmp_path / "old/rollout_data/rollout-1.pt"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"data")
    runs = {"old": (1, 4)}
    hashes = stage(tmp_path, runs, archive_name=EXTENSION)
    with pytest.raises(ValueError, match="Staging inventory"):
        verify_sources(tmp_path, hashes, runs=runs)
    with pytest.raises(ValueError, match="top-level"):
        verify_sources(tmp_path, {"old/checkpoints/rollout-1.pt": {}}, runs=runs, archive_name=EXTENSION)
    with pytest.raises(ValueError, match="Unknown"):
        verify_sources(tmp_path, hashes, runs=runs, archive_name="../other")
    records = verify_sources(tmp_path, hashes, runs=runs, archive_name=EXTENSION)
    source.write_bytes(b"edit")
    with pytest.raises(ValueError, match="changed"):
        remove_verified(tmp_path, records, archive_name=EXTENSION)
    assert source.read_bytes() == b"edit"


def test_extension_evidence_pins_every_restored_file_and_generation(tmp_path, monkeypatch):
    import json
    from experiments.tcs_async_rl import strategy_extension_cleanup as cleanup
    from experiments.tcs_async_rl.rl_artifacts import file_sha256

    proof = cleanup.read(cleanup.EVIDENCE)
    approval = cleanup.read(cleanup.APPROVAL)
    scope = cleanup.read(cleanup.PROPOSAL)
    files = proof["matched_files"]
    folder = tmp_path / cleanup.EXTENSION
    folder.mkdir()
    (folder / "source.json").write_text(json.dumps(files, indent=2) + "\n")
    monkeypatch.setattr(cleanup, "AMD", tmp_path)
    monkeypatch.setattr(cleanup, "extension_inventory", lambda *_: {k: v["size"] for k, v in files.items()})
    intent = dict(run=cleanup.CLEANUP, metadata=proof["pinned_metadata"], receipt=approval["receipt"],
                  session_uuid=approval["session_uuid"], approval_sha256=file_sha256(cleanup.APPROVAL))
    checked, runs = cleanup.checked_files(intent)
    assert checked == files and set(runs) == set(scope["runs"])
    for field in ["approval_sha256", "session_uuid", "receipt"]:
        with pytest.raises(ValueError):
            cleanup.checked_files({**intent, field: "wrong"})
    with pytest.raises(ValueError):
        cleanup.checked_files({**intent, "metadata": {**intent["metadata"], "generation": "0"}})
    (folder / "source.json").write_text("{}")
    with pytest.raises(ValueError):
        cleanup.checked_files(intent)
