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
