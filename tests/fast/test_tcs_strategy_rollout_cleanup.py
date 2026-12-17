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
