import hashlib

import pytest

from experiments.tcs_async_rl.strategy_rollout_archive import NAME, stage, verify


def test_only_closed_top_level_rollouts(tmp_path):
    root = tmp_path / "run" / "rollout_data"
    root.mkdir(parents=True)
    for path in ("rollout-1.pt", "rollout-1.jsonl.gz", "checkpoint.pt", "rollout-1.extra.pt"):
        (root / path).write_bytes(b"data")
    files = stage(tmp_path, {"run": (2, 8)})
    assert len(files) == 2
    for path in files:
        assert (tmp_path / NAME / "closed" / path).samefile(tmp_path / path)
        assert files[path]["sha256"] == hashlib.sha256(b"data").hexdigest()
    assert verify(files, dict(files=files, receipt="pinned", restore_verified=True))["source_deletions"] == 0
    with pytest.raises(ValueError):
        verify(files, dict(files={}, restore_verified=True))
    with pytest.raises(ValueError):
        verify(files, dict(files=files, restore_verified=False))
    with pytest.raises(ValueError):
        stage(tmp_path, {"run": (3, 8)})


def test_rollout_link_rejected(tmp_path):
    root = tmp_path / "run" / "rollout_data"
    root.mkdir(parents=True)
    (tmp_path / "other").write_bytes(b"keep")
    (root / "rollout-0.pt").symlink_to(tmp_path / "other")
    with pytest.raises(ValueError):
        stage(tmp_path, {"run": (1, 4)})
