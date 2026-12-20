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


def test_extension_pins_names_even_when_counts_and_sizes_match(tmp_path):
    from experiments.tcs_async_rl.strategy_rollout_archive import AMD, EXTENSION, extension_inventory

    inventory = tmp_path / "inventory.txt"
    name = "old/rollout_data/rollout-2.pt"
    inventory.write_text(f"{name} 4 1\n")
    plan = dict(source_root=str(AMD), inventory_sha256=hashlib.sha256(inventory.read_bytes()).hexdigest(),
                files=1, size_bytes=4, runs={"old": {"files": 1, "bytes": 4}})
    sizes = extension_inventory(inventory, plan)
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    wrong = path.with_name("rollout-3.pt")
    wrong.write_bytes(b"same")
    with pytest.raises(ValueError, match="inventory"):
        stage(tmp_path, {"old": (1, 4)}, archive_name=EXTENSION, inventory=sizes)
    wrong.rename(path)
    files = stage(tmp_path, {"old": (1, 4)}, archive_name=EXTENSION, inventory=sizes)
    assert files == {name: dict(size=4, sha256=hashlib.sha256(b"same").hexdigest())}
    assert (tmp_path / EXTENSION / "closed" / name).samefile(path)
    assert not (tmp_path / NAME).exists()
    inventory.write_text("old/checkpoints/rollout-2.pt 4 1\n")
    with pytest.raises(ValueError, match="scope"):
        extension_inventory(inventory, plan)
    plan["inventory_sha256"] = hashlib.sha256(inventory.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Out-of-scope"):
        extension_inventory(inventory, plan)
