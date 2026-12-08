"""Exercise exact old-copy removal and refusal before deletion on corruption."""

import hashlib
import json

import pytest

from experiments.tcs_async_rl.approved_checkpoint_cleanup import execute


def fixture(tmp_path):
    runs = tmp_path / "runs"
    operation = tmp_path / "operation"
    operation.mkdir()
    items = []
    total = 0
    for iteration, name in [(136, "easy-medium-236-v2"), (64, "easy-overfit-v12"), (22, "easy-medium-group8-v3")]:
        root = runs / name / "checkpoints"
        target = root / f"iter_{iteration:07d}"
        target.mkdir(parents=True)
        for name in [".metadata", "__0_0.distcp", "__1_0.distcp", "metadata.json"]:
            (target / name).write_bytes(f"{iteration}:{name}".encode())
        (root / "latest_checkpointed_iteration.txt").write_text(str(iteration))
        (root / "preserve.txt").write_text("rollout state fixture")
        if iteration == 22:
            continue
        files = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        sizes = {k: {"Size": len(v)} for k, v in files.items()}
        box = {"source": str(root), "destination": "fixture:box", "readback_verified": True,
               "verified_files": len(files), "verified_bytes": sum(len(v) for v in files.values()),
               "files": sizes, "remote_file_hashes_and_ids": [
                   {"Path": k, "Size": len(v), "Hashes": {"sha1": hashlib.sha1(v).hexdigest()}} for k, v in files.items()]}
        box_data = json.dumps(box).encode()
        (operation / f"box-{iteration}.json").write_bytes(box_data)
        approval = {"checkpoint_root": str(root), "iteration": iteration, "session_uuid": "owner",
                    "delete_after_verified_backup": True, "user_quote": "Cool do it then",
                    "backup_receipt_sha256": hashlib.sha256(box_data).hexdigest(),
                    "gcs_generation_pinned_receipt": f"fixture:gcs#{iteration}",
                    "files": [k for k in files if k.startswith(target.name + "/")]}
        (operation / f"approval-{iteration}.json").write_text(json.dumps(approval))
        gcs = {"restore_verified": True, "item": {"source": str(root)},
               "receipt": approval["gcs_generation_pinned_receipt"],
               "files": {k: {"size": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k, v in files.items()}}
        (operation / f"gcs-{iteration}.json").write_text(json.dumps(gcs))
        items.append({"approval_file": f"approval-{iteration}.json", "box_receipt_file": f"box-{iteration}.json",
                      "gcs_verified_file": f"gcs-{iteration}.json"})
        total += sum(len(files[k]) for k in approval["files"])
    plan = {"session_uuid": "owner", "items": items, "protected_iteration": 22,
            "protected_checkpoint_root": str(runs / "easy-medium-group8-v3/checkpoints"), "approved_removed_bytes": total}
    (operation / "execution-plan.json").write_text(json.dumps(plan))
    return operation, runs


def test_removes_only_the_eight_approved_files(tmp_path):
    operation, runs = fixture(tmp_path)
    result = execute(operation)
    assert result["protected22_stat_inventory_unchanged"]
    for name, iteration in [("easy-medium-236-v2", 136), ("easy-overfit-v12", 64)]:
        root = runs / name / "checkpoints"
        assert not (root / f"iter_{iteration:07d}").exists()
        assert (root / "preserve.txt").read_text() == "rollout state fixture"
        assert (root / "latest_checkpointed_iteration.txt").read_text() == str(iteration)
    assert (runs / "easy-medium-group8-v3/checkpoints/iter_0000022/__0_0.distcp").exists()


def test_corrupt_second_copy_prevents_either_deletion(tmp_path):
    operation, runs = fixture(tmp_path)
    (runs / "easy-overfit-v12/checkpoints/iter_0000064/__0_0.distcp").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        execute(operation)
    assert (runs / "easy-medium-236-v2/checkpoints/iter_0000136").is_dir()
    assert (runs / "easy-overfit-v12/checkpoints/iter_0000064").is_dir()
