"""Execute the two December 8 cleanup approvals inside a CPU allocation.

Fresh source SHA-256 values must match the fully restored GCS archive before
the existing eviction helper checks the Box backup and removes either copy.
"""

import argparse
import datetime
import fcntl
import json
import shutil
from pathlib import Path

from experiments.tcs_async_rl.checkpoint_backup import manifest
from experiments.tcs_async_rl.checkpoint_eviction import evict
from experiments.tcs_async_rl.gcs_checkpoint_backup import save


def protected_inventory(root):
    if root.is_symlink() or int((root / "latest_checkpointed_iteration.txt").read_text()) != 22:
        raise ValueError("Protected checkpoint must still be iteration22")
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Protected tree contains a symlink")
        if path.is_file():
            stat = path.stat()
            result[str(path.relative_to(root))] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                                                  "inode": stat.st_ino}
    if "iter_0000022/.metadata" not in result:
        raise ValueError("Protected checkpoint22is incomplete")
    return result


def preflight(directory, plan):
    protected = Path(plan["protected_checkpoint_root"])
    runs = protected.parent.parent
    allowed = {136: runs / "easy-medium-236-v2/checkpoints", 64: runs / "easy-overfit-v12/checkpoints"}
    if len(plan["items"]) != 2 or plan["protected_iteration"] != 22:
        raise ValueError("Expected exactly the approved two-copy cleanup")
    checked = []
    for item in plan["items"]:
        approval = json.loads((directory / item["approval_file"]).read_text())
        iteration = approval["iteration"]
        if (iteration not in allowed or Path(approval["checkpoint_root"]) != allowed[iteration]
                or approval["session_uuid"] != plan["session_uuid"]):
            raise ValueError("Target differs from the exact human-approved scope")
        gcs = json.loads((directory / item["gcs_verified_file"]).read_text())
        if (gcs.get("restore_verified") is not True or gcs["item"]["source"] != approval["checkpoint_root"]
                or gcs["receipt"] != approval["gcs_generation_pinned_receipt"]):
            raise ValueError("GCS restore receipt does not match the approved source")
        print(json.dumps({"phase": "source_sha256", "iteration": iteration}), flush=True)
        tracked, current = manifest(allowed[iteration])
        expected = {name: {"bytes": row["size"], "sha256": row["sha256"]} for name, row in gcs["files"].items()}
        if tracked != iteration or current != expected:
            raise ValueError("Fresh source SHA-256 values differ from the restored GCS copy")
        checked.append((item, approval, current))
    if {approval["iteration"] for _, approval, _ in checked} != {136, 64}:
        raise ValueError("Repeated target in cleanup plan")
    return protected, checked


def execute(directory):
    plan = json.loads((directory / "execution-plan.json").read_text())
    output = directory / "results"
    output.mkdir(exist_ok=False)
    before = protected_inventory(Path(plan["protected_checkpoint_root"]))
    save(output / "protected22-before.json", before)
    # Check both complete GCS source inventories before deleting either copy.
    protected, checked = preflight(directory, plan)
    free_before = shutil.disk_usage(protected).free
    receipts = []
    for item, approval, current in checked:
        print(json.dumps({"phase": "box_rehash_and_scoped_eviction", "iteration": approval["iteration"]}), flush=True)
        child = output / str(approval["iteration"])
        child.mkdir()
        save(child / "source-manifest.json", current)
        receipt = evict(approval, current, child, plan["session_uuid"],
                        backup_receipt=directory / item["box_receipt_file"])
        receipts.append(receipt)
        after = protected_inventory(protected)
        if after != before:
            raise RuntimeError("Protected checkpoint22changed during cleanup")
        save(output / "protected22-after.json", after)
    removed = sum(row["removed_bytes"] for row in receipts)
    if removed != plan["approved_removed_bytes"]:
        raise RuntimeError("Removed-byte total differs from the exact approval")
    result = {"at_utc": datetime.datetime.now(datetime.UTC).isoformat(), "removed_bytes": removed,
              "receipts": receipts, "protected22_stat_inventory_unchanged": True,
              "protected22_files": len(before), "all_source_sha256_match_restored_gcs": True,
              "free_bytes_before": free_before, "free_bytes_after": shutil.disk_usage(protected).free,
              "new_gpu_submissions": 0}
    save(output / "cleanup-receipt.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    with (directory / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(execute(directory)), flush=True)
