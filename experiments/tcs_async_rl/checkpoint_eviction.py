"""Remove one unchanged iteration only under an exact recorded user exception."""

import argparse
import datetime
import hashlib
import json
import re
import shutil
from pathlib import Path

from experiments.tcs_async_rl.checkpoint_backup import manifest
from experiments.tcs_async_rl.rl_artifacts import file_sha256


def verify_flame_backup(root, expected, approval, receipt_path):
    """Match the entire freshly hashed source to the original generation-pinned restore."""
    if receipt_path is None or file_sha256(receipt_path) != approval["backup_receipt_sha256"]:
        raise ValueError("Flame receipt digest changed")
    backup = json.loads(receipt_path.read_text())
    generation = approval["generation_metadata"]
    name = f"research-artifacts/miles/{root.parent.name}/weights/{backup['tar_sha256']}.tar"
    uri = f"gs://cmu-gpucloud-geney/{name}#{generation['generation']}"
    files = {k: {"size": v["bytes"], "sha256": v["sha256"]} for k, v in expected.items()}
    if (
        not re.fullmatch("[1-9][0-9]*", generation["generation"])
        or not re.fullmatch("[0-9a-f]{64}", backup["tar_sha256"])
        or generation["name"] != name
        or int(generation["size"]) != backup["tar_bytes"]
        or uri != approval["backup_uri"] or uri != backup["receipt"]
        or backup["item"]["source"] != str(root)
        or backup["item"]["run"] != root.parent.name or backup["item"]["stage"] != "weights"
        or backup["restore_verified"] is not True
        or backup["restored_file_count"] != len(files)
        or backup["restored_file_bytes"] != sum(v["size"] for v in files.values())
        or backup["files"] != files
        or approval["files"] != {k: files[k] for k in approval["files"]}
    ):
        raise ValueError("Flame restore differs from the approved checkpoint")
    return {"destination": uri, "verified_files": len(files), "verified_bytes": backup["restored_file_bytes"]}


def verify_box_backup(root, expected, approval, receipt_path):
    """Rehash the source against the separately read-back, pinned Box receipt."""
    if receipt_path is None or file_sha256(receipt_path) != approval["backup_receipt_sha256"]:
        raise ValueError("Box backup receipt does not match the approved digest")
    backup = json.loads(receipt_path.read_text())
    rows = backup["remote_file_hashes_and_ids"]
    indexed = {row["Path"]: row for row in rows}
    if (
        backup["source"] != str(root)
        or backup["readback_verified"] is not True
        or backup["verified_files"] != len(expected)
        or backup["verified_bytes"] != sum(item["bytes"] for item in expected.values())
        or len(rows) != len(indexed)
        or set(indexed) != set(expected)
        or set(backup["files"]) != set(expected)
    ):
        raise ValueError("Box backup does not cover the exact current source inventory")
    for name, item in expected.items():
        row = indexed[name]
        if row["Size"] != item["bytes"] or backup["files"][name]["Size"] != item["bytes"]:
            raise ValueError("Box backup file size differs from the source")
        with (root / name).open("rb") as source:
            digest = hashlib.file_digest(source, "sha1").hexdigest()
        if digest != row["Hashes"]["sha1"]:
            raise ValueError("Box backup SHA1 differs from the current source")
    return {"destination": backup["destination"], "receipt_sha256": file_sha256(receipt_path),
            "verified_files": len(expected), "verified_bytes": backup["verified_bytes"]}


def evict(approval, expected, output, session_uuid, *, backup_receipt=None):
    root = Path(approval["checkpoint_root"])
    iteration = approval["iteration"]
    backed_up = approval.get("delete_after_verified_backup") is True
    if type(iteration) is not int or iteration < 0 or approval["session_uuid"] != session_uuid or (approval.get("delete_without_backup") is not True and not backed_up) or not approval["user_quote"] or root.resolve() != root:
        raise ValueError("Expected the exact recorded local-deletion exception")
    flame = approval.get("backup_kind") == "flame_gcs"
    if flame and not backed_up:
        raise ValueError("Flame eviction requires verified backup approval")
    initial_stats = {root / name: (root / name).lstat() for name in expected} if flame else {}
    tracked, current = manifest(root)
    if tracked != iteration or current != expected:
        raise ValueError("Checkpoint contents or tracker changed since review")
    target = root / f"iter_{iteration:07d}"
    if output.resolve() == target or target in output.resolve().parents:
        raise ValueError("Eviction evidence must stay outside the removed directory")
    removed = {name: item for name, item in expected.items() if name.startswith(target.name + "/")}
    kept = {name: item for name, item in expected.items() if name not in removed}
    if not removed:
        raise ValueError("Expected a nonempty, exactly scoped checkpoint")
    backup = None
    if backed_up:
        if set(approval["files"]) != set(removed) or {str(p.relative_to(root)) for p in target.rglob("*")} != set(removed):
            raise ValueError("Deletion must contain exactly the approved files")
        verify = verify_flame_backup if flame else verify_box_backup
        backup = verify(root, expected, approval, backup_receipt)
    output.mkdir(parents=True, exist_ok=True)
    intent = {"approval": approval, "removed_files": removed, "preserved_files": len(kept), "backup_verification": backup}
    (output / "eviction-intent.json").write_text(json.dumps(intent, indent=2) + "\n")
    free_before = shutil.disk_usage(root).free
    if flame:
        for path, original in initial_stats.items():
            now = path.lstat()
            if (original.st_ino, original.st_ctime_ns) != (now.st_ino, now.st_ctime_ns) or path.resolve() != path:
                raise ValueError("Source changed during verification")
        for name in removed:
            (root / name).unlink()
        target.rmdir()
    else:
        shutil.rmtree(target)
    for name, item in kept.items():
        path = root / name
        if path.stat().st_size != item["bytes"] or file_sha256(path) != item["sha256"]:
            raise RuntimeError("A protected file changed during the scoped eviction")
    receipt = {
        **intent,
        "at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "removed_directory": str(target),
        "removed_bytes": sum(item["bytes"] for item in removed.values()),
        "protected_files_verified": True,
        "remote_weight_backup_exists": backup is not None,
        "free_bytes_before": free_before,
        "free_bytes_after": shutil.disk_usage(root).free,
    }
    text = json.dumps(receipt, indent=2) + "\n"
    (output / "eviction-receipt.json").write_text(text)
    (root / f"evicted-{target.name}.json").write_text(text)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session-uuid", required=True)
    parser.add_argument("--backup-receipt", type=Path)
    cli = parser.parse_args()
    approval = json.loads(cli.approval.read_text())
    if cli.manifest is not None:
        expected = json.loads(cli.manifest.read_text())
    elif cli.backup_receipt is not None and approval.get("delete_after_verified_backup") is True:
        _, expected = manifest(Path(approval["checkpoint_root"]))
        cli.output.mkdir(parents=True, exist_ok=True)
        (cli.output / "source-manifest.json").write_text(json.dumps(expected, indent=2) + "\n")
    else:
        parser.error("An explicit manifest is required without a verified backup")
    result = evict(approval, expected, cli.output, cli.session_uuid,
                   backup_receipt=cli.backup_receipt)
    print(json.dumps(result), flush=True)
