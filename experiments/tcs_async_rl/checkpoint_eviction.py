"""Remove one unchanged iteration only under an exact recorded user exception."""

import argparse
import datetime
import json
import shutil
from pathlib import Path

from experiments.tcs_async_rl.checkpoint_backup import manifest
from experiments.tcs_async_rl.rl_artifacts import file_sha256


def evict(approval, expected, output, session_uuid):
    root = Path(approval["checkpoint_root"])
    iteration = approval["iteration"]
    if type(iteration) is not int or iteration < 0 or approval["session_uuid"] != session_uuid or approval["delete_without_backup"] is not True or not approval["user_quote"] or root.resolve() != root:
        raise ValueError("Expected the exact recorded local-deletion exception")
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
    output.mkdir(parents=True, exist_ok=True)
    intent = {"approval": approval, "removed_files": removed, "preserved_files": len(kept)}
    (output / "eviction-intent.json").write_text(json.dumps(intent, indent=2) + "\n")
    free_before = shutil.disk_usage(root).free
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
        "remote_weight_backup_exists": False,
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
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session-uuid", required=True)
    cli = parser.parse_args()
    result = evict(json.loads(cli.approval.read_text()), json.loads(cli.manifest.read_text()), cli.output, cli.session_uuid)
    print(json.dumps(result), flush=True)
