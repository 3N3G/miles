"""Evict only checksum-verified VM duplicates after the matched study is complete."""

import argparse
import datetime
import fcntl
import json
import shutil
from pathlib import Path

from experiments.tcs_async_rl.rl_archive import verify_uploaded
from experiments.tcs_async_rl.rl_artifacts import file_sha256


def main(*, evict=False):
    base = Path("/home/ubuntu/.cache/miles/tcs-async-rl/runs")
    runs = ("easy-medium-group8-after-v1", "easy-medium-group8-before-v2", "easy-medium-group8-v3")
    report = {"at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
              "reason": "Completed matched comparison is archived. Restore the VM startup reserve before held-out evaluation.",
              "free_before": shutil.disk_usage(base).free, "eviction_requested": evict, "runs": []}
    for name in runs:
        root = base / name
        publication = json.loads((root / "archive-publication.json").read_text())
        if publication.get("verified") is not True:
            raise ValueError("Completed run has no verified immutable archive")
        lock_name = "supervisor.lock" if name.endswith("-v3") else "screen-monitor.lock"
        with (root / lock_name).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = json.loads((root / "artifact-verification-request.json").read_text())
            selected = {}
            for path in root.rglob("*"):
                if not path.is_file() or path.is_symlink():
                    continue
                relative = str(path.relative_to(root))
                provider = relative.startswith("judging/") and path.name.startswith("online-") and "-order" in path.name
                trace = relative.startswith("rollout_data/") and path.name.endswith((".generated.json.gz", ".jsonl.gz"))
                if not (provider or trace):
                    continue
                entry = manifest.get(relative)
                if not entry or path.stat().st_size != entry["bytes"] or file_sha256(path) != entry["sha256"]:
                    raise ValueError("Cache copy is not pinned by the completed archive")
                selected[relative] = entry
            receipt = {"run": name, "immutable_archive": publication["commit_url"], "entries": selected}
            (root / "cold-cache-eviction-plan-20261205.json").write_text(json.dumps(receipt, indent=2) + "\n")
            verify_uploaded(root, publication["commit_url"], selected)
            if evict:
                for relative, entry in selected.items():
                    path = root / relative
                    if file_sha256(path) != entry["sha256"]:
                        raise ValueError("A verified cache changed before eviction")
                    path.unlink()
            report["runs"].append({"run": name, "immutable_archive": publication["commit_url"],
                                   "verified_files": len(selected),
                                   "verified_bytes": sum(entry["bytes"] for entry in selected.values()),
                                   "reclaimed_bytes": sum(entry["bytes"] for entry in selected.values()) if evict else 0,
                                   "plan": str(root / "cold-cache-eviction-plan-20261205.json")})
    report["free_after"] = shutil.disk_usage(base).free
    output = Path(__file__).with_name("group8_verified_cache_" + ("eviction" if evict else "plan") + "_20261205.json")
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evict-verified", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    cli = parser.parse_args()
    if cli.evict_verified and cli.verify_only:
        parser.error("Choose verification or approved eviction, not both")
    main(evict=cli.evict_verified)
