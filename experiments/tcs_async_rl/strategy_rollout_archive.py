"""Stage only the four approved closed rollout sets and check a complete Flame restore.

The CPU stage uses hard links. Neither stage removes any source or checkpoint.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from experiments.tcs_async_rl.gcs_checkpoint_backup import archive_one, save
from experiments.tcs_async_rl.watch_group import ACTIVE, remote_state

NAME = "strategy-rollouts-20261213-v1"
AMD = Path("/work1/aviralkumar/geney/tcs-async-rl/runs")
VM = Path.home() / ".cache/miles/tcs-async-rl/runs" / NAME
# Count and byte size before hashing. Refuse another version of the data.
RUNS = {
    "easy-medium-236-v1": (38, 7524882856),
    "easy-medium-236-v2": (24, 5093648673),
    "cap-penalty-236-v1": (28, 5443238583),
    "easy-medium-group8-v3": (46, 8381193795),
}


def stage(base, expected):
    view = base / NAME / "closed"
    files = {}
    for run, totals in expected.items():
        folder = base / run / "rollout_data"
        if folder.resolve(strict=True) != folder:
            raise ValueError("Indirect rollout root")
        paths = sorted(path for path in folder.iterdir() if re.fullmatch(r"rollout-\d+\.(pt|jsonl\.gz)", path.name))
        if any(not p.is_file() or p.is_symlink() or p.stat().st_uid != os.getuid() for p in paths):
            raise ValueError("Foreign or indirect source")
        if (len(paths), sum(p.stat().st_size for p in paths)) != totals:
            raise ValueError(f"Inventory drift in {run}")
        for path in paths:
            relative = str(path.relative_to(base))
            before = path.stat()
            with path.open("rb") as source:
                sha = hashlib.file_digest(source, "sha256").hexdigest()
            dest = view / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                os.link(path, dest)
            if dest.is_symlink() or not dest.samefile(path) or before.st_mtime_ns != path.stat().st_mtime_ns:
                raise ValueError("Changed source or staging target")
            files[relative] = {"size": before.st_size, "sha256": sha}
    if any(p.is_symlink() for p in view.rglob("*")) or set(files) != {
        str(p.relative_to(view)) for p in view.rglob("*") if p.is_file()
    }:
        raise ValueError("Unexpected files in archive view")
    save(view.parent / "source.json", files)
    return files


def verify(files, restored):
    if not restored.get("restore_verified") or files != restored["files"]:
        raise ValueError("Restored rollout inventory or SHA256 differs from source")
    return {
        "receipt": restored["receipt"],
        "bytes": sum(f["size"] for f in files.values()),
        "count": len(files),
        "all_sha256_match": True,
        "source_deletions": 0,
    }


def archive(submission):
    job = submission["job_id"]
    for _attempt in range(240):
        state = remote_state(job)
        save(VM / "heartbeat.json", state)
        if state["state"] not in ACTIVE | {"UNKNOWN"}:
            break
        time.sleep(30)
    if state["state"] != "COMPLETED" or state["exit_code"] != "0:0":
        raise RuntimeError("Source hashing did not complete")
    files = json.loads(
        subprocess.check_output(["ssh", "amd", "cat", str(AMD / NAME / "source.json")], text=True, timeout=60)
    )
    if len(files) != 136 or sum(f["size"] for f in files.values()) != 26442963907:
        raise ValueError("Wrong original inventory")
    save(VM / "source.json", files)
    item = {
        "id": "rollouts",
        "run": NAME,
        "stage": "graded",
        "source": str(AMD / NAME / "closed"),
        "host": "amd",
        "expected_files": {name: f["size"] for name, f in files.items()},
    }
    restored = archive_one(item, VM)
    return verify(files, restored)


def worker():
    from experiments.tcs_async_rl.heldout_submit import SESSION

    submission = json.loads((VM / "submission.json").read_text())
    if submission["session_uuid"] != SESSION or submission["remote_directory"] != str(AMD / NAME):
        raise ValueError("Unexpected job owner or path")
    with (VM / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((VM / file).exists() for file in ("completion.json", "rollouts.publication.json", "wake-intent.json")):
            raise ValueError("Existing publication or completion. Reconcile before retry.")
        try:
            report = {"status": "COMPLETED", **archive(submission)}
        except Exception as error:
            report = {"status": "FAILED", "error_type": type(error).__name__, "source_deletions": 0}
        save(VM / "completion.json", report)
        message = (
            f"Automatic strategy storage notification. {NAME} {report['status']}. "
            f"Resume tcs-async-rl-recon from {VM}/submission.json and completion.json. "
            "Verify and register the CPU job, pinned Flame receipt and full SHA256 readback. "
            "Preserve all checkpoints. Do not evict original rollouts while judge access is blocked. "
            "Check current workstream and receipts. At staging the Luna reference control returned 429 account_limit. "
            "Do not submit any GPU job before the approved controls pass. No duplicate services or training. "
            "User authorized quiet owning-thread archive notifications."
        )
        save(VM / "wake-intent.json", {"thread_id": SESSION, "message": message})
        result = subprocess.run(
            ["codex", "queue", "--thread", SESSION, "--message", message, "--resume"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        save(
            VM / "wake-receipt.json",
            {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr},
        )
        result.check_returncode()
        if report["status"] != "COMPLETED":
            raise RuntimeError("Archive needs inspection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "worker"))
    if parser.parse_args().action == "stage":
        if not os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Stage only in a CPU allocation")
        stage(AMD, RUNS)
    else:
        worker()
