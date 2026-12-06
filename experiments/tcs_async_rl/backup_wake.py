"""Quietly observe one owned Box backup and notify its existing task once.

No scheduler calls, GPU submissions, source deletions or service restarts.
"""

import argparse
import datetime
import fcntl
import json
import subprocess
import time
from pathlib import Path

from experiments.tcs_async_rl.rl_artifacts import _atomic_bytes


def save(path, value):
    _atomic_bytes(path, (json.dumps(value, indent=2) + "\n").encode())


def deliver(directory, status, *, invoke=subprocess.run):
    owner = json.loads((directory / "owning-thread.json").read_text())
    if owner["thread_id"] != owner["session_uuid"] or owner.get("notification_enabled") is not True:
        raise ValueError("Backup notification must target its recorded owning task")
    intent, receipt = directory / "wake-intent.json", directory / "wake-receipt.json"
    if intent.exists():
        return
    message = (
        f"Automatic checkpoint archive notification: {directory.name} is {status}. "
        f"Resume tcs-async-rl-recon from {directory} and its owning-thread.json. "
        "The requested medium/hard run uses original Qwen3.5-4B, group8, raw0–7rewards, "
        "rejects eight exact zeros or at least seven scores>=5, and advances to a fresh problem without retries. "
        "The GPU run was unsubmitted when this backup started. Read current workstream and submission receipts "
        "before taking any action. Preserve the full FOCS/STOC2026training exclusion. "
        "Verify the actual Box byte-readback receipt and archive the backup evidence. "
        "Do not delete AMD checkpoint copies unless the exact user approval is recorded. "
        "Checkpoint136has an existing verified Box copy. This backup covers old easy-overfit-v12iteration64. "
        "Current checkpoint22and all other checkpoint copies are protected. "
        "Read PLAN_MEDIUM_HARD_GROUP8_20261205.md and the current workstream before proceeding. "
        "Do not guess permission or duplicate a submission. The task has authorized quiet owning-thread notifications."
    )
    save(intent, {"thread_id": owner["thread_id"], "status": status, "message": message})
    result = invoke(["codex", "queue", "--thread", owner["thread_id"], "--message", message, "--resume"],
                    capture_output=True, text=True, timeout=30)
    save(receipt, {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr})
    result.check_returncode()


def watch(directory):
    owner = json.loads((directory / "owning-thread.json").read_text())
    with (directory / "backup-observer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            result = subprocess.run(["systemctl", "--user", "show", owner["backup_unit"],
                                     "-p", "ActiveState", "-p", "ExecMainStatus"],
                                    capture_output=True, text=True, check=True)
            unit = dict(line.split("=", 1) for line in result.stdout.splitlines())
            backup = directory / "backup-receipt.json"
            done = json.loads(backup.read_text()) if backup.exists() else {}
            finished = unit["ActiveState"] not in ("active", "activating", "reloading")
            valid = unit.get("ExecMainStatus") == "0" and done.get("readback_verified") is True
            phase = "COMPLETED" if finished and valid else "FAILED" if finished else (
                "readback" if (directory / "readback.log").exists() else "copy")
            save(directory / "backup-observer-heartbeat.json", {
                "observed_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "phase": phase, "unit": unit, "extra_scheduler_queries": 0,
                "gpu_jobs_submitted": 0, "source_deletions": 0,
            })
            if finished:
                deliver(directory, phase)
                return
            time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    watch(parser.parse_args().directory)
