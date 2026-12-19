"""Wake the strategy run's owner if local supervision or optimizer progress stalls.

Read the existing monitors' local files. Never query Slurm, control a job,
change a receipt or retry a delivery of uncertain status.
"""

import argparse
import datetime
import fcntl
import json
import shutil
import subprocess
import time
from pathlib import Path

from experiments.tcs_async_rl.auto_rl import save
from experiments.tcs_async_rl.watch_group import ACTIVE


def read(path):
    return json.loads(path.read_text())


def owner(directory):
    receipt = read(directory / "submission.json")
    config = read(directory / "thread-notification-config.json")
    budget = read(directory / "conditional-budget.json")
    if not (
        config["kind"] == "strategy_resume" and budget["repair_authorized"] is True
        and budget["run"] == directory.name and receipt["job_id"] == config["job_id"] == budget["job_id"]
        and receipt["session_uuid"] == config["thread_id"] == config["session_uuid"] == budget["session_uuid"]
    ):
        raise ValueError("Health observer requires the exact owned strategy repair")
    return receipt["job_id"], config["thread_id"]


def inspect(directory, job, *, now, last, free):
    state = read(directory / "handoff-state.json")
    if job != state["job_id"]:
        raise ValueError("Supervisor job changed")
    if state.get("phase") == "finished":
        return None
    phase = state["scheduler"]["state"]
    if phase not in ACTIVE | {"UNKNOWN"}:
        return None
    count = state["training"]["valid_updates"]
    since = last.get("since", now)
    if phase != last.get("phase") or count != last.get("updates"):
        since = now
    issues = []
    if free < 2 * 2**30:
        issues.append("under 2 GiB free on the VM")
    for path in ("handoff-state.json", "resource-guard-state.json", "reward-tunnel-state.json"):
        heartbeat = directory / path
        if not heartbeat.exists() or now - heartbeat.stat().st_mtime > 600:
            issues.append("missing or stale " + path)
    if phase == "RUNNING":
        if now - since > 3600:
            issues.append("no new optimizer update for one hour")
        if not (directory / "first-update-wake-receipt.json").exists():
            observer = directory / "first-update-wake-heartbeat.json"
            if not observer.exists() or now - observer.stat().st_mtime > 600:
                issues.append("first-update observer missing or stale")
        if now - since > 300 and not (directory / "thread-notification-receipt.json").exists():
            issues.append("missing allocation wake receipt")
        if (directory / "thread-notification-error.json").exists():
            issues.append("allocation wake error")
    return dict(job_id=job, phase=phase, updates=count, since=since, checked=now, issues=issues, free=free)


def watch(directory, output):
    job, thread = owner(directory)
    path = output / "health.json"
    with (output / "health.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        last = read(path) if path.exists() else {}
        while True:
            now = datetime.datetime.now(datetime.UTC).timestamp()
            row = inspect(directory, job, now=now, last=last, free=shutil.disk_usage(directory).free)
            if row is None:
                return
            new = sorted(set(row["issues"]) - set(last.get("issues", [])))
            save(path, row)
            if new:
                message = (
                    f"AMD strategy health alert for job {job}. " + ", ".join(new) + ". "
                    f"Resume tcs-async-rl-recon from {directory}/submission.json and conditional-budget.json. "
                    "Check current state and repair monitoring or training under the supervised repair amendment. "
                    "Preserve healthy services, all checkpoints, one job at a time, two-hour reviews and 24 total "
                    "training hours subject to the plateau check. No new evaluation. The user authorized this alert."
                )
                event = output / f"health-{int(now)}"
                save(event.with_suffix(".intent.json"), dict(thread=thread, message=message, state=row))
                result = subprocess.run(["codex", "queue", "--thread", thread, "--message", message, "--resume"],
                                        capture_output=True, text=True, timeout=30)
                save(event.with_suffix(".receipt.json"), dict(returncode=result.returncode, stdout=result.stdout))
                result.check_returncode()
            last = row
            time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    cli = parser.parse_args()
    watch(cli.directory, cli.output)
