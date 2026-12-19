"""Wake the existing task once its first optimizer update is published.

Uses the supervisor heartbeat and synchronized events. Adds no scheduler query,
GPU job, service restart, or experiment change. Regular two-hour reviews remain
separately scheduled; this is a one-time startup milestone.
"""

import argparse
import datetime
import fcntl
import json
import subprocess
import time
from pathlib import Path

from experiments.tcs_async_rl.auto_rl import save
from experiments.tcs_async_rl.watch_group import ACTIVE


def ready(directory):
    path = directory / "handoff-state.json"
    if not path.exists():
        return False
    state = json.loads(path.read_text())
    if state.get("training", {}).get("nonfinite_steps"):
        return True
    if state.get("training", {}).get("valid_updates", 0) < 1:
        return False
    events = directory / "events/main.jsonl"
    if not events.exists():
        return False
    config = directory / "approved-config.json"
    initial = 0
    if config.exists():
        from experiments.tcs_async_rl.rl_smoke import initial_optimizer_updates

        initial = initial_optimizer_updates(json.loads(config.read_text()))
    for line in events.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("type") == "inference_engine_weight_checksum" and row.get("rollout_id", -1) >= initial:
            return True
    return False


def deliver(directory, *, invoke=subprocess.run):
    receipt = json.loads((directory / "submission.json").read_text())
    owner = json.loads((directory / "thread-notification-config.json").read_text())
    if (owner["thread_id"] != receipt["session_uuid"] or owner["session_uuid"] != receipt["session_uuid"]
            or owner["job_id"] != receipt["job_id"]):
        raise ValueError("First-update notification must target this job's recorded owner")
    intent = directory / "first-update-wake-intent.json"
    if intent.exists():
        return
    message = (
        f"Automatic first-optimizer milestone for AMD job {receipt['job_id']}. "
        f"Resume tcs-async-rl-recon from {directory}/submission.json. "
        "The existing supervisor reports an optimizer publication or a nonfinite-step flag. "
        "Verify the actual native step, all loss/entropy/reference-divergence/mismatch/ESS/clipping/gradient/lr/accumulation/direction metrics, "
        "three-engine changed-weight publications, real group8scores and filter outcomes, GCS raw-before-grade receipts, "
        "memory, services and W&B rows/axes. Diagnose problems under the approved repair scope. "
        "This is a one-time startup audit. Preserve the separately armed two-hour review timer and its full cutoff. "
        "Do not submit a duplicate job, restart healthy services, or launch an unselected evaluation. "
        "The user authorized quiet owning-thread run notifications and supervision."
    )
    save(intent, {"thread_id": owner["thread_id"], "job_id": receipt["job_id"], "message": message})
    result = invoke(["codex", "queue", "--thread", owner["thread_id"], "--message", message, "--resume"],
                    capture_output=True, text=True, timeout=30)
    save(directory / "first-update-wake-receipt.json", {"returncode": result.returncode,
                                                       "stdout": result.stdout, "stderr": result.stderr})
    result.check_returncode()


def watch(directory):
    with (directory / "first-update-wake.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            path = directory / "handoff-state.json"
            state = json.loads(path.read_text()) if path.exists() else {}
            terminal = state.get("scheduler", {}).get("state") not in ACTIVE | {None, "UNKNOWN"}
            save(directory / "first-update-wake-heartbeat.json", {
                "observed_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "job_id": state.get("job_id"), "training": state.get("training", {}),
                "scheduler_queries": 0, "gpu_jobs_submitted": 0})
            if terminal:
                return
            if ready(directory):
                deliver(directory)
                return
            time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    watch(parser.parse_args().directory)
