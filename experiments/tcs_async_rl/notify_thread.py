"""Wake this job's owning Codex thread once it starts, or ends before starting.

Opt in with thread-notification-config.json in the existing VM run directory.
The supervisor already owns scheduler polling. This hook adds no GPU job or
scheduler query. A durable intent prevents duplicate messages after a crash.
"""

import datetime
import fcntl
import json
import re
import subprocess

from experiments.tcs_async_rl.rl_artifacts import _atomic_bytes
from experiments.tcs_async_rl.watch_group import ACTIVE


def _write(path, value):
    _atomic_bytes(path, (json.dumps(value, indent=2) + "\n").encode())


def notify(directory, scheduler, *, invoke=subprocess.run):
    config_path = directory / "thread-notification-config.json"
    state = scheduler["state"]
    if not config_path.exists() or state == "UNKNOWN" or (state in ACTIVE and state != "RUNNING"):
        return None
    with (directory / "thread-notification.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt_path = directory / "thread-notification-receipt.json"
        intent_path = directory / "thread-notification-intent.json"
        if receipt_path.exists():
            return json.loads(receipt_path.read_text())
        if intent_path.exists():
            # The CLI may have queued a message before interruption. Reconcile
            # its queue ID manually rather than submitting a duplicate.
            return {"status": "delivery_uncertain", "intent": str(intent_path)}
        config = json.loads(config_path.read_text())
        submission = json.loads((directory / "submission.json").read_text())
        if (config["job_id"] != submission["job_id"]
                or config["thread_id"] != submission["session_uuid"]
                or config["session_uuid"] != submission["session_uuid"]):
            raise ValueError("Notification must target this job's recorded owning thread")
        message = (
            f"Automatic job notification: AMD job {submission['job_id']} is {state}. "
            f"Resume the approved experiment from {directory}/submission.json and "
            "the tcs-async-rl-recon workstream. "
            "The deterministic supervisor remains responsible for monitoring and saving. "
            "Do not submit a duplicate job. Follow the frozen run configuration. "
            "For running training, audit startup, first optimizer update, real grades, "
            "memory, weight publication and W&B. For a zero-update screen, verify "
            "the pinned answers, source weights and zero optimizer updates. If terminal, "
            "diagnose and finish checkpoint, archive and W&B verification. "
            "The user authorized this wake-up hook and quiet waiting while queued."
        )
        intent = {"at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                  "job_id": submission["job_id"], "thread_id": config["thread_id"],
                  "scheduler": scheduler, "message": message}
        _write(intent_path, intent)
        try:
            result = invoke(
                ["codex", "queue", "--thread", config["thread_id"], "--message", message, "--resume"],
                capture_output=True, text=True, timeout=30, check=False,
            )
        except (OSError, subprocess.SubprocessError) as error:
            receipt = {**intent, "status": "delivery_uncertain", "error_type": type(error).__name__}
        else:
            match = re.search(r"Queued message ([\w-]+) for thread ([\w-]+)\.", result.stdout)
            accepted = (result.returncode == 0 and match is not None
                        and match[2] == config["thread_id"])
            receipt = {**intent, "status": "queued" if accepted else "delivery_uncertain",
                       "queue_id": match[1] if accepted else None, "returncode": result.returncode,
                       "stdout": result.stdout, "stderr": result.stderr}
            if accepted and result.stderr.strip():
                receipt["status"] = "queued_with_resume_warning"
        _write(receipt_path, receipt)
        return receipt
