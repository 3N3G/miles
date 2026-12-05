"""Deliver one authorized two-hour review using existing evaluation heartbeats."""

import argparse
import datetime
import fcntl
import json
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.auto_rl import save


def wake(review_file):
    config = json.loads(review_file.read_text())
    intent = review_file.with_name(config["unit"] + "-intent.json")
    receipt = review_file.with_name(config["unit"] + "-receipt.json")
    with review_file.with_name("scheduled-review-wake.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if intent.exists():
            return
        active = []
        for value in config["arms"]:
            root = Path(value["directory"])
            submission = json.loads((root / "submission.json").read_text())
            heartbeat = json.loads((root / "screen-monitor-heartbeat.json").read_text())
            if (submission["job_id"] != value["job_id"] or heartbeat["job_id"] != value["job_id"]
                    or submission["session_uuid"] != config["session_uuid"]
                    or config["thread_id"] != config["session_uuid"]):
                raise ValueError("Review must target these two owned evaluations and their existing thread")
            if heartbeat["scheduler"]["state"] == "RUNNING":
                active.append(value["job_id"])
        if not active:
            save(receipt, {"at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                           "status": "skipped_no_running_evaluation", "extra_scheduler_queries": 0})
            return
        message = (
            "Scheduled two-hour held-out evaluation review, authorized by the user. "
            f"Resume tcs-async-rl-recon and {review_file}. "
            "The original4B evaluation is job593972 and checkpoint22 evaluation is job593973. "
            "Do not submit duplicate jobs or restart healthy services. The deterministic supervisors "
            "own continuous monitoring and saving. Review every new answer/grade since the saved cutoff, "
            "question coverage, caps/lengths, real proof examples and provider decisions, source weights, "
            "three-engine publications, zero new optimizer updates, GPU memory, scorer/tunnel/monitor "
            "health, disk space and archive progress. Both arms have120questions and960answers. "
            "Keep the frozen Luna/high v5 recipe and preserve the reference-control warning. "
            "If either is RUNNING, arm one new paired review for two hours later and verify its timer. "
            "If both are terminal, finish actual zero-update acceptance, immutable archives and the "
            "frozen paired paper-cluster comparison plus separate W&B evaluation publication. "
            "The old12-question comparator is not valid for this test. The new hard-inclusive RL run "
            "is deferred by the user. Do not start training."
        )
        save(intent, {"at_utc": datetime.datetime.now(datetime.UTC).isoformat(), "message": message,
                      "thread_id": config["thread_id"], "running_jobs": active})
        result = subprocess.run(["codex", "queue", "--thread", config["thread_id"],
                                 "--message", message, "--resume"], capture_output=True, text=True, timeout=30)
        save(receipt, {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
                       "running_jobs": active, "extra_scheduler_queries": 0})
        result.check_returncode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-file", type=Path, required=True)
    wake(parser.parse_args().review_file)
