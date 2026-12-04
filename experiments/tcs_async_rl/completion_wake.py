"""Wake the owning task at screen termination using its existing monitor heartbeat.

This adds no scheduler polling and never changes a GPU job or healthy service.
"""

import argparse
import datetime
import fcntl
import json
import time
from pathlib import Path

from experiments.tcs_async_rl.auto_rl import save
from experiments.tcs_async_rl.notify_thread import notify


def watch(directory):
    submission = json.loads((directory / "submission.json").read_text())
    with (directory / "completion-wake.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            path = directory / "screen-monitor-heartbeat.json"
            heartbeat = json.loads(path.read_text()) if path.exists() else None
            if heartbeat is not None:
                if heartbeat["job_id"] != submission["job_id"]:
                    raise ValueError("Completion observer does not match the owned screen")
                receipt = notify(directory, heartbeat["scheduler"], event="completion")
                save(directory / "completion-wake-heartbeat.json", {
                    "observed_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                    "job_id": submission["job_id"],
                    "screen_monitor_observed_at_utc": heartbeat["observed_at_utc"],
                    "screen_scheduler_state": heartbeat["scheduler"]["state"],
                    "notification_status": receipt["status"] if receipt else "waiting",
                    "extra_scheduler_queries": 0,
                })
                if receipt is not None:
                    return
            time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    watch(args.directory)
