"""One scheduled fallback review, silent if the screen already terminated."""

import datetime
import json
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.auto_rl import save
from experiments.tcs_async_rl.watch_group import ACTIVE


def main():
    directory = Path("/home/ubuntu/.cache/miles/tcs-async-rl/runs/easy-medium-group8-after-v1")
    submission = json.loads((directory / "submission.json").read_text())
    assert submission["job_id"] == "592549"
    assert submission["session_uuid"] == "01a1ed24-1032-7731-910b-824f484f5f71"
    heartbeat = json.loads((directory / "screen-monitor-heartbeat.json").read_text())
    assert heartbeat["job_id"] == submission["job_id"]
    if heartbeat["scheduler"]["state"] not in ACTIVE | {"UNKNOWN"}:
        save(directory / "scheduled-review-skipped.json", {
            "at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "reason": "Screen is terminal. Its separately owned completion hook handles the result review.",
        })
        return
    intent = directory / "scheduled-review-wake-intent.json"
    if intent.exists():
        return
    message = (
        "Authorized two-hour evaluation review: AMD job 592549 may still be active. "
        f"Read {directory}/submission.json and matched-review-handoff.json. "
        "Do not duplicate the job or restart healthy services. Audit the frozen zero-update "
        "checkpoint 22 screen, actual restored weights, all new pinned answers and real grades, "
        "GPU memory, tunnel/monitor health and archival progress. If terminal, let the existing "
        "supervisor finish and complete the approved paired comparison against the original "
        "pretrained baseline 586061. Keep all approved settings and raw evidence."
    )
    save(intent, {"at_utc": datetime.datetime.now(datetime.UTC).isoformat(), "message": message})
    result = subprocess.run(["codex", "queue", "--thread", submission["session_uuid"],
                             "--message", message, "--resume"], capture_output=True, text=True, timeout=30)
    save(directory / "scheduled-review-wake-receipt.json", {
        "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
    })
    result.check_returncode()


if __name__ == "__main__":
    main()
