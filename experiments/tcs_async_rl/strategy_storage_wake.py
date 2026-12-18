"""Read the shared AMD quota and wake the approved pilot's owner once space returns."""

import datetime
import json
import shlex
import shutil
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.rl_archive import VM_STARTUP_RESERVE_BYTES
from experiments.tcs_async_rl.rl_artifacts import _atomic_bytes, file_sha256

HERE = Path(__file__).parent
BASE = Path.home() / ".cache/miles/tcs-async-rl"


def check(base, *, invoke=subprocess.run):
    audit = json.loads((HERE / "evidence/strategy_before_20261218.json").read_text())
    baseline = base / "runs" / audit["run"]
    source = json.loads((baseline / "submission.json").read_text())
    owner = json.loads((baseline / "thread-notification-config.json").read_text())
    thread = audit["session_uuid"]
    if (
        source["job_id"] != audit["job_id"]
        or owner["job_id"] != source["job_id"]
        or source["session_uuid"] != thread
        or owner["thread_id"] != thread
        or owner["session_uuid"] != thread
        or not owner["completion_enabled"]
        or owner["kind"] != "strategy_before"
    ):
        raise ValueError("The baseline notification owner has changed")
    config = HERE / "rl_strategy_bedrock_v1.json"
    if file_sha256(config) != audit["amd"]["config_sha256"]:
        raise ValueError("The approved pilot configuration has changed")
    pilot = json.loads(config.read_text())
    remote = Path(pilot["overrides"]["save_trigger_sentinel"]).parent
    directory = base / "strategy-space-618407"
    directory.mkdir(exist_ok=True)
    intent = directory / "wake-intent.json"
    if intent.exists() or (base / "runs" / remote.name).exists():
        return "already handled"
    command = f"if test -e {shlex.quote(str(remote))}; then echo staged; else df -B1 --output=avail {shlex.quote(str(remote.parent))}; fi"
    result = invoke(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "amd", command],
        check=True,
        text=True,
        capture_output=True,
        timeout=40,
    )
    available = result.stdout.strip().splitlines()[-1].strip()
    if available == "staged":
        return "already staged"
    state = {
        "at": datetime.datetime.now(datetime.UTC).isoformat(),
        "amd_free": int(available),
        "amd_required": audit["amd"]["required_bytes"],
        "vm_free": shutil.disk_usage(base).free,
        "vm_required": VM_STARTUP_RESERVE_BYTES,
    }
    _atomic_bytes(directory / "last-check.json", (json.dumps(state, indent=2) + "\n").encode())
    if state["amd_free"] < state["amd_required"]:
        return "waiting for AMD storage"
    message = (
        f"AMD shared space has recovered since baseline {source['job_id']}. Resume tcs-async-rl-recon "
        f"from {baseline}/matched-review-handoff.json and PLAN_STRATEGY_EFFICIENCY_20261213.md. "
        "Check current approvals, job registry, VM and AMD storage, queues, frozen Bedrock controls and input hashes. "
        "Only the single approved 12-hour strategy pilot and its matched final screen remain. "
        "No checkpoint deletion, duplicate submission, benchmark retest or additional training. "
        "This read-only storage notification has not launched anything."
    )
    # An uncertain queue delivery must be reconciled before another attempt.
    with intent.open("x") as output:
        json.dump({"thread": thread, "message": message, **state}, output, indent=2)
    queued = invoke(
        ["codex", "queue", "--thread", thread, "--message", message, "--resume"],
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    _atomic_bytes(
        directory / "wake-receipt.json", json.dumps({"stdout": queued.stdout, "stderr": queued.stderr}).encode()
    )
    return "storage notification attempted"


if __name__ == "__main__":
    print(check(BASE))
