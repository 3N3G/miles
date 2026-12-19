"""Notify this run's owner when its supervisor exits, without polling or restart.

Installed as the owned supervisor unit's OnSuccess/OnFailure target. A process
exit alone never certifies cloud or checkpoint verification; the resumed agent
must inspect the actual immutable receipts and final W&B history.
"""

import argparse
import json
import subprocess
from pathlib import Path

from experiments.tcs_async_rl.auto_rl import save
from experiments.tcs_async_rl.notify_thread import strategy_review_instructions


def deliver(directory, *, invoke=subprocess.run):
    receipt = json.loads((directory / "submission.json").read_text())
    owner = json.loads((directory / "thread-notification-config.json").read_text())
    if (owner["thread_id"] != receipt["session_uuid"] or owner["session_uuid"] != receipt["session_uuid"]
            or owner["job_id"] != receipt["job_id"]):
        raise ValueError("Finalization notification must target this run's recorded owner")
    intent = directory / "finalization-notify-intent.json"
    if intent.exists():
        return
    # A failed supervisor may exit before writing its first heartbeat.
    heartbeat = directory / "handoff-state.json"
    state = json.loads(heartbeat.read_text()) if heartbeat.exists() else {}
    phase = "FINISHED" if state.get("phase") == "finished" else "NEEDS_REVIEW"
    message = (
        f"Automatic finalization notification: AMD job {receipt['job_id']} supervisor exited, phase {phase}. "
        f"Resume tcs-async-rl-recon from {directory}/submission.json and terminal-audit/handoff.json. "
        "The GPU job has ended. Read its checkpoint and metric records for actual counts and saved iteration. "
        "Do not submit any GPU job, restart a healthy service, delete a checkpoint or launch an unselected evaluation. "
        "Verify the supervisor's real final status, runtime acceptance, generation-pinned final original weights "
        "and results receipts with complete restores, all raw/graded receipts, all native/W&B rows and axes, "
        "and final scorer draining. Diagnose failures within the approved repair scope. "
        "Preserve the original trained checkpoint and all protected checkpoint copies. Finish the standalone run report and registry. "
        "Only after final verification, retire the recorded owning-thread review timer and this completed hook. "
        "Report that training-only returns do not establish improvement and no matched evaluation was selected. "
        "The user authorized quiet owning-thread completion notifications and finalization repair."
    )
    if owner.get("kind") in ("strategy_training", "strategy_resume"):
        message = (
            f"Automatic strategy supervisor exit for AMD job {receipt['job_id']}, phase {phase}. "
            f"Resume tcs-async-rl-recon from {directory}/submission.json. Verify current Slurm state. "
            "If still active, restore monitoring without duplicating jobs or restarting healthy services. "
            "If terminal, verify native metrics, three-engine publications, raw and graded receipts, "
            "the saved checkpoint and archive integrity. Preserve the results in the report and registry. "
            "The user authorized quiet notifications and operational repair. "
        ) + strategy_review_instructions(directory, continuation=owner["kind"] == "strategy_resume")
    save(intent, {"thread_id": owner["thread_id"], "job_id": receipt["job_id"], "phase": phase, "message": message})
    result = invoke(["codex", "queue", "--thread", owner["thread_id"], "--message", message, "--resume"],
                    capture_output=True, text=True, timeout=30)
    save(directory / "finalization-notify-receipt.json", {
        "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr})
    result.check_returncode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    deliver(parser.parse_args().directory)
