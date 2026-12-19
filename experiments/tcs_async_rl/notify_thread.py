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


def strategy_review_instructions(directory, *, continuation=False):
    if continuation and (directory / "conditional-budget.json").is_file():
        budget = json.loads((directory / "conditional-budget.json").read_text())
        receipt = json.loads((directory / "submission.json").read_text())
        if budget.get("repair_authorized") is True:
            if (budget["job_id"] != receipt["job_id"] or budget["session_uuid"] != receipt["session_uuid"]
                    or budget["run"] != directory.name or budget["maximum_total_allocation_seconds"] != 86400):
                raise ValueError("Repair handoff does not match this allocation")
            return (
                f"Read {directory}/conditional-budget.json, matched-review-handoff.json and the December 19 "
                "supervised repair amendment in PLAN_STRATEGY_EFFICIENCY_20261213.md in the main checkout. "
                "The researcher asked for active repair and continued training up to 24 hours TOTAL unless plateauing. "
                "Verify the parity test, actual restored weights, optimizer, carried grades, memory, first new update "
                "and all three engine publications. Review every two hours. Use strategy_progress on reconciled "
                "prefilter scans across all attempts. Inspect actual proofs before any plateau or progress decision. "
                "At termination verify Slurm, acceptance, actual saved iteration, scorer drain, W&B and full original "
                "weights restore before results. If a failure blocks training, diagnose, validate, document and retry "
                "from the last verified checkpoint within the remaining budget. Check prior submissions first. "
                "Charge all elapsed training attempts. Keep one job at a time, preserve every checkpoint, all 2026 "
                "FOCS/STOC and validation exclusions, and the recipe. No screen or benchmark retest."
            )
        if (
            budget["job_id"] == receipt["job_id"]
            and budget["session_uuid"] == receipt["session_uuid"]
            and budget["job_id"] == "619900"
        ):
            return (
                f"Read {directory}/conditional-budget.json, matched-review-handoff.json and the updated "
                "PLAN_STRATEGY_EFFICIENCY_20261213.md in the main checkout. The user approved up to 24 "
                "training hours TOTAL while improving. This supersedes the earlier limit. Verify runtime "
                "acceptance, source and actual final checkpoint, scorer drain, W&B and complete restores "
                "of weights then results. Run strategy_progress on reconciled prefilter scans and inspect "
                "the proof evidence. Only if progress and all gates pass, resume once from the verified "
                "checkpoint within the remaining whole minutes after subtracting both Slurm elapsed times. "
                "Check for prior submissions first. Preserve all checkpoints, recipe, and FOCS/STOC 2026 "
                "exclusion. No additional screen or benchmark test. On plateau stop and report."
            )
    if continuation:
        return (
            f"Read {directory}/matched-review-handoff.json and the December 19 continuation amendment "
            "in PLAN_STRATEGY_EFFICIENCY_20261213.md. Verify iteration 14 restored from the interrupted "
            "pilot, with native updates starting at ID 15. Exclude inherited history. Trace any carried "
            "groups to their original grades. Preserve all checkpoints and the FOCS/STOC 2026 exclusion. "
            "Verify the actual new checkpoint, scorer drain, W&B and full restores of weights then results. "
            "The previous matched screen is complete. No additional training, screen or benchmark retest."
        )
    return (
        f"Read {directory}/matched-review-handoff.json and PLAN_STRATEGY_EFFICIENCY_20261213.md. "
        "Preserve all checkpoints, the frozen strategy configuration and the FOCS/STOC 2026 exclusion. "
        "Check training acceptance. For an interrupted run require an explicit researcher decision in the plan "
        "and matching handoff for that exact failure checkpoint. Preserve the failed status. "
        "Verify the actual iteration, scorer drain, W&B closure and full restores of weights then results. "
        "Check prior submissions and controls before the single approved matched final screen. "
        "No further training, checkpoint deletion or benchmark retest."
    )


def notify(directory, scheduler, *, invoke=subprocess.run, event="allocation"):
    if event not in ("allocation", "completion"):
        raise ValueError("Unknown notification event")
    config_path = directory / "thread-notification-config.json"
    state = scheduler["state"]
    if not config_path.exists() or state == "UNKNOWN" or (state in ACTIVE and state != "RUNNING"):
        return None
    if event == "completion" and state in ACTIVE:
        return None
    stem = "thread-notification" if event == "allocation" else "thread-completion-notification"
    with (directory / f"{stem}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt_path = directory / f"{stem}-receipt.json"
        intent_path = directory / f"{stem}-intent.json"
        if receipt_path.exists():
            return json.loads(receipt_path.read_text())
        if intent_path.exists():
            # The CLI may have queued a message before interruption. Reconcile
            # its queue ID manually rather than submitting a duplicate.
            return {"status": "delivery_uncertain", "intent": str(intent_path)}
        config = json.loads(config_path.read_text())
        if event == "completion" and not config.get("completion_enabled", False):
            return None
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
        if event == "completion":
            message = (
                f"Automatic training completion notification: AMD job {submission['job_id']} is {state}. "
                f"Resume tcs-async-rl-recon from {directory}/submission.json and the frozen approved config. "
                "The deterministic supervisor owns final synchronization, scorer draining, saving and GCS archiving. "
                "Do not submit a duplicate or replacement GPU job. Verify actual optimizer updates and saved checkpoint "
                "iteration, raw and graded GCS receipts, final weights, cloud restores and W&B rows/axes. "
                "Diagnose failures within the approved repair scope and report remaining work. "
                "Preserve the frozen training recipe and group filter. "
                "Do not launch an unselected evaluation panel. User authorized quiet owning-thread completion wake-ups."
            ) if config.get("kind") in ("training", "strategy_training", "strategy_resume") else (
                f"Automatic evaluation completion notification: AMD job {submission['job_id']} is {state}. "
                f"Resume tcs-async-rl-recon from {directory}/submission.json and matched-review-handoff.json. "
                "The user explicitly requested this completion wake-up. Do not submit a duplicate GPU job "
                "or restart healthy services. The existing screen supervisor owns final synchronization and "
                "archiving. Verify its actual zero optimizer updates, restored source weights, real grades "
                "and immutable archive. If failed, diagnose under the approved repair scope. If successful, "
                "finish the already approved matched comparison with the original pretrained baseline, "
                "including the frozen paired-question bootstrap, raw proof checks and uncertainty, "
                "then report the result to the user."
            )
        if event == "completion" and config.get("kind") == "strategy_before":
            message = (
                f"Automatic strategy baseline notification. AMD job {submission['job_id']} is {state}. "
                f"Resume tcs-async-rl-recon from {directory}/submission.json and matched-review-handoff.json. "
                "Let the screen supervisor finish. Verify original 4B weights, 640 answers, zero updates, "
                "raw and graded GCS receipts, scorer drain and results restore. No duplicate job. "
                "Follow PLAN_STRATEGY_EFFICIENCY_20261213.md. The user approved one 12-hour training pilot "
                "and two matched two-hour screens. Verify storage and controls before training. "
                "No benchmark retest, checkpoint deletion or additional training. User authorized quiet notifications."
            )
        if config.get("kind") == "strategy_after":
            message += (
                f" Read {directory}/matched-review-handoff.json and PLAN_STRATEGY_EFFICIENCY_20261213.md."
                " Verify iteration 14 from the interrupted pilot after 15 updates against all three engines."
                " Use the original 4B baseline, 64 validation papers and 16 fitting questions separately."
                " Check training exposure and complete the blinded proof audit before unmasking paired results."
                " Preserve the 2026 FOCS/STOC exclusion. No extra training or benchmark evaluation."
            )
        if config.get("kind") in ("strategy_training", "strategy_resume"):
            if state == "RUNNING":
                message += (
                    " Verify the first-update observer and arm the two-hour owning-thread review timer. "
                    "Check cache capacity, retractions, filter throughput and GPU memory inside this allocation."
                )
            instructions = strategy_review_instructions(directory, continuation=config["kind"] == "strategy_resume")
            if config["kind"] == "strategy_resume" and (directory / "conditional-budget.json").is_file():
                budget = json.loads((directory / "conditional-budget.json").read_text())
                if budget.get("repair_authorized") is True:
                    message = message.replace("duplicate or replacement GPU job", "duplicate GPU job")
            message += " " + instructions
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
