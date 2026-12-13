"""Monitor one owned inference-only screen through validation and verified archival."""

import argparse
import datetime
import fcntl
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from experiments.tcs_async_rl.amd_preflight import load_configs
from experiments.tcs_async_rl.auto_rl import remote, save
from experiments.tcs_async_rl.notify_thread import notify
from experiments.tcs_async_rl.pending_capacity import review_pending_capacity
from experiments.tcs_async_rl.rl_archive import archive_snapshot
from experiments.tcs_async_rl.rl_job_state import record
from experiments.tcs_async_rl.screen_results import summarize
from experiments.tcs_async_rl.watch_group import ACTIVE, remote_state
from experiments.tcs_async_rl.watch_rl import drain_gcs_scorer, run_training_evidence, sync_outputs


def close_helpers(directory, session_uuid):
    closed = []
    for name in ("tunnel-controller-process.json", "reward-service-process.json"):
        receipt = json.loads((directory / name).read_text())
        if receipt["session_uuid"] != session_uuid:
            raise ValueError("Screen helper belongs to another session")
        unit = receipt["unit"]
        if not unit.startswith("miles-") or not unit.endswith(".service"):
            raise ValueError("Unexpected screen helper unit")
        current = int(subprocess.check_output(
            ["systemctl", "--user", "show", unit, "--property=MainPID", "--value"], text=True
        ))
        if current not in (0, receipt["pid"]):
            raise ValueError("Screen helper PID changed. Reconcile ownership before stopping it.")
        if current:
            subprocess.run(["systemctl", "--user", "stop", unit], check=True, timeout=60)
        closed.append({"unit": unit, "owned_pid": receipt["pid"], "closed": True})
    save(directory / "helpers-closed.json", {"session_uuid": session_uuid, "helpers": closed})


def screen_acceptance(directory, scheduler, *, expected_answers):
    inventory = directory / "checkpoint-inventory.json"
    checks = {
        "scheduler_completed": scheduler["state"] == "COMPLETED" and scheduler["exit_code"] == "0:0",
        "launcher_completed": (directory / "training-finished.json").exists(),
        "no_optimizer_updates": not run_training_evidence(directory)["valid_updates"],
        "no_checkpoint_save": inventory.exists() and not json.loads(inventory.read_text())["iterations"],
    }
    summary = None
    if all(checks.values()):
        summary = summarize(directory)
        checks["all_pinned_samples_verified"] = summary["answers"] == expected_answers and summary["optimizer_updates"] == 0
    return {"runtime_acceptance_passed": all(checks.values()), "checks": checks,
            "optimizer_updates": 0 if checks["no_optimizer_updates"] else None,
            "screen_summary": summary}


def monitor(cli):
    receipt = json.loads((cli.directory / "submission.json").read_text())
    config, _ = load_configs(cli.config)
    if (receipt["session_uuid"] != cli.session_uuid or config.get("execution") != "checkpoint_screen"
            or not config.get("evaluation_only") or config["scope"]["optimizer_updates"] != 0
            or json.loads((cli.directory / "approved-config.json").read_text()) != config):
        raise ValueError("Expected this session's frozen zero-update screening job")
    previous = None
    while True:
        try:
            scheduler = remote_state(receipt["job_id"])
            status = {"observed_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                      "job_id": receipt["job_id"], "scheduler": scheduler, "monitor_pid": os.getpid(),
                      "vm_free_bytes": shutil.disk_usage(cli.directory).free}
            save(cli.directory / "screen-monitor-heartbeat.json", status)
            try:
                notify(cli.directory, scheduler)
            except (OSError, ValueError, KeyError) as error:
                save(cli.directory / "thread-notification-error.json", {"error_type": type(error).__name__})
            if scheduler["state"] == "PENDING" and config["allocation"]["partition"] == "mi3508x":
                review_pending_capacity(cli.directory, config, receipt["job_id"])
            if scheduler["state"] != previous:
                record(cli.state_repo, {**status, "phase": "screen_monitoring", "status": scheduler["state"]},
                       summary=f"Inference-only screen {receipt['job_id']} is {scheduler['state']}",
                       next_action="Inspect screen weights, raw answers and rewards. Preserve zero optimizer updates.")
                previous = scheduler["state"]
            sync_outputs(cli.remote_directory, cli.directory, bounded=False)
            if scheduler["state"] not in ACTIVE | {"UNKNOWN"}:
                drain_gcs_scorer(config, cli.directory)
                close_helpers(cli.directory, cli.session_uuid)
                remote(["env", f"PYTHONPATH={cli.checkout}", config["host_python"], "-m",
                        "experiments.tcs_async_rl.rl_submission", "--run-dir", cli.remote_directory, "--audit-only"])
                sync_outputs(cli.remote_directory, cli.directory, bounded=False)
                result = screen_acceptance(
                    cli.directory, scheduler,
                    expected_answers=config["scope"]["prompt_count"] * config["overrides"]["n_samples_per_eval_prompt"],
                )
                save(cli.directory / "runtime-acceptance.json", result)
                publication = archive_snapshot(cli.directory)
                complete = {**status, "phase": "finished", "status": scheduler["state"],
                            "runtime_acceptance_passed": result["runtime_acceptance_passed"], "archive": publication}
                save(cli.directory / "screen-monitor-complete.json", complete)
                record(cli.state_repo, complete,
                       summary=f"Screen {receipt['job_id']} ended {scheduler['state']}; acceptance {result['runtime_acceptance_passed']}",
                       next_action=("Finish the paired held-out evaluation and paper-cluster uncertainty. Do not use test outcomes for tuning."
                                    if config.get("dataset_contract", {}).get("heldout_evaluation") else
                                    "Compare the matched before/after scores, review raw proofs and report uncertainty."
                                    if config.get("resume") else
                                    "Review seeded raw proofs and per-question scores before the approved training phase."))
                return
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, KeyError) as error:
            save(cli.directory / "screen-monitor-error.json", {
                "observed_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "error_type": type(error).__name__, "detail": str(error), "job_id": receipt["job_id"]})
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "directory", "remote-directory", "checkout", "state-repo"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--session-uuid", required=True)
    cli = parser.parse_args()
    with (cli.directory / "screen-monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor(cli)
