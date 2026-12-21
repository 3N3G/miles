"""Read the shared AMD quota and wake the approved strategy run's owner once space returns."""

import argparse
import datetime
import json
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from experiments.tcs_async_rl.checkpoint_policy import storage_required
from experiments.tcs_async_rl.resource_estimate import model_inputs
from experiments.tcs_async_rl.rl_archive import vm_startup_reserve
from experiments.tcs_async_rl.rl_artifacts import _atomic_bytes, file_sha256
from experiments.tcs_async_rl.strategy_health import owner as repair_owner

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
    message = (
        f"AMD shared space has recovered since baseline {source['job_id']}. Resume tcs-async-rl-recon "
        f"from {baseline}/matched-review-handoff.json and PLAN_STRATEGY_EFFICIENCY_20261213.md. "
        "Check current approvals, job registry, VM and AMD storage, queues, frozen Bedrock controls and input hashes. "
        "Only the single approved 12-hour strategy pilot and its matched final screen remain. "
        "No checkpoint deletion, duplicate submission, benchmark retest or additional training. "
        "This read-only storage notification has not launched anything."
    )
    return probe(base, directory, remote, thread, message, audit["amd"]["required_bytes"], pilot, invoke)


def check_extension(base, *, transport_repair=False, invoke=subprocess.run):
    """Wake the verified owner for the single remaining continuation. Never submit."""
    closure = "strategy_transport_closure_20261220.json" if transport_repair else "strategy_repair_closure_20261220.json"
    audit = json.loads((HERE / "evidence" / closure).read_text())
    source = base / "runs" / audit["run"]
    job, thread = repair_owner(source)
    state = json.loads((source / "handoff-state.json").read_text())
    recipe = "rl_strategy_bedrock_v5.json" if transport_repair else "rl_strategy_bedrock_v4.json"
    config = json.loads((HERE / recipe).read_text())
    remote = Path(config["overrides"]["save_trigger_sentinel"]).parent
    if transport_repair:
        valid_run = (
            state["status"] == audit["runtime_status"] == "FAILED"
            and state["runtime_acceptance_passed"] is audit["runtime_confirmed"] is False
            and file_sha256(source / "handoff-state.json") == audit["closure_handoff_sha256"]
            and file_sha256(HERE / recipe) == audit["repair_config_sha256"]
            and audit["scorer_drained"] == {"drained": True, "pending": 0}
            and audit["checkpoint"]["tracker"] == "54"
            and audit["chronological"]["remaining_whole_minutes_after_finalization"] == 529
        )
        description = "interrupted strategy job"
    else:
        valid_run = (
            state["status"] == "COMPLETED"
            and state["runtime_acceptance_passed"]
            and audit["progress"]["signal"] == "progress"
        )
        description = "completed strategy job"
    if not (
        job == audit["job"] == state["job_id"]
        and thread == audit["owner"]
        and json.loads((source / "thread-notification-config.json").read_text())["completion_enabled"]
        and state["phase"] == "finished"
        and valid_run
        and state["gcs_results"] == audit["verified_archives"]["results"]
        and audit["closure_passed"]
        and config["resume"]["source_run"] == source.name
        and str(config["resume"]["iteration"]) == audit["checkpoint"]["tracker"]
        and remote.name == config["artifact_archive"]["run_id"]
    ):
        raise ValueError("Continuation source or owner changed")
    model = model_inputs(json.loads((HERE / config["training_config"]).read_text()), base_dir=HERE)
    required = storage_required(config, remote, model["text_parameters"] + model["mtp_parameters"])
    minutes = audit["chronological"]["remaining_whole_minutes_after_finalization"]
    message = (
        f"AMD space recovered after {description} {job}. Resume tcs-async-rl-recon from "
        f"{source}/conditional-budget.json, the December 20 plan in PLAN_STRATEGY_EFFICIENCY_20261213.md "
        f"and {closure}. Only the final {minutes} whole minutes remain "
        "under the 24-hour total. Recheck all Slurm elapsed times, prior receipts and intents, current "
        "storage, queues, original checkpoint and optimizer, progress, input hashes and six controls. "
        f"If still eligible, submit the single approved continuation with {recipe}, "
        "record it immediately and verify continuous supervision, quiet hooks and two-hour reviews. "
        "Preserve every checkpoint and held-out exclusion. No screen, benchmark, deletion or duplicate. "
        "This authorized read-only observer submitted nothing."
    )
    if transport_repair:
        message += (
            f" Read {source}/terminal-audit/handoff.json. Checkpoint 7 cleanup completed. "
            "The researcher authorized this repair from checkpoint 54. Keep the failed status. "
            "Preserve all 2026 FOCS/STOC and validation exclusions. Do not repeat the cleanup."
        )
    return probe(base, base / f"strategy-space-{job}", remote, thread, message, required, config, invoke)


def probe(base, directory, remote, thread, message, required, config, invoke):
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
        "amd_required": required,
        "vm_free": shutil.disk_usage(base).free,
        "vm_required": vm_startup_reserve(config),
    }
    _atomic_bytes(directory / "last-check.json", (json.dumps(state, indent=2) + "\n").encode())
    if state["amd_free"] < state["amd_required"]:
        return "waiting for AMD storage"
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
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch-extension", action="store_true")
    mode.add_argument("--watch-transport-repair", action="store_true")
    args = parser.parse_args()
    if args.watch_extension or args.watch_transport_repair:
        while check_extension(BASE, transport_repair=args.watch_transport_repair) == "waiting for AMD storage":
            time.sleep(600)
    else:
        print(check(BASE))
