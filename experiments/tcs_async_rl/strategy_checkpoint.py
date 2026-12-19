"""Eligibility checks for the approved screen of the interrupted strategy run."""

import hashlib
import json
import math
import re

from experiments.tcs_async_rl.heldout_submit import WORK
from experiments.tcs_async_rl.rl_artifacts import file_sha256


def read(path):
    return json.loads(path.read_text())


def check_match(config, before, audit):
    """Only the output namespace, job description and reviewed source may differ."""
    original = before["artifact_archive"]["run_id"]
    expected = json.loads(json.dumps(before).replace(original, config["artifact_archive"]["run_id"]))
    source = WORK / "runs" / audit["run"]
    expected["job_name"] = before["job_name"].replace("before", "after")
    expected["scope"]["purpose"] = config["scope"]["purpose"]
    expected["resume"] = {
        "checkpoint_root": str(source / "checkpoints"),
        "source_run": audit["run"],
        "iteration": int(audit["terminal"]["checkpoint"]["tracker"]),
    }
    expected["source_publication_file"] = str(source / "events/main.jsonl")
    if config != expected:
        raise ValueError("Screen differs from the actual baseline or reviewed checkpoint")


def restored(directory, filename, stage):
    snapshot = read(directory / filename)
    item = snapshot["item"]
    digest = snapshot["tar_sha256"]
    prefix = f"gs://cmu-gpucloud-geney/research-artifacts/miles/{directory.name}/{stage}/{digest}.tar#"
    sizes = {name: data["size"] for name, data in snapshot["files"].items()}
    if (
        not re.fullmatch("[0-9a-f]{64}", digest)
        or not re.fullmatch(re.escape(prefix) + "[1-9][0-9]*", snapshot["receipt"])
        or snapshot["restore_verified"] is not True
        or not sizes
        or snapshot["restored_file_count"] != len(sizes)
        or snapshot["restored_file_bytes"] != sum(sizes.values())
        or item["run"] != directory.name
        or item["stage"] != stage
        or item["expected_files"] != sizes
        or snapshot != read(directory / "gcs-receipts" / (item["id"] + ".verified.json"))
    ):
        raise ValueError(f"Missing or inconsistent {stage} restore")
    return snapshot


def matches_wandb_closure(current, audited):
    """Terminal retries refresh the time since the last scorer write. All other fields are fixed."""
    time_key = "judge_ledger_quiet_seconds"
    elapsed = current.get(time_key)
    return (
        isinstance(elapsed, (float, int))
        and math.isfinite(elapsed)
        and elapsed >= audited[time_key]
        and current == {**audited, time_key: elapsed}
    )


def verify_source(directory, audit):
    """Keep the failed status. Only the audited interruption qualifies for the exception."""
    state = read(directory / "handoff-state.json")
    terminal = audit["terminal"]
    if (
        state["phase"] != "finished"
        or state["job_id"] != audit["job_id"]
        or state["status"] != "FAILED"
        or state["runtime_acceptance_passed"] is not False
        or directory.name != audit["run"]
        or read(directory / "submission.json") != terminal["original_submission"]
    ):
        raise ValueError("Interrupted pilot has not finished finalization or has a different identity")
    runtime = read(directory / "runtime-acceptance.json")
    tracker = terminal["checkpoint"]["tracker"]
    updates = int(tracker) + 1
    if (
        runtime["completed_updates"] != updates
        or runtime["runtime_acceptance_passed"] is not False
        or runtime["training"]["valid_updates"] != [[step, 0, 0] for step in range(updates)]
        or not runtime["checks"]["finite_step_metrics"]
        or not runtime["checks"]["no_skipped_updates"]
        or read(directory / "checkpoint-inventory.json") != terminal["checkpoint"]
        or read(directory / "scorer-drained.json") != {"drained": True, "pending": 0}
        or not matches_wandb_closure(read(directory / "wandb-live-metrics.json"), terminal["wandb_closure"])
    ):
        raise ValueError("Checkpoint, optimizer, scorer or W&B differs from the audited run")
    weights = restored(directory, "final-gcs-weights.json", "weights")
    results = restored(directory, "archive-publication.json", "results")
    if (
        weights["item"]["expected_files"] != audit["source_tree_inventory"]
        or weights["files"]["latest_checkpointed_iteration.txt"]["sha256"]
        != hashlib.sha256(tracker.encode()).hexdigest()
        or results["receipt"] != state["gcs_results"]
        or int(weights["receipt"].split("#")[-1]) >= int(results["receipt"].split("#")[-1])
    ):
        raise ValueError("Checkpoint inventory, iteration or publication order differs")
    for name in (
        "final-gcs-weights.json",
        "runtime-acceptance.json",
        "checkpoint-inventory.json",
        "scorer-drained.json",
        "wandb-live-metrics.json",
    ):
        if results["files"][name]["sha256"] != file_sha256(directory / name):
            raise ValueError(f"Restored results disagree with {name}")
    return {"weights": weights["receipt"], "results": results["receipt"]}
