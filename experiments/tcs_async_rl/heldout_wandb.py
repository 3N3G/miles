"""Publish the verified120-question comparison as its own two-point W&B evaluation."""

import argparse
import json
import math
import time
from pathlib import Path

from experiments.tcs_async_rl.rl_artifacts import file_sha256

RUN_ID = "tcs-heldout120-4b-matched-20261205"


def attach_evidence(run, directory, wandb):
    for path in sorted(directory.glob("*.png")):
        run.summary["plots/" + path.stem] = wandb.Image(str(path))
    for name in ("README.md", "comparison.json", "provenance.json", "per-question.csv", "raw-proof-review.json"):
        run.save(str(directory / name), base_path=str(directory), policy="now")
    print((directory / "README.md").read_text(), flush=True)


def history_matches(actual, expected):
    return len(actual) == 2 and all(
        all(key in observed and math.isclose(observed[key], value, rel_tol=1e-9, abs_tol=1e-12)
            for key, value in row.items()) for row, observed in zip(expected, actual, strict=True)
    )


def repair_attachments(directory):
    """Resume only evidence uploads after verifying the two already-written rows."""
    import wandb

    intent = json.loads((directory / "wandb-publication-intent.json").read_text())
    if intent["comparison_sha256"] != file_sha256(directory / "comparison.json"):
        raise ValueError("Comparison changed after the original publication intent")
    remote = wandb.Api().run("geney/tcs-async-rl/" + RUN_ID)
    if not history_matches(remote.history(samples=100, pandas=False), intent["expected_history"]):
        raise ValueError("Reconcile unexpected remote history before resuming attachments")
    client = directory.parent / ".wandb-clients" / directory.name
    run = wandb.init(entity="geney", project="tcs-async-rl", id=RUN_ID, resume="must", mode="online", dir=str(client))
    try:
        attach_evidence(run, directory, wandb)
    finally:
        run.finish()
    return verify_publication(directory, intent["expected_history"], wandb)


def verify_publication(directory, rows, wandb):
    for attempt in range(12):
        remote = wandb.Api().run("geney/tcs-async-rl/" + RUN_ID)
        if history_matches(remote.history(samples=100, pandas=False), rows) and remote.state == "finished":
            break
        if attempt < 11:
            time.sleep(3)
    else:
        raise RuntimeError("Published evaluation history or finished state failed readback")
    receipt = {"url": remote.url, "state": remote.state, "verified_history_points": 2,
               "axis": "evaluation/completed_training_updates", "coordinates": [0, 23],
               "expected_history": rows, "training_history_written": False,
               "comparison_archive": json.loads((directory / "archive-publication.json").read_text())["commit_url"]}
    (directory / "wandb-publication.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def expected_rows(comparison):
    result = []
    for phase, updates in (("before", 0), ("after", 23)):
        row = {"evaluation/completed_training_updates": updates}
        for subset in ("all", "proof_writing", "proof_strategy"):
            values = comparison["results"][subset]
            for metric in ("normalized_score", "full_credit_fraction", "cap_fraction", "mean_response_tokens"):
                row[f"evaluation/{subset}_{metric}"] = values[metric][phase]
        result.append(row)
    return result


def publish(directory):
    import wandb

    comparison = json.loads((directory / "comparison.json").read_text())
    provenance = json.loads((directory / "provenance.json").read_text())
    before_directory = directory.parent / Path(provenance["before"]["submission"]["remote_run_dir"]).name
    summary_path = before_directory / "screen-summary.json"
    if file_sha256(summary_path) != provenance["before"]["summary_sha256"]:
        raise ValueError("Require the pinned original evaluation summary for sampling configuration")
    sampling = json.loads(summary_path.read_text())["sampling"]
    publication = json.loads((directory / "archive-publication.json").read_text())
    if publication.get("verified") is not True:
        raise ValueError("Require the verified immutable comparison archive before W&B publication")
    rows = expected_rows(comparison)
    receipt_path = directory / "wandb-publication.json"
    if receipt_path.exists():
        return json.loads(receipt_path.read_text())
    intent = directory / "wandb-publication-intent.json"
    if intent.exists():
        raise ValueError("Reconcile the existing W&B publication intent before appending any history")
    intent.write_text(json.dumps({"run_id": RUN_ID, "expected_history": rows,
                                  "comparison_sha256": file_sha256(directory / "comparison.json")}, indent=2) + "\n")
    client = directory.parent / ".wandb-clients" / directory.name
    client.mkdir(parents=True, exist_ok=True)
    run = wandb.init(entity="geney", project="tcs-async-rl", id=RUN_ID, resume="never", mode="online",
                     name="4B held-out TCS: original vs 23 RL updates", group="heldout120",
                     job_type="evaluation", dir=str(client),
                     config={"evaluation_only": True, "new_optimizer_updates": 0, "questions": 120,
                             "samples_per_question": 8, "source_training_updates": 23,
                             "judge": "gpt-6-luna", "judge_reasoning_effort": "high",
                             "judge_prompt_sha256": "8a3f737f10d43655d2cf6b64b7990d3841b75b0d5f8b6ad88971a3c351610926",
                             "sampling": sampling,
                             "source_provenance": provenance, "limits": comparison["uncertainty"]})
    try:
        run.define_metric("evaluation/completed_training_updates")
        run.define_metric("evaluation/*", step_metric="evaluation/completed_training_updates")
        for row in rows:
            run.log(row)
        run.summary["comparison_archive"] = publication["commit_url"]
        run.summary["paired_results"] = comparison["results"]
        run.summary["reference_control_warning"] = "Same reference scored7and4 in identical requests. Reference omits required estimates. Frozen prompt and actual grades preserved."
        run.summary["proof_audit_warning"] = "Score-visible assistant checks found an unjustified connectivity point and inconsistent conditional probability credit. Actual scores remain frozen. See raw-proof-review.json."
        attach_evidence(run, directory, wandb)
    finally:
        run.finish()
    return verify_publication(directory, rows, wandb)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--repair-attachments", action="store_true")
    args = parser.parse_args()
    action = repair_attachments if args.repair_attachments else publish
    print(json.dumps(action(args.directory)), flush=True)
