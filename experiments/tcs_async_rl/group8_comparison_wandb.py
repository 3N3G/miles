"""Publish the verified original-versus-trained screen as a separate evaluation run."""

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

from experiments.tcs_async_rl.auto_rl import save
from experiments.tcs_async_rl.rl_artifacts import file_sha256

RUN_PATH = "geney/tcs-async-rl/tcs-group8-matched-20261205"
TRAINING_PATH = "geney/tcs-async-rl/261204-035009-331-native"


def expected_rows(comparison, details):
    result = []
    for phase, updates in (("before", 0), ("after", 23)):
        row = {"evaluation/completed_training_updates": updates}
        for difficulty in ("easy", "medium"):
            values = details[phase]["by_difficulty"][difficulty]
            assert values["answers"] == 192
            assert values["mean_score"] == comparison["by_difficulty"][difficulty][f"{phase}_mean_reward"]
            row.update({f"evaluation/{difficulty}_mean_score": values["mean_score"],
                        f"evaluation/{difficulty}_full_credit_fraction": values["full_credit"] / 192,
                        f"evaluation/{difficulty}_cap_fraction": values["capped"] / 192,
                        f"evaluation/{difficulty}_mean_tokens": values["mean_tokens"]})
        result.append(row)
    return result


def publish(directory):
    import wandb

    comparison = json.loads((directory / "comparison.json").read_text())
    details = json.loads((directory / "answer-audit.json").read_text())
    provenance = json.loads((directory / "comparison-provenance.json").read_text())
    publication = json.loads((directory / "archive-publication.json").read_text())
    if not publication["verified"]:
        raise ValueError("Require the immutable comparison archive first")
    rows = expected_rows(comparison, details)
    receipt_path = directory / "wandb-comparison-receipt.json"
    if receipt_path.exists():
        return json.loads(receipt_path.read_text())
    intent = directory / "wandb-comparison-intent.json"
    if intent.exists():
        raise ValueError("Reconcile the recorded W&B intent before any repeat publication")
    before_training = wandb.Api().run(TRAINING_PATH)
    original_history = before_training.history(samples=1000, pandas=False)
    if before_training.state != "finished" or len(original_history) != 23:
        raise ValueError("Expected the verified completed training run")
    save(intent, {"run_path": RUN_PATH, "comparison_sha256": file_sha256(directory / "comparison.json"),
                  "expected_history": rows, "archive": publication})
    client = directory.parent / ".wandb-clients" / directory.name
    client.mkdir(parents=True, exist_ok=True)
    run = wandb.init(entity="geney", project="tcs-async-rl", id=RUN_PATH.rsplit("/", 1)[1],
                     name="Qwen3.5-4B: original vs 23 RL updates", group="group8-full-support",
                     job_type="evaluation", dir=str(client), mode="online", resume="never",
                     config={"evaluation_only": True, "new_optimizer_updates": 0,
                             "source_training_updates": 23, "evaluation_samples_per_question": 32,
                             "training_samples_per_question": 8, "provenance": provenance,
                             "comparison_sha256": file_sha256(directory / "comparison.json")})
    try:
        run.define_metric("evaluation/completed_training_updates")
        run.define_metric("evaluation/*", step_metric="evaluation/completed_training_updates")
        for row in rows:
            run.log(row)
        run.summary["comparison_archive"] = publication["commit_url"]
        run.summary["training_run"] = before_training.url
        run.summary["paired_question_intervals"] = comparison["paired_question_intervals"]
        run.summary["full_credit_before"] = sum(details["before"]["by_difficulty"][d]["full_credit"] for d in ("easy", "medium"))
        run.summary["full_credit_after"] = sum(details["after"]["by_difficulty"][d]["full_credit"] for d in ("easy", "medium"))
        for path in directory.glob("*.png"):
            run.summary["plots/" + path.stem] = wandb.Image(str(path))
        for name in ("README.md", "DETAILS.md", "comparison.json", "per-question.csv", "comparison-provenance.json"):
            run.save(str(directory / name), base_path=str(directory), policy="now")
        print((directory / "README.md").read_text(), flush=True)
    finally:
        run.finish()
    for attempt in range(12):
        remote = wandb.Api().run(RUN_PATH)
        observed = remote.history(samples=100, pandas=False)
        if len(observed) == 2 and all(all(key in actual and math.isclose(actual[key], value, rel_tol=1e-9, abs_tol=1e-12)
                                        for key, value in expected.items())
                                     for actual, expected in zip(observed, rows, strict=True)) and remote.state == "finished":
            break
        if attempt < 11:
            time.sleep(3)
    else:
        raise RuntimeError("Evaluation history or finished state failed readback")
    training = wandb.Api().run(TRAINING_PATH)
    training.summary["matched_evaluation/group8/run"] = remote.url
    training.summary["matched_evaluation/group8/archive"] = publication["commit_url"]
    training.summary["matched_evaluation/group8/results"] = comparison["by_difficulty"]
    training.summary.update()
    training_after = wandb.Api().run(TRAINING_PATH)
    history_after = training_after.history(samples=1000, pandas=False)
    if training_after.state != "finished" or history_after != original_history:
        raise ValueError("Training history or terminal state changed during summary-only cross-linking")
    receipt = {"url": remote.url, "state": remote.state, "verified_history_points": 2,
               "axis": "evaluation/completed_training_updates", "expected_history": rows,
               "training_url": training_after.url, "training_history_unchanged": True,
               "training_state_preserved": "finished", "training_points": 23,
               "comparison_archive": publication["commit_url"],
               "publisher_source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    save(receipt_path, receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.directory)), flush=True)
