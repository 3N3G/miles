"""Run one narrow prompt regression using immutable original comparator verdicts."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from experiments.tcs_async_rl.compare_reference_prompts import validate_labels
from experiments.tcs_async_rl.grade_group import Budget, grade_one
from experiments.tcs_async_rl.judge_client import load_credentials
from experiments.tcs_async_rl.judge_comparison import comparison_metrics, digest, judge_settings, save
from experiments.tcs_async_rl.reward_hook import question_key

ORIGINAL_HASHES = {
    "verdicts.json": "920989f17ba7398b89ed465f0df2f8c1c359720c6934cffee8f7967db13ab78a",
    "control-results.json": "3134018b8de3d575eeb83ab0ab017d50bc51252f1e7024c86849af0ef2550879",
}
PACKET_SHA256 = "d6f3df5dc72b4e4007ccab06d56c6665c263f09e4db239a1d336fde57a3fb16d"
LABELS_SHA256 = "2b4d1966b295b332d4447fe53f423f3b83ba45839dd2f69b3385811d16ecf277"


async def run(cli):
    packet = cli.directory / "packet"
    if digest(packet / "packet.json") != PACKET_SHA256 or digest(packet / "labels.json") != LABELS_SHA256:
        raise ValueError("Regression cases or original labels changed")
    for name, expected in ORIGINAL_HASHES.items():
        if digest(cli.directory / "verified-original-v5" / name) != expected:
            raise ValueError("The original comparator is not the immutable v5 verdict")
    cases = json.loads((packet / "packet.json").read_text())["cases"]
    labels = json.loads((packet / "labels.json").read_text())
    validate_labels({"cases": cases}, labels)
    config = json.loads(cli.config.read_text())
    judge = judge_settings(cli.config, config)
    prompt_file = cli.config.parent / config["prompt_files"]["reference_v6"]
    freeze = {"packet_sha256": PACKET_SHA256, "labels_sha256": LABELS_SHA256,
              "original_comparator_sha256": ORIGINAL_HASHES, "config_sha256": digest(cli.config),
              "candidate_prompt_sha256": digest(prompt_file), "judge": judge}
    freeze_path = cli.directory / "pre-call-freeze.json"
    if freeze_path.exists() and json.loads(freeze_path.read_text()) != freeze:
        raise ValueError("Prompt diagnostic changed after its pre-call freeze")
    save(freeze_path, freeze)
    save(cli.directory / "client-process.json", {"pid": os.getpid(), "directory": str(cli.directory)})
    key = load_credentials(Path.home() / ".config/api-keys.env")[judge["api_key_env"]]
    budget = Budget(cli.directory / "judging", config)
    semaphore = asyncio.Semaphore(config["max_concurrency"])
    prompt = prompt_file.read_text()

    async def one(identity, question, candidate):
        directory = cli.directory / "judging" / identity / "reference_v6"
        directory.mkdir(parents=True, exist_ok=True)
        return await grade_one(identity=identity, candidate=candidate, row=question, swapped=False,
                               judge=judge, config=config, prompt=prompt, key=key, budget=budget,
                               semaphore=semaphore, directory=directory)

    original = json.loads((cli.directory / "verified-original-v5/verdicts.json").read_text())
    verdicts = await asyncio.gather(*(one(case["case"], case["question"], case["candidate"]) for case in cases))
    combined = {case["case"]: {"reference_v5": original[case["case"]]["reference_v5"], "reference_v6": [verdict]}
                for case, verdict in zip(cases, verdicts, strict=True)}
    save(cli.directory / "verdicts.json", combined)
    metrics = comparison_metrics(cases, labels, combined)
    save(cli.directory / "comparison.json", metrics)
    questions = {question_key(case["question"]): case["question"] for case in cases}
    specs = [(qid, question, name, answer, expected) for qid, question in questions.items()
             for name, answer, expected in (("reference", question["answer"], 7), ("empty", "", 0),
                                             ("irrelevant", "The answer is 42.", 0))]
    controls = await asyncio.gather(*(one(f"control-{qid}-{name}", question, answer)
                                      for qid, question, name, answer, _ in specs))
    checks = [{"question_key": qid, "control": name, "expected": expected,
               "actual": verdict["candidate"]["score"], "passed": verdict["candidate"]["score"] == expected}
              for (qid, _, name, _, expected), verdict in zip(specs, controls, strict=True)]
    save(cli.directory / "control-results.json", checks)
    development = []
    for difficulty in ("easy", "medium"):
        example = json.loads((cli.early_examples / f"{difficulty}-unlabeled.json").read_text())
        verdict = await one(f"new-{difficulty}-development", example["question"], example["candidate"] or "")
        development.append({"difficulty": difficulty, "actual": verdict["candidate"]["score"],
                            "candidate_items": verdict["candidate"]["items"]})
    save(cli.directory / "development-results.json", development)
    passed = (metrics["reference_v6"]["passes_observed_gate"] and all(row["passed"] for row in checks)
              and development[0]["actual"] == 7 and development[1]["actual"] <= 4)
    result = {"candidate_passes_all_checks": passed,
              "comparison": {name: {key: value for key, value in row.items() if key != "cases"} for name, row in metrics.items()},
              "controls": len(checks), "control_failures": sum(not row["passed"] for row in checks),
              "development_scores": development, "this_phase_spent_plus_reserved_usd": budget.total,
              "new_v5_calls": 0, "new_solver_generations": 0,
              "limits": "Reused40-case regression packet and assistant labels. Not independent validation or population accuracy."}
    save(cli.directory / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "config", "early-examples"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(asyncio.run(run(parser.parse_args())), indent=2), flush=True)
