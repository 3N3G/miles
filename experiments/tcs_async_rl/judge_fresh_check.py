"""Compare a frozen new prompt with verified original saved-answer receipts."""

import argparse
import asyncio
import json
import os
import random
import statistics
from pathlib import Path

from experiments.tcs_async_rl.compare_reference_prompts import validate_labels
from experiments.tcs_async_rl.diagnose_rl import completed_judge_receipt
from experiments.tcs_async_rl.grade_group import Budget, grade_one
from experiments.tcs_async_rl.judge_client import load_credentials
from experiments.tcs_async_rl.judge_comparison import comparison_metrics, digest, judge_settings, save
from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.rubric_judge import messages, parse_grade, rubric_items


def frozen_inputs(directory, freeze_path):
    freeze = json.loads(freeze_path.read_text())
    packet_path, labels_path = directory / "packet/packet.json", directory / "packet/labels.json"
    if digest(packet_path) != freeze["packet_sha256"] or digest(labels_path) != freeze["labels_sha256"]:
        raise ValueError("Cases or prereveal labels changed")
    packet, labels = json.loads(packet_path.read_text()), json.loads(labels_path.read_text())
    validate_labels(packet, labels)
    if not all(row["judge_outputs_seen_for_this_candidate"] is False for row in labels["cases"]):
        raise ValueError("Expected prereveal labels")
    return packet["cases"], labels


def original_verdicts(directory, cases, judge, prompt):
    root = directory / "original-v5-source/miles/checkpoint-final236-screen-v5"
    manifest = json.loads((directory / "original-v5-fetch-manifest.json").read_text())
    for relative, entry in manifest.items():
        path = root / relative
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError("Original receipt differs from the immutable source manifest")
    provenance = {r["case"]: r for r in json.loads(
        (directory / "selection-provenance-not-for-labeling.json").read_text())}
    results = {}
    for case in cases:
        source = provenance[case["case"]]
        if source["question_key"] != question_key(case["question"]):
            raise ValueError("Original question identity differs")
        folder = root / "judging" / source["question_key"]
        receipt = completed_judge_receipt(folder, source["judge_identity"], 0)
        payload = receipt["payload"]
        request = json.loads(payload["messages"][1]["content"])
        request.pop("output_contract", None)  # Retry provenance is checked by completed_judge_receipt.
        expected = messages(case["question"], case["candidate"], swapped=False,
                            system_prompt=prompt, grading_method="reference_guided")
        if (payload["messages"][0] != expected[0] or request != json.loads(expected[1]["content"])
                or payload["model"] != judge["primary_model"]
                or payload["reasoning_effort"] != judge["reasoning_effort"]):
            raise ValueError("Original request differs from this case or frozen grading recipe")
        grade = parse_grade(receipt["body"]["choices"][0]["message"]["content"],
                            rubric_items(case["question"]["rubric"]), answer_labels=("candidate",))["candidate"]
        score = json.loads((folder / f"{source['judge_identity']}-score.json").read_text())
        if score["scores"] != [grade["score"]] or score["reward"] != grade["score"]:
            raise ValueError("Original verdict differs from the original awarded reward")
        name = f"{source['judge_identity']}-order0-{receipt['request_sha256'][:12]}.json"
        results[case["case"]] = {"identity": source["judge_identity"], "swapped": False,
                                  "candidate": grade, "reference": None,
                                  "receipt": str((folder / name).relative_to(directory)),
                                  "reused_exact_baseline": True}
    return results


def cluster_intervals(metrics, *, draws=10000, seed=20261203):
    """Resample questions, retaining all sampled answers of each drawn question."""
    methods = tuple(metrics)
    names = ("exact_score_match", "item_agreement", "absolute_score_error")
    grouped = {m: {} for m in methods}
    for method in methods:
        for row in metrics[method]["cases"]:
            grouped[method].setdefault(row["question_key"], []).append(row)
    questions = sorted(grouped[methods[0]])
    if any(sorted(grouped[m]) != questions for m in methods):
        raise ValueError("Paired methods have different questions")
    rng, samples = random.Random(seed), {m: {n: [] for n in names} for m in methods}
    differences = []
    for _ in range(draws):
        chosen = rng.choices(questions, k=len(questions))
        for method in methods:
            rows = [row for qid in chosen for row in grouped[method][qid]]
            for name in names:
                samples[method][name].append(statistics.mean(row[name] for row in rows))
        differences.append(samples[methods[1]][names[0]][-1] - samples[methods[0]][names[0]][-1])

    def interval(values):
        ordered = sorted(values)
        return [ordered[int(.025 * (draws - 1))], ordered[int(.975 * (draws - 1))]]

    return {"unit": "question", "questions": len(questions), "draws": draws, "seed": seed,
            "confidence": .95, "descriptive_only": True,
            "methods": {m: {n: interval(samples[m][n]) for n in names} for m in methods},
            "paired_v6_minus_v5_exact_agreement": interval(differences)}


def select_candidate(metrics, controls):
    old, new = metrics["reference_v5"], metrics["reference_v6"]
    better = (new["exact_score_agreement"] > old["exact_score_agreement"] or
              (new["exact_score_agreement"] == old["exact_score_agreement"]
               and new["mean_absolute_score_error"] < old["mean_absolute_score_error"]))
    return new["passes_observed_gate"] and better and all(row["passed"] for row in controls)


async def run(cli):
    cases, labels = frozen_inputs(cli.directory, cli.freeze)
    config = json.loads(cli.config.read_text())
    judge = judge_settings(cli.config, config)
    prompts = {name: (cli.config.parent / path).read_text() for name, path in config["prompt_files"].items()}
    originals = original_verdicts(cli.directory, cases, judge, prompts["reference_v5"])
    save(cli.directory / "verified-original-v5-verdicts.json", originals)
    freeze = {"labels_freeze_sha256": digest(cli.freeze), "config_sha256": digest(cli.config),
              "original_manifest_sha256": digest(cli.directory / "original-v5-fetch-manifest.json"),
              "original_verdicts_sha256": digest(cli.directory / "verified-original-v5-verdicts.json"),
              "prompts_sha256": {n: digest(cli.config.parent / p) for n, p in config["prompt_files"].items()}}
    target = cli.directory / "pre-call-freeze.json"
    if target.exists() and json.loads(target.read_text()) != freeze:
        raise ValueError("Comparison changed after its pre-call freeze")
    save(target, freeze)
    save(cli.directory / "client-process.json", {"pid": os.getpid(), "directory": str(cli.directory)})
    (cli.directory / "judging").mkdir(exist_ok=True)
    budget, semaphore = Budget(cli.directory / "judging", config), asyncio.Semaphore(config["max_concurrency"])
    key = load_credentials(Path.home() / ".config/api-keys.env")[judge["api_key_env"]]

    async def one(identity, question, candidate):
        folder = cli.directory / "judging" / identity / "reference_v6"
        folder.mkdir(parents=True, exist_ok=True)
        return await grade_one(identity=identity, candidate=candidate, row=question, swapped=False,
                               judge=judge, config=config, prompt=prompts["reference_v6"], key=key,
                               budget=budget, semaphore=semaphore, directory=folder)

    grades = await asyncio.gather(*(one(c["case"], c["question"], c["candidate"]) for c in cases))
    verdicts = {c["case"]: {"reference_v5": [originals[c["case"]]], "reference_v6": [v]}
                for c, v in zip(cases, grades, strict=True)}
    save(cli.directory / "verdicts.json", verdicts)
    metrics = comparison_metrics(cases, labels, verdicts)
    save(cli.directory / "comparison.json", metrics)
    questions = {question_key(c["question"]): c["question"] for c in cases}
    specs = [(qid, q, name, answer, expected) for qid, q in questions.items()
             for name, answer, expected in (("reference", q["answer"], 7), ("empty", "", 0),
                                             ("irrelevant", "The answer is 42.", 0))]
    checks = await asyncio.gather(*(one(f"control-{qid}-{n}", q, a) for qid, q, n, a, _ in specs))
    controls = [{"question_key": qid, "control": n, "expected": expected,
                 "actual": v["candidate"]["score"], "passed": v["candidate"]["score"] == expected}
                for (qid, _, n, _, expected), v in zip(specs, checks, strict=True)]
    save(cli.directory / "control-results.json", controls)
    save(cli.directory / "bootstrap.json", cluster_intervals(metrics))
    result = {"candidate_selected": select_candidate(metrics, controls),
              "comparison": {m: {k: v for k, v in r.items() if k != "cases"} for m, r in metrics.items()},
              "controls": len(controls), "control_failures": sum(not r["passed"] for r in controls),
              "new_v5_calls": 0, "new_solver_generations": 0, "spent_plus_reserved_usd": budget.total,
              "limits": "Assistant labels, not human labels.40 saved answers,12 development questions,one draw per prompt. Ambiguities retained."}
    save(cli.directory / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "freeze", "config"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(asyncio.run(run(parser.parse_args())), indent=2), flush=True)
