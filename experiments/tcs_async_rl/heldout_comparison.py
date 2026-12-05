"""Compare the frozen120-question test using paired paper-cluster uncertainty."""

import argparse
import collections
import json
import math
import random
import statistics
from pathlib import Path

from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.rl_artifacts import file_sha256

METRICS = {"normalized_score": ("mean_reward", 7), "full_credit_fraction": ("full_credit", 8),
           "cap_fraction": ("capped", 8), "mean_response_tokens": ("mean_response_tokens", 1)}


def validate_arm(summary, questions):
    rows = summary["questions"]
    if (summary["optimizer_updates"] != 0 or summary["answers"] != 960 or len(rows) != 120
            or summary.get("evaluation_split") != "held_out_test"
            or summary["grade_method"] != "reference_guided" or summary["judge_reasoning_effort"] != "high"
            or len({row["question_key"] for row in rows}) != 120
            or {row["question_key"] for row in rows} != set(questions)):
        raise ValueError("Expected all120pinned held-out questions and960real grades")
    for row in rows:
        counts = {float(score): count for score, count in row["reward_counts"].items()}
        if (row["answers"] != 8 or len(counts) != len(row["reward_counts"])
                or any(not math.isfinite(score) or not 0 <= score <= 7 for score in counts)
                or any(type(count) is not int or count < 1 for count in counts.values())
                or sum(counts.values()) != 8 or counts.get(7, 0) != row["full_credit"]
                or counts.get(0, 0) != row["zero"]
                or not math.isclose(sum(score * count for score, count in counts.items()) / 8, row["mean_reward"])
                or type(row["capped"]) is not int or not 0 <= row["capped"] <= 8
                or not math.isfinite(row["mean_response_tokens"]) or row["mean_response_tokens"] < 0):
            raise ValueError("Per-question grades do not match the complete eight-answer histogram")
        original = questions[row["question_key"]]
        if any(row[field] != original[field] for field in ("paper_id", "prompt_type", "difficulty")):
            raise ValueError("A question's metadata differs from its frozen source")


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def paired_paper_interval(rows, *, metric, seed=20261205, resamples=10000):
    """Keep all questions in a sampled paper together and preserve conference strata."""
    if not rows or metric not in METRICS or type(seed) is not int or type(resamples) is not int or resamples < 1:
        raise ValueError("Require paired rows, a declared metric and a positive explicit bootstrap size")
    field, divisor = METRICS[metric]
    strata = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in rows:
        difference = (row["after"][field] - row["before"][field]) / divisor
        strata[row["cohort"]][row["paper_id"]].append(difference)
    clusters = [[(sum(values), len(values)) for _, values in sorted(papers.items())]
                for _, papers in sorted(strata.items())]
    rng, draws = random.Random(seed), []
    for _ in range(resamples):
        total, questions = 0.0, 0
        for papers in clusters:
            for _ in papers:
                value, count = rng.choice(papers)
                total += value
                questions += count
        draws.append(total / questions)
    before = statistics.mean(row["before"][field] / divisor for row in rows)
    after = statistics.mean(row["after"][field] / divisor for row in rows)
    return {"before": before, "after": after, "change": after - before,
            "paired_paper_bootstrap_95_interval": [percentile(draws, 0.025), percentile(draws, 0.975)],
            "questions": len(rows), "papers": sum(len(papers) for papers in strata.values()),
            "conference_clusters": {key: len(value) for key, value in strata.items()},
            "seed": seed, "resamples": resamples}


def compare(before, after, bundle):
    questions = {question_key(row): row for row in bundle["questions"]}
    validate_arm(before, questions)
    validate_arm(after, questions)
    for key in ("dataset_sha256", "judge_prompt_sha256", "judge_config_sha256", "sampling"):
        if before[key] != after[key]:
            raise ValueError("Held-out comparison changed questions, grading or inference settings")
    if before["checkpoint_rollout_id"] != -1 or after["checkpoint_rollout_id"] != 22:
        raise ValueError("Expected the frozen original-versus-actual22comparison")
    later = {row["question_key"]: row for row in after["questions"]}
    rows = [{"question_key": first["question_key"], "paper_id": first["paper_id"],
             "cohort": questions[first["question_key"]]["cohort"], "prompt_type": first["prompt_type"],
             "before": first, "after": later[first["question_key"]]} for first in before["questions"]]
    subsets = {"all": rows, **{kind: [row for row in rows if row["prompt_type"] == kind]
                              for kind in ("proof_writing", "proof_strategy")}}
    results = {name: {metric: paired_paper_interval(members, metric=metric) for metric in METRICS}
               for name, members in subsets.items()}
    for name, members in subsets.items():
        results[name]["score_counts"] = {phase: score_histogram(members, phase) for phase in ("before", "after")}
        results[name]["mean_best_of_8_credit"] = {phase: statistics.mean(
            max(float(score) for score in row[phase]["reward_counts"]) / 7 for row in members)
            for phase in ("before", "after")}
        results[name]["questions_with_any_full_credit"] = {phase: sum(row[phase]["full_credit"] > 0 for row in members)
                                                          for phase in ("before", "after")}
    return {"primary_contrast": "all/normalized_score", "results": results, "questions": rows,
            "uncertainty": "Pointwise95%paired paper-cluster bootstrap, stratified by conference. Category intervals resample their own paper subsets. One training seed; no judge-error or training-seed uncertainty. Secondary comparisons unadjusted."}


def score_histogram(rows, phase):
    counts = collections.Counter({float(score): 0 for score in range(8)})
    for row in rows:
        counts.update({float(score): count for score, count in row[phase]["reward_counts"].items()})
    return {str(score): count for score, count in sorted(counts.items())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    summaries = []
    for directory in (args.before, args.after):
        acceptance = json.loads((directory / "runtime-acceptance.json").read_text())
        if not acceptance["runtime_acceptance_passed"]:
            raise ValueError("Both actual evaluations must pass runtime acceptance first")
        summary = json.loads((directory / "screen-summary.json").read_text())
        if file_sha256(directory / "input.json") != summary["dataset_sha256"]:
            raise ValueError("Actual screen input differs from its receipt")
        summaries.append(summary)
    result = compare(*summaries, json.loads((args.before / "input.json").read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
