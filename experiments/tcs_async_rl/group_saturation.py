"""Describe initially full-credit groups without selecting a training cutoff."""

import argparse
import collections
import csv
import json
from pathlib import Path

from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.rl_artifacts import file_sha256


def audit(training, baseline):
    questions = {question_key(q): q for q in json.loads((training / "input.json").read_text())["questions"]}
    cache_path = training / "consumed-summary-cache.json"
    cache = json.loads(cache_path.read_text())
    groups, merged, sources = [], collections.defaultdict(list), {}
    for name, entry in cache.items():
        summary = entry["summary"]
        if set(summary["decode_tokens_by_weight_version"]) != {"0"}:
            continue
        sources[name] = entry["sha256"]
        members = summary["by_question"]
        if len(members) != 32 or summary["samples"] != 256:
            raise ValueError("Require complete original-weight batches of32distinct eight-answer groups")
        for key, row in members.items():
            scores = row["scores"]
            if len(scores) != 8 or any(score not in range(8) for score in scores):
                raise ValueError("Require eight valid original rubric scores per question")
            groups.append({"source": name, "question_key": key, "difficulty": questions[key]["difficulty"],
                           "prompt_type": questions[key]["prompt_type"], "full_credit_answers": scores.count(7),
                           "scores": scores})
            merged[key].extend(scores)
    before_path = baseline / "screen-summary.json"
    before = json.loads(before_path.read_text())
    if before["checkpoint_rollout_id"] != -1 or before["optimizer_updates"] != 0:
        raise ValueError("The supplementary screen must use original weights with no updates")
    for row in before["questions"]:
        if row["question_key"] not in questions:
            raise ValueError("Screen question is outside the training-eligible corpus")
        for score, count in row["reward_counts"].items():
            merged[row["question_key"]].extend([float(score)] * count)
    histogram = collections.Counter(row["full_credit_answers"] for row in groups)
    cutoffs = {}
    for cutoff in (0.75, 0.875, 0.9, 1.0):
        excluded = [key for key, scores in merged.items() if scores.count(7) / len(scores) >= cutoff]
        cutoffs[str(cutoff)] = {"excluded_questions": excluded, "count": len(excluded),
                               "excluded_by_type": dict(collections.Counter(questions[key]["prompt_type"]
                                                                            for key in excluded))}
    return {"scope": "Original-weight training groups only. No held-out questions or later trained scores.",
            "groups": groups, "group_histogram": {str(k): histogram[k] for k in range(9)},
            "eligible_questions": len(questions), "original_group_questions": len({g["question_key"] for g in groups}),
            "source_cache_sha256": file_sha256(cache_path), "source_rollout_sha256": sources,
            "supplementary_original_screen_sha256": file_sha256(before_path),
            "supplementary_screen_answers_per_question": 32,
            "combined_original_question_coverage": len(merged),
            "unmeasured_questions": len(questions) - len(merged),
            "candidate_cutoffs_using_all_available_original_answers": cutoffs,
            "limits": "Early groups have8answers each. Supplementary screen has32per question. Coverage is incomplete. "
                      "Cutoffs describe observed proportions, not known solve probabilities. No filter selected."}


def plot(result, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    counts = [result["group_histogram"][str(k)] for k in range(9)]
    axes[0].bar(range(9), counts, color="#0072B2")
    for k, count in enumerate(counts):
        axes[0].text(k, count + 0.4, str(count), ha="center", fontsize=10)
    axes[0].set(title=f"Original weights: {len(result['groups'])} training groups",
                ylabel="Groups (count)", ylim=(0, 1.13 * max(counts)))
    for kind, offset, color, label in (("proof_writing", -0.18, "#0072B2", "Proof writing"),
                                       ("proof_strategy", 0.18, "#D55E00", "Proof strategy")):
        hist = collections.Counter(g["full_credit_answers"] for g in result["groups"] if g["prompt_type"] == kind)
        axes[1].bar([k + offset for k in range(9)], [hist[k] for k in range(9)], width=0.34, color=color, label=label)
    axes[1].set(title="Same groups, split by task type", ylabel="Groups (count)", ylim=(0, None))
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set(xlabel="Answers scoring 7/7 in an eight-answer group", xticks=range(9))
    fig.text(0.5, 0.01, f"{8 * len(result['groups'])} answers on {result['original_group_questions']} distinct "
             "training-eligible questions. Both batches used only weight version 0.\n"
             "No 7/7 answer does not mean zero reward. These are observed counts, without uncertainty intervals.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    for suffix in ("png", "svg"):
        fig.savefig(output / f"initial-group-saturation.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = audit(args.training, args.baseline)
    (args.output / "distribution.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.output / "group-counts.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["full_credit_answers_out_of_8", "groups", "percent_of_groups"])
        for k in range(9):
            count = result["group_histogram"][str(k)]
            writer.writerow([k, count, 100 * count / len(result["groups"])])
    plot(result, args.output)
