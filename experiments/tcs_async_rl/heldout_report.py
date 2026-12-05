"""Package complete held-out answers, frozen statistics and plots for private archival."""

import argparse
import collections
import csv
import gzip
import json
import random
import statistics
from pathlib import Path

from experiments.tcs_async_rl.diagnose_rl import judge_receipts
from experiments.tcs_async_rl.heldout_comparison import compare
from experiments.tcs_async_rl.heldout_controls import select_controls
from experiments.tcs_async_rl.reward_hook import question_key
from experiments.tcs_async_rl.rl_artifacts import file_sha256


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def audit_arm(directory, output, phase, selected):
    complete = json.loads((directory / "screen-complete.json").read_text())
    source = directory / "rollout_data" / Path(complete["responses"]).name
    if file_sha256(source) != complete["responses_sha256"]:
        raise ValueError("Actual answer snapshot differs from its pinned completion receipt")
    questions = {question_key(q): q for q in json.loads((directory / "input.json").read_text())["questions"]}
    summary = json.loads((directory / "screen-summary.json").read_text())
    actual, cache, indices, totals = collections.defaultdict(list), {}, set(), []
    with gzip.open(source, "rt") as stream:
        for line in stream:
            sample = json.loads(line)
            key = sample["metadata"]["question_key"]
            if key not in questions or sample["index"] in indices:
                raise ValueError("Unpinned or duplicate answer")
            indices.add(sample["index"])
            identity = (key, sample["judge_identity"])
            if identity not in cache:
                cache[identity] = judge_receipts(directory, questions[key], sample)
            grade = cache[identity]
            if sample["reward"]["reward"] != grade["order_scores"][0]:
                raise ValueError("Answer reward differs from its actual provider verdict")
            if sample["status"] not in ("completed", "truncated"):
                raise ValueError("Inference failure is not an evaluation answer")
            entry = {"index": sample["index"], "score": sample["reward"]["reward"],
                     "tokens": sample["response_length"], "status": sample["status"],
                     "empty_final": not bool(sample["final_answer"]),
                     "items": grade["candidate_decisions"][0]}
            actual[key].append(entry)
            totals.append(entry)
            if key in selected and sample["index"] == selected[key]:
                save(output / "examples" / f"{key}-{phase}.json",
                     {"selection": "Two seeded questions per conference/category stratum and one frozen answer index per question. Seed20261205. No outcome selection.",
                      "question": questions[key], "sample": sample, "actual_judge": grade})
    if len(indices) != 960 or len(actual) != 120 or any(len(rows) != 8 for rows in actual.values()):
        raise ValueError("Require every one of the120eight-answer groups")
    for row in summary["questions"]:
        counts = collections.Counter(float(item["score"]) for item in actual[row["question_key"]])
        if counts != {float(score): count for score, count in row["reward_counts"].items()}:
            raise ValueError("Provider-verified answers differ from the per-question summary")
    return {"answers": len(totals), "questions": len(actual), "unique_candidate_judgments": len(cache),
            "empty_finals": sum(row["empty_final"] for row in totals),
            "capped": sum(row["status"] == "truncated" for row in totals),
            "mean_tokens": statistics.mean(row["tokens"] for row in totals),
            "by_question": {key: sorted(rows, key=lambda row: row["index"]) for key, rows in actual.items()}}


def frozen_examples(directory, output):
    """Choose question identities from inputs and response IDs without reading scores."""
    bundle = json.loads((directory / "input.json").read_text())
    chosen = [question_key(row) for row in select_controls(bundle["questions"])]
    complete = json.loads((directory / "screen-complete.json").read_text())
    source = directory / "rollout_data" / Path(complete["responses"]).name
    indices = collections.defaultdict(list)
    with gzip.open(source, "rt") as stream:
        for line in stream:
            sample = json.loads(line)
            indices[sample["metadata"]["question_key"]].append(sample["index"])
    rng = random.Random(20261205)
    selected = {key: rng.choice(sorted(indices[key])) for key in chosen}
    save(output / "raw-example-selection.json", {"seed": 20261205, "question_and_answer_indices": selected,
                                                "outcome_based_selection": False})
    return selected


def plots(comparison, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [("all", "All 120 questions"), ("proof_writing", "Proof writing"), ("proof_strategy", "Proof strategy")]
    for metric, axis, multiplier in (("normalized_score", "Mean rubric credit (%)", 100),
                                      ("full_credit_fraction", "Full-credit answers (%)", 100),
                                      ("cap_fraction", "Answers reaching the token cap (%)", 100),
                                      ("mean_response_tokens", "Mean generated output (tokens)", 1)):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for index, (key, _) in enumerate(labels):
            result = comparison["results"][key][metric]
            for phase, offset, color in (("before", -0.18, "#666666"), ("after", 0.18, "#0072B2")):
                axes[0].bar(index + offset, multiplier * result[phase], width=0.34,
                            label=phase.capitalize() if index == 0 else None, color=color)
            lower, upper = result["paired_paper_bootstrap_95_interval"]
            axes[1].vlines(index, multiplier * lower, multiplier * upper, color="#0072B2", linewidth=2)
            axes[1].scatter(index, multiplier * result["change"], color="#0072B2", marker="s", zorder=3)
        axes[0].set(ylim=(0, None), ylabel=axis, title="Original versus 23 RL updates")
        axes[0].legend(frameon=False)
        axes[1].axhline(0, color="#777777", linestyle="--", linewidth=1)
        change_axis = axis.replace("(%)", "(percentage points)")
        axes[1].set(ylabel="After minus before: " + change_axis, title="Paired change and 95% interval")
        for ax in axes:
            ax.set_xticks(range(3), [label for _, label in labels], rotation=15)
        fig.text(0.5, 0.01, "120 held-out questions × 8 answers per model. Paired paper-cluster bootstrap, stratified by conference.\n"
                 "Pointwise intervals. One training seed; judge error is not included.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        for suffix in ("png", "svg"):
            fig.savefig(output / f"heldout-{metric}.{suffix}", dpi=180, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (key, label) in zip(axes, labels[1:], strict=True):
        for phase, offset, color in (("before", -0.18, "#666666"), ("after", 0.18, "#0072B2")):
            counts = comparison["results"][key]["score_counts"][phase]
            ax.bar([score + offset for score in range(8)], [counts.get(str(float(score)), 0) for score in range(8)],
                   width=0.34, color=color, label=phase.capitalize())
        ax.set(title=label, xlabel="Rubric score (points out of 7)", xticks=range(8), ylim=(0, None))
    axes[0].set_ylabel("Answers (480 per condition)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"heldout-score-distributions.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    points = comparison["questions"]
    maximum = max(25, 110 * max(max(row["before"]["mean_reward"], row["after"]["mean_reward"]) / 7 for row in points))
    for kind, marker, label in (("proof_writing", "o", "Proof writing"), ("proof_strategy", "^", "Proof strategy")):
        rows = [row for row in points if row["prompt_type"] == kind]
        ax.scatter([100 * row["before"]["mean_reward"] / 7 for row in rows],
                   [100 * row["after"]["mean_reward"] / 7 for row in rows],
                   color="#0072B2", marker=marker, alpha=0.65, label=label)
    ax.plot([0, maximum], [0, maximum], color="#777777", linestyle="--")
    ax.set(xlim=(0, maximum), ylim=(0, maximum), xlabel="Original mean rubric credit (%)",
           ylabel="After 23 updates: mean rubric credit (%)", title="Matched means for all 120 questions")
    ax.set_aspect("equal")
    ax.legend(frameon=False)
    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(output / f"heldout-per-question.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def question_table(comparison, output):
    rows = []
    for row in comparison["questions"]:
        value = {key: row[key] for key in ("question_key", "paper_id", "cohort", "prompt_type")}
        for phase in ("before", "after"):
            value[phase + "_normalized_score"] = row[phase]["mean_reward"] / 7
            for key in ("full_credit", "capped", "mean_response_tokens"):
                value[phase + "_" + key] = row[phase][key]
        rows.append(value)
    with (output / "per-question.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def package(before, after, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "examples").mkdir(exist_ok=True)
    summaries, provenance = [], {}
    for phase, directory in (("before", before), ("after", after)):
        acceptance = json.loads((directory / "runtime-acceptance.json").read_text())
        publication = json.loads((directory / "archive-publication.json").read_text())
        if not acceptance["runtime_acceptance_passed"] or publication.get("verified") is not True:
            raise ValueError("Both actual runs must pass validation and immutable archival first")
        summaries.append(json.loads((directory / "screen-summary.json").read_text()))
        provenance[phase] = {"submission": json.loads((directory / "submission.json").read_text()),
                             "archive": publication, "acceptance": acceptance["checks"],
                             "completion": json.loads((directory / "screen-complete.json").read_text()),
                             "summary_sha256": file_sha256(directory / "screen-summary.json")}
    result = compare(*summaries, json.loads((before / "input.json").read_text()))
    save(output / "comparison.json", result)
    selected = frozen_examples(before, output)
    details = {phase: audit_arm(directory, output, phase, selected)
               for phase, directory in (("before", before), ("after", after))}
    if len(list((output / "examples").glob("*.json"))) != 16:
        raise ValueError("The frozen proof packet lacks one of its16paired examples")
    save(output / "answer-audit.json", details)
    save(output / "provenance.json", provenance)
    question_table(result, output)
    plots(result, output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    package(**vars(parser.parse_args()))
