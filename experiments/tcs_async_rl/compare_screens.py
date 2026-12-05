"""Compare fixed-question checkpoint screens under the same grading recipe.

These are descriptive observations from one sampling run per checkpoint. The
questions can enter training. Neither this table nor its plots measure held-out
generalization or seed-level uncertainty.
"""

import argparse
import csv
import json
import math
import shutil
import statistics
from pathlib import Path

from experiments.tcs_async_rl.rl_artifacts import file_sha256
from experiments.tcs_async_rl.toy_countdown_stochastic_analysis import paired_change


def validate_summary(summary):
    rows = summary["questions"]
    if (
        summary["optimizer_updates"] != 0
        or summary["grade_method"] != "reference_guided"
        or summary["judge_reasoning_effort"] != "high"
        or summary["answers"] != 384
        or len(rows) != 12
        or len({row["question_key"] for row in rows}) != 12
        or sorted(row["difficulty"] for row in rows) != ["easy"] * 6 + ["medium"] * 6
    ):
        raise ValueError("Expected a complete fixed twelve-question Luna-high screen")
    for row in rows:
        counts = {float(score): count for score, count in row["reward_counts"].items()}
        if (
            row["answers"] != 32
            or not counts
            or len(counts) != len(row["reward_counts"])
            or any(not math.isfinite(score) or not 0 <= score <= 7 for score in counts)
            or any(type(count) is not int or count <= 0 for count in counts.values())
            or sum(counts.values()) != 32
            or counts.get(7, 0) != row["full_credit"]
            or not math.isclose(sum(score * count for score, count in counts.items()) / 32, row["mean_reward"])
            or type(row["capped"]) is not int
            or not 0 <= row["capped"] <= 32
            or not math.isfinite(row["mean_response_tokens"])
            or row["mean_response_tokens"] < 0
        ):
            raise ValueError("Screen summary differs from its per-question score counts")


def compare(before, after=None):
    validate_summary(before)
    if after is not None:
        validate_summary(after)
        for key in ("dataset_sha256", "judge_prompt_sha256", "judge_config_sha256", "sampling"):
            if before[key] != after[key]:
                raise ValueError("Screen comparison changed its questions or grading recipe")
        if after["checkpoint_rollout_id"] <= before["checkpoint_rollout_id"]:
            raise ValueError("The after screen must use a later saved checkpoint")
        if {row["question_key"] for row in before["questions"]} != {row["question_key"] for row in after["questions"]}:
            raise ValueError("Screen comparison has different question identities")
    later = {row["question_key"]: row for row in after["questions"]} if after else {}
    rows, indices = [], {"easy": 0, "medium": 0}
    for first in before["questions"]:
        last = later.get(first["question_key"])
        difficulty = first["difficulty"]
        indices[difficulty] += 1
        if last and any(first[key] != last[key] for key in ("paper_id", "difficulty")):
            raise ValueError("Question metadata changed between screens")
        row = {
            "label": f"{difficulty[0].upper()}{indices[difficulty]}",
            "question_key": first["question_key"],
            "paper_id": first["paper_id"],
            "difficulty": difficulty,
        }
        for key in ("mean_reward", "full_credit", "capped", "mean_response_tokens"):
            row[f"before_{key}"] = first[key]
            row[f"after_{key}"] = last[key] if last else None
            row[f"change_{key}"] = last[key] - first[key] if last else None
        rows.append(row)
    aggregates = {}
    for difficulty in indices:
        members = [row for row in rows if row["difficulty"] == difficulty]
        aggregates[difficulty] = {
            "questions": len(members),
            "answers_per_checkpoint": 32 * len(members),
            **{
                f"{phase}_mean_reward": (
                    statistics.mean(row[f"{phase}_mean_reward"] for row in members)
                    if phase == "before" or after
                    else None
                )
                for phase in ("before", "after", "change")
            },
        }
    return {"questions": rows, "by_difficulty": aggregates, "paired": after is not None}


def paired_question_intervals(result, *, seed, resamples):
    """Resample matched question means, keeping the two difficulty strata apart."""
    if not result["paired"]:
        raise ValueError("Paired uncertainty requires two complete checkpoint screens")
    if type(seed) is not int or type(resamples) is not int or resamples <= 0:
        raise ValueError("Use an explicit integer bootstrap seed and positive resample count")
    by_difficulty = {}
    for difficulty in ("easy", "medium"):
        members = [row for row in result["questions"] if row["difficulty"] == difficulty]
        estimates = {}
        for metric, field, divisor in (
            ("mean_reward", "mean_reward", 1),
            ("full_credit_fraction", "full_credit", 32),
            ("cap_fraction", "capped", 32),
        ):
            before = {row["question_key"]: row[f"before_{field}"] / divisor for row in members}
            after = {row["question_key"]: row[f"after_{field}"] / divisor for row in members}
            estimates[metric] = paired_change(before, after, seed=seed, resamples=resamples)
        by_difficulty[difficulty] = estimates
    return {
        "method": "Percentile paired question bootstrap, stratified by difficulty",
        "confidence_level": 0.95,
        "seed": seed,
        "resamples": resamples,
        "evaluation_runs_per_checkpoint": 1,
        "training_seed_uncertainty_measured": False,
        "not_a_causal_effect_estimate": True,
        "by_difficulty": by_difficulty,
    }


def plot_paired_intervals(intervals, output, *, title="Matched-question change: after minus before"):
    import matplotlib.pyplot as plt

    for metric, label, bound in (
        ("mean_reward", "Change in mean rubric score (points)", 7),
        ("full_credit_fraction", "Change in full-credit fraction", 1),
        ("cap_fraction", "Change in capped-answer fraction", 1),
    ):
        fig, ax = plt.subplots(figsize=(7, 5))
        for position, difficulty in enumerate(("easy", "medium")):
            estimate = intervals["by_difficulty"][difficulty][metric]
            lower, upper = estimate["paired_question_bootstrap_95_interval"]
            ax.vlines(position, lower, upper, color="#0072B2", linewidth=2)
            ax.hlines([lower, upper], position - 0.05, position + 0.05, color="#0072B2")
            ax.scatter(position, estimate["change"], color="#0072B2", marker="s", zorder=3)
        ax.axhline(0, color="#777777", linestyle="--", linewidth=1)
        ax.set(xticks=[0, 1], xticklabels=["Easy (6 questions)", "Medium (6 questions)"],
               ylabel=label, ylim=(-bound, bound), xlim=(-0.5, 1.5))
        ax.set_title(title)
        fig.text(0.5, 0.015, "95% paired question-bootstrap intervals. One training seed.\n"
                 "Development questions; no untreated continuation control.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.075, 1, 1))
        for suffix in ("png", "svg"):
            fig.savefig(output / f"screen-change-{metric}.{suffix}", dpi=180, bbox_inches="tight")
        plt.close(fig)


def plot_comparison(result, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = result["questions"]
    for key, axis, maximum in (
        ("mean_reward", "Mean rubric score (points)", 7.15),
        ("full_credit", "Full-credit answers out of 32", 33),
        ("capped", "Answers reaching the 90,000-token limit, out of 32", 33),
        ("mean_response_tokens", "Mean generated response length (tokens)", None),
    ):
        fig, ax = plt.subplots(figsize=(9, 7))
        positions = list(range(len(rows)))
        ax.scatter([row[f"before_{key}"] for row in rows], positions, color="#666666", label="Before training")
        if result["paired"]:
            for index, row in enumerate(rows):
                ax.plot([row[f"before_{key}"], row[f"after_{key}"]], [index, index], color="#BBBBBB", zorder=0)
            ax.scatter(
                [row[f"after_{key}"] for row in rows], positions, color="#0072B2", marker="s", label="After training"
            )
        ax.set(
            xlabel=axis,
            yticks=positions,
            yticklabels=[f"{row['label']} ({row['difficulty']})" for row in rows],
            xlim=(0, maximum),
        )
        ax.set_title("Fixed-question checkpoint screen under Luna high", pad=40)
        ax.invert_yaxis()
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False)
        fig.text(
            0.5,
            0.01,
            "32 answers per question. One sampling run per checkpoint. No inferential error bars.",
            ha="center",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(output / f"screen-{key}.png", dpi=180, bbox_inches="tight")
        fig.savefig(output / f"screen-{key}.svg", bbox_inches="tight")
        plt.close(fig)


def write_report(result, output):
    lines = [
        "# Fixed-question checkpoint screen",
        "",
        "This screen asks whether the saved Qwen3.5-4B policy changes its scores on the same twelve questions.",
        "Each checkpoint generates 32 answers per question, on six easy and six medium questions.",
        "GPT-6 Luna at high effort grades the final answer against the supplied reference and weighted binary rubric.",
        "Scores range from zero to seven points. The input, grading recipe and sampling settings must match.",
        "",
        "| Difficulty | Questions | Answers per checkpoint | Before mean | After mean | Change |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for difficulty, values in result["by_difficulty"].items():
        scores = [
            f"{values[f'{phase}_mean_reward']:.3f}" if values[f"{phase}_mean_reward"] is not None else "Unrun"
            for phase in ("before", "after", "change")
        ]
        lines.append(
            f"| {difficulty} | {values['questions']} | {values['answers_per_checkpoint']} | {' | '.join(scores)} |"
        )
    intervals = result.get("paired_question_intervals")
    if intervals is not None:
        lines.extend([
            "", "The following descriptive intervals resample matched questions within each difficulty.",
            f"They use {intervals['resamples']:,} resamples with seed {intervals['seed']}.",
            "They do not measure uncertainty across training seeds or isolate any individual training setting's causal effect.",
            "", "| Difficulty | Metric | After minus before | 95% question-bootstrap interval |",
            "|---|---|---:|---:|",
        ])
        for difficulty, estimates in intervals["by_difficulty"].items():
            for metric, estimate in estimates.items():
                lower, upper = estimate["paired_question_bootstrap_95_interval"]
                lines.append(f"| {difficulty} | {metric.replace('_', ' ')} | {estimate['change']:.3f} | [{lower:.3f}, {upper:.3f}] |")
    lines.extend(
        [
            "",
            "One sampling run per checkpoint does not measure uncertainty across training seeds.",
            ("Per-question plots show observed values. Separate change plots show the question-bootstrap intervals."
             if intervals is not None else "The plots are descriptive and have no inferential error bars."),
            "These are training-eligible development questions. Source configurations record actual training exposure.",
            "These scores do not measure held-out generalization. FOCS 2026 and STOC 2026 remain sealed.",
            "The judge was checked against assistant audits, without independent human calibration.",
            "",
            "Every question has one uniformly selected raw answer per checkpoint below.",
            "An example is an individual answer, not its question's mean score.",
            "The labels E and M identify easy and medium questions. Full paper names are in the CSV.",
            "",
            "| Question | Before mean | Before raw answer | After mean | After raw answer |",
            "|---|---:|---|---:|---|",
        ]
    )
    for row in result["questions"]:
        after = f"{row['after_mean_reward']:.3f}" if result["paired"] else "Unrun"
        raw = f"[Answer](examples/{row['label']}-after.json)" if result["paired"] else "Unrun"
        lines.append(
            f"| {row['label']} | {row['before_mean_reward']:.3f} | [Answer](examples/{row['label']}-before.json) | {after} | {raw} |"
        )
    lines.extend(["", "[Per-question numeric values](per-question.csv). [Source fingerprints](comparison.json).", ""])
    (output / "README.md").write_text("\n".join(lines))


def write_comparison(before_directory, after_directory, output, *, bootstrap_seed=None, bootstrap_resamples=None):
    summaries = [json.loads((before_directory / "screen-summary.json").read_text())]
    if after_directory:
        summaries.append(json.loads((after_directory / "screen-summary.json").read_text()))
    result = compare(*summaries)
    if bootstrap_seed is not None or bootstrap_resamples is not None:
        result["paired_question_intervals"] = paired_question_intervals(
            result, seed=bootstrap_seed, resamples=bootstrap_resamples
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "examples").mkdir(exist_ok=True)
    provenance = []
    for phase, directory, summary in zip(
        ("before", "after"), (before_directory, after_directory), summaries, strict=False
    ):
        provenance.append(
            {
                "phase": phase,
                "checkpoint_rollout_id": summary["checkpoint_rollout_id"],
                "summary_sha256": file_sha256(directory / "screen-summary.json"),
                "responses_sha256": summary["responses_sha256"],
            }
        )
        examples = {row["question_key"]: row["seeded_example"] for row in summary["questions"]}
        for row in result["questions"]:
            source = directory / examples[row["question_key"]]
            if source.resolve().parent != (directory / "seeded-examples").resolve():
                raise ValueError("Raw example escaped the screen example directory")
            shutil.copyfile(source, output / "examples" / f"{row['label']}-{phase}.json")
    result.update(
        provenance=provenance,
        dataset_sha256=summaries[0]["dataset_sha256"],
        judge_prompt_sha256=summaries[0]["judge_prompt_sha256"],
    )
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output / "per-question.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["questions"][0]))
        writer.writeheader()
        writer.writerows(result["questions"])
    plot_comparison(result, output)
    if "paired_question_intervals" in result:
        plot_paired_intervals(result["paired_question_intervals"], output)
    write_report(result, output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-seed", type=int)
    parser.add_argument("--bootstrap-resamples", type=int)
    cli = parser.parse_args()
    print(json.dumps(write_comparison(cli.before, cli.after, cli.output,
                                     bootstrap_seed=cli.bootstrap_seed,
                                     bootstrap_resamples=cli.bootstrap_resamples), indent=2))
