"""Plot exact matched-screen score counts, checking every question against its summary."""

import argparse
import collections
import csv
import json
from pathlib import Path

from experiments.tcs_async_rl.rl_artifacts import file_sha256


def plot(audit_path, before_path, after_path, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    audit = json.loads(audit_path.read_text())
    summaries = {phase: json.loads(path.read_text())
                 for phase, path in (("before", before_path), ("after", after_path))}
    counts = {}
    for phase in ("before", "after"):
        rows = audit[phase]["rows"]
        assert len(rows) == 384 and len({row["sample_index"] for row in rows}) == 384
        assert all(row["reward"] in range(8) for row in rows)
        for question in summaries[phase]["questions"]:
            group = [row for row in rows if row["question_key"] == question["question_key"]]
            expected = {int(float(score)): count for score, count in question["reward_counts"].items()}
            assert dict(collections.Counter(int(row["reward"]) for row in group)) == expected
            assert len(group) == 32
        for difficulty in ("easy", "medium"):
            members = [row for row in rows if row["difficulty"] == difficulty]
            assert len(members) == 192
            counts[phase, difficulty] = collections.Counter(int(row["reward"]) for row in members)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "score-counts.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["difficulty", "score", "before_count", "after_count", "before_percent", "after_percent"])
        for difficulty in ("easy", "medium"):
            for score in range(8):
                before, after = counts["before", difficulty][score], counts["after", difficulty][score]
                writer.writerow([difficulty, score, before, after, 100 * before / 192, 100 * after / 192])
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    for ax, difficulty in zip(axes, ("easy", "medium"), strict=True):
        for phase, offset, color, label in (
            ("before", -0.19, "#777777", "Original weights"),
            ("after", 0.19, "#0072B2", "After 23 RL updates"),
        ):
            bars = ax.bar([score + offset for score in range(8)],
                          [counts[phase, difficulty][score] for score in range(8)],
                          width=0.36, color=color, label=label, zorder=3)
            annotations = ax.bar_label(bars, labels=[str(int(bar.get_height())) if bar.get_height() else "" for bar in bars],
                                       padding=3, fontsize=9)
            for bar, annotation in zip(bars, annotations, strict=True):
                if phase == "after" and bar.get_height() >= 100:
                    annotation.set_position((0, 14))
        ax.set(title=difficulty.title() + " (192 answers per checkpoint)", xlabel="Rubric score (0–7)", xticks=list(range(8)),
               xlim=(-0.65, 7.65), ylim=(0, 140), yticks=list(range(0, 141, 20)))
        ax.grid(axis="y", color="#E5E5E5", zorder=0)
    axes[0].set_ylabel("Number of answers")
    fig.suptitle("Rubric-score distributions: original vs trained Qwen3.5-4B", fontsize=16, y=0.99)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=2, frameon=False)
    fig.text(0.5, 0.015, "Six fixed questions per difficulty × 32 answers. One training seed. Training-eligible questions.\n"
             "Zero scores fall in both difficulties. Full-credit counts change by one answer each.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.79, wspace=0.08)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"rubric-score-distributions.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    result = {"input_sha256": {str(path): file_sha256(path) for path in (audit_path, before_path, after_path)},
              "answers_per_difficulty_per_phase": 192, "all_question_histograms_match": True,
              "score_counts": {difficulty: {phase: [counts[phase, difficulty][i] for i in range(8)]
                                            for phase in ("before", "after")}
                               for difficulty in ("easy", "medium")},
              "error_bars": "None. These are observed counts, not population-frequency estimates.",
              "new_inference_or_judge_calls": 0}
    (output / "distribution-provenance.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "before-summary", "after-summary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(plot(args.audit, args.before_summary, args.after_summary, args.output)))
