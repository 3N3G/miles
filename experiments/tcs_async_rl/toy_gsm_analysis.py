"""Analyze frozen GSM8K toy trials using native evaluation times and paired scores."""

import argparse
import json
import random
import statistics
from pathlib import Path

from experiments.tcs_async_rl.gsm8k_artifacts import write_json
from experiments.tcs_async_rl.gsm8k_results import paired_accuracy
from experiments.tcs_async_rl.gsm8k_time_comparison import allocation_clock, join_evaluation_times
from experiments.tcs_async_rl.native_metrics import read_native_metrics


def summarize(directory):
    frozen = json.loads((directory / "toy-finalization.json").read_text())
    if not frozen["coverage"]["all_source_traces_covered"] or not frozen["wandb"]["passed"]:
        raise ValueError("Unverified source trial")
    config = json.loads((directory / "approved-config.json").read_text())
    resolved = json.loads((directory / "resolved-config.json").read_text())
    start, end, seconds = allocation_clock(frozen["scheduler"], "America/Chicago")
    summaries = [json.loads(path.read_text()) for path in (directory / "evaluations").glob("*.json")]
    events = [json.loads(line) for line in (directory / "events/rollout_executor.jsonl").open()]
    points = join_evaluation_times(summaries, events, start, end, config["allocation"]["physical_gpus"])
    before, after = points[0], points[-1]
    if after["optimizer_updates"] != frozen["optimizer_updates"]:
        raise ValueError("Timed curve omits the final checkpoint")
    paired = paired_accuracy(before["scores"], after["scores"], seed=20261129)
    paired.pop("bonferroni_two_comparisons_p")
    native = read_native_metrics(directory, allow_pending=True, require_publication=True)
    return {"trial": directory.name, "arm": resolved["arm"], "seed": config["seed"],
            "evaluation_overlaps_training": config["partitions"].get("evaluation_overlaps_training", False),
            "allocated_seconds": seconds, "optimizer_updates": frozen["optimizer_updates"],
            "learning_rate": config["shared"]["lr"], "paired": paired,
            "curve": [{k: v for k, v in point.items() if k != "scores"} for point in points],
            "native": native, "hf": json.loads((directory / "final-publication.json").read_text()),
            "wandb": frozen["wandb"]["url"]}


def seed_summary(rows):
    result = {}
    for arm in sorted({row["arm"] for row in rows}):
        values = [row["paired"]["change"] for row in rows if row["arm"] == arm]
        rng = random.Random(20261129)
        boot = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(10000))
        result[arm] = {"seeds": len(values), "individual_changes": values,
                       "mean_change": statistics.mean(values),
                       "observed_seed_bootstrap_95_interval": [boot[250], boot[9750]] if len(values) > 1 else None,
                       "limit": "Resamples only the observed training seeds. Few seeds and inference variation limit precision."}
    return result


def plots(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"reference": "#0072B2", "cispo": "#D55E00"}
    labels = {"reference": "GRPO", "cispo": "CISPO"}
    overlap = {row.get("evaluation_overlaps_training", False) for row in rows}
    if len(overlap) != 1:
        raise ValueError("Plot training-subset accuracy separately from development accuracy")
    accuracy_label = "Training-subset exact accuracy (%)" if overlap == {True} else "Development exact accuracy (%)"
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    for name, key, ylabel in [
        ("accuracy-time", None, accuracy_label),
        ("entropy-updates", "train/full_policy_entropy", "Policy entropy (nats/token)"),
        ("reference-kl-updates", "train/kl_loss", "Reference KL estimate (nats/token)"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
        used = set()
        for row in rows:
            arm = row["arm"]
            label = labels[arm] if arm not in used else None
            used.add(arm)
            if key is None:
                x = [p["elapsed_seconds"] / 60 for p in row["curve"]]
                y = [p["accuracy"] * 100 for p in row["curve"]]
                ax.plot(x, y, color=colors[arm], alpha=.65, marker=".", label=label)
            else:
                values = [point for point in row["native"] if key in point]
                ax.plot([p["optimizer_step"] + 1 for p in values], [p[key] for p in values],
                        color=colors[arm], alpha=.65, label=label)
        ax.set(xlabel="Allocated GPU time (minutes, one GPU)" if key is None else "Completed optimizer updates",
               ylabel=ylabel)
        if key is None:
            ax.set_ylim(0, 100)
        else:
            ax.set_ylim(bottom=0)
        ax.grid(alpha=.2)
        ax.legend()
        fig.savefig(output / f"{name}.png", dpi=180)
        fig.savefig(output / f"{name}.pdf")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for row in rows:
        arm, paired = row["arm"], row["paired"]
        x = row["seed"] - 1700 + (-.12 if arm == "reference" else .12)
        lo, hi = paired["paired_problem_bootstrap_95_interval"]
        ax.errorbar(x, paired["change"] * 100,
                    yerr=[[100 * (paired["change"] - lo)], [100 * (hi - paired["change"])]],
                    color=colors[arm], marker="o", capsize=4,
                    label=labels[arm] if row["seed"] == min(r["seed"] for r in rows) else None)
    ax.axhline(0, color="black", linewidth=.8)
    seeds = sorted({row["seed"] for row in rows})
    ax.set(xticks=[seed - 1700 for seed in seeds], xticklabels=[str(seed) for seed in seeds],
           xlabel="Training seed", ylabel="Final minus initial accuracy (percentage points)")
    ax.grid(axis="y", alpha=.2)
    ax.legend()
    fig.savefig(output / "paired-gains.png", dpi=180)
    fig.savefig(output / "paired-gains.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [summarize(directory) for directory in args.directory]
    write_json(args.output / "analysis.json", {"trials": rows, "seed_summary": seed_summary(rows),
               "significance_claims": False, "bootstrap_seed": 20261129})
    plots(rows, args.output)
    print(json.dumps(seed_summary(rows), indent=2))
