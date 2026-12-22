"""Render the strategy training diagnostics and the combined reward history."""

import argparse
import datetime
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).parent / "evidence"
BLUE = "#0072B2"
ORANGE = "#C44E00"


def read(name):
    return json.loads((ROOT / name).read_text())


def reward_series():
    """Join the audits on native optimizer ID, excluding inherited history and failed attempts."""
    pilot = read("strategy_terminal_20261219.json")
    resumed = read("strategy_repair_terminal_20261220.json")
    last = read("strategy_transport_interruption_20261220.json")
    batches = {r["step"]: r["strata"]["all"] for r in pilot["analysis"]["updates"]}
    batches.update({int(i): r["all"] for i, r in resumed["analysis"]["by_update"].items()})
    batches.update({int(i): r for i, r in last["batches"].items()})
    scores = []
    for run in (pilot, resumed, last):
        if run["wandb"]["history_rows"] != len(run["native"]):
            raise ValueError("W&B history differs from the native update count")
        for row in run["native"]:
            step = row["optimizer_step"]
            score = row["rollout/episode_raw_reward"]
            if step != len(scores) or row["train/step"] != step or row["rollout/step"] != step:
                raise ValueError(f"Nonconsecutive or misaligned optimizer step {step}")
            if row["rollout/num_training_samples"] != 128 or not 0 <= score <= 7:
                raise ValueError(f"Unexpected batch size or reward at step {step}")
            if score != row["rollout/raw_reward"] or score != batches[step]["mean"]:
                raise ValueError(f"Reward differs from consumed answers at step {step}")
            scores.append(score)
    if len(scores) != last["wandb"]["last_verified_optimizer_step"] + 1:
        raise ValueError("Reward history ends at the wrong step")
    return [(i, score, statistics.mean(scores[i - 9 : i + 1]) if i >= 9 else None) for i, score in enumerate(scores)]


def reward_plot():
    """Plot the selected batches, using only complete ten-update windows."""
    rows = reward_series()
    steps, scores, smooth = zip(*rows, strict=True)
    with plt.rc_context({"pdf.use14corefonts": True, "font.family": "Helvetica", "font.size": 11}):
        fig, ax = plt.subplots(figsize=(7.5, 4.15))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.6, color="#dddddd")
        ax.plot(steps, scores, "o-", markersize=3, linewidth=1.1, color="#5683a7", label="Batch mean")
        ax.plot(steps[9:], smooth[9:], color="#b44709", linewidth=2.4, label="Trailing 10-step mean")
        ax.set(
            xlim=(-0.5, 55),
            xticks=[0, 10, 20, 30, 40, 50, 54],
            ylim=(0, 2.5),
            yticks=[0, 0.5, 1, 1.5, 2, 2.5],
            xlabel="Optimizer step",
            ylabel="Mean rubric score (out of 7)",
        )
        ax.set_title("Qwen3.5-4B training reward on proof strategy", loc="left", pad=10)
        ax.legend(loc="upper left", ncol=2, frameon=False)
        ax.text(
            0,
            -0.26,
            "Each step used 16 groups of 8 answers after filtering. The question mix varied by step.",
            transform=ax.transAxes,
            fontsize=10,
        )
        fig.savefig(
            ROOT / "strategy_reward_20261222.pdf", bbox_inches="tight", pad_inches=0.08, metadata={"CreationDate": None}
        )
        plt.close(fig)


def resumed_series():
    """Count groups generated and consumed on the resumed allocation, excluding the buffer."""
    audit = read("strategy_repair_terminal_20261220.json")
    startup = read("strategy_repair_startup_20261220.json")
    start = datetime.datetime.fromisoformat(startup["operation"]["allocation_start_utc"])
    analysis = audit["analysis"]
    count = 0
    points = []
    for publication in audit["publications"]:
        step = publication["step"]
        count += analysis["by_update"][str(step)]["hard"]["varied"]
        if step == startup["operation"]["first_new_optimizer_id"]:
            count -= analysis["panels"]["carry"]["hard"]["varied"]
        elapsed = datetime.datetime.fromisoformat(publication["publication"]) - start
        points.append((elapsed.total_seconds() * 8 / 3600, count))
    assert count == analysis["panels"]["consumed_current_only"]["hard"]["varied"]
    assert points[-1][0] <= analysis["gpu_hours"]
    return audit, points, analysis["gpu_hours"]


def training_plots(*, resumed=False):
    if resumed:
        audit, strategy, duration = resumed_series()
        suffix = "repair_20261220"
    else:
        audit = read("strategy_terminal_20261219.json")
        strategy = [
            (r["wall_minutes_since_start"] * 8 / 60, r["cumulative_varied_hard"])
            for r in audit["analysis"]["updates"]
        ]
        duration = audit["progress"]["gpu_hours"]
        suffix = "20261219"
    prior = read("strategy_finalization_20261219.json")["prior_comparison"]["published"]
    plt.rcParams.update(
        {
            "pdf.use14corefonts": True,
            "font.family": "Helvetica",
            "font.size": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.axisbelow": True,
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.45), layout="constrained")
    for color, label, points, end in (
        (
            BLUE,
            "Resumed strategy" if resumed else "Strategy only",
            strategy,
            duration,
        ),
        (
            ORANGE,
            "Mixed tasks",
            [(r["gpu_hours"], sum(s["varied_hard"] for s in prior[: i + 1])) for i, r in enumerate(prior)],
            read("medium_hard_terminal_20261209.json")["actual_gpu_hours"],
        ),
    ):
        count = points[-1][1]
        hours, counts = zip((0, 0), *points, (end, count), strict=True)
        ax.step(hours, counts, where="post", linewidth=2.1, color=color)
        ax.plot(end, count, "o", color=color)
        left = resumed or color == ORANGE
        ax.annotate(
            f"{label}   {count} groups",
            (end, count),
            xytext=(-5, 10) if left else (7, 0),
            textcoords="offset points",
            color=color,
            ha="right" if left else "left",
            va="center",
        )
    ax.set(
        xlim=(0, 85),
        ylim=(0, 540 if resumed else 213),
        xticks=range(0, 81, 10),
        yticks=range(0, 501, 100) if resumed else range(0, 201, 50),
        xlabel="Elapsed GPU-hours (eight GPUs)",
        ylabel="Hard strategy groups with varied scores",
    )
    ax.grid(axis="y", color="#dedede")
    fig.savefig(ROOT / f"strategy_throughput_{suffix}.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    metrics = audit["native"]
    fig, axes = plt.subplots(3, 2, figsize=(7.6, 6.2), layout="constrained", sharex=True)
    for ax, (key, name, scale) in zip(
        axes.flat,
        [
            ("rollout/cap_penalty/cap_fraction", "Reached output limit (%)", 100),
            ("rollout/response_lengths", "Mean output (thousand tokens)", 0.001),
            ("rollout/fully_async/max_staleness", "Maximum policy lag (updates)", 1),
            ("train/full_policy_entropy", "Policy entropy (nats/token)", 1),
            ("train/kl_loss", "Reference KL (millinats/token)", 1000),
            ("train/grad_norm", "Gradient norm", 1),
        ],
        strict=True,
    ):
        ax.plot(
            [r["optimizer_step"] + 1 for r in metrics],
            [r[key] * scale for r in metrics],
            color=BLUE,
            linewidth=1.6,
            marker="o",
            ms=3.3,
        )
        ticks = [16, 25, 35, 45, 51] if resumed else [1, 5, 10, 15]
        ax.set(title=name, xticks=ticks, xlim=(ticks[0] - 0.4, ticks[-1] + 0.4))
        ax.grid(axis="y", color="#dedede")
    fig.supxlabel("Completed optimizer updates", fontsize=11)
    fig.savefig(ROOT / f"strategy_diagnostics_{suffix}.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resumed", action="store_true", help="Plot the continuation after 15 updates.")
    mode.add_argument("--rewards", action="store_true", help="Join the three runs that completed updates.")
    args = parser.parse_args()
    if args.rewards:
        reward_plot()
    else:
        training_plots(resumed=args.resumed)
