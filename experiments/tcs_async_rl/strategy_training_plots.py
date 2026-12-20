"""Render the fixed training diagnostics from the two verified publication series."""

import argparse
import datetime
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).parent / "evidence"
BLUE = "#0072B2"
ORANGE = "#C44E00"


def read(name):
    return json.loads((ROOT / name).read_text())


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
    parser.add_argument("--resumed", action="store_true", help="Plot the continuation after 15 updates.")
    training_plots(**vars(parser.parse_args()))
