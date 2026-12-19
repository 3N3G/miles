"""Render the fixed training diagnostics from the two verified publication series."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).parent / "evidence"
BLUE = "#0072B2"
ORANGE = "#C44E00"


def read(name):
    return json.loads((ROOT / name).read_text())


def training_plots():
    audit = read("strategy_terminal_20261219.json")
    current = audit["analysis"]["updates"]
    prior = read("strategy_finalization_20261219.json")["prior_comparison"]["published"]
    durations = audit["progress"]["gpu_hours"], read("medium_hard_terminal_20261209.json")["actual_gpu_hours"]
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
            "Strategy only",
            [(r["wall_minutes_since_start"] * 8 / 60, r["cumulative_varied_hard"]) for r in current],
            durations[0],
        ),
        (
            ORANGE,
            "Mixed tasks",
            [(r["gpu_hours"], sum(s["varied_hard"] for s in prior[: i + 1])) for i, r in enumerate(prior)],
            durations[1],
        ),
    ):
        count = points[-1][1]
        hours, counts = zip((0, 0), *points, (end, count), strict=True)
        ax.step(hours, counts, where="post", linewidth=2.1, color=color)
        ax.plot(end, count, "o", color=color)
        ax.annotate(
            f"{label}   {count} groups",
            (end, count),
            xytext=(7, 0) if color == BLUE else (-5, 10),
            textcoords="offset points",
            color=color,
            ha="left" if color == BLUE else "right",
            va="center",
        )
    ax.set(
        xlim=(0, 85),
        ylim=(0, 213),
        xticks=range(0, 81, 10),
        yticks=range(0, 201, 50),
        xlabel="Elapsed GPU-hours (eight GPUs)",
        ylabel="Hard strategy groups with varied scores",
    )
    ax.grid(axis="y", color="#dedede")
    fig.savefig(ROOT / "strategy_throughput_20261219.pdf", bbox_inches="tight", pad_inches=0.06)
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
        ax.set(title=name, xticks=[1, 5, 10, 15], xlim=(0.6, 15.4))
        ax.grid(axis="y", color="#dedede")
    fig.supxlabel("Completed optimizer updates", fontsize=11)
    fig.savefig(ROOT / "strategy_diagnostics_20261219.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    training_plots()
