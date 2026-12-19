"""Plot the prespecified paper-level comparison and separate fitting changes."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).parent / "evidence"


def plot_panel(name, data):
    validation = name == "validation"
    stats = data["stats"]
    gains = sorted(q["change"] for q in data["by_question"].values())
    fig, ax = plt.subplots(figsize=(7.6, 3.7), layout="constrained")
    ax.axhline(0, color="#556272", lw=1)
    area = 21 if validation else 38
    for sign, color in [(1, "#0072B2"), (0, "#687785"), (-1, "#C44E00")]:
        rows = [(i, g) for i, g in enumerate(gains, 1) if ((g > 0) - (g < 0)) == sign]
        x, y = zip(*rows, strict=True)
        ax.vlines(x, 0, y, color=color, lw=1.0)
        ax.scatter(x, y, s=area, color=color, zorder=4)
    x_mean = len(gains) + (7 if validation else 2)
    mean = stats["change"]
    ax.axvline((len(gains) + x_mean) / 2, color="#b3bbc1", lw=0.8)
    if validation:
        low, high = stats["primary"]["paired_question_bootstrap_95_interval"]
        ax.errorbar(x_mean, mean, yerr=[[mean - low], [high - mean]], capsize=5, lw=2, color="#172533")
        title = "Validation    |    64 new papers"
        note = f"Mean {mean:+.3f} points. 95% paired bootstrap interval across papers [{low:.3f}, {high:+.3f}]."
        ticks = [1, 16, 32, 48, 64]
        ax.set(yticks=[-0.5, -0.25, 0, 0.25, 0.5], ylim=(-0.72, 0.72))
    else:
        title = "Fitting    |    16 training-pool questions"
        note = f"Mean {mean:+.3f} points. One question contributed {max(gains) / sum(gains):.0%} of the net increase."
        ticks = [1, 4, 8, 12, 16]
        ax.set(yticks=[-0.5, 0, 0.5, 1, 1.5], ylim=(-0.9, 1.8))
    ax.scatter(x_mean, mean, marker="D", color="#172533", s=38, zorder=5)
    ax.set_xticks([*ticks, x_mean], [*map(str, ticks), "Mean"])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:+g}" if y else "0"))
    ax.set(
        xlim=(0, x_mean + (3 if validation else 0.9)),
        ylabel="Score change (points out of 7)",
        xlabel=("Validation paper" if validation else "Fitting question")
        + " ranked by change in the eight-answer mean",
    )
    ax.set_title(title, loc="left", weight="bold", pad=10, fontsize=13)
    ax.set_title(
        f"{stats['declined']} lower    {stats['tied']} tied    {stats['improved']} higher",
        loc="right",
        pad=10,
        fontsize=10.5,
    )
    ax.grid(axis="y", color="#e4e8ea", lw=0.7)
    fig.supxlabel(note, fontsize=10.5)
    fig.savefig(ROOT / f"strategy_{name}_changes_20261219.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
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
    result = json.loads((ROOT / "strategy_comparison_20261219.json").read_text())
    for group in ("validation", "fit"):
        plot_panel(group, result[group])
