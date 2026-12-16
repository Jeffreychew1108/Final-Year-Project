"""Build Figure 87k from the published historical replay metrics.

Run from the repository copy of this script or pass the repository root.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

MODELS = [
    ("Fixed Threshold (k=5.25)", "Fixed\nThreshold"),
    ("Isolation Forest", "Isolation\nForest"),
    ("Smoothed DAE", "DAE"),
    ("Combined IF + DAE (p264)", "Combined V1"),
    ("Combined IF + DAE (v2)", "Combined V2"),
    ("Combined IF + DAE (v3)", "Combined V3"),
]
CATEGORIES = ["Outside-only", "Mixed", "Inside-only"]
COLORS = ["#19577d", "#bd6027", "#248276"]


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", nargs="?", type=Path, default=here.parents[1])
    args = parser.parse_args()
    with (args.repo / "results/final_comparison/model_comparison.csv").open(
        encoding="utf-8-sig", newline=""
    ) as source:
        metrics = {row["model"]: row for row in csv.DictReader(source) if row["split"] == "test"}

    counts = []
    for model, label in MODELS:
        row = metrics[model]
        total = int(row["total_alert_episodes"])
        outside_only = int(row["false_alert_episodes"])
        touches_outside = int(row["any_outside_episodes"])
        if not 0 <= outside_only <= touches_outside <= total:
            raise ValueError(f"Inconsistent episode counts for {model}")
        counts.append((outside_only, touches_outside - outside_only, total - touches_outside))

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.labelcolor": "#202f3d",
        "text.color": "#202f3d", "xtick.color": "#202f3d", "ytick.color": "#202f3d",
    })
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.05))
    fig.subplots_adjust(left=.092, right=.984, top=.77, bottom=.27, wspace=.31)
    for panel, ax in enumerate(axes):
        start = panel * 3
        series = counts[start:start + 3]
        ax.set_title(["A  Individual detectors", "B  Combined configurations"][panel],
                     weight="bold", fontsize=13, pad=14)
        ax.set_ylabel("Alert episodes")
        ax.set_ylim(0, [1250, 38][panel])
        ax.set_yticks([0, 250, 500, 750, 1000, 1250] if panel == 0 else [0, 10, 20, 30])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", color="#d9e2e8", lw=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#8d9aa4")
        ax.tick_params(axis="both", length=0, pad=8)
        ax.set_xlim(-.6, 2.6)
        ax.set_xticks(range(3), [label for _, label in MODELS[start:start + 3]])
        for slot, values in enumerate(series):
            bottom = 0
            for count, color in zip(values, COLORS):
                ax.bar(slot, count, bottom=bottom, color=color, width=.59)
                bottom += count
            ax.annotate(f"{bottom:,}", (slot, bottom), xytext=(0, 5),
                        textcoords="offset points", ha="center", weight="bold")
            for index, (count, color) in enumerate(zip(values, COLORS)):
                ax.text(slot + (index - 1) * .28, -.29, f"{count:,}",
                        transform=ax.get_xaxis_transform(), ha="center",
                        va="center", color=color, fontsize=9, weight="bold")

    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in COLORS]
    fig.legend(handles, CATEGORIES, loc="upper center", bbox_to_anchor=(.52, .99),
               ncol=3, frameon=False, handlelength=1.6, columnspacing=2.0)
    fig.text(.53, .055, "Panels use different y-axis scales. Counts below each bar follow the legend order.",
             ha="center", fontsize=10, color="#465764")
    fig.savefig(here / "figure_87k.png", dpi=420, facecolor="white")


if __name__ == "__main__":
    main()
