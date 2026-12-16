"""Reproduce the three Section 4.5.2 figures from the supplied report tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUTPUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
blue, teal, grey = "#325577", "#22716B", "#727984"


def save(fig, filename):
    fig.savefig(OUTPUT / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def development():
    stages = ["Initial completed cycle", "Tuned completed cycle", "Running cycle",
              "Trailing median", "20 features (retained)", "DV pressure only"]
    f1 = [77.85, 78.12, 59.38, 59.57, 60.83, 77.73]
    fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
    bars = ax.barh(stages, f1, color=[grey, grey, blue, blue, teal, grey], height=.60)
    ax.bar_label(bars, fmt="%.2f%%", padding=5)
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Validation F1-score")
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    save(fig, "development.png")


def smoothing():
    counts = [256, 73]
    fig, ax = plt.subplots(figsize=(6, 2.3), layout="constrained")
    bars = ax.barh(["Unsmoothed", "Two-minute trailing median"], counts,
                   color=[grey, teal], height=.50)
    ax.bar_label(bars, padding=5)
    ax.invert_yaxis()
    ax.set(xlim=(0, 295), xlabel="Alert episodes during validation")
    save(fig, "smoothing.png")


def feature_comparison():
    metrics = ["Precision", "Recall", "F1-score"]
    fig, ax = plt.subplots(figsize=(6.8, 3.7), layout="constrained")
    for offset, values, name, color in [
        (-.19, [42.77, 98.10, 59.57], "24 features", grey),
        (.19, [43.92, 98.88, 60.83], "20 features", teal),
    ]:
        bars = ax.bar([i + offset for i in range(3)], values, width=.36,
                      label=name, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=10)
    ax.set_xticks(range(3), metrics)
    ax.set(ylim=(0, 108), yticks=range(0, 101, 20), ylabel="Validation score (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=2, frameon=False)
    save(fig, "feature_comparison.png")


if __name__ == "__main__":
    development()
    smoothing()
    feature_comparison()
