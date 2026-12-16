"""Plot Figure 87h.1 from the FYP historical replay (requires matplotlib)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
METRICS = HERE.parents[1] / "results" / "final_comparison" / "model_comparison.csv"


def main():
    with METRICS.open(encoding="utf-8-sig", newline="") as source:
        rows = {r["model"]: r for r in csv.DictReader(source) if r["split"] == "test"}
    v1, v2 = (rows["Combined IF + DAE (" + key + ")"] for key in ("p264", "v2"))
    if any(v1[key] != v2[key] for key in ("observations", "reference_positive_rows")):
        raise ValueError("The two models must use the same replay.")
    # Combined V2 only filters existing V1 flags. Each bar has its own V1 denominator.
    fig, ax = plt.subplots(figsize=(8.6, 3.05), layout="constrained")
    labels = []
    for i, (field, label) in enumerate([("tp", "Inside reported windows"),
                                        ("fp", "Outside reported windows")]):
        total, kept = int(v1[field]), int(v2[field])
        if not 0 <= kept <= total or total == 0:
            raise ValueError("Invalid flag counts")
        labels.append(f"{label}\n{total:,} V1 flags")
        start = 0
        for count, color, name in [(kept, "#19577d", "Retained by V2"),
                                   (total - kept, "#aa471b", "Suppressed by V2")]:
            width = 100 * count / total
            ax.barh(i, width, left=start, color=color, height=.57,
                    label=name if i == 0 else None)
            ax.text(start + width / 2, i, f"{width:.2f}%\n{count:,}",
                    color="white", fontsize=9 if width < 12 else 11,
                    ha="center", va="center", linespacing=1.35)
            start += width
    ax.set_yticks([0, 1], labels)
    ax.set(xlim=(0, 100), ylim=(1.52, -.52))
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_xlabel("Share of Combined V1 flags in each group")
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, .98), ncol=2, frameon=False)
    fig.savefig(HERE / "figure_87h_1.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
