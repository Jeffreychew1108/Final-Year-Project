"""Rebuild Chapter 5 figures from the dashboard cache and final comparison CSV."""
import csv
import sqlite3
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = [
    ("fixed", "Fixed Threshold", "Fixed Threshold (k=5.25)", "#586678"),
    ("if", "Isolation Forest", "Isolation Forest", "#ac480e"),
    ("dae", "DAE", "Smoothed DAE", "#008476"),
    ("combined", "Combined V1", "Combined IF + DAE (p264)", "#2453ab"),
    ("combined_v2", "Combined V2", "Combined IF + DAE (v2)", "#87286a"),
]


def plot_ranking(db, metrics):
    """Collapse equal scores into a single threshold before measuring AP."""
    cols = ", ".join(model + "_score" for model, *_ in MODELS)
    query = f"SELECT reported_failure_reference, {cols} FROM records WHERE split='test'"
    labels, *scores = np.asarray(db.execute(query).fetchall(), dtype=float).T
    fig, ax = plt.subplots(figsize=(8.5, 5.3), layout="constrained")
    for values, (_, name, key, color) in zip(scores, MODELS):
        assert np.isfinite(values).all()
        order = np.argsort(-values, kind="stable")
        ranked = values[order]
        ends = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True])
        tp = np.cumsum(labels[order])[ends]
        recall, precision = tp / labels.sum(), tp / (ends + 1)
        ap = np.dot(np.diff(np.r_[0, recall]), precision)
        print(name, f"AP {ap:.8f}")
        assert abs(ap - float(metrics[key]["average_precision_AP"])) < 1e-7
        ax.step(np.r_[0, recall], np.r_[1, precision], where="pre", lw=1.6,
                color=color, label=f"{name}  (AP {ap:.4f})")
    ax.axhline(labels.mean(), ls="--", color="#222222", lw=1.2,
               label=f"Reference prevalence  {labels.mean():.4f}")
    ax.set(xlim=(0, 1), ylim=(0, 1.025), xlabel="Recall", ylabel="Precision")
    ax.grid(alpha=.17)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2,
              frameon=False, fontsize=10)
    fig.savefig(HERE / "figure_87j.png", dpi=300)
    plt.close(fig)


def plot_episodes(db, metrics):
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    names = []
    colors = ["#225881", "#d78a19", "#158273"]
    categories = ["Outside-only", "Mixed", "Inside-only"]
    for i, (model, name, key, _) in enumerate(MODELS):
        row = metrics[key]
        outside = int(row["false_alert_episodes"])
        any_out = int(row["any_outside_episodes"])
        total = int(row["total_alert_episodes"])
        counts = (outside, any_out - outside, total - any_out)
        actual = db.execute(
            """SELECT SUM(reference_rows=0),
                      SUM(reference_rows>0 AND reference_rows<alert_rows),
                      SUM(reference_rows=alert_rows)
               FROM episodes WHERE split='test' AND model=?""", (model,)
        ).fetchone()
        assert counts == actual and sum(counts) == total
        names.append(f"{name}\n{total:,} episodes")
        left = 0
        for j, count in enumerate(counts):
            width = 100 * count / total
            ax.barh(i, width, left=left, height=.52, color=colors[j],
                    label=categories[j] if i == 0 else None)
            left += width
        ax.text(0, i+.49, f"{outside:,} outside-only     /     {counts[1]} mixed     /     {counts[2]} inside-only",
                fontsize=10, va="center", color="#26364a")
    ax.set_yticks(range(len(names)), names)
    ax.set(xlim=(0, 100), ylim=(4.78, -.48), xlabel="Share of each detector’s alert episodes")
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    fig.savefig(HERE / "figure_87k.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    with (ROOT / "results/final_comparison/model_comparison.csv").open(encoding="utf-8-sig") as f:
        metrics = {r["model"]: r for r in csv.DictReader(f) if r["split"] == "test"}
    cache = ROOT / "outputs/metropt3_dashboard/cache.sqlite"
    with sqlite3.connect(cache.as_uri() + "?mode=ro", uri=True) as db:
        plot_episodes(db, metrics)
        plot_ranking(db, metrics)
