"""Plots of the TCN context x size sweep (CC25): test macro F1 against context, per split and model size, and a
split comparison. Reads results/tcn_sweep_fits.csv (written by slurm/sweep_table.py). Writes
results/tcn_sweep_by_size.png and results/tcn_sweep_by_split.png.
Run: .venv/bin/python slurm/sweep_plot.py
"""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "results"
DESIGNS = [("time_blocks", "Time blocks"), ("random_windows", "Random windows"), ("temporal", "Temporal")]
MAX_CONTEXT = {"time_blocks": 120, "random_windows": 60, "temporal": 240}
SIZE_STEPS = [1, 2, 4, 8, 16]
# Reference palette: ordinal blue ramp (light->dark, starting at step 250 on a light surface) for model size,
# the first three categorical slots (validated all-pairs) for split identity.
SIZE_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
SPLIT_COLORS = {"time_blocks": "#2a78d6", "random_windows": "#eb6834", "temporal": "#1baf7a"}
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
METRICS = [("test_f1", "Test macro F1 (capture-balanced)"),
           ("test_f1_wo_kaiji", "Test macro F1 without Kaiji")]

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlecolor": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def load():
    points = defaultdict(list)
    for row in csv.DictReader(open(f"{OUT}/tcn_sweep_fits.csv")):
        if row["status"] != "ok":
            continue
        design, context, target = row["design"], int(row["context"]), int(row["target_parameters"])
        if context > MAX_CONTEXT[design]:
            continue
        step = target * 15 // (4096 * context)
        points[(design, context, step)].append({k: float(row[k]) for k, _ in METRICS if row.get(k)})
    return points


def style(ax):
    ax.set_xscale("log", base=2)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.grid(False, axis="x")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def contexts_of(design):
    return [15 * 2 ** k for k in range(10) if 15 * 2 ** k <= MAX_CONTEXT[design]]


def by_size(points, metric, label, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)  # Temporal test F1 (Kaiji unseen) sits far lower.
    for ax, (design, title) in zip(axes, DESIGNS):
        for step, color in zip(SIZE_STEPS, SIZE_COLORS):
            xs, ys, sd = [], [], []
            for context in contexts_of(design):
                values = [r[metric] for r in points.get((design, context, step), []) if metric in r]
                if values:
                    xs.append(context)
                    ys.append(statistics.mean(values))
                    sd.append(statistics.stdev(values) if len(values) > 1 else 0.0)
            if not xs:
                continue
            ax.fill_between(xs, [y - s for y, s in zip(ys, sd)], [y + s for y, s in zip(ys, sd)], color=color, alpha=0.06, linewidth=0)
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=f"×{step}")
        style(ax)
        ax.set_xticks(contexts_of(design))
        ax.set_xticklabels([str(c) for c in contexts_of(design)])
        ax.set_xlim(contexts_of(design)[0] / 1.25, contexts_of(design)[-1] * 1.25)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("Context (flows)")
    for ax in axes:
        ax.set_ylabel(label if ax is axes[0] else "")
    handles, labels = axes[2].get_legend_handles_labels() if axes[2].lines else axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Model size (× 4,096 × context/15 params)", loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.02), fontsize=9, title_fontsize=9)
    fig.text(0.01, -0.02, "Mean of 3 seeds (split 0); band = ±1 SD. Contexts stop where validation/test inputs become mostly "
             "padding. Random designs use strict partition-isolated context; temporal context is contiguous history.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def by_split(points, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, (metric, label) in zip(axes, METRICS):
        for design, title in DESIGNS:
            xs, best, mean = [], [], []
            for context in contexts_of(design):
                cells = [[r[metric] for r in points.get((design, context, step), []) if metric in r] for step in SIZE_STEPS]
                cells = [statistics.mean(c) for c in cells if len(c) == 3]
                if cells:
                    xs.append(context)
                    best.append(max(cells))
                    mean.append(statistics.mean(cells))
            if not xs:
                continue
            color = SPLIT_COLORS[design]
            ax.plot(xs, best, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5,
                    label=f"{title}: best size")
            ax.plot(xs, mean, color=color, linewidth=1.5, linestyle=(0, (4, 3)), label=f"{title}: mean over sizes")
            ax.annotate(title, (xs[-1], best[-1]), xytext=(6, 0), textcoords="offset points", fontsize=9, color=INK2, va="center")
        style(ax)
        ticks = [15 * 2 ** k for k in range(5)]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlim(15 / 1.25, 240 * 1.6)
        ax.set_xlabel("Context (flows)")
        ax.set_title(label, loc="left", fontsize=11, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    fig.text(0.01, -0.02, "Solid: best of the 5 model sizes at each context (mean of 3 seeds); dashed: mean over sizes. "
             "Kaiji appears only in the temporal test period, so the right panel is the comparable view for temporal.",
             fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    points = load()
    by_size(points, "test_f1", METRICS[0][1], f"{OUT}/tcn_sweep_by_size.png")
    by_size(points, "test_f1_wo_kaiji", METRICS[1][1], f"{OUT}/tcn_sweep_by_size_wo_kaiji.png")
    by_split(points, f"{OUT}/tcn_sweep_by_split.png")
    print("plots written to", OUT)
