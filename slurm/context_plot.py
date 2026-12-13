"""Plots of the context x size sweep (CC25) for TCN, TE and GDN: test macro F1 against context per model, split
and size, and a model comparison per split. Reads results/context_sweep_fits.csv (written by
slurm/context_table.py). Writes results/context_sweep_by_size{,_wo_kaiji}.png and context_sweep_by_model.png.
Run: .venv/bin/python slurm/context_plot.py
"""
import csv
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/users/azq/tetcn/results"
PREFIX = os.environ.get("CONTEXT_PREFIX", "context_sweep")  # context_sweep_60ep: the 60-epoch reference.
VARIANTS = [("tcn", "TCN"), ("transformer", "TE"), ("gdn", "GDN")]
DESIGNS = [("time_blocks", "Time blocks"), ("random_windows", "Random windows"), ("temporal", "Temporal")]
MAX_CONTEXT = {"time_blocks": 120, "random_windows": 60, "temporal": 240}
SIZE_STEPS = [1, 2, 4, 8, 16]
# Reference palette: ordinal blue ramp (from step 250 on a light surface) for model size; the first three
# categorical slots (validated all-pairs) for model identity.
SIZE_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
MODEL_COLORS = {"tcn": "#2a78d6", "transformer": "#eb6834", "gdn": "#1baf7a"}
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
METRICS = [("test_f1", "Test macro F1 (capture-balanced)"),
           ("test_f1_wo_kaiji", "Test macro F1 without Kaiji")]
# Hybrid sweep (Nov 1, CONTEXT_PREFIX=hybrid_sweep): families of skip variants, plotted per family; the plain
# models of the context sweep are drawn as gray references in the family comparison.
FAMILIES = [("tetcn", "TETCN", ["te", "tcn"]), ("tcnte", "TCNTE", ["tcn", "te"]),
            ("gdntetcn", "GDNTETCN", ["gdn", "te", "tcn"]), ("gdntcnte", "GDNTCNTE", ["gdn", "tcn", "te"])]
STAGE = {"te": "TE", "tcn": "TCN", "gdn": "GDN"}
SKIP_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # Categorical slots 1-4 (adjacent pairs validated).

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlecolor": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def load():
    points = defaultdict(list)
    global EPOCHS
    for row in csv.DictReader(open(f"{OUT}/{PREFIX}_fits.csv")):
        EPOCHS = row["epochs"]
        if row["status"] != "ok":
            continue
        context, target = int(row["context"]), int(row["target_parameters"])
        step = target * 15 // (4096 * context)
        points[(row["variant"], row["design"], context, step)].append({k: float(row[k]) for k, _ in METRICS if row.get(k)})
    return points


def contexts_of(design):
    return [15 * 2 ** k for k in range(10) if 15 * 2 ** k <= MAX_CONTEXT[design]]


def style(ax, design=None):
    ax.set_xscale("log", base=2)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.grid(False, axis="x")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ticks = contexts_of(design) if design else [15 * 2 ** k for k in range(5)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlim(ticks[0] / 1.25, ticks[-1] * 1.25)


def line(ax, xs, ys, color, **kwargs):
    ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5, **kwargs)


def by_size(points, metric, label, path):
    fig, axes = plt.subplots(3, 3, figsize=(13, 11), sharey="col")
    for i, (variant, model_name) in enumerate(VARIANTS):
        for j, (design, title) in enumerate(DESIGNS):
            ax = axes[i][j]
            for step, color in zip(SIZE_STEPS, SIZE_COLORS):
                xs, ys, sd = [], [], []
                for context in contexts_of(design):
                    values = [r[metric] for r in points.get((variant, design, context, step), []) if metric in r]
                    if values:
                        xs.append(context)
                        ys.append(statistics.mean(values))
                        sd.append(statistics.stdev(values) if len(values) > 1 else 0.0)
                if xs:
                    ax.fill_between(xs, [y - s for y, s in zip(ys, sd)], [y + s for y, s in zip(ys, sd)], color=color, alpha=0.06, linewidth=0)
                    line(ax, xs, ys, color, label=f"×{step}")
            style(ax, design)
            ax.set_title(f"{model_name} · {title}", loc="left", fontsize=11, fontweight="bold")
            if i == 2:
                ax.set_xlabel("Context (flows)")
            if j == 0:
                ax.set_ylabel(label)
    handles, labels = max((ax.get_legend_handles_labels() for row in axes for ax in row), key=lambda hl: len(hl[0]))
    fig.legend(handles, labels, title="Model size (× 4,096 × context/15 params)", loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=9, title_fontsize=9)
    fig.text(0.01, -0.01, f"Mean of 3 seeds (split 0); band = ±1 SD. AdamW, warmup + linear decay over {EPOCHS} epochs, lowest-validation-loss "
             "checkpoint. Random designs use strict partition-isolated context; temporal context is contiguous history.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def by_model(points, path):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    for i, (metric, label) in enumerate(METRICS):
        for j, (design, title) in enumerate(DESIGNS):
            ax = axes[i][j]
            for variant, model_name in VARIANTS:
                xs, best, mean = [], [], []
                for context in contexts_of(design):
                    cells = [[r[metric] for r in points.get((variant, design, context, step), []) if metric in r] for step in SIZE_STEPS]
                    cells = [statistics.mean(c) for c in cells if len(c) == 3]
                    if cells:
                        xs.append(context)
                        best.append(max(cells))
                        mean.append(statistics.mean(cells))
                if not xs:
                    continue
                color = MODEL_COLORS[variant]
                line(ax, xs, best, color, label=f"{model_name}: best size")
                ax.plot(xs, mean, color=color, linewidth=1.5, linestyle=(0, (4, 3)), label=f"{model_name}: mean over sizes")
                ax.annotate(model_name, (xs[-1], best[-1]), xytext=(6, 0), textcoords="offset points", fontsize=9, color=INK2, va="center")
            style(ax, design)
            ax.set_xlim(contexts_of(design)[0] / 1.25, contexts_of(design)[-1] * 1.6)
            ax.set_title(f"{title}", loc="left", fontsize=11, fontweight="bold")
            if i == 1:
                ax.set_xlabel("Context (flows)")
            if j == 0:
                ax.set_ylabel(label)
    handles, labels = axes[0][2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.01, -0.02, "Solid: best of the 5 model sizes at each context (mean of 3 seeds); dashed: mean over sizes. "
             "Kaiji appears only in the temporal test period, so the lower row is the comparable view for temporal.",
             fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def skip_variants(base, stages):
    later = stages[1:]
    out = []
    for mask in range(2 ** len(later)):
        skips = [x for i, x in enumerate(later) if mask >> i & 1]
        out.append((base + "".join(f"+{x}" for x in skips), "skip " + " + ".join(STAGE[x] for x in skips) if skips else "no skip"))
    return out


def best_and_mean(points, variant, design, metric):
    xs, best, mean = [], [], []
    for context in contexts_of(design):
        cells = [[r[metric] for r in points.get((variant, design, context, step), []) if metric in r] for step in SIZE_STEPS]
        cells = [statistics.mean(c) for c in cells if len(c) == 3]
        if cells:
            xs.append(context)
            best.append(max(cells))
            mean.append(statistics.mean(cells))
    return xs, best, mean


def hybrid_by_skip(points, reference, metric, label, path):
    """Rows: hybrid families; columns: splits; one line per skip variant (best size), plain TCN as gray reference."""
    fig, axes = plt.subplots(len(FAMILIES), 3, figsize=(13, 3.3 * len(FAMILIES)), sharey="col")
    for i, (base, name, stages) in enumerate(FAMILIES):
        for j, (design, title) in enumerate(DESIGNS):
            ax = axes[i][j]
            xs, best, _ = best_and_mean(reference, "tcn", design, metric)
            if xs:
                ax.plot(xs, best, color=AXIS, linewidth=1.5, linestyle=(0, (4, 3)), label="TCN alone (context sweep)")
            for (variant, skip_label), color in zip(skip_variants(base, stages), SKIP_COLORS):
                xs, best, _ = best_and_mean(points, variant, design, metric)
                if xs:
                    line(ax, xs, best, color, label=skip_label)
            style(ax, design)
            ax.set_title(f"{name} · {title}", loc="left", fontsize=11, fontweight="bold")
            if i == len(FAMILIES) - 1:
                ax.set_xlabel("Context (flows)")
            if j == 0:
                ax.set_ylabel(label)
        handles, labels = max((ax.get_legend_handles_labels() for ax in axes[i]), key=lambda hl: len(hl[0]))
        axes[i][2].legend(handles, labels, frameon=False, fontsize=8, loc="lower right")
    fig.text(0.01, -0.01, f"Best of the 5 model sizes at each context (mean of 3 seeds, split 0). AdamW, warmup + linear decay over {EPOCHS} "
             "epochs. Skip = stage-level x + stage(x) around the named later stage(s).", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def hybrid_by_size(points, base, name, stages, metric, label, path):
    variants = skip_variants(base, stages)
    fig, axes = plt.subplots(len(variants), 3, figsize=(13, 3.3 * len(variants)), sharey="col", squeeze=False)
    for i, (variant, skip_label) in enumerate(variants):
        for j, (design, title) in enumerate(DESIGNS):
            ax = axes[i][j]
            for step, color in zip(SIZE_STEPS, SIZE_COLORS):
                xs, ys = [], []
                for context in contexts_of(design):
                    values = [r[metric] for r in points.get((variant, design, context, step), []) if metric in r]
                    if values:
                        xs.append(context)
                        ys.append(statistics.mean(values))
                if xs:
                    line(ax, xs, ys, color, label=f"×{step}")
            style(ax, design)
            ax.set_title(f"{name}, {skip_label} · {title}", loc="left", fontsize=11, fontweight="bold")
            if i == len(variants) - 1:
                ax.set_xlabel("Context (flows)")
            if j == 0:
                ax.set_ylabel(label)
    handles, labels = max((ax.get_legend_handles_labels() for row in axes for ax in row), key=lambda hl: len(hl[0]))
    fig.legend(handles, labels, title="Model size (× 4,096 × context/15 params)", loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=9, title_fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__" and PREFIX.startswith("hybrid"):
    points = load()
    saved = PREFIX
    PREFIX = "context_sweep"
    reference = load()
    PREFIX = saved
    for metric, label in METRICS:
        hybrid_by_skip(points, reference, metric, label, f"{OUT}/{PREFIX}_by_skip{'_wo_kaiji' if 'kaiji' in metric else ''}.png")
    for base, name, stages in FAMILIES:
        hybrid_by_size(points, base, name, stages, "test_f1_wo_kaiji", METRICS[1][1], f"{OUT}/{PREFIX}_by_size_{base}.png")
    print("plots written to", OUT)
elif __name__ == "__main__":
    points = load()
    by_size(points, "test_f1", METRICS[0][1], f"{OUT}/{PREFIX}_by_size.png")
    by_size(points, "test_f1_wo_kaiji", METRICS[1][1], f"{OUT}/{PREFIX}_by_size_wo_kaiji.png")
    by_model(points, f"{OUT}/{PREFIX}_by_model.png")
    print("plots written to", OUT)
