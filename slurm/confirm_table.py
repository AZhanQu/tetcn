"""Confirmation study report (Nov 3): TCN, TE, GDN, TCNTE with the TE skip and GDN->TCN->TE at their best size
per design and context (chosen on split-0 validation F1), on 5 splits x 3 seeds (random designs) or 10 seeds
(temporal). Combines the confirm_cc25 fits with the split-0 sweep fits of the same specs.
Writes results/confirm_fits.csv, results/confirm_table.md, results/confirm_f1.png and results/confirm_vs_tcn.png.
Run: .venv/bin/python slurm/confirm_table.py
"""
import csv
import importlib.util
import json
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

spec = importlib.util.spec_from_file_location("t", "/home/users/azq/tetcn/tetcn.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)

OUT = "/home/users/azq/tetcn/results"
MODELS = [("tcn", "TCN"), ("transformer", "TE"), ("gdn", "GDN"), ("tcnte+te", "TCNTE + TE skip"), ("gdntcnte", "GDN→TCN→TE")]
SINGLES = ["tcn", "transformer", "gdn"]
LABEL = dict(MODELS)
DESIGNS = [("time_blocks", "Time blocks"), ("random_windows", "Random windows"), ("temporal", "Temporal")]
# Categorical slots 1-5 of the reference palette, in fixed order.
COLORS = {"tcn": "#2a78d6", "transformer": "#eb6834", "gdn": "#1baf7a", "tcnte+te": "#eda100", "gdntcnte": "#e87ba4"}
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlecolor": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def runs(design):
    if design == "temporal":
        return [(0, seed) for seed in t.SWEEP_SEEDS + t.CONFIRM_TEMPORAL_SEEDS]
    return [(split, seed) for split in t.design_splits(design) for seed in t.SWEEP_SEEDS]


def load():
    fits = []
    for (name, design, context), (score, base) in sorted(t.confirm_selection().items()):
        for split, seed in runs(design):
            item = {k: v for k, v in base.items() if not k.startswith("_") and k not in ("tags", "resources")}
            item = {**item, "data": {**item["data"], "split_index": split}, "seed": seed, "pipeline_version": t.PIPELINE_VERSION}
            trial = t.trial_id(item)
            row = {"trial": trial, "model": name, "design": design, "context": context, "split": split, "seed": seed,
                   "parameters": base["model"]["_parameters"], "selection_val_f1": round(score, 4), "status": "missing"}
            directory = t.trial_dir(trial)
            record = t.trial_result(trial)
            if record:
                row["status"], row["device"] = record["status"], record.get("device")
                result = record.get("result") or {}
                test = (result.get("evaluations") or {}).get("test") or {}
                metrics = test.get("metrics") or {}
                row.update(test_f1=metrics.get("capture_balanced_macro_f1"),
                           test_f1_wo_kaiji=metrics.get("capture_balanced_macro_f1_without_kaiji"),
                           fit_minutes=(result.get("fit_seconds") or 0) / 60, best_epoch=result.get("best_epoch"),
                           infer_ms_per_window=test.get("inference_ms_per_window"))
                try:
                    seconds = [float(r["epoch_seconds"]) for r in csv.DictReader(open(directory / "history.csv"))]
                    row["epoch_seconds"] = statistics.median(seconds)
                except (OSError, KeyError, ValueError):
                    pass
            fits.append(row)
    return fits


def mean_ci(values):
    m = statistics.mean(values)
    if len(values) < 2:
        return m, 0.0, 0.0
    sd = statistics.stdev(values)
    return m, sd, stats.t.ppf(0.975, len(values) - 1) * sd / len(values) ** 0.5


def paired(fits, model, other, design, context, metric):
    a = {(r["split"], r["seed"]): r[metric] for r in fits if r["model"] == model and r["design"] == design
         and r["context"] == context and r.get(metric) is not None}
    b = {(r["split"], r["seed"]): r[metric] for r in fits if r["model"] == other and r["design"] == design
         and r["context"] == context and r.get(metric) is not None}
    keys = sorted(set(a) & set(b))
    return [a[k] - b[k] for k in keys]


def cell(fits, model, design, context, metric):
    return [r[metric] for r in fits if r["model"] == model and r["design"] == design and r["context"] == context
            and r.get(metric) is not None]


def contexts(design):
    return [c for c in t.SWEEP_CONTEXTS if c <= t.SWEEP_MAX_CONTEXT[design]]


def fmt_diff(diffs):
    if len(diffs) < 2:
        return "…"
    m, sd, half = mean_ci(diffs)
    mark = " ✓" if m - half > 0 else " ✗" if m + half < 0 else ""
    return f"{m:+.4f} [{m - half:+.4f}, {m + half:+.4f}]{mark}"


def bench():
    rows = {}
    for device in ("cpu", "cuda"):
        path = f"{OUT}/confirm_timing_{device}.csv"
        if os.path.exists(path):
            for r in csv.DictReader(open(path)):
                rows[(device, r["model"], r["design"], int(r["context"]))] = r
    return rows


def write_markdown(fits, path):
    timing = bench()
    ok = [r for r in fits if r["status"] == "ok"]
    lines = ["# Confirmation study (CC25)", "",
             "Each model at its best size per design and context, chosen by mean split-0 **validation** F1 of the sweeps "
             "(seeds 42-44), so test scores are unselected. Random designs: 5 splits × 3 seeds = 15 fits per cell; "
             "temporal (one split): 10 seeds. 120 epochs, AdamW with warmup and linear decay (TCN LR 0.03, TE/GDN 0.01).",
             "", f"Fits: {len(ok)} ok of {len(fits)}.", "",
             "Differences are paired (same split and seed) with a 95% t interval; ✓ = interval above 0, ✗ = below 0.",
             "\"Best single\" is the single model (TCN/TE/GDN) with the highest mean test F1 in that cell.", ""]
    for design, title in DESIGNS:
        metrics = [("test_f1", "test F1")] + ([("test_f1_wo_kaiji", "test F1 without Kaiji")] if design == "temporal" else [])
        for metric, metric_label in metrics:
            lines += [f"## {title}: {metric_label}", "",
                      "| Context | Model | Params | Mean ± SD | vs TCN | vs best single |", "|---|---|---|---|---|---|"]
            for context in contexts(design):
                means = {m: statistics.mean(cell(fits, m, design, context, metric)) for m in SINGLES
                         if cell(fits, m, design, context, metric)}
                best_single = max(means, key=means.get) if means else None
                for model, label in MODELS:
                    values = cell(fits, model, design, context, metric)
                    if not values:
                        continue
                    m, sd, _ = mean_ci(values)
                    params = next(r["parameters"] for r in fits if r["model"] == model and r["design"] == design and r["context"] == context)
                    versus_tcn = "—" if model == "tcn" else fmt_diff(paired(fits, model, "tcn", design, context, metric))
                    versus_best = ("—" if model in SINGLES or not best_single else
                                   f"{LABEL[best_single]}: {fmt_diff(paired(fits, model, best_single, design, context, metric))}")
                    lines.append(f"| {context} | {label} | {params:,} | {m:.4f} ± {sd:.4f} (n={len(values)}) | {versus_tcn} | {versus_best} |")
            lines.append("")
    lines += ["## Time", "",
              "Per fit (median over the cell's fits, on whatever device ran it: CPU = 2 threads with four fits sharing a "
              "node): training minutes for 120 epochs, seconds per epoch, test inference ms per window. Fixed-hardware "
              "benchmark (one node each, random weights): training step at batch 128, inference µs per window at batch "
              "1,024, latency of a single window (batch 1). CPU benchmark = 2 threads.", "",
              "| Design | Context | Model | Params | Fit min (CPU / GPU) | s/epoch (CPU / GPU) | Infer ms/window (CPU / GPU) "
              "| Bench step ms (CPU / GPU) | Bench µs/window b1024 (CPU / GPU) | Bench latency ms b1 (CPU / GPU) |",
              "|---|---|---|---|---|---|---|---|---|---|"]

    def median_on(rows, key, gpu):
        values = [r[key] for r in rows if r.get(key) is not None and (r.get("device") or "").startswith("cuda") == gpu]
        return f"{statistics.median(values):.{2 if key == 'infer_ms_per_window' else 1}f}" if values else "–"

    for design, title in DESIGNS:
        for context in contexts(design):
            for model, label in MODELS:
                rows = [r for r in ok if r["model"] == model and r["design"] == design and r["context"] == context]
                if not rows:
                    continue
                b = [timing.get((d, model, design, context)) for d in ("cpu", "cuda")]

                def bench_pair(key):
                    return " / ".join(x[key] if x else "–" for x in b)
                lines.append(f"| {title} | {context} | {label} | {rows[0]['parameters']:,} | "
                             f"{median_on(rows, 'fit_minutes', False)} / {median_on(rows, 'fit_minutes', True)} | "
                             f"{median_on(rows, 'epoch_seconds', False)} / {median_on(rows, 'epoch_seconds', True)} | "
                             f"{median_on(rows, 'infer_ms_per_window', False)} / {median_on(rows, 'infer_ms_per_window', True)} | "
                             f"{bench_pair('train_step_ms')} | {bench_pair('infer_us_per_window_b1024')} | {bench_pair('latency_ms_b1')} |")
    open(path, "w").write("\n".join(lines) + "\n")


def style(ax, design):
    ax.set_xscale("log", base=2)
    ax.set_xticks(contexts(design))
    ax.set_xticklabels([str(c) for c in contexts(design)])
    ax.set_xlim(contexts(design)[0] / 1.3, contexts(design)[-1] * 1.3)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("Context (flows)")


PANELS = [("time_blocks", "test_f1", "Time blocks"), ("random_windows", "test_f1", "Random windows"),
          ("temporal", "test_f1_wo_kaiji", "Temporal, without Kaiji"), ("temporal", "test_f1", "Temporal, with Kaiji")]


def plot_f1(fits, path):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3))
    offsets = {m: 1.045 ** (i - 2) for i, (m, _) in enumerate(MODELS)}  # Small x dodge so the intervals don't overlap.
    for ax, (design, metric, title) in zip(axes, PANELS):
        for model, label in MODELS:
            xs, ys, err = [], [], []
            for context in contexts(design):
                values = cell(fits, model, design, context, metric)
                if len(values) >= 2:
                    m, _, half = mean_ci(values)
                    xs.append(context * offsets[model]); ys.append(m); err.append(half)
            if xs:
                ax.errorbar(xs, ys, yerr=err, color=COLORS[model], linewidth=2, marker="o", markersize=5, capsize=0,
                            elinewidth=1.2, markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
        style(ax, design)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Test macro F1 (capture-balanced)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=9)
    fig.text(0.01, -0.03, "Mean with 95% interval; random designs 5 splits × 3 seeds, temporal 10 seeds. Each model at its "
             "best size per context, chosen on split-0 validation F1.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_vs_tcn(fits, path):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3))
    others = [m for m in MODELS if m[0] != "tcn"]
    offsets = {m: 1.05 ** (i - 1.5) for i, (m, _) in enumerate(others)}
    for ax, (design, metric, title) in zip(axes, PANELS):
        ax.axhline(0, color=AXIS, linewidth=1)
        for model, label in others:
            xs, ys, err = [], [], []
            for context in contexts(design):
                diffs = paired(fits, model, "tcn", design, context, metric)
                if len(diffs) >= 2:
                    m, _, half = mean_ci(diffs)
                    xs.append(context * offsets[model]); ys.append(m); err.append(half)
            if xs:
                ax.errorbar(xs, ys, yerr=err, color=COLORS[model], linewidth=0, marker="o", markersize=6, elinewidth=1.6,
                            markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
        style(ax, design)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Test F1 minus TCN (paired)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.04), fontsize=9)
    fig.text(0.01, -0.03, "Paired difference from TCN on the same split and seed, mean with 95% t interval. Above 0 = better "
             "than TCN.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fits = load()
    keys = ["trial", "model", "design", "context", "split", "seed", "parameters", "selection_val_f1", "status", "device",
            "test_f1", "test_f1_wo_kaiji", "best_epoch", "fit_minutes", "epoch_seconds", "infer_ms_per_window"]
    with open(f"{OUT}/confirm_fits.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader(); writer.writerows(fits)
    write_markdown(fits, f"{OUT}/confirm_table.md")
    plot_f1(fits, f"{OUT}/confirm_f1.png")
    plot_vs_tcn(fits, f"{OUT}/confirm_vs_tcn.png")
    print(f"{sum(r['status'] == 'ok' for r in fits)}/{len(fits)} fits ok; written to {OUT}")
