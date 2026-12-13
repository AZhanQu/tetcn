"""Temporal confirmation report (Nov 7): the tuned GDN hybrids, TCNTE+TE and the tuned TCN on the temporal split at
contexts 15/30/60, each at its learning rates from lr_tune_cc25 (TCN) or lr_grid_cc25 (hybrids), on ten fresh seeds
(45-54; study confirm_temporal_cc25). Seeds 42-44 chose every learning rate, so they are shown only to compare.
Writes results/confirm_temporal_fits.csv, confirm_temporal_table.md and confirm_temporal_delta.png.
Run: .venv/bin/python slurm/confirm_temporal_table.py
"""
import csv
import statistics
import sys

sys.path.insert(0, "/home/users/azq/tetcn/slurm")
import lr_grid_table as grid  # noqa: E402  (loads tetcn.py as grid.t, sets the plot style)
import lr_tune_table as tune  # noqa: E402
from lr_tune_table import mean, paired, plt, style  # noqa: E402

t = grid.t
OUT = tune.OUT
CONTEXTS = tune.CONTEXTS
SEEDS, SELECTION_SEEDS = t.CONFIRM_T_SEEDS, t.LR_TUNE_SEEDS
PICKS = {15: "gdntetcn+te+tcn", 30: "gdntcnte+tcn+te", 60: "gdntetcn"}  # The LR grid's best hybrid by val per context.
ORDER = ["tcn", "tcnte+te", "gdntetcn+te+tcn", "gdntcnte+tcn+te", "gdntetcn", "gdntetcn+te", "gdntcnte+te"]
COLUMNS = {"val": 0, "test": 1, "test_wo_kaiji": 2}


def label(name):
    return "TCN" if name == "tcn" else grid.label(name)


def role(name, context):
    if name == "tcn":
        return "baseline (best tuned single)"
    if name == "tcnte+te":
        return "confirmed hybrid (06)"
    if PICKS[context] == name:
        return "**pick for this context**"
    pick_contexts = [str(c) for c, n in PICKS.items() if n == name]
    return f"pick at ctx {', '.join(pick_contexts)}" if pick_contexts else "consistent variant"


def lrs_text(base, exponents):
    groups = sorted(base["train"]["learning_rates"].items())
    if len(groups) == 1:
        return f"{groups[0][1] * 2.0 ** exponents[0]:g}"
    return grid.rates_text(groups, exponents)


def delta(new, old, column):
    shared = [s for s in set(new) & set(old) if new[s][column] is not None and old[s][column] is not None]
    return paired({s: new[s] for s in shared}, {s: old[s] for s in shared}, column) if len(shared) > 1 else None


def load():
    """(model, context, 'confirm' | 'selection') -> {seed: (val, test, test w/o Kaiji)}, and the confirmation fits."""
    cells = t.confirm_temporal_cells()
    data, fits = {}, []
    for (name, context), (base, exponents) in cells.items():
        for kind, seeds in (("confirm", SEEDS), ("selection", SELECTION_SEEDS)):
            data[(name, context, kind)] = {}
            for seed in seeds:
                identifier = grid.trial_for(base, exponents, seed)
                row = grid.record_row(identifier)
                if row is None:
                    continue
                status, values, extras = row
                data[(name, context, kind)][seed] = values
                if kind == "confirm":
                    fits.append({"model": name, "context": context, "parameters": base["model"]["_parameters"],
                                 "lrs": lrs_text(base, exponents), "seed": seed, "trial": identifier, "status": status,
                                 "val_f1": values[0], "test_f1": values[1], "test_f1_wo_kaiji": values[2], **extras})
    return cells, data, fits


def main():
    cells, data, fits = load()
    rows = []
    for context in CONTEXTS:
        tcn, tcnte = data[("tcn", context, "confirm")], data[("tcnte+te", context, "confirm")]
        for name in ORDER:
            base, exponents = cells[(name, context)]
            confirm, selection = data[(name, context, "confirm")], data[(name, context, "selection")]
            cpu = [f for f in fits if f["model"] == name and f["context"] == context and f["device"] == "cpu" and f["status"] == "ok"]
            wo = [v[2] for v in confirm.values() if v[2] is not None]
            rows.append({"context": context, "model": name, "label": label(name), "role": role(name, context),
                         "parameters": base["model"]["_parameters"], "lrs": lrs_text(base, exponents), "seeds": len(confirm),
                         "val": mean(v[0] for v in confirm.values()), "test_wo_kaiji": mean(wo),
                         "test_wo_kaiji_sd": statistics.stdev(wo) if len(wo) > 1 else float("nan"),
                         "test_with_kaiji": mean(v[1] for v in confirm.values()),
                         "d_vs_tcn": None if name == "tcn" else delta(confirm, tcn, 2),
                         "d_vs_tcn_with_kaiji": None if name == "tcn" else delta(confirm, tcn, 1),
                         "d_vs_tcnte_te": None if name in ("tcn", "tcnte+te") else delta(confirm, tcnte, 2),
                         "d_selection_vs_tcn": None if name == "tcn" else delta(selection, data[("tcn", context, "selection")], 2),
                         "fit_minutes_cpu": statistics.median(f["fit_minutes"] for f in cpu) if cpu else float("nan"),
                         "infer_ms_per_window_cpu": statistics.median(f["infer_ms_per_window"] for f in cpu
                                                                      if f["infer_ms_per_window"] is not None) if cpu else float("nan")})
    write_csv("confirm_temporal_fits.csv", fits)
    write_markdown(rows, fits)
    plot(rows)
    return rows, fits


def write_csv(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{OUT}/{name}", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def f4(x):
    return grid.f4(x)


def write_markdown(rows, fits):
    total = len(SEEDS) * len(ORDER) * len(CONTEXTS)
    ok = sum(f["status"] == "ok" for f in fits)
    status = (f"**Complete: {len(fits)} fits ({ok} ok).**" if len(fits) == total else
              f"**Running: {len(fits)} of {total} fits done ({ok} ok).** Means and intervals use the seeds done so far.")
    lines = ["# Temporal confirmation of the tuned hybrids (confirm_temporal_cc25)", "", status, "",
             "Temporal split only (one split), contexts 15/30/60. Every model runs at its best hybrid-sweep size and at its tuned "
             "learning rates: TCN from the single-model tuning (lr_tune_cc25), the hybrids from the hybrid grid (lr_grid_cc25). "
             "The hybrids are each context's best hybrid by val in the grid (the pick), the two variants that were most "
             "consistent across settings (GDN→TE→TCN and GDN→TCN→TE, each with a skip around the TE), and TCNTE+TE, already "
             "confirmed against TCN in 06. All seven run at every context.", "",
             f"**Ten fresh seeds ({SEEDS[0]}-{SEEDS[-1]})**, none used to choose anything; the grid chose every learning rate on "
             f"seeds {SELECTION_SEEDS[0]}-{SELECTION_SEEDS[-1]}, so those are shown only to compare (the grid Δ column). "
             "**Test F1 is without Kaiji** unless the column says otherwise (with Kaiji it swings by up to ±0.06 between seeds). "
             "Δ = mean paired difference over seeds with its 95% t interval; ✓ above 0, ✗ below. The three picks vs TCN are "
             "the planned comparisons; the other 15 hybrid-vs-TCN rows are exploratory (about 0.4 would clear 0 by chance).", "",
             "## Planned comparison: each context's pick vs the tuned TCN", "",
             "| Ctx | Pick | LRs | Test pick / TCN | Δ test vs TCN (10 fresh seeds) | Δ in the grid (seeds 42-44) | Δ test with Kaiji | Δ vs TCNTE+TE |",
             "|---|---|---|---|---|---|---|---|"]
    for context in CONTEXTS:
        r = next(r for r in rows if r["context"] == context and r["model"] == PICKS[context])
        tcn = next(r for r in rows if r["context"] == context and r["model"] == "tcn")
        lines.append(f"| {context} | {r['label']} | {r['lrs']} | {f4(r['test_wo_kaiji'])} / {f4(tcn['test_wo_kaiji'])} | "
                     f"{grid.ci(r['d_vs_tcn'])} | {grid.ci(r['d_selection_vs_tcn'])} | {grid.ci(r['d_vs_tcn_with_kaiji'])} | "
                     f"{grid.ci(r['d_vs_tcnte_te'])} |")
    lines.append("")
    for context in CONTEXTS:
        lines += [f"## Context {context}", "",
                  "| Model | Role | Params | LRs | Seeds | Val | Test (mean ± sd) | Test with Kaiji | Δ test vs TCN | Δ vs TCNTE+TE | "
                  "Grid Δ vs TCN (42-44) | Fit min (CPU, median) | Inference ms/window (CPU) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in (r for r in rows if r["context"] == context):
            lines.append(f"| {r['label']} | {r['role']} | {r['parameters']:,} | {r['lrs']} | {r['seeds']} | {f4(r['val'])} | "
                         f"{f4(r['test_wo_kaiji'])} ± {r['test_wo_kaiji_sd']:.4f} | {f4(r['test_with_kaiji'])} | "
                         f"{grid.ci(r['d_vs_tcn'])} | {grid.ci(r['d_vs_tcnte_te'])} | {grid.ci(r['d_selection_vs_tcn'])} | "
                         f"{r['fit_minutes_cpu']:.1f} | {r['infer_ms_per_window_cpu']:.3f} |")
        lines.append("")
    lines += ["Fit and inference times are medians over the CPU fits on the shared cluster (mixed nodes and load), so they "
              "are rough; 06 has fixed-hardware timings for TCN, TCNTE+TE and GDN→TCN→TE. Every fit is in "
              "confirm_temporal_fits.csv.", ""]
    open(f"{OUT}/confirm_temporal_table.md", "w").write("\n".join(lines))


def plot(rows):
    """Test F1 change vs the tuned TCN for each hybrid and context: ten fresh seeds, and the grid's selection seeds."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    models = ORDER[1:]
    for ax, context in zip(axes, CONTEXTS):
        ax.axhspan(-0.01, 0.01, color=tune.BAND, zorder=0)
        ax.axhline(0, color=tune.AXIS, linewidth=1)
        for x, name in enumerate(models):
            r = next(r for r in rows if r["context"] == context and r["model"] == name)
            color = grid.FAMILY_COLORS[name.split("+")[0]]
            if r["d_selection_vs_tcn"]:
                ax.plot(x + 0.22, r["d_selection_vs_tcn"][0], "o", ms=6, mfc=tune.SURFACE, mec=color, mew=1.5, zorder=3)
            if r["d_vs_tcn"]:
                m, lo, hi = r["d_vs_tcn"]
                ax.plot([x, x], [lo, hi], color=color, linewidth=1.6, alpha=0.6, solid_capstyle="round", zorder=2)
                ax.plot(x, m, "o", ms=7, color=color, mec=tune.SURFACE, mew=1, zorder=3)
                if name == PICKS[context]:
                    ax.plot(x, m, "o", ms=14, mfc="none", mec=tune.INK, mew=1.5, zorder=4)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([label(n).replace(" (", "\n(") for n in models], fontsize=7.5, rotation=40, ha="right")
        ax.set_title(f"Temporal, context {context}", loc="left", fontsize=11); style(ax)
    axes[0].set_ylabel("Test F1 without Kaiji − tuned TCN")
    handles = [plt.Line2D([], [], marker="o", ls="", color=grid.FAMILY_COLORS[f], ms=7, label=l)
               for f, l in grid.FAMILIES if f != "tetcn"]
    handles += [plt.Line2D([], [], color=tune.MUTED, linewidth=1.6, label=f"95% CI ({len(SEEDS)} fresh seeds)"),
                plt.Line2D([], [], marker="o", ls="", mfc=tune.SURFACE, mec=tune.MUTED, mew=1.5, ms=6, label="Grid seeds 42-44 (chose the LRs)"),
                plt.Line2D([], [], marker="o", ls="", mfc="none", mec=tune.INK, ms=12, label="Planned pick for the context"),
                tune.matplotlib.patches.Patch(color=tune.BAND, label="±0.01 seed noise")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=9)
    fig.suptitle("Temporal confirmation: tuned hybrids vs the tuned TCN", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(f"{OUT}/confirm_temporal_delta.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    rows, fits = main()
    print(len(fits), "fits;", sum(f["status"] == "ok" for f in fits), "ok")
