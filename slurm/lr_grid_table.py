"""Hybrid learning-rate grid report (Nov 6): every hybrid (4 stage orders x skip sets = 12 models) at its best
hybrid-sweep size per design and context 15/30/60, LRs searched on the full factor-of-2 grid around each part's
tuned single-model rate (study lr_grid_cc25, split 0, seeds 42-44, chosen on val F1). Works on a running study:
finished settings report their final best point, unfinished ones the best complete point so far.
Compares each hybrid at its sweep LRs (hybrid-sweep fits), its starting LRs and its best LRs, and against the best
tuned single model (lr_tune_cc25) of the same design and context.
Writes results/lr_grid_fits.csv, lr_grid_points.csv, lr_grid_cells.csv, lr_grid_table.md and lr_grid_vs_single.png.
Run: .venv/bin/python slurm/lr_grid_table.py
"""
import csv
import json
import sys
from collections import defaultdict

sys.path.insert(0, "/home/users/azq/tetcn/slurm")
import lr_tune_table as tune  # noqa: E402  (loads tetcn.py as tune.t, sets the plot style)
from lr_tune_table import mean, metrics, multiplier, paired, plt, style  # noqa: E402

t = tune.t
OUT = tune.OUT
STUDY = t.RUNS_ROOT / "studies" / "lr_grid_cc25"
DESIGNS, CONTEXTS, SEEDS = tune.DESIGNS, tune.CONTEXTS, t.LR_TUNE_SEEDS
SINGLES = [("tcn", "TCN"), ("transformer", "TE"), ("gdn", "GDN")]
SINGLE_GROUP = {single: group for group, single in t.LR_GRID_SINGLE.items()}  # The LR group each single model's rate seeds.
GROUP_LABEL = {"encoder": "TE", "gdn": "GDN", "tcn": "TCN"}
FAMILIES = [("tetcn", "TE→TCN"), ("tcnte", "TCN→TE"), ("gdntetcn", "GDN→TE→TCN"), ("gdntcnte", "GDN→TCN→TE")]
# Categorical slots 1-4 of the reference palette, in fixed order, one per stage order.
FAMILY_COLORS = dict(zip([f for f, _ in FAMILIES], ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]))
MAIN_TEST = {"temporal": 2}  # Temporal test F1 without Kaiji (column 2); with Kaiji it swings by up to ±0.06 between seeds.


def label(name):
    variant, *skips = name.split("+")
    text = "→".join(GROUP_LABEL["encoder" if s == "te" else s] for s in t.STAGES[variant])
    return text + (f" (skip {', '.join(GROUP_LABEL['encoder' if s == 'te' else s] for s in skips)})" if skips else "")


def trial_for(base, exponents, seed):
    return t.trial_id({**t._lr_point_spec(base, exponents, seed, "lr_grid"), "pipeline_version": t.PIPELINE_VERSION})


def record_row(identifier):
    """(status, (val, test, test without Kaiji), extras) of a finished fit, or None while it is pending."""
    record = t.trial_result(identifier)
    if not record:
        return None
    val, test = metrics(identifier, "val"), metrics(identifier, "test")
    result = record.get("result") or {}
    extras = {"device": record.get("device"), "fit_minutes": round((result.get("fit_seconds") or 0) / 60, 2),
              "best_epoch": result.get("best_epoch"),
              "infer_ms_per_window": ((result.get("evaluations") or {}).get("test") or {}).get("inference_ms_per_window")}
    return record.get("status"), (val.get("capture_balanced_macro_f1"), test.get("capture_balanced_macro_f1"),
                                  test.get("capture_balanced_macro_f1_without_kaiji")), extras


def load(cells):
    """cell -> exponents -> {seed: (val, test, test w/o Kaiji)} for finished fits, and the per-fit rows.
    Adds each cell's sweep-LR point (the hybrid-sweep fits) when the search never visited it."""
    points = defaultdict(lambda: defaultdict(dict))
    fits = []
    visited = defaultdict(dict)
    for line in open(STUDY / "trials.jsonl"):
        trial = json.loads(line)
        tags = trial["tags"]
        visited[(tags["variant"], tags["design"], tags["context"])][(tuple(tags["lr_exponents"]), tags["seed"])] = trial["id"]
    for key, base in cells.items():
        zero = (0,) * len(base["train"]["learning_rates"])
        for seed in SEEDS:
            visited[key].setdefault((zero, seed), trial_for(base, zero, seed))
        groups = sorted(base["train"]["learning_rates"].items())
        for (exponents, seed), identifier in visited[key].items():
            row = record_row(identifier)
            if row is None:
                continue
            status, values, extras = row
            points[key][exponents][seed] = values
            fits.append({"hybrid": key[0], "design": key[1], "context": key[2], "parameters": base["model"]["_parameters"],
                         "exponents": " ".join(map(str, exponents)),
                         **{f"lr_{g}": f"{r * 2.0 ** e:g}" for (g, r), e in zip(groups, exponents)},
                         "seed": seed, "trial": identifier, "status": status, "val_f1": values[0], "test_f1": values[1],
                         "test_f1_wo_kaiji": values[2], **extras})
    return points, fits


def score(seeds):
    values = [seeds[s][0] for s in SEEDS if s in seeds]
    return -1.0 if None in values else sum(values) / len(values)


def complete(points):
    return {e: seeds for e, seeds in points.items() if all(s in seeds for s in SEEDS)}


def rates_text(groups, exponents):
    return ", ".join(f"{GROUP_LABEL[g]} {r * 2.0 ** e:g}" for (g, r), e in zip(groups, exponents))


def multipliers_text(groups, exponents):
    return ", ".join(f"{GROUP_LABEL[g]} {multiplier(e)}" for (g, _), e in zip(groups, exponents))


def safe_paired(new, old, column):
    shared = [s for s in SEEDS if s in new and s in old and new[s][column] is not None and old[s][column] is not None]
    return paired({s: new[s] for s in shared}, {s: old[s] for s in shared}, column) if shared else None


def ci(d):
    if d is None or isinstance(d, str):
        return d or "–"
    m, lo, hi = d
    return f"{m:+.4f} [{lo:+.3f}, {hi:+.3f}]" + ("✓" if lo > 0 else ("✗" if hi < 0 else ""))


def best_singles():
    """(design, context) -> (name, exponents, seeds) of the tuned single model with the best val F1."""
    points = tune.load()
    tuned = {tuple(d["cell"]): tuple(d["best"]) for d in map(json.loads, open(tune.STUDY / "decisions.jsonl"))}
    best = {}
    for design, _ in DESIGNS:
        for context in CONTEXTS:
            options = [(name, tuned[(name, design, context)]) for name, _ in SINGLES if (name, design, context) in tuned]
            name, exponents = max(options, key=lambda o: mean(v[0] for v in points[(o[0], design, context)][o[1]].values()))
            best[(design, context)] = (name, exponents, points[(name, design, context)][exponents])
    return best


def main():
    cells, starts = t.lr_grid_cells()
    decisions = {tuple(d["cell"]): d for d in map(json.loads, open(STUDY / "decisions.jsonl"))} if (STUDY / "decisions.jsonl").exists() else {}
    points, fits = load(cells)
    singles = best_singles()
    rows, point_rows = [], []
    for name in t.LR_GRID_MODELS:
        for design, _ in DESIGNS:
            for context in CONTEXTS:
                key = (name, design, context)
                base = cells[key]
                groups = sorted(base["train"]["learning_rates"].items())
                done = complete(points[key])
                finished = key in decisions
                best = tuple(decisions[key]["best"]) if finished else (max(done, key=lambda e: score(done[e])) if done else None)
                zero, start = (0,) * len(groups), starts[key]
                single_name, single_exponents, single = singles[(design, context)]
                column = MAIN_TEST.get(design, 1)
                at = {k: done.get(e) for k, e in (("sweep", zero), ("start", start), ("best", best))}
                avg = lambda which, col: mean(v[col] for v in at[which].values()) if at[which] else float("nan")  # noqa: E731
                rows.append({"hybrid": name, "label": label(name), "family": name.split("+")[0], "design": design,
                             "context": context, "parameters": base["model"]["_parameters"],
                             "status": "done" if finished else "running", "points": len(done),
                             "sweep_lrs": rates_text(groups, zero), "start_lrs": rates_text(groups, start),
                             "best_lrs": rates_text(groups, best) if best else "", "best_vs_sweep": multipliers_text(groups, best) if best else "",
                             "best_exponents": " ".join(map(str, best)) if best else "",
                             **{f"val_{w}": avg(w, 0) for w in ("sweep", "start", "best")},
                             **{f"test_{w}": avg(w, 1) for w in ("sweep", "start", "best")},
                             **{f"test_wo_kaiji_{w}": avg(w, 2) for w in ("sweep", "start", "best")},
                             "d_test_best_vs_sweep": "same point" if best == zero else (safe_paired(at["best"], at["sweep"], column) if at["best"] and at["sweep"] else None),
                             "d_test_best_vs_start": "same point" if best == start else (safe_paired(at["best"], at["start"], column) if at["best"] and at["start"] else None),
                             "best_single": f"{dict(SINGLES)[single_name]}, LR {t.HYBRID_LR[SINGLE_GROUP[single_name]] * 2.0 ** single_exponents[0]:g}",
                             "single_val": mean(v[0] for v in single.values()), "single_test": mean(v[column] for v in single.values()),
                             "d_test_vs_single": safe_paired(at["best"], single, column) if at["best"] else None})
                for exponents, seeds in sorted(points[key].items()):
                    point_rows.append({"hybrid": name, "design": design, "context": context, "exponents": " ".join(map(str, exponents)),
                                       **{f"lr_{g}": f"{r * 2.0 ** e:g}" for (g, r), e in zip(groups, exponents)},
                                       "seeds_done": len(seeds), "val_f1": round(mean(v[0] for v in seeds.values()), 4),
                                       "test_f1": round(mean(v[1] for v in seeds.values()), 4),
                                       "test_f1_wo_kaiji": round(mean(v[2] for v in seeds.values()), 4),
                                       "is_sweep": exponents == zero, "is_start": exponents == start, "is_best": exponents == best,
                                       "cell_status": "done" if finished else "running"})
    write_csv("lr_grid_fits.csv", fits)
    write_csv("lr_grid_points.csv", point_rows)
    write_csv("lr_grid_cells.csv", [{k: (" ".join(f"{x:.4f}" for x in v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in rows])
    write_markdown(rows, fits)
    plot(rows)
    return rows


def write_csv(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{OUT}/{name}", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def f4(x):
    return "–" if x != x else f"{x:.4f}"


def write_markdown(rows, fits):
    done = [r for r in rows if r["status"] == "done"]
    ok = sum(f["status"] == "ok" for f in fits)
    status = (f"**Complete: all {len(rows)} settings finished; {len(fits)} fits ({ok} ok).**" if len(done) == len(rows) else
              f"**Status: {len(done)} of {len(rows)} settings finished; {len(fits)} fits done ({ok} ok).** "
              "Unfinished settings show their best complete point so far.")
    lines = ["# Hybrid learning-rate grid (lr_grid_cc25)", "", status, "",
             "Each hybrid runs at its best hybrid-sweep size. Its learning rates (one per part: TE, GDN, TCN) start at the rate "
             "the single-model tuning (lr_tune_cc25) chose for that part at the same design and context. Each round runs every "
             "point within one factor of 2 on all rates at once (8 neighbours for 2-part hybrids, 26 for 3-part ones); a setting "
             "ends when every neighbour of its best point is worse. Points are 3 seeds (42-44) on split 0, chosen by mean val F1; "
             "test F1 is never used in the search.", "",
             "Sweep = the hybrid sweep's rates (TE 0.01, GDN 0.01, TCN 0.03). **Temporal test F1 is without Kaiji** (with Kaiji "
             "it swings by up to ±0.06 between seeds; it is in its own column of the temporal table and in the CSVs). Δ = mean paired difference over the 3 seeds with 95% t "
             "interval; ✓ above 0, ✗ below. Val F1 of the best point is optimistic: it is the maximum of many noisy points.", "",
             "## Tuned hybrids vs tuned single models", "",
             "Per design and context: the best tuned single model, and the finished hybrid with the best val F1 (selected on "
             "val, so a fair comparison).", "",
             "| Design | Ctx | Best single (tuned LR) | Single val / test | Best hybrid by val | Hybrid LRs | Hybrid val / test | Δ test vs single | Hybrids done |",
             "|---|---|---|---|---|---|---|---|---|"]
    for design, design_label in DESIGNS:
        for context in CONTEXTS:
            group = [r for r in done if r["design"] == design and r["context"] == context]
            any_row = next(r for r in rows if r["design"] == design and r["context"] == context)
            if not group:
                lines.append(f"| {design_label} | {context} | {any_row['best_single']} | {f4(any_row['single_val'])} / "
                             f"{f4(any_row['single_test'])} | – | | | | 0 of 12 |")
                continue
            h = max(group, key=lambda r: r["val_best"])
            lines.append(f"| {design_label} | {context} | {h['best_single']} | {f4(h['single_val'])} / {f4(h['single_test'])} | "
                         f"{h['label']} | {h['best_lrs']} | {f4(h['val_best'])} / {f4(h['test_best' if design != 'temporal' else 'test_wo_kaiji_best'])} | "
                         f"{ci(h['d_test_vs_single'])} | {len(group)} of 12 |")
    lines.append("")
    for design, design_label in DESIGNS:
        temporal = design == "temporal"
        test = "test_wo_kaiji" if temporal else "test"
        lines += [f"## {design_label}", "",
                  "| Hybrid | Ctx | Params | Status | Points | Start LRs | Best LRs (vs sweep) | Val sweep / start / best | "
                  f"Test{' w/o Kaiji' if temporal else ''} sweep / start / best | "
                  f"{'Test with Kaiji sweep / start / best | ' if temporal else ''}Δ test best − sweep | Δ test best − start | Δ test vs best single |",
                  "|---|---|---|---|---|---|---|---|---|" + ("---|" if temporal else "") + "---|---|---|"]
        for r in rows:
            if r["design"] != design:
                continue
            lines.append(f"| {r['label']} | {r['context']} | {r['parameters']:,} | {r['status']} | {r['points']} | {r['start_lrs']} | "
                         f"{r['best_lrs']} ({r['best_vs_sweep']}) | {f4(r['val_sweep'])} / {f4(r['val_start'])} / {f4(r['val_best'])} | "
                         f"{f4(r[test + '_sweep'])} / {f4(r[test + '_start'])} / {f4(r[test + '_best'])} | "
                         + (f"{f4(r['test_sweep'])} / {f4(r['test_start'])} / {f4(r['test_best'])} | " if temporal else "")
                         + f"{ci(r['d_test_best_vs_sweep'])} | {ci(r['d_test_best_vs_start'])} | {ci(r['d_test_vs_single'])} |")
        lines.append("")
    lines += ["Every point tried is in lr_grid_points.csv, every fit in lr_grid_fits.csv, and this table in lr_grid_cells.csv.", ""]
    open(f"{OUT}/lr_grid_table.md", "w").write("\n".join(lines))


def plot(rows):
    """Test F1 change of each finished hybrid (at its best LRs) against the best tuned single model."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, (design, design_label) in zip(axes, DESIGNS):
        ax.axhspan(-0.01, 0.01, color=tune.BAND, zorder=0)
        ax.axhline(0, color=tune.AXIS, linewidth=1)
        for c, context in enumerate(CONTEXTS):
            group = [r for r in rows if r["design"] == design and r["context"] == context]
            chosen = max((r for r in group if r["status"] == "done"), key=lambda r: r["val_best"], default=None)
            for i, r in enumerate(group):
                if r["status"] != "done" or r["d_test_vs_single"] is None:
                    continue
                x = c + (i - (len(group) - 1) / 2) * 0.065
                m, lo, hi = r["d_test_vs_single"]
                color = FAMILY_COLORS[r["hybrid"].split("+")[0]]
                ax.plot([x, x], [lo, hi], color=color, linewidth=1.2, alpha=0.45, solid_capstyle="round", zorder=2)
                ax.plot(x, m, "o", ms=6, color=color, mec=tune.SURFACE, mew=1, zorder=3)
                if r is chosen:
                    ax.plot(x, m, "o", ms=13, mfc="none", mec=tune.INK, mew=1.5, zorder=4)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"ctx {c}" for c in CONTEXTS])
        ax.set_title(design_label + (" (test without Kaiji)" if design == "temporal" else ""), loc="left", fontsize=11); style(ax)
    axes[0].set_ylabel("Test F1 − best tuned single model")
    handles = [plt.Line2D([], [], marker="o", ls="", color=FAMILY_COLORS[f], ms=7, label=l) for f, l in FAMILIES]
    handles += [plt.Line2D([], [], marker="o", ls="", mfc="none", mec=tune.INK, ms=12, label="Best hybrid by val F1"),
                plt.Line2D([], [], color=tune.MUTED, linewidth=1.2, label="95% CI (3 seeds)"),
                tune.matplotlib.patches.Patch(color=tune.BAND, label="±0.01 seed noise")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=9)
    done = sum(r["status"] == "done" for r in rows)
    progress = f"all {done} settings" if done == len(rows) else f"{done} of {len(rows)} settings finished"
    fig.suptitle(f"Tuned hybrids vs the best tuned single model ({progress}; skip variants side by side)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(f"{OUT}/lr_grid_vs_single.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    rows = main()
    print(sum(r["status"] == "done" for r in rows), "of", len(rows), "settings done")
