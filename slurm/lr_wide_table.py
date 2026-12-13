"""Wide learning-rate search report (Nov 8): the six confirmation hybrids (TCNTE+TE and five GDN hybrids) on all three
designs at contexts 15/30/60 (study lr_wide_cc25, split 0, seeds 42-46, chosen on mean val F1). Round 1 scans every
part from /16 to x16 in x4 steps plus the lr_grid best; then sqrt(2)-step grid search from the best point. Works on a
running study: finished settings report their final best point, unfinished ones the best complete (5-seed) point so far.
Compares each setting's best point with the lr_grid best (its start), the sweep rates and the best tuned single model.
Writes results/lr_wide_fits.csv, lr_wide_points.csv, lr_wide_cells.csv, lr_wide_table.md and lr_wide_delta.png.
Run: .venv/bin/python slurm/lr_wide_table.py
"""
import json
import sys
from collections import defaultdict

sys.path.insert(0, "/home/users/azq/tetcn/slurm")
import lr_grid_table as grid  # noqa: E402  (loads tetcn.py as grid.t, sets the plot style)
import lr_tune_table as tune  # noqa: E402
from lr_grid_table import ci, f4, label, rates_text, safe_paired, write_csv  # noqa: E402
from lr_tune_table import mean, plt, style  # noqa: E402

t = grid.t
OUT = tune.OUT
STUDY = t.RUNS_ROOT / "studies" / "lr_wide_cc25"
DESIGNS, CONTEXTS, SEEDS = tune.DESIGNS, tune.CONTEXTS, t.LR_WIDE_SEEDS
MAIN_TEST = grid.MAIN_TEST
ORDER = ["tcnte+te", "gdntetcn+te+tcn", "gdntcnte+tcn+te", "gdntetcn", "gdntetcn+te", "gdntcnte+te"]
# Categorical slots of the reference palette, one per hybrid, in ORDER.
COLORS = dict(zip(ORDER, ["#eda100", "#2a78d6", "#eb6834", "#1baf7a", "#e87ba4", "#8a5cd6"]))


def multipliers_text(groups, exponents):
    """Half-log2 exponents as multipliers of the sweep rates."""
    return ", ".join(f"{grid.GROUP_LABEL[g]} {multiplier(e)}" for (g, _), e in zip(groups, exponents))


def multiplier(e):
    factor = 2.0 ** (e / 2)
    return "×1" if e == 0 else (f"×{factor:.3g}" if e > 0 else f"÷{1 / factor:.3g}")


def load(cells):
    """cell -> exponents -> {seed: (val, test, test w/o Kaiji)} for finished fits, the per-fit rows, and queued counts."""
    points = defaultdict(lambda: defaultdict(dict))
    queued = defaultdict(set)
    fits = []
    for line in open(STUDY / "trials.jsonl"):
        trial = json.loads(line)
        tags = trial["tags"]
        # Tags store log2 exponents; the search (starts, decisions x2) counts half-log2 steps.
        key, exponents = (tags["variant"], tags["design"], tags["context"]), tuple(round(2 * e) for e in tags["lr_exponents"])
        queued[key].add(exponents)
        row = grid.record_row(trial["id"])
        if row is None:
            continue
        status, values, extras = row
        points[key][exponents][tags["seed"]] = values
        groups = sorted(cells[key]["train"]["learning_rates"].items())
        fits.append({"hybrid": key[0], "design": key[1], "context": key[2], "exponents_half_log2": " ".join(f"{e:g}" for e in exponents),
                     **{f"lr_{g}": f"{r * 2.0 ** (e / 2):g}" for (g, r), e in zip(groups, exponents)},
                     "seed": tags["seed"], "trial": trial["id"], "status": status, "val_f1": values[0], "test_f1": values[1],
                     "test_f1_wo_kaiji": values[2], **extras})
    return points, queued, fits


def complete(seeds_by_point):
    return {e: s for e, s in seeds_by_point.items() if all(seed in s for seed in SEEDS)}


def score(seeds):
    values = [seeds[s][0] for s in SEEDS]
    return -1.0 if None in values else sum(values) / len(values)


def main():
    cells, starts = t.lr_wide_cells()
    decisions = {tuple(d["cell"]): d for d in map(json.loads, open(STUDY / "decisions.jsonl"))} if (STUDY / "decisions.jsonl").exists() else {}
    points, queued, fits = load(cells)
    singles = grid.best_singles()
    rows, point_rows = [], []
    for design, _ in DESIGNS:
        for context in CONTEXTS:
            for name in ORDER:
                key = (name, design, context)
                base = cells[key]
                groups = sorted(base["train"]["learning_rates"].items())
                done = complete(points[key])
                finished = key in decisions
                # decisions.jsonl stores log2 exponents; points use half-log2 units.
                best = tuple(round(2 * e) for e in decisions[key]["best"]) if finished else (max(done, key=lambda e: score(done[e])) if done else None)
                zero, start = (0,) * len(groups), starts[key]
                round1 = 1 + len(grid.t.LR_WIDE_SCAN) ** len(groups)
                stage = "done" if finished else ("round 1" if len(done) < round1 and len(queued[key]) <= round1 else "refining")
                column = MAIN_TEST.get(design, 1)
                at = {k: done.get(e) for k, e in (("sweep", zero), ("start", start), ("best", best))}
                avg = lambda which, col: mean(v[col] for v in at[which].values()) if at[which] else float("nan")  # noqa: E731
                single_name, single_exponents, single = singles[(design, context)]
                rows.append({"hybrid": name, "label": label(name), "design": design, "context": context,
                             "parameters": base["model"]["_parameters"], "status": stage,
                             "points_done": len(done), "points_queued": len(queued[key]), "round1_points": round1,
                             "start_lrs": rates_text(groups, tuple(e / 2 for e in start)),
                             "best_lrs": rates_text(groups, tuple(e / 2 for e in best)) if best else "",
                             "best_vs_sweep": multipliers_text(groups, best) if best else "",
                             "best_exponents_half_log2": " ".join(f"{e:g}" for e in best) if best else "",
                             **{f"val_{w}": avg(w, 0) for w in ("sweep", "start", "best")},
                             **{f"test_{w}": avg(w, column) for w in ("sweep", "start", "best")},
                             "test_with_kaiji_best": avg("best", 1),
                             "d_test_best_vs_start": "same point" if best == start else (safe_paired(at["best"], at["start"], column) if at["best"] and at["start"] else None),
                             "d_test_best_vs_sweep": "same point" if best == zero else (safe_paired(at["best"], at["sweep"], column) if at["best"] and at["sweep"] else None),
                             "best_single": f"{dict(grid.SINGLES)[single_name]}, LR {t.HYBRID_LR[grid.SINGLE_GROUP[single_name]] * 2.0 ** single_exponents[0]:g}",
                             "single_test": mean(v[column] for v in single.values()),
                             "d_test_vs_single": safe_paired(at["best"], single, column) if at["best"] else None})
                for exponents, seeds in sorted(points[key].items()):
                    point_rows.append({"hybrid": name, "design": design, "context": context,
                                       "exponents_half_log2": " ".join(f"{e:g}" for e in exponents),
                                       **{f"lr_{g}": f"{r * 2.0 ** (e / 2):g}" for (g, r), e in zip(groups, exponents)},
                                       "seeds_done": len(seeds), "val_f1": round(mean(v[0] for v in seeds.values()), 4),
                                       "test_f1": round(mean(v[1] for v in seeds.values()), 4),
                                       "test_f1_wo_kaiji": round(mean(v[2] for v in seeds.values()), 4),
                                       "is_sweep": exponents == zero, "is_lr_grid_best": exponents == start, "is_best": exponents == best})
    write_csv("lr_wide_fits.csv", fits)
    write_csv("lr_wide_points.csv", point_rows)
    write_csv("lr_wide_cells.csv", [{k: (" ".join(f"{x:.4f}" for x in v) if isinstance(v, tuple) else v) for k, v in r.items()} for r in rows])
    write_markdown(rows, fits)
    plot(rows)
    return rows


def write_markdown(rows, fits):
    done = sum(r["status"] == "done" for r in rows)
    ok = sum(f["status"] == "ok" for f in fits)
    status = (f"**Complete: all {len(rows)} settings finished; {len(fits)} fits ({ok} ok).**" if done == len(rows) else
              f"**Status: {done} of {len(rows)} settings finished, {sum(r['status'] == 'refining' for r in rows)} refining, "
              f"{sum(r['status'] == 'round 1' for r in rows)} in the round-1 scan; {len(fits)} fits done ({ok} ok).** "
              "Unfinished settings show their best complete (5-seed) point so far; settings with no complete point show –.")
    lines = ["# Wide learning-rate search (lr_wide_cc25)", "", status, "",
             "Six hybrids (TCNTE+TE and the five GDN hybrids of the temporal confirmation) at their confirmation sizes, every "
             "design, contexts 15/30/60, split 0, **5 seeds (42-46)**. Round 1 runs a ×4 grid from ÷16 to ×16 of the sweep rates "
             "on every part (25 or 125 points) plus the lr_grid best; then a √2-step grid search (all 3^k − 1 neighbours) from "
             "the best point by mean val F1, until every neighbour of the best is done and worse. Test F1 is never used in the search.", "",
             "Start = the lr_grid best (3 seeds, factor-2 grid). **Temporal test F1 is without Kaiji.** Δ = mean paired "
             "difference with 95% t interval (5 seeds; 3 shared seeds, 42-44, against the single model); ✓ above 0, ✗ below. "
             "The best point's val F1 is optimistic: it is the maximum of 25-125+ noisy points.", ""]
    for design, design_label in DESIGNS:
        lines += [f"## {design_label}", "",
                  "| Hybrid | Ctx | Status | Points done / queued | Start LRs (lr_grid) | Best LRs (vs sweep) | Val sweep / start / best | "
                  "Test sweep / start / best | Δ test best − start | Δ test best − sweep | Best single | Δ test vs single |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["design"] != design:
                continue
            lines.append(f"| {r['label']} | {r['context']} | {r['status']} | {r['points_done']} / {r['points_queued']} | {r['start_lrs']} | "
                         f"{r['best_lrs']} ({r['best_vs_sweep']}) | {f4(r['val_sweep'])} / {f4(r['val_start'])} / {f4(r['val_best'])} | "
                         f"{f4(r['test_sweep'])} / {f4(r['test_start'])} / {f4(r['test_best'])} | {ci(r['d_test_best_vs_start'])} | "
                         f"{ci(r['d_test_best_vs_sweep'])} | {r['best_single']} ({f4(r['single_test'])}) | {ci(r['d_test_vs_single'])} |")
        lines.append("")
    lines += ["Every point is in lr_wide_points.csv, every fit in lr_wide_fits.csv, and these tables in lr_wide_cells.csv.", ""]
    open(f"{OUT}/lr_wide_table.md", "w").write("\n".join(lines))


def plot(rows):
    """Test F1 of each setting's best point minus its lr_grid start, and minus the best tuned single model."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharey="row")
    for row_axes, field, ylabel in ((axes[0], "d_test_best_vs_start", "Test F1: best − lr_grid start"),
                                    (axes[1], "d_test_vs_single", "Test F1: best − tuned single")):
        for ax, (design, design_label) in zip(row_axes, DESIGNS):
            ax.axhspan(-0.01, 0.01, color=tune.BAND, zorder=0)
            ax.axhline(0, color=tune.AXIS, linewidth=1)
            for c, context in enumerate(CONTEXTS):
                for i, name in enumerate(ORDER):
                    r = next(r for r in rows if r["hybrid"] == name and r["design"] == design and r["context"] == context)
                    d = r[field]
                    if d == "same point":
                        d = (0.0, 0.0, 0.0)
                    if not d:
                        continue
                    x = c + (i - (len(ORDER) - 1) / 2) * 0.11
                    m, lo, hi = d
                    filled = r["status"] == "done"
                    ax.plot([x, x], [lo, hi], color=COLORS[name], linewidth=1.2, alpha=0.45, zorder=2)
                    ax.plot(x, m, "o", ms=6, color=COLORS[name], mfc=COLORS[name] if filled else tune.SURFACE, mec=COLORS[name], mew=1.2, zorder=3)
            ax.set_xticks(range(3)); ax.set_xticklabels([f"ctx {c}" for c in CONTEXTS])
            if field == "d_test_best_vs_start":
                ax.set_title(design_label + (" (test without Kaiji)" if design == "temporal" else ""), loc="left", fontsize=11)
            style(ax)
        row_axes[0].set_ylabel(ylabel)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[n], ms=7, label=label(n)) for n in ORDER]
    handles += [plt.Line2D([], [], marker="o", ls="", mfc=tune.SURFACE, mec=tune.MUTED, ms=7, label="setting still running"),
                tune.matplotlib.patches.Patch(color=tune.BAND, label="±0.01")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    done = sum(r["status"] == "done" for r in rows)
    fig.suptitle(f"Wide LR search: best point vs lr_grid start and vs tuned single ({done} of {len(rows)} settings finished)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(f"{OUT}/lr_wide_delta.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    rows = main()
    print(sum(r["status"] == "done" for r in rows), "of", len(rows), "settings done")
