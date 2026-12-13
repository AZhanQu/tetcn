"""Single-model learning rates with five seeds (Nov 8): seeds 45-46 added to every point lr_tune_cc25 tried for TE and
GDN (study lr_tune_seeds_cc25, split 0), with the axis search continued only where the 5-seed best moved. Reports
whether the best rate moved, the paired test change when it did, and the seed SD from 3 vs 5 seeds.
Writes results/lr_tune_seeds_table.md and lr_tune_seeds_points.csv.
Run: .venv/bin/python slurm/lr_tune_seeds_table.py
"""
import json
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, "/home/users/azq/tetcn/slurm")
import lr_tune_table as tune  # noqa: E402  (loads tetcn.py as tune.t)
from lr_grid_table import ci, f4, write_csv  # noqa: E402
from lr_tune_table import mean, metrics, multiplier, paired  # noqa: E402

t = tune.t
STUDY = t.RUNS_ROOT / "studies" / "lr_tune_seeds_cc25"
OLD = t.RUNS_ROOT / "studies" / "lr_tune_cc25"
MODELS = [("transformer", "TE"), ("gdn", "GDN")]
SEEDS3, SEEDS5 = t.LR_TUNE_SEEDS, t.LR_TUNE_SEEDS + t.LR_TUNE_EXTRA_SEEDS
MAIN_TEST = {"temporal": 2}


def load():
    """cell -> exponents -> {seed: (val, test, test w/o Kaiji)} over both studies."""
    cells = defaultdict(lambda: defaultdict(dict))
    for study in (OLD, STUDY):
        for line in open(study / "trials.jsonl"):
            trial = json.loads(line)
            tags = trial["tags"]
            if tags["variant"] not in dict(MODELS):
                continue
            val, test = metrics(trial["id"], "val"), metrics(trial["id"], "test")
            if not val:
                continue
            cells[(tags["variant"], tags["design"], tags["context"])][tuple(tags["lr_exponents"])][tags["seed"]] = (
                val.get("capture_balanced_macro_f1"), test.get("capture_balanced_macro_f1"),
                test.get("capture_balanced_macro_f1_without_kaiji"))
    return cells


def sd(seeds, wanted, column):
    values = [seeds[s][column] for s in wanted if s in seeds and seeds[s][column] is not None]
    return statistics.stdev(values) if len(values) > 1 else float("nan")


def main():
    cells = load()
    old = {tuple(d["cell"]): tuple(d["best"]) for d in map(json.loads, open(OLD / "decisions.jsonl"))}
    new = {tuple(d["cell"]): tuple(d["best"]) for d in map(json.loads, open(STUDY / "decisions.jsonl"))}
    rows, point_rows = [], []
    for name, model_label in MODELS:
        for design, design_label in tune.DESIGNS:
            for context in tune.CONTEXTS:
                key = (name, design, context)
                if key not in new:
                    continue
                points, column = cells[key], MAIN_TEST.get(design, 1)
                rate = t.HYBRID_LR["encoder" if name == "transformer" else "gdn"]
                five = {e: s for e, s in points.items() if all(x in s for x in SEEDS5)}
                sd3 = [sd(s, SEEDS3, 0) for s in five.values()]
                sd5 = [sd(s, SEEDS5, 0) for s in five.values()]
                sdt3 = [sd(s, SEEDS3, column) for s in five.values()]
                sdt5 = [sd(s, SEEDS5, column) for s in five.values()]
                o, n = old[key], new[key]
                rows.append({"model": model_label, "design": design_label, "context": context, "points": len(five),
                             "old_lr": rate * 2.0 ** o[0], "new_lr": rate * 2.0 ** n[0], "moved": o != n,
                             "move": multiplier(n[0] - o[0]) if o != n else "",
                             "val_old3": mean(points[o][s][0] for s in SEEDS3), "val_old5": mean(points[o][s][0] for s in SEEDS5),
                             "val_new5": mean(points[n][s][0] for s in SEEDS5),
                             "test_old5": mean(points[o][s][column] for s in SEEDS5), "test_new5": mean(points[n][s][column] for s in SEEDS5),
                             "d_test": paired({s: points[n][s] for s in SEEDS5}, {s: points[o][s] for s in SEEDS5}, column) if o != n else "same point",
                             "val_sd3": statistics.mean(sd3), "val_sd5": statistics.mean(sd5),
                             "test_sd3": statistics.mean(sdt3), "test_sd5": statistics.mean(sdt5)})
                for e, s in sorted(points.items()):
                    point_rows.append({"model": name, "design": design, "context": context, "lr": rate * 2.0 ** e[0], "seeds": len(s),
                                       "val_f1_3": round(mean(s[x][0] for x in SEEDS3 if x in s), 4),
                                       "val_f1_5": round(mean(s[x][0] for x in SEEDS5 if x in s), 4),
                                       "test_f1_5": round(mean(s[x][column] for x in SEEDS5 if x in s), 4),
                                       "val_sd_5": round(sd(s, SEEDS5, 0), 4), "old_best": e == o, "new_best": e == n})
    write_csv("lr_tune_seeds_points.csv", point_rows)
    moved = [r for r in rows if r["moved"]]
    lines = ["# Single-model learning rates with five seeds (lr_tune_seeds_cc25)", "",
             f"**Complete: {len(rows)} settings (TE and GDN × 3 designs × contexts 15/30/60).** Seeds 45-46 were added to every "
             "learning rate lr_tune_cc25 tried (seeds 42-44); where the 5-seed mean val F1 moved the best rate, the factor-of-2 "
             "axis search continued with 5 seeds. Temporal test F1 is without Kaiji. Δ = paired test change of the new best "
             "rate vs the old one over the 5 seeds, 95% t interval.", "",
             f"**Best rate moved in {len(moved)} of {len(rows)} settings.** Seed SD of val F1 (mean over points with 5 seeds): "
             f"{statistics.mean(r['val_sd3'] for r in rows):.4f} from seeds 42-44, {statistics.mean(r['val_sd5'] for r in rows):.4f} "
             f"from 42-46; test: {statistics.mean(r['test_sd3'] for r in rows):.4f} vs {statistics.mean(r['test_sd5'] for r in rows):.4f}.", "",
             "| Model | Design | Ctx | Points | Old best LR (3 seeds) | New best LR (5 seeds) | Val old (3 / 5 seeds) / new | "
             "Test old / new (5 seeds) | Δ test new − old | Val SD 3 / 5 seeds | Test SD 3 / 5 seeds |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['design']} | {r['context']} | {r['points']} | {r['old_lr']:g} | "
                     f"{r['new_lr']:g}{' (' + r['move'] + ')' if r['moved'] else ''} | {f4(r['val_old3'])} / {f4(r['val_old5'])} / {f4(r['val_new5'])} | "
                     f"{f4(r['test_old5'])} / {f4(r['test_new5'])} | {ci(r['d_test'])} | {r['val_sd3']:.4f} / {r['val_sd5']:.4f} | "
                     f"{r['test_sd3']:.4f} / {r['test_sd5']:.4f} |")
    lines += ["", "Every point is in lr_tune_seeds_points.csv.", ""]
    open(f"{tune.OUT}/lr_tune_seeds_table.md", "w").write("\n".join(lines))
    return rows


if __name__ == "__main__":
    main()
