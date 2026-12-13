"""Learning-rate tuning report (Nov 5): greedy factor-of-2 search of each learning-rate group around the sweep's
rates, per model, design and context 15/30/60 (study lr_tune_cc25, split 0, seeds 42-44, chosen on val F1).
Writes results/lr_tune_points.csv, results/lr_tune_table.md, results/lr_tune_delta.png and results/lr_tune_curves.png.
Run: .venv/bin/python slurm/lr_tune_table.py
"""
import csv
import importlib.util
import json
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
STUDY = t.RUNS_ROOT / "studies" / "lr_tune_cc25"
MODELS = [("tcn", "TCN"), ("transformer", "TE"), ("gdn", "GDN"), ("tcnte+te", "TCNTE + TE skip"), ("gdntcnte", "GDN→TCN→TE")]
LABEL = dict(MODELS)
DESIGNS = [("time_blocks", "Time blocks"), ("random_windows", "Random windows"), ("temporal", "Temporal")]
CONTEXTS = (15, 30, 60)
# Categorical slots 1-5 of the reference palette, in fixed order (as in confirm_table.py).
COLORS = {"tcn": "#2a78d6", "transformer": "#eb6834", "gdn": "#1baf7a", "tcnte+te": "#eda100", "gdntcnte": "#e87ba4"}
SURFACE, INK, INK2, MUTED, GRID, AXIS, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#efeee9"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlecolor": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def metrics(identifier, split):
    record = t.trial_result(identifier)
    if not record or record.get("status") != "ok":
        return {}
    return ((((record.get("result") or {}).get("evaluations") or {}).get(split) or {}).get("metrics") or {})


def load():
    """cell -> exponents -> {seed: (val F1, test F1, test F1 without Kaiji)}"""
    cells = defaultdict(lambda: defaultdict(dict))
    for line in open(STUDY / "trials.jsonl"):
        trial = json.loads(line)
        tags = trial["tags"]
        val, test = metrics(trial["id"], "val"), metrics(trial["id"], "test")
        cells[(tags["variant"], tags["design"], tags["context"])][tuple(tags["lr_exponents"])][tags["seed"]] = (
            val.get("capture_balanced_macro_f1"), test.get("capture_balanced_macro_f1"),
            test.get("capture_balanced_macro_f1_without_kaiji"))
    return cells


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else float("nan")


def paired(new, old, column):
    """Mean of new - old over shared seeds, with the 95% t interval."""
    diffs = [new[s][column] - old[s][column] for s in sorted(set(new) & set(old))
             if new[s][column] is not None and old[s][column] is not None]
    m = statistics.mean(diffs)
    half = stats.t.ppf(0.975, len(diffs) - 1) * statistics.stdev(diffs) / len(diffs) ** 0.5 if len(diffs) > 1 else 0.0
    return m, m - half, m + half


def multiplier(e):
    return "×1" if e == 0 else (f"×{2 ** e:g}" if e > 0 else f"÷{2 ** -e:g}")


def main():
    cells = load()
    decisions = {tuple(d["cell"]): d for d in map(json.loads, open(STUDY / "decisions.jsonl"))}
    selection = {key: base for key, (score, base) in t.confirm_selection().items() if key[2] in CONTEXTS}
    rows, point_rows, grids = [], [], []
    for name, _ in MODELS:
        for design, _ in DESIGNS:
            for context in CONTEXTS:
                key = (name, design, context)
                if key not in decisions:
                    continue
                points, decision = cells[key], decisions[key]
                groups = sorted(selection[key]["train"]["learning_rates"].items())
                center, best = (0,) * len(groups), tuple(decision["best"])
                old, new = points[center], points[best]
                seed_sd = statistics.stdev([v[0] for v in old.values()])
                val_d = paired(new, old, 0)
                test_d = paired(new, old, 1)
                wk_d = paired(new, old, 2) if design == "temporal" else None
                rows.append(dict(model=name, design=design, context=context, groups=[g for g, _ in groups],
                                 old_rates=[r for _, r in groups], best=best, points=len(points),
                                 parameters=selection[key]["model"]["_parameters"],
                                 val_old=mean(v[0] for v in old.values()), val_new=mean(v[0] for v in new.values()),
                                 test_old=mean(v[1] for v in old.values()), test_new=mean(v[1] for v in new.values()),
                                 wk_old=mean(v[2] for v in old.values()), wk_new=mean(v[2] for v in new.values()),
                                 seed_sd=seed_sd, val_d=val_d, test_d=test_d, wk_d=wk_d))
                for exponents, seeds in sorted(points.items()):
                    point_rows.append({"model": name, "design": design, "context": context,
                                       "exponents": " ".join(map(str, exponents)),
                                       "rates": " ".join(f"{g}={r * 2.0 ** e:g}" for (g, r), e in zip(groups, exponents)),
                                       "val_f1": round(mean(v[0] for v in seeds.values()), 4),
                                       "val_sd": round(statistics.stdev([v[0] for v in seeds.values()]), 4),
                                       "test_f1": round(mean(v[1] for v in seeds.values()), 4),
                                       "best": exponents == best})
                grids.append((key, groups, points, best))
    with open(f"{OUT}/lr_tune_points.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(point_rows[0]))
        writer.writeheader(); writer.writerows(point_rows)
    write_markdown(rows, grids)
    plot_delta(rows)
    plot_curves(cells)
    return rows


def ci(d):
    m, lo, hi = d
    mark = "✓" if lo > 0 else ("✗" if hi < 0 else "")
    return f"{m:+.4f} [{lo:+.3f}, {hi:+.3f}]{mark}"


def write_markdown(rows, grids):
    moved = [r for r in rows if any(r["best"])]
    lines = ["# Learning-rate tuning (lr_tune_cc25)", "",
             "Greedy search in factors of 2 per learning-rate group, starting at the sweep's rates, for each model at its "
             "confirmation size (best split-0 size per design and context). Each point is 3 seeds (42-44) on split 0, scored "
             "by mean val capture-balanced macro F1; a setting stops when every ×2 and ÷2 neighbour of its best point is worse. "
             "Test F1 was not used in the search.", "",
             f"**{len(moved)} of {len(rows)} settings moved; {sum(r['points'] for r in rows)} points, "
             f"{3 * sum(r['points'] for r in rows)} fits (the centre points reuse the sweep's fits).**", "",
             "Δ columns: mean paired difference (best − old) over the 3 seeds with 95% t interval; ✓ = interval above 0, "
             "✗ = below. Val Δ is optimistic: the best point is the maximum of the points tried on the same val data. "
             "Seed SD = SD of val F1 over the 3 seeds at the old rates.", "",
             "Groups: encoder = TE, gdn = GDN, tcn = TCN stage; single models have one rate (all).", ""]
    for design, design_label in DESIGNS:
        lines += [f"## {design_label}", "",
                  "| Model | Ctx | Params | Old LR | Best LR | Points | Val old → new | Val Δ | Test old → new | Test Δ | Seed SD |"
                  + (" Test w/o Kaiji old → new |" if design == "temporal" else ""),
                  "|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if design == "temporal" else "")]
        for r in rows:
            if r["design"] != design:
                continue
            old = ", ".join(f"{g} {x:g}" for g, x in zip(r["groups"], r["old_rates"])) if len(r["groups"]) > 1 else f"{r['old_rates'][0]:g}"
            best = ", ".join(f"{g} {multiplier(e)}" for g, e in zip(r["groups"], r["best"])) if any(r["best"]) else "same"
            if any(r["best"]):
                best = f"**{best}**"
            line = (f"| {LABEL[r['model']]} | {r['context']} | {r['parameters']:,} | {old} | {best} | {r['points']} | "
                    f"{r['val_old']:.4f} → {r['val_new']:.4f} | {ci(r['val_d']) if any(r['best']) else '–'} | "
                    f"{r['test_old']:.4f} → {r['test_new']:.4f} | {ci(r['test_d']) if any(r['best']) else '–'} | {r['seed_sd']:.4f} |")
            if design == "temporal":
                line += f" {r['wk_old']:.4f} → {r['wk_new']:.4f} |"
            lines.append(line)
        lines.append("")
    if moved:
        test_gains = [r["test_d"][0] for r in moved]
        lines += ["## Summary of moved settings", "",
                  f"- Mean test Δ over the {len(moved)} moved settings: {statistics.mean(test_gains):+.4f} "
                  f"(range {min(test_gains):+.4f} to {max(test_gains):+.4f}); "
                  f"{sum(r['test_d'][1] > 0 for r in moved)} with test interval above 0, "
                  f"{sum(r['test_d'][2] < 0 for r in moved)} below.",
                  f"- Mean val Δ: {statistics.mean(r['val_d'][0] for r in moved):+.4f}."]
        steady = [r["test_d"][0] for r in moved if r["design"] != "temporal"]
        steady += [r["wk_new"] - r["wk_old"] for r in moved if r["design"] == "temporal"]
        lines += [f"- Temporal test F1 with Kaiji swings by up to ±0.06 between seeds, so using test F1 without Kaiji for the "
                  f"temporal settings instead: mean test Δ {statistics.mean(steady):+.4f} "
                  f"(range {min(steady):+.4f} to {max(steady):+.4f}).", ""]
    lines += ["## Every point tried", "", "Mean val F1 (± seed SD) and mean test F1 per point; ★ = best. Exponents follow the group order.", ""]
    for (name, design, context), groups, points, best in grids:
        lines += [f"**{LABEL[name]}, {dict(DESIGNS)[design]}, context {context}** ({', '.join(g for g, _ in groups)})", "",
                  "| LR | Val F1 | Test F1 |", "|---|---|---|"]
        for exponents, seeds in sorted(points.items(), key=lambda item: -mean(v[0] for v in item[1].values())):
            label = ", ".join(f"{g} {r * 2.0 ** e:g}" for (g, r), e in zip(groups, exponents))
            val = [v[0] for v in seeds.values()]
            lines.append(f"| {label}{' ★' if exponents == best else ''} | {mean(val):.4f} ± {statistics.stdev(val):.4f} | "
                         f"{mean(v[1] for v in seeds.values()):.4f} |")
        lines.append("")
    open(f"{OUT}/lr_tune_table.md", "w").write("\n".join(lines))


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_delta(rows):
    """Test and val change (best − old) per setting, against a ±0.01 seed-noise band."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (design, design_label) in zip(axes, DESIGNS):
        ax.axhspan(-0.01, 0.01, color=BAND, zorder=0)
        ax.axhline(0, color=AXIS, linewidth=1)
        for c, context in enumerate(CONTEXTS):
            for m, (name, _) in enumerate(MODELS):
                r = next((r for r in rows if (r["model"], r["design"], r["context"]) == (name, design, context)), None)
                if r is None:
                    continue
                x = c + (m - 2) * 0.15
                if not any(r["best"]):
                    ax.plot(x, 0, "o", ms=5, mfc=SURFACE, mec=COLORS[name], mew=1.2, zorder=3)
                    continue
                m_, lo, hi = r["wk_d"] or r["test_d"]
                ax.plot([x, x], [lo, hi], color=COLORS[name], linewidth=2, solid_capstyle="round", zorder=2)
                ax.plot(x, m_, "o", ms=8, color=COLORS[name], mec=SURFACE, mew=2, zorder=4)
                ax.plot(x, r["val_d"][0], "^", ms=6, color=COLORS[name], mec=SURFACE, mew=1, zorder=3, alpha=0.8)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"ctx {c}" for c in CONTEXTS])
        ax.set_title(design_label + (" (test without Kaiji)" if design == "temporal" else ""), loc="left", fontsize=11); style(ax)
    axes[0].set_ylabel("Change with tuned LR (best − old)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[n], ms=8, label=l) for n, l in MODELS]
    handles += [plt.Line2D([], [], marker="o", ls="-", color=MUTED, ms=8, label="Test Δ, 95% CI (3 seeds)"),
                plt.Line2D([], [], marker="^", ls="", color=MUTED, ms=6, label="Val Δ (selection metric)"),
                plt.Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=MUTED, ms=5, label="Unchanged LR"),
                matplotlib.patches.Patch(color=BAND, label="±0.01 seed noise")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("Learning-rate tuning: change in F1 per setting", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(f"{OUT}/lr_tune_delta.png", dpi=150); plt.close(fig)


def plot_curves(cells):
    """Val F1 against the LR multiplier for the single-rate models."""
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True)
    for i, (design, design_label) in enumerate(DESIGNS):
        for j, context in enumerate(CONTEXTS):
            ax = axes[i][j]
            for name in ("tcn", "transformer", "gdn"):
                points = cells.get((name, design, context))
                if not points:
                    continue
                xs = sorted(e[0] for e in points)
                ys = [mean(v[0] for v in points[(e,)].values()) for e in xs]
                ax.plot(xs, ys, "-o", color=COLORS[name], linewidth=2, ms=6, mec=SURFACE, mew=1.5, label=LABEL[name])
                k = max(range(len(xs)), key=lambda q: ys[q])
                ax.plot(xs[k], ys[k], "o", ms=10, mfc="none", mec=COLORS[name], mew=1.5)
            ax.axvline(0, color=AXIS, linewidth=1, linestyle=":")
            ax.set_title(f"{design_label}, ctx {context}", loc="left", fontsize=10); style(ax)
            if i == 2:
                ax.set_xlabel("LR multiplier (log2; 0 = sweep rate)")
            if j == 0:
                ax.set_ylabel("Val F1 (mean of 3 seeds)")
    handles = [plt.Line2D([], [], marker="o", color=COLORS[n], label=LABEL[n]) for n in ("tcn", "transformer", "gdn")]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="none", mec=MUTED, ms=10, label="Best point"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Validation F1 vs learning rate, single models", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(f"{OUT}/lr_tune_curves.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    for r in main():
        if any(r["best"]):
            print(r["model"], r["design"], r["context"], r["best"], f"val {r['val_d'][0]:+.4f}",
                  f"test {r['test_d'][0]:+.4f} [{r['test_d'][1]:+.3f},{r['test_d'][2]:+.3f}] sd {r['seed_sd']:.4f}")
