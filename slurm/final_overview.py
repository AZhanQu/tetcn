"""Overview page of the final experiments (user, Nov 20): every model's architecture diagrams with its tuning results
at each budget, plus the tuning comparison chart. Fills results/final_overview.template.html with
results/final_architectures.json (architectures) and the learning-rate searches (via final_lr_live.collect), and
writes results/final_overview.html. slurm/final_lr_live.py --loop calls write() after each live-page write, so both
pages come from the same data; run on its own with: .venv/bin/python slurm/final_overview.py"""
import json
import statistics
import html
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rates_text(rates, live):
    """A point's rates as page text (HTML with superscripts): "rate 0.01×3⁻¹" or "GDN … · TE … · TCN …"."""
    return live.rates_html(rates)


CAUSAL_MODELS = ("causal_transformer", "causal_tetcn", "causal_gdntetcn+te+tcn", "causal_igdnte+te")
def label_steps(n):
    """User, Nov 20: F1 is labelled after each third of the context: 5, 10, 15 at context 15; 10, 20, 30 at context 30."""
    return [round(n * k / 3) for k in (1, 2, 3)]
CAUSAL_COLOUR = {"causal_transformer": "m2", "causal_tetcn": "m4", "causal_gdntetcn+te+tcn": "m5", "causal_igdnte+te": "m6"}
_CURVES = {}  # trial id -> per-step test F1 curve and last-step test F1, once finished


def step_curve(T, identifier):
    # Nov 26 (~10:20 PM PST): keyed on result.json's mtime too, so a fit re-scored onto the 1M windows (slurm/rescore_eval.py
    # loop) is read again; before, the page loop kept the 4.5M test F1 of such fits until it was restarted.
    path = T.trial_dir(identifier) / "result.json"
    try:
        mtime = path.stat().st_mtime
    except FileNotFoundError:
        return None
    if identifier not in _CURVES or _CURVES[identifier][0] != mtime:
        try:
            record = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        result = record.get("result") or {}
        curve = (result.get("per_step_f1") or {}).get("test")
        test = (((result.get("evaluations") or {}).get("test") or {}).get("metrics") or {}).get("capture_balanced_macro_f1")
        _CURVES[identifier] = (mtime, curve, test)
    return _CURVES[identifier][1:]


def thirds(curve):
    n = len(curve)
    a, b = round(n / 3), round(2 * n / 3)
    return [statistics.fmean(curve[:a]), statistics.fmean(curve[a:b]), statistics.fmean(curve[b:])]


def causal_stats(T, cell):
    """User, Nov 20: per-step statistics of a causal setting at its best rate: AUC (mean test F1 over the steps, the
    area under the per-step curve scaled to 0-1) and the same over the first, middle and last third of the steps,
    each the mean (and SD) over the point's fits, plus the mean per-step curve."""
    if cell["best"] is None:
        return None
    fits = [step_curve(T, i) for i in cell["points"][cell["best"]]["ids"]]
    curves = [c for c, _ in (f for f in fits if f) if c]
    if not curves:
        return None
    n = min(len(c) for c in curves)
    curves = [c[:n] for c in curves]
    aucs = [statistics.fmean(c) for c in curves]
    parts = [thirds(c) for c in curves]
    tests = [t for _, t in (f for f in fits if f) if t is not None]
    sd = lambda values: statistics.pstdev(values) if len(values) > 1 else 0.0  # noqa: E731
    return {"fits": len(curves), "steps": n, "auc": statistics.fmean(aucs), "auc_sd": sd(aucs),
            "thirds": [statistics.fmean(p[k] for p in parts) for k in range(3)], "thirds_sd": [sd([p[k] for p in parts]) for k in range(3)],
            "test": statistics.fmean(tests) if tests else None, "test_sd": sd(tests),
            "curve": [statistics.fmean(c[i] for c in curves) for i in range(n)],
            # F1 after each third of the context (mean over the fits), as [step, F1] pairs.
            "at": [[k, statistics.fmean(c[k - 1] for c in curves)] for k in label_steps(n)]}


def curves_svg(series, steps, title="", names=None):
    """Mean per-step test F1 (0 to 1) of one or more causal models, thirds of the steps marked."""
    W, H, left, right, top, bottom = 260, 132, 34, 10, 12, 30
    names = names or {}
    sx = lambda i: left + i / max(1, steps - 1) * (W - left - right)  # noqa: E731
    sy = lambda v: top + (1 - max(0.0, min(1.0, v))) * (H - top - bottom)  # noqa: E731
    out = [f'<svg class="pstep" viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title or "test F1 by step")}">']
    for v in (0.0, 0.5, 1.0):
        out.append(f'<line class="grid" x1="{left}" x2="{W - right}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>'
                   f'<text class="tick" x="{left - 5}" y="{sy(v) + 3.5:.1f}" text-anchor="end">{v:.1f}</text>')
    a, b = round(steps / 3), round(2 * steps / 3)
    for cut in (a, b):
        x = (sx(cut - 1) + sx(cut)) / 2
        out.append(f'<line class="third" x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{H - bottom}"/>')
    for label, lo, hi in (("first", 0, a - 1), ("middle", a, b - 1), ("last", b, steps - 1)):
        out.append(f'<text class="tick" x="{(sx(lo) + sx(hi)) / 2:.1f}" y="{top - 2}" text-anchor="middle">{label}</text>')
    out.append(f'<line class="axis" x1="{left}" x2="{W - right}" y1="{H - bottom}" y2="{H - bottom}"/>')
    for k in [1] + label_steps(steps):  # User, Nov 20: ticks at the labelled steps (5/10/15, or 10/20/30).
        out.append(f'<line class="axis" x1="{sx(k - 1):.1f}" x2="{sx(k - 1):.1f}" y1="{H - bottom}" y2="{H - bottom + 3}"/>'
                   f'<text class="tick" x="{sx(k - 1):.1f}" y="{H - bottom + 12}" text-anchor="middle">{k}</text>')
    out.append(f'<text class="label" x="{(left + W - right) / 2:.1f}" y="{H - 3}" text-anchor="middle">step (packet)</text>')
    for name, curve in series:
        points = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(curve[:steps]))
        out.append(f'<polyline fill="none" stroke="var(--{CAUSAL_COLOUR[name]})" stroke-width="2" stroke-dasharray="5 3" '
                   f'stroke-linejoin="round" points="{points}"><title>{html.escape(names.get(name, name))}</title></polyline>')
    for name, curve in series:
        for k in label_steps(steps):  # Mark F1 after each third of the context (every model); print it when one model is drawn.
            if k <= len(curve):
                x, y = sx(k - 1), sy(curve[k - 1])
                out.append(f'<circle class="mark" cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="var(--{CAUSAL_COLOUR[name]})">'
                           f'<title>{html.escape(names.get(name, name))}, step {k}: test F1 {curve[k - 1]:.4f}</title></circle>')
                if len(series) == 1:
                    out.append(f'<text class="tick" x="{x:.1f}" y="{y - 7:.1f}" text-anchor="{"end" if k == steps else "middle"}">{curve[k - 1]:.2f}</text>')
    out.append("</svg>")
    return "".join(out)


def causal_summary(live, data, dataset, context, stats):
    """The causal tab's summary (user, Nov 20): each causal setting's last-step test F1, AUC and thirds, next to its
    non-causal twin's test F1, and the per-step curves by budget."""
    T = live.T
    rows, figures = [], []
    for budget in T.FINAL_BUDGETS:
        series = []
        for name in CAUSAL_MODELS:
            cell, st = data["cells"][(name, budget, context)], stats.get((name, budget, context))
            if not st:
                continue
            twin = live.best_of(data["cells"][(name.removeprefix(T.FINAL_CAUSAL), budget, context)])
            star = "" if cell["status"] == "tuned" else " *"
            fmt = lambda m, s: f'<span class="score">{m:.4f} <span class="dim">± {s:.4f}</span></span>'  # noqa: E731
            rows.append(f'<tr><th scope="row">{live.key(name)}{live.MODEL_NAMES[name]}</th><td>{live.BUDGET_NAMES[budget]}</td>'
                        f'<td class="rates">{rates_text(cell["points"][cell["best"]]["rates"], live).removeprefix("rate ")}{star}</td>'
                        f'<td>{fmt(st["test"], st["test_sd"]) if st["test"] is not None else "–"}</td><td>{fmt(st["auc"], st["auc_sd"])}</td>'
                        + "".join(f'<td title="SD {s:.4f}">{m:.4f}</td>' for m, s in zip(st["thirds"], st["thirds_sd"]))
                        + "".join(f"<td>{v:.4f}</td>" for k, v in st["at"])
                        + f'<td>{"–" if not twin else format(twin["test"], ".4f") + (" †" if twin.get("earlier") else "")}</td></tr>')
            series.append((name, st["curve"]))
        if series:
            steps = min(len(c) for _, c in series)
            figures.append(f'<figure>{curves_svg(series, steps, f"{live.BUDGET_NAMES[budget]}: test F1 by step", live.MODEL_NAMES)}'
                           f'<figcaption>{live.BUDGET_NAMES[budget]}: mean test F1 after each step</figcaption></figure>')
    waiting = sum(1 for name in CAUSAL_MODELS for budget in T.FINAL_BUDGETS
                  if data["cells"][(name, budget, context)].get("rerun") and not stats.get((name, budget, context)) and not T.final_paused((name, budget, context), dataset))
    rerun_note = (f'<p class="note">{waiting} causal setting{"s" if waiting != 1 else ""} at this context {"are" if waiting != 1 else "is"} being re-run on the 0.01×3<sup>n</sup> '
                  'grid and will appear here once the re-run has a finished rate.</p>') if waiting else ""
    if not rows:
        return '<p class="note">No causal setting on this dataset and context has a finished rate on the 0.01×3<sup>n</sup> grid yet.</p>' + rerun_note
    legend = "".join(f'<span>{live.key(name)}{live.MODEL_NAMES[name]}</span>' for name in CAUSAL_MODELS)
    return ('<p class="note">Causal models at their best rates (* still searching), trained with softsign step weights. Test F1 is the '
            'window\'s answer, the last step. AUC is the mean test F1 over every step (the area under the per-step curve, 0 to 1). '
            'The thirds split the steps into first, middle and last (5 steps each at context 15, 10 at context 30). Mean over the '
            'fits, ± one SD for the first two; hover a third for its SD. The last column is the non-causal twin\'s test F1 at the same size; † marks a twin not yet tuned on '
            'the 0.01×3<sup>n</sup> grid, whose value is from its earlier search on another rate grid.</p>'
            '<div class="scroll"><table class="cstats"><thead><tr><th>Model</th><th>Budget</th><th>Best rates</th><th>Test F1, last step</th><th>AUC</th>'
            f'<th>First third</th><th>Middle third</th><th>Last third</th>{"".join(f"<th>Step {k}</th>" for k in label_steps(context))}<th>Non-causal twin</th></tr></thead><tbody>'
            + "".join(rows) + f'</tbody></table></div>{rerun_note}<div class="legend">{legend}</div><div class="pstepgrid">{"".join(figures)}</div>')


def write(live=None, datasets=None):
    """datasets: {dataset: collect() result} when the caller already has them (the live-page loop)."""
    if live is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import final_lr_live as live
    T = live.T
    rows = json.loads((RESULTS / "final_architectures.json").read_text())
    for row in rows:
        if "attnres_every" not in row:  # Interleaved rows carry their own (Nov 25: 0 with the single closing residual).
            row["attnres_every"] = 3 if "te" in row["stages"] else 0
    results, compare, causal = {}, {}, {}
    for dataset in T.FINAL_DATASETS:
        data = (datasets or {}).get(dataset) or live.collect(dataset)
        if data is None:
            continue
        legend = "".join(f'<span>{live.key(name)}{live.MODEL_NAMES[name]}</span>' for name in live.ORDER)
        compare[dataset] = {"progress": live.progress(data)}
        stats = {key: causal_stats(T, cell) for key, cell in data["cells"].items() if key[0] in CAUSAL_MODELS}
        causal[dataset] = {str(context): causal_summary(live, data, dataset, context, stats) for context in T.FINAL_CONTEXTS}
        for context in T.FINAL_CONTEXTS:
            compare[dataset][str(context)] = (
                f'<p class="note">{live.COMPARE_NOTE}</p>'
                f'<div class="legend">{legend}</div><div class="comparegrid">{live.compare_figure(data, context)}</div>')
        for (name, budget, context), cell in data["cells"].items():
            entry = {"status": cell["status"], "points": len(cell["points"]), "note": cell.get("note"),
                     "label": live.chip_text(cell)}
            done = [f for f in cell["xgb"] if f[0] not in live.UNFINISHED]
            tests = [f[2] for f in done if f[2] is not None]
            entry.update(xgb_done=len(done), xgb_total=len(cell["xgb"]),
                         xgb=(sum(tests) / len(tests)) if tests and len(done) == len(cell["xgb"]) else None)
            if cell["points"]:  # The learning-rate search charts of the live page, one per tuned rate.
                entry["charts"] = "".join(live.chart(cell, group, live.T.final_groups(name), name)
                                          for group in live.in_name_order(live.T.final_groups(name)))
            st = stats.get((name, budget, context))
            if st:
                entry["causal"] = {k: st[k] for k in ("fits", "steps", "auc", "auc_sd", "thirds", "thirds_sd", "test", "test_sd", "at")}
                entry["causal"]["svg"] = curves_svg([(name, st["curve"])], st["steps"], names=live.MODEL_NAMES)
            if cell["best"] is not None:
                best = cell["points"][cell["best"]]
                entry.update(test=best["test"], sd=best["test_sd"], val=best["mean"], rates=rates_text(best["rates"], live))
            if entry.get("test") is None and cell.get("earlier"):  # Being re-run on the grid: its earlier result, marked on the page.
                earlier = cell["earlier"]
                entry["earlier"] = {"test": earlier["test"], "sd": earlier["test_sd"], "val": earlier["val"], "rates": rates_text(earlier["rates"], live)}
            results.setdefault(dataset, {}).setdefault(name, {}).setdefault(str(budget), {})[str(context)] = entry
    template = (RESULTS / "final_overview.template.html").read_text()
    for marker in ("/*DATA*/", "/*RESULTS*/", "/*COMPARE*/", "/*CAUSAL*/", "<!--STAMP-->", "<!--SIZE_NOTE-->"):
        assert template.count(marker) == 1, marker
    page = (template.replace("/*DATA*/", json.dumps(rows, separators=(",", ":")))
            .replace("/*RESULTS*/", json.dumps(results, separators=(",", ":")).replace("</", "<\\/"))
            .replace("/*COMPARE*/", json.dumps(compare, separators=(",", ":")).replace("</", "<\\/"))
            .replace("/*CAUSAL*/", json.dumps(causal, separators=(",", ":")).replace("</", "<\\/"))
            .replace("<!--SIZE_NOTE-->", live.SIZE_NOTE)
            .replace("<!--STAMP-->", live.stamp_text()))
    temporary = RESULTS / "final_overview.html.tmp"
    temporary.write_text(page)
    temporary.replace(RESULTS / "final_overview.html")


if __name__ == "__main__":
    write()
    print("wrote", RESULTS / "final_overview.html")
