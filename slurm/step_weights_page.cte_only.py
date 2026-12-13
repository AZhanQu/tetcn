"""Live page of the step-weighting study of the causal TE at 10K (user, Nov 20; queued by slurm/step_weights_study.py):
progress, a result table per dataset and context (best rate by validation F1, last-step test F1, paired change against
uniform, early and mean per-step F1) and the per-step test F1 curves. Writes results/step_weights.html; the live
learning-rate loop calls write() each round. Run on its own: .venv/bin/python slurm/step_weights_page.py"""
import html
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

RESULTS = Path(__file__).resolve().parents[1] / "results"
STUDY = "stepweights_causal10k"
SCHEMES = {"uniform": "Uniform", "linear": "Linear", "sigmoid": "Sigmoid", "mix": "Mix"}
DATASETS = {"cc25": "CESNET-CC25", "tls_year22": "TLS-Year22", "quic22": "QUIC22"}
_CACHE = {}


def outcome(identifier):
    if identifier in _CACHE:
        return _CACHE[identifier]
    record = T.trial_result(identifier)
    if record is None:
        return ("running" if (T.trial_dir(identifier) / "log.txt").exists() else "queued"), None
    result = record.get("result") or {}
    metrics = {part: ((result.get("evaluations") or {}).get(part) or {}).get("metrics", {}).get("capture_balanced_macro_f1")
               for part in ("val", "test")}
    metrics["curve"] = (result.get("per_step_f1") or {}).get("test")
    _CACHE[identifier] = (record.get("status"), metrics)
    return _CACHE[identifier]


def collect():
    path = T.RUNS_ROOT / "studies" / STUDY / "trials.jsonl"
    cells, counts, seen = {}, {"ok": 0, "running": 0, "queued": 0, "failed": 0}, set()
    for row in (T.read_jsonl(path) if path.exists() else []):
        tags = row["tags"]
        key = (row["id"], tags["step_weights"])
        if key in seen:
            continue
        seen.add(key)
        status, metrics = outcome(row["id"])
        counts[status if status in counts else "failed"] += 1
        spec = T.read_json(T.trial_dir(row["id"]) / "spec.json")
        dataset, context = spec["data"]["dataset"], tags["context"]
        rate = spec["train"]["learning_rates"]["all"]
        point = cells.setdefault((dataset, context), {}).setdefault(tags["step_weights"], {}).setdefault(rate, {})
        point[(tags["split"], tags["seed"])] = (status, metrics)
    return cells, counts


def t_interval(values):
    if len(values) < 2:
        return None
    from scipy.stats import t
    half = t.ppf(0.975, len(values) - 1) * statistics.stdev(values) / math.sqrt(len(values))
    return statistics.fmean(values) - half, statistics.fmean(values) + half


def summarise(schemes):
    """Per scheme: its best complete rate (validation F1) with test mean, SD, curve; then paired test change vs uniform."""
    out = {}
    for scheme, rates in schemes.items():
        complete = {}
        for rate, runs in rates.items():
            done = {run: m for run, (s, m) in runs.items() if s == "ok" and m["val"] is not None}
            if len(done) == len(runs) == 15:
                complete[rate] = done
        progress = sum(1 for runs in rates.values() for s, _ in runs.values() if s not in ("queued", "running"))
        total = sum(len(runs) for runs in rates.values())
        entry = {"done": progress, "total": total, "rates": len(rates), "complete_rates": len(complete)}
        if complete:
            best = max(complete, key=lambda r: statistics.fmean(m["val"] for m in complete[r].values()))
            runs = complete[best]
            tests = [m["test"] for m in runs.values()]
            curves = [m["curve"] for m in runs.values() if m["curve"]]
            curve = [statistics.fmean(c[i] for c in curves) for i in range(min(len(c) for c in curves))] if curves else None
            entry.update(rate=best, val=statistics.fmean(m["val"] for m in runs.values()), test=statistics.fmean(tests),
                         sd=statistics.stdev(tests), runs=runs, curve=curve, all_rates_done=len(complete) == len(rates),
                         val_by_rate={r: statistics.fmean(m["val"] for m in d.values()) for r, d in complete.items()})
            if curve:
                third = max(1, len(curve) // 3)
                entry.update(early=statistics.fmean(curve[:third]), mean_curve=statistics.fmean(curve))
        out[scheme] = entry
    base = out.get("uniform", {})
    for scheme, entry in out.items():
        if scheme != "uniform" and "runs" in entry and "runs" in base:
            shared = sorted(set(entry["runs"]) & set(base["runs"]))
            diffs = [entry["runs"][r]["test"] - base["runs"][r]["test"] for r in shared]
            entry["delta"] = statistics.fmean(diffs) if diffs else None
            entry["delta_ci"] = t_interval(diffs)
    return out


def curve_svg(summary, context):
    W, H, left, right, top, bottom = 560, 280, 48, 18, 16, 40
    curves = {s: e["curve"] for s, e in summary.items() if e.get("curve")}
    if not curves:
        return '<p class="empty">No point has all 15 fits done yet.</p>'
    values = [v for c in curves.values() for v in c]
    low = max(0.0, math.floor((min(values) - 0.01) * 20) / 20)
    high = min(1.0, math.ceil((max(values) + 0.005) * 20) / 20)
    steps = max(len(c) for c in curves.values())
    sx = lambda i: left + i / max(1, steps - 1) * (W - left - right)  # noqa: E731
    sy = lambda v: top + (high - v) / (high - low) * (H - top - bottom)  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Per-step test F1 by weighting scheme, context {context}">']
    ticks = 5
    for i in range(ticks + 1):
        v = low + (high - low) * i / ticks
        out.append(f'<line class="grid" x1="{left}" x2="{W - right}" y1="{sy(v):.1f}" y2="{sy(v):.1f}"/>'
                   f'<text class="tick" x="{left - 6}" y="{sy(v) + 3.5:.1f}" text-anchor="end">{v:.2f}</text>')
    for i in range(steps):
        if (i + 1) % 5 == 0 or i == 0:
            out.append(f'<text class="tick" x="{sx(i):.1f}" y="{H - bottom + 15}" text-anchor="middle">{i + 1}</text>')
    out.append(f'<line class="axis" x1="{left}" x2="{W - right}" y1="{H - bottom}" y2="{H - bottom}"/>'
               f'<text class="label" x="{(left + W - right) / 2:.1f}" y="{H - 6}" text-anchor="middle">step (flows or packets seen)</text>')
    for scheme, curve in curves.items():
        points = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(curve))
        out.append(f'<polyline class="curve {scheme}" points="{points}"><title>{SCHEMES[scheme]}: test F1 {curve[0]:.3f} at step 1, '
                   f'{curve[-1]:.3f} at step {len(curve)}</title></polyline>')
        out.append(f'<circle class="end {scheme}" cx="{sx(len(curve) - 1):.1f}" cy="{sy(curve[-1]):.1f}" r="3.5"/>')
    out.append("</svg>")
    return "".join(out)


def fmt_ci(entry):
    if entry.get("delta") is None:
        return "–"
    ci = entry.get("delta_ci")
    text = f'{entry["delta"]:+.4f}'
    if ci:
        mark = " ✓" if ci[0] > 0 else (" ✗" if ci[1] < 0 else "")
        text += f' <span class="dim">[{ci[0]:+.4f}, {ci[1]:+.4f}]</span>{mark}'
    return text


def table(summary):
    rows = []
    for scheme, name in SCHEMES.items():
        e = summary.get(scheme, {})
        status = f'{e.get("done", 0)} of {e.get("total", 0)} fits'
        if "test" not in e:
            rows.append(f'<tr><td><span class="sw {scheme}"></span>{name}</td><td colspan="6" class="dim">{status}</td></tr>')
            continue
        star = "" if e.get("all_rates_done") else " *"
        rows.append(f'<tr><td><span class="sw {scheme}"></span>{name}</td><td>{e["rate"]:.4g}{star}</td>'
                    f'<td>{e["val"]:.4f}</td><td>{e["test"]:.4f} <span class="dim">± {e["sd"]:.4f}</span></td><td>{fmt_ci(e)}</td>'
                    f'<td>{e.get("early", float("nan")):.4f}</td><td>{e.get("mean_curve", float("nan")):.4f}</td></tr>')
    return ('<div class="scroll"><table><thead><tr><th>Scheme</th><th>Best rate</th><th>Validation F1</th><th>Test F1 (last step)</th>'
            '<th>Δ test vs uniform, 95% CI</th><th>Early F1 (first third)</th><th>Mean per-step F1</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


def weights_svg():
    """The four weightings over one window (T = 30, no padding)."""
    W, H, left, right, top, bottom = 300, 150, 34, 10, 10, 30
    T_ = 30
    curves = {}
    for scheme in SCHEMES:
        u = [(t + 1) / T_ for t in range(T_)]
        w = {"uniform": [1.0] * T_, "linear": u, "sigmoid": [1 / (1 + math.exp(-10 * (x - 0.5))) for x in u],
             "mix": [0.5 / T_] * (T_ - 1) + [0.5 / T_ + 0.5]}[scheme]
        total = sum(w)
        curves[scheme] = [x / total for x in w]
    high = 0.12
    sx = lambda i: left + i / (T_ - 1) * (W - left - right)  # noqa: E731
    sy = lambda v: top + (high - min(v, high)) / high * (H - top - bottom)  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Loss weight of each step under each scheme">']
    out.append(f'<line class="axis" x1="{left}" x2="{W - right}" y1="{H - bottom}" y2="{H - bottom}"/>')
    for v in (0.0, 0.05, 0.10):
        out.append(f'<text class="tick" x="{left - 4}" y="{sy(v) + 3:.1f}" text-anchor="end">{v:.2f}</text>')
    for i in (0, 9, 19, 29):
        out.append(f'<text class="tick" x="{sx(i):.1f}" y="{H - bottom + 13}" text-anchor="middle">{i + 1}</text>')
    out.append(f'<text class="label" x="{(left + W - right) / 2:.1f}" y="{H - 3}" text-anchor="middle">step (context 30)</text>')
    for scheme, curve in curves.items():
        out.append(f'<polyline class="curve {scheme}" points="' + " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(curve)) + '"/>')
    out.append(f'<text class="tick" x="{sx(29) - 4:.1f}" y="{top + 8}" text-anchor="end">mix: 0.52 at the last step</text>')
    out.append("</svg>")
    return "".join(out)


def page():
    cells, counts = collect()
    sections = []
    for dataset, name in DATASETS.items():
        for context in T.FINAL_CONTEXTS:
            summary = summarise(cells.get((dataset, context), {}))
            sections.append(f'<section class="panel" data-dataset="{dataset}" data-context="{context}">'
                            f'<h2>{name}, context {context}</h2><figure>{curve_svg(summary, context)}'
                            '<figcaption>Test F1 of the prediction made after each step, at each scheme\'s best rate (mean of 15 fits). '
                            'The last step is the window\'s answer, the score the other models are compared on.</figcaption></figure>'
                            f'{table(summary)}</section>')
    stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    recommendation = (RESULTS / "step_weights_recommendation.html")
    rec = recommendation.read_text() if recommendation.exists() else (
        '<p class="note">Recommendations will be written here once every point has its 15 fits.</p>')
    return TEMPLATE.replace("<!--STAMP-->", stamp).replace("<!--WEIGHTS-->", weights_svg()).replace("<!--REC-->", rec).replace(
        "<!--COUNTS-->", f'{counts["ok"]} of {sum(counts.values())} fits finished, {counts["running"]} running, {counts["queued"]} queued, {counts["failed"]} failed').replace(
        "<!--SECTIONS-->", "".join(sections))


def write():
    temporary = RESULTS / "step_weights.html.tmp"
    temporary.write_text(page())
    temporary.replace(RESULTS / "step_weights.html")


TEMPLATE = """<title>Causal Step Weighting</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap">
<style>
/* Layout: method and weight shapes up top, sticky dataset/context tabs, then one panel (curve + table) per setting. */
:root {
  --bg: #f6f8fa; --surface: #ffffff; --fg: #18212b; --muted: #5b6875; --line: #d3dae1; --grid: #e6ebf0;
  --uniform: #6b7280; --linear: #1d4ed8; --sigmoid: #c2410c; --mix: #0f766e;
  --display: "Space Grotesk", "Segoe UI", system-ui, sans-serif; --body: Inter, "Segoe UI", system-ui, sans-serif;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #10161c; --surface: #18212b; --fg: #e6ecf1; --muted: #9aa7b4; --line: #334150; --grid: #25303c;
  --uniform: #b4bcc6; --linear: #60a5fa; --sigmoid: #fb923c; --mix: #2dd4bf; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #10161c; --surface: #18212b; --fg: #e6ecf1; --muted: #9aa7b4; --line: #334150; --grid: #25303c;
  --uniform: #b4bcc6; --linear: #60a5fa; --sigmoid: #fb923c; --mix: #2dd4bf; color-scheme: dark }
body { background: var(--bg); color: var(--fg); font-family: var(--body); font-size: 15px; line-height: 1.5; }
body::before { content: ""; position: fixed; inset: 0 0 auto; height: env(safe-area-inset-top, 0px); z-index: 21; background: var(--bg); }
.wrap { max-width: 1040px; margin: 0 auto; padding-block: 28px 56px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: flex; flex-direction: column; gap: 20px; }
h1 { font-family: var(--display); font-size: 1.8rem; font-weight: 600; margin: 0; text-wrap: balance; }
h2 { font-family: var(--display); font-size: 1.25rem; font-weight: 600; margin: 0; }
p { margin: 0; max-width: 72ch; }
.lede, .note, .dim, .empty { color: var(--muted); }
.note, .empty { font-size: 0.88rem; }
.stamp { font-variant-numeric: tabular-nums; font-weight: 600; color: var(--fg); }
.method { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 320px); gap: 18px; align-items: start; }
.method ul { margin: 0; padding-left: 18px; display: flex; flex-direction: column; gap: 4px; font-size: 0.92rem; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 0.88rem; }
.sw { display: inline-block; width: 18px; height: 3px; border-radius: 2px; vertical-align: middle; margin-right: 7px; }
.sw.uniform { background: var(--uniform); } .sw.linear { background: var(--linear); } .sw.sigmoid { background: var(--sigmoid); } .sw.mix { background: var(--mix); }
.controls { display: flex; flex-wrap: wrap; gap: 12px 24px; align-items: center; position: sticky; top: env(safe-area-inset-top, 0px);
  z-index: 20; background: var(--bg); padding-block: 10px; border-bottom: 1px solid var(--line); }
.label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-right: 8px; }
.seg { display: inline-flex; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; background: var(--surface); }
.seg button { font: inherit; font-size: 0.875rem; padding: 6px 12px; border: 0; background: transparent; color: var(--fg); cursor: pointer; }
.seg button + button { border-left: 1px solid var(--line); }
.seg button[aria-pressed="true"] { background: var(--fg); color: var(--bg); }
.seg button:focus-visible { outline: 2px solid var(--linear); outline-offset: -2px; }
.panel { display: flex; flex-direction: column; gap: 12px; }
figure { margin: 0; background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 12px; display: flex; flex-direction: column; gap: 6px; min-width: 0; }
figcaption { font-size: 0.82rem; color: var(--muted); }
svg { display: block; width: 100%; height: auto; }
svg text { font-family: var(--body); }
svg .tick { font-size: 10px; fill: var(--muted); font-variant-numeric: tabular-nums; }
svg .label { font-size: 10.5px; fill: var(--muted); }
svg .grid { stroke: var(--grid); stroke-width: 1; } svg .axis { stroke: var(--muted); stroke-width: 1; }
svg .curve { fill: none; stroke-width: 2.2; stroke-linejoin: round; stroke-linecap: round; }
svg .curve.uniform { stroke: var(--uniform); stroke-dasharray: 5 4; } svg .curve.linear { stroke: var(--linear); }
svg .curve.sigmoid { stroke: var(--sigmoid); } svg .curve.mix { stroke: var(--mix); }
svg .end { stroke: var(--surface); stroke-width: 1.5; }
svg .end.uniform { fill: var(--uniform); } svg .end.linear { fill: var(--linear); } svg .end.sigmoid { fill: var(--sigmoid); } svg .end.mix { fill: var(--mix); }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-size: 0.86rem; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 6px 14px 6px 0; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { color: var(--muted); font-weight: 500; }
.rec { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; }
@media (max-width: 720px) { .method { grid-template-columns: 1fr; } }
</style>
<div class="wrap">
  <header style="display:flex;flex-direction:column;gap:8px">
    <h1>Causal step weighting</h1>
    <p class="lede">The causal Transformer (cTE) at 10K parameters, trained with four ways of weighting its per-step loss. Each scheme is tried at TE's tuned 10K rate and one factor of 3 either side, 15 fits per rate (5 random-window splits, 3 seeds), on all three datasets at contexts 15 and 30. Rates are picked on validation F1; the table reports test F1. F1 is the balanced macro F1 used everywhere in these experiments.</p>
    <p class="note">Updated <span class="stamp"><!--STAMP--></span>. <!--COUNTS-->. This study runs ahead of all other work.</p>
  </header>
  <div class="method">
    <ul>
      <li><b>Uniform</b>: every step counts equally (the current loss of the causal models).</li>
      <li><b>Linear</b>: weight grows in proportion to the step, t / L.</li>
      <li><b>Sigmoid</b>: little weight early, a rise mid-window, near-full weight late: sigmoid(10 (t/L − ½)).</li>
      <li><b>Mix</b>: half the loss is the mean over all steps, half is the last step alone.</li>
      <li>Weights are normalised to sum to 1 per window. On TLS/QUIC, L is the flow's own packets: after a short flow ends, the padded steps keep the last weight.</li>
    </ul>
    <figure><!--WEIGHTS--><div class="legend"><span><span class="sw uniform"></span>Uniform</span><span><span class="sw linear"></span>Linear</span><span><span class="sw sigmoid"></span>Sigmoid</span><span><span class="sw mix"></span>Mix</span></div></figure>
  </div>
  <section class="rec"><h2>Recommendation</h2><!--REC--></section>
  <div class="controls">
    <div><span class="label">Dataset</span><span class="seg" id="seg-dataset"><button type="button" id="ds-cc25" data-key="dataset" data-value="cc25">CESNET-CC25</button><button type="button" id="ds-tls" data-key="dataset" data-value="tls_year22">TLS-Year22</button><button type="button" id="ds-quic" data-key="dataset" data-value="quic22">QUIC22</button></span></div>
    <div><span class="label">Context</span><span class="seg" id="seg-context"><button type="button" id="ctx-15" data-key="context" data-value="15">15</button><button type="button" id="ctx-30" data-key="context" data-value="30">30</button></span></div>
    <div class="legend"><span><span class="sw uniform"></span>Uniform</span><span><span class="sw linear"></span>Linear</span><span><span class="sw sigmoid"></span>Sigmoid</span><span><span class="sw mix"></span>Mix</span></div>
  </div>
  <!--SECTIONS-->
  <p class="note">* not every rate of that scheme has finished, so its best rate may still change. Δ is the mean paired difference over the 15 (split, seed) fits; ✓ / ✗ = 95% interval above / below 0. Early F1 averages the first third of the steps. The recommendation compares last-step test F1 first (the windowed score) and the per-step curve second (streaming use).</p>
</div>
<script>
(function () {
  var state = {dataset: "cc25", context: "15"};
  try { var saved = JSON.parse(localStorage.getItem("stepweights-tabs") || "{}"); if (saved.dataset) state.dataset = saved.dataset; if (saved.context) state.context = saved.context; } catch (e) {}
  function apply() {
    document.querySelectorAll(".panel").forEach(function (p) { p.hidden = !(p.getAttribute("data-dataset") === state.dataset && p.getAttribute("data-context") === state.context); });
    document.querySelectorAll(".seg button").forEach(function (b) { b.setAttribute("aria-pressed", String(state[b.getAttribute("data-key")] === b.getAttribute("data-value"))); });
  }
  document.querySelectorAll(".seg button").forEach(function (b) {
    b.addEventListener("click", function () { state[b.getAttribute("data-key")] = b.getAttribute("data-value"); apply();
      try { localStorage.setItem("stepweights-tabs", JSON.stringify(state)); } catch (e) {} });
  });
  apply();
})();
</script>
"""


if __name__ == "__main__":
    write()
    print("wrote", RESULTS / "step_weights.html")
