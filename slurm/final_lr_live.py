"""Live page of the final experiments' learning-rate searches: one small chart per setting (mean validation
F1 against learning rate), re-written as fits finish.
  .venv/bin/python slurm/final_lr_live.py            write once
  .venv/bin/python slurm/final_lr_live.py --loop 120 re-write every 120 s (run on a login node, setsid nohup)
Writes results/final_lr_live.html (opens from disk, reloads itself every 60 s) and
results/final_lr_live.artifact.html (the same page without the reload, for publishing)."""
import html
import json
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

RESULTS = Path(__file__).resolve().parents[1] / "results"
NAMES = {"cc25": "CESNET-CC25", "tls_year22": "CESNET-TLS-Year22", "quic22": "CESNET-QUIC22"}
MODEL_NAMES = {"tcn": "TCN", "transformer": "TE", "causal_transformer": "cTE", "gdn": "GDN", "tetcn": "TETCN",
               "causal_tetcn": "cTETCN", "gdntetcn+te+tcn": "GDNTETCN", "causal_gdntetcn+te+tcn": "GDNcTETCN",
               # User, Nov 25: the interleaved GDN hybrid without TCN and its causal twin (see final_experiments.md).
               "igdnte+te": "iGDNTE", "causal_igdnte+te": "iGDNcTE"}
# Display order and groups (user, Nov 20): each causal model directly under its twin.
GROUPS = [("Base models", ["tcn", "transformer", "causal_transformer", "gdn"]),
          ("Hybrids", ["tetcn", "causal_tetcn", "gdntetcn+te+tcn", "causal_gdntetcn+te+tcn", "igdnte+te", "causal_igdnte+te"])]
ORDER = [name for _, names in GROUPS for name in names if name in T.FINAL_MODELS] + [n for n in T.FINAL_MODELS if n not in MODEL_NAMES]
# Model colours (user, Nov 20): TCN blue (s1), TE red (s2), GDN gold (s3), TETCN purple (s4), GDNTETCN near-black, light
# grey in dark mode (s5); a causal model takes its twin's colour with a dashed line.
SLOT = {"tcn": 1, "transformer": 2, "gdn": 3, "tetcn": 4, "gdntetcn+te+tcn": 5,
        "causal_transformer": 2, "causal_tetcn": 4, "causal_gdntetcn+te+tcn": 5,
        "igdnte+te": 6, "causal_igdnte+te": 6}  # iGDNTE: teal (s6), checked against the other five with the palette validator.
DASHED = {"causal_transformer", "causal_tetcn", "causal_gdntetcn+te+tcn", "causal_igdnte+te"}


def key(name):
    """Legend swatch: a short line in the model's colour, dashed for a causal model."""
    dash = ' stroke-dasharray="4 3"' if name in DASHED else ""
    return (f'<svg class="lkey" viewBox="0 0 18 8" aria-hidden="true"><line x1="1.5" y1="4" x2="16.5" y2="4" '
            f'stroke="var(--s{SLOT[name]})" stroke-width="2.5" stroke-linecap="round"{dash}/></svg>')
PART_NAMES = {"all": "learning rate", "encoder": "TE part", "tcn": "TCN part", "gdn": "GDN part"}
PART_ORDER = {"gdn": 0, "encoder": 1, "tcn": 2, "all": 3}  # User, Nov 20: a hybrid's parts in the order of its name.


def in_name_order(items):
    """(part, value) pairs or part names, ordered as in the model's name (GDN, TE, TCN)."""
    return sorted(items, key=lambda item: PART_ORDER[item[0] if isinstance(item, tuple) else item])


BUDGET_NAMES = {10_000: "10K", 100_000: "100K", 1_000_000: "1M", 10_000_000: "10M"}


def stamp_text():
    """The pages' time stamp in Pacific time (the user reads times in PST), e.g. "2026-11-22 7:20 PM PST"."""
    now = datetime.now(ZoneInfo("America/Los_Angeles"))
    return f"{now:%Y-%m-%d} {now.hour % 12 or 12}:{now:%M %p %Z}"
RESCORED = {"tls_year22", "quic22"}  # Final evaluations on 1M windows since Nov 25 (earlier fits re-scored).
RESCORE_TOLERANCE = 0.002
_CACHE = {}  # trial id -> (result file time, (status, val F1, test F1)) once finished


_LIVE = {"at": 0.0, "claims": set(), "queued": set()}
UNFINISHED = ("running", "queued", "set aside")


def live_sets():
    """Trial ids with a live claim (running) or a queue entry (queued), refreshed once a minute (audit, Nov 20: a fit
    whose job was cancelled, or whose queue entry a rule or the user moved aside, is neither; it counts as set aside)."""
    if time.time() - _LIVE["at"] > 60:
        queued = {e.name.rsplit(".", 1)[0].split("_")[-1] for e in (T.RUNS_ROOT / "queue").iterdir()}
        claims, now = set(), time.time()
        for claim in (T.RUNS_ROOT / "claims").iterdir():
            try:
                if "." not in claim.name and now - claim.stat().st_mtime < T.STALE_CLAIM_SECONDS:
                    claims.add(claim.name)
            except FileNotFoundError:
                pass
        _LIVE.update(at=time.time(), claims=claims, queued=queued)
    return _LIVE


def outcome(identifier):
    # Remembered per result file version (Nov 25): slurm/rescore_eval.py rewrites a finished fit's result.json when it
    # re-scores it on the 1M evaluation sample, and the page must then show the new scores.
    try:
        stamp = (T.trial_dir(identifier) / "result.json").stat().st_mtime_ns
    except FileNotFoundError:
        stamp = None
    if stamp is None:
        sets = live_sets()
        return ("running" if identifier in sets["claims"] else "queued" if identifier in sets["queued"] else "set aside"), None, None
    if identifier not in _CACHE or _CACHE[identifier][0] != stamp:
        record = T.trial_result(identifier)
        if record is None:
            sets = live_sets()
            return ("running" if identifier in sets["claims"] else "queued" if identifier in sets["queued"] else "set aside"), None, None
        evaluations = (record.get("result") or {}).get("evaluations") or {}
        scores = [((evaluations.get(part) or {}).get("metrics") or {}).get("capture_balanced_macro_f1") for part in ("val", "test")]
        _CACHE[identifier] = (stamp, (record.get("status"), scores[0], scores[1]))
    return _CACHE[identifier][1]


def collect(dataset):
    study = T.RUNS_ROOT / "studies" / f"final_{dataset}"
    cells = {(name, budget, context): {"points": {}, "xgb": []} for name in T.FINAL_MODELS for budget in T.FINAL_BUDGETS
             for context in T.FINAL_CONTEXTS}
    counts = {"ok": 0, "running": 0, "queued": 0, "set aside": 0, "failed": 0}
    if not (study / "trials.jsonl").exists():
        return None
    seen = set()
    for row in T.read_jsonl(study / "trials.jsonl"):
        tags = row["tags"]
        if row["id"] in seen or tags.get("stage") != "final":
            continue
        seen.add(row["id"])
        status, val, test = outcome(row["id"])
        counts[status if status in counts else "failed"] += 1
        cell = cells[(tags["variant"], tags["budget"], tags["context"])]
        if tags["arm"] == "with_xgboost":  # Kept by point: a best that moves (CC25 component rule) gets new fits.
            cell.setdefault("xgb_at", {}).setdefault(tuple(tags.get("lr_exponents") or ()), []).append((status, val, test))
            continue
        exponents = tuple(tags["lr_exponents"])
        point = cell["points"].setdefault(exponents, {"rates": None, "fits": [], "ids": []})
        point["ids"].append(row["id"])
        if point["rates"] is None:
            point["rates"] = T.read_json(T.trial_dir(row["id"]) / "spec.json")["train"]["learning_rates"]
        point["fits"].append((status, val, test))
    decisions = {}
    if (study / "decisions.jsonl").exists():
        decisions = {tuple(d["cell"]): d for d in map(json.loads, open(study / "decisions.jsonl"))}
    # Dec 18 (user): 10M points stopped after their probe of 5 fits (see final_stop_pass in parts/p10_studies.py), keyed by setting and steps.
    stopped = {}
    if (study / "stopped_points.jsonl").exists():
        stopped = {(tuple(r["cell"]), tuple(r["exponents"])): r for r in map(json.loads, open(study / "stopped_points.jsonl"))}
    # Re-grid (user, Nov 22): settings whose earlier search used a rate off 0.01 x 3^n were archived and are re-run on the
    # grid (slurm/final_regrid.py, kept in tag baseline-live). offgrid_results.json lists them, with the earlier result of
    # those that were tuned.
    regrid = {}
    if (study / "offgrid_results.json").exists():
        regrid = {tuple(e["cell"]): e for e in json.loads((study / "offgrid_results.json").read_text())}
    for key, cell in cells.items():
        for point in cell["points"].values():
            fits = point["fits"]
            finished = [f for f in fits if f[0] not in UNFINISHED]
            values = [f[1] if f[1] is not None else -1.0 for f in finished]
            point.update(done=len(finished), total=len(fits), complete=len(finished) == len(fits),
                         mean=statistics.fmean(values) if values else None,
                         sd=statistics.pstdev(values) if len(values) > 1 else 0.0,
                         test=statistics.fmean([f[2] for f in finished if f[2] is not None]) if any(f[2] is not None for f in finished) else None,
                         test_sd=statistics.pstdev([f[2] for f in finished if f[2] is not None]) if sum(f[2] is not None for f in finished) > 1 else 0.0)
        for exponents, point in cell["points"].items():
            # Dec 18: a stopped point shows its probe's mean and SD, even when its other fits have finished since. It is never
            # complete, so it is never the best; the fits moved aside are set aside (not waiting).
            if (key, exponents) in stopped:
                point.update(stopped=stopped[(key, exponents)], complete=False, mean=stopped[(key, exponents)]["probe_mean"],
                             sd=stopped[(key, exponents)]["probe_sd"])
        complete = {e: p for e, p in cell["points"].items() if p["complete"]}
        cell["best"] = max(complete, key=lambda e: complete[e]["mean"]) if complete else None
        cell["decision"] = decisions.get(key)
        # Tuned (audit, Nov 17): the driver's latest decision names the current best point and every point the
        # setting has is finished. A decision alone is not enough: a search that was reopened (diagonal check, extended
        # search) keeps its old decision on file while new points run.
        # Dec 2: "every point finished" is replaced by "no fit queued or running" (see settled below).
        decision = decisions.get(key)
        # CC25 (user, Nov 20): a search stopped on a 1 SD plateau leaves its unfinished points aside, and a hybrid's
        # best can be its component point (each part at its base model's tuned rate) when within 2 SD of the
        # search's best: the decision then names the search's best as search_best.
        search_best = (decision or {}).get("search_best", (decision or {}).get("best"))
        chosen = tuple(decision["best"]) if decision is not None else None
        # Nov 25: TLS/QUIC fits were re-scored on the 1M evaluation sample, which moves a 15-fit mean by a few
        # ten-thousandths; where that turned a near-tie around, the recorded decision stands (the driver searches no
        # further): the decision's point may be up to RESCORE_TOLERANCE below the point that now scores highest.
        same_best = decision is not None and cell["best"] is not None and (
            list(search_best) == list(cell["best"]) or (
                dataset in RESCORED and tuple(search_best) in cell["points"] and tuple(search_best) in complete
                and cell["points"][cell["best"]]["mean"] - cell["points"][tuple(search_best)]["mean"] <= RESCORE_TOLERANCE))
        # Dec 2: an unfinished point blocks "tuned" only when one of its fits is queued or running. Leftover points that
        # were queued by mistake on Nov 30 for decided settings and then taken out of the queue stay in the run records as
        # set-aside fits and used to block every rule but plateau_1sd. A point with fits queued or running means the search
        # was reopened (Nov 23: base models need a worse rate on each side), so it is not settled. Complete points have
        # no queued or running fit, so this covers every unfinished point.
        settled = (decision is not None and cell["best"] is not None and same_best and chosen in complete
                   and not any(f[0] in ("queued", "running") for p in cell["points"].values() for f in p["fits"]))
        cell["search_best"] = None
        if settled and chosen != cell["best"]:
            cell["search_best"], cell["best"] = (cell["best"] if list(search_best) == list(cell["best"]) else tuple(search_best)), chosen
            if cell["search_best"] == chosen:
                cell["search_best"] = None
        cell["unfinished"] = len(cell["points"]) - len(complete)
        # User, Nov 23: show how many points are being searched now, not how many have been tried.
        cell["running_points"] = sum(1 for p in cell["points"].values() if any(f[0] == "running" for f in p["fits"]))
        cell["queued_points"] = sum(1 for p in cell["points"].values() if not p["complete"] and not any(f[0] == "running" for f in p["fits"])
                                    and any(f[0] == "queued" for f in p["fits"]))
        xgb_at = cell.pop("xgb_at", {})
        cell["xgb"] = xgb_at.get(cell["best"], [])
        paused = T.final_paused(key, dataset)
        # User, Nov 24: context 15 only for the remainder. A context-30 setting tuned before the pause keeps its result
        # and still counts as tuned; the others show as paused. Nov 26 (~9:10 PM PST): context 30 resumed on CPU only, so
        # only the context-30 settings that need a GPU are still held.
        context_hold = paused and key[2] in (T.FINAL_PAUSED_CONTEXTS | T.FINAL_CPU_ONLY_CONTEXTS) and key[1] not in T.FINAL_PAUSED_BUDGETS and key[0] not in T.FINAL_PAUSED_MODELS
        if context_hold and settled:
            paused = False
        cell["note"] = ("Paused: 10M runs only for the settings started so far (GDN, iGDNTE and iGDNcTE on TLS-Year22 and QUIC22 are being tuned at both contexts)." if key[1] in T.FINAL_PAUSED_BUDGETS
                        else (f"Paused: context {key[2]} runs on CPUs and GPUs, and this setting is still held." if key[2] in T.FINAL_CPU_ONLY_CONTEXTS
                              else f"Paused: context {key[2]} is on hold.") if context_hold else "Paused.")
        cell["status"] = "paused" if paused else ("tuned" if settled else ("searching" if cell["points"] else "waiting"))
        entry = regrid.get(key)
        cell["rerun"] = entry is not None  # Its earlier search was off the grid.
        cell["earlier"] = entry["earlier"] if entry and entry["status"] == "tuned" and (entry.get("earlier") or {}).get("test") is not None else None
        cell["phase"] = cc25_phase(dataset, key, cell, decision, complete, decisions) if cell["status"] == "searching" else None
    return {"cells": cells, "counts": counts}


def cc25_phase(dataset, key, cell, decision, complete, decisions):
    """What a CC25 search still waits for under the Nov 20 rules (audit, Nov 20): "component" when its own search is
    done and only its component point (each part at the same-size base model's tuned rate) is unfinished; "plateau"
    when it has stopped on a 1 SD plateau and only fits that were already running remain."""
    name, budget, context = key
    unfinished = [e for e, p in cell["points"].items() if not p["complete"]]
    if name not in T.FINAL_BASE and dataset in T.FINAL_COMPONENT_DATASETS:
        groups = sorted(T.final_groups(name))
        bases = [decisions.get((T.final_base_of(name, g), budget, context)) for g in groups]
        if None not in bases:
            for exponents, point in cell["points"].items():
                if all(math.isclose(point["rates"][g], b["rates"]["all"], rel_tol=2e-3) for g, b in zip(groups, bases)):
                    cell["component"] = exponents
    active = [e for e in unfinished if any(f[0] in ("queued", "running") for f in cell["points"][e]["fits"])]
    plateau = (dataset in T.FINAL_PLATEAU_DATASETS and bool(complete) and decision is None and T.final_plateau(
        {e: p["mean"] for e, p in complete.items()}, {e: p["sd"] for e, p in complete.items()}) is not None)
    searched = plateau or (decision is not None and cell["best"] is not None and set(unfinished) <= {cell.get("component")}
                           and list(decision.get("search_best", decision.get("best"))) == list(cell["best"]))
    if searched and active and active == [cell.get("component")]:
        return "component"
    if plateau and not any(f[0] == "queued" for e in unfinished for f in cell["points"][e]["fits"]):
        return "plateau"
    return None


def now_text(cell):
    """What a setting that is not tuned is doing right now: how many of its rate points have fits running (user, Nov 23:
    "instead of showing how many points have been searched, show how many points are currently being searched")."""
    running = cell["running_points"]
    if running:
        return f"{running} point{'s' if running != 1 else ''} running"
    return "queued" if cell["queued_points"] else "between rounds"


def chip_text(cell):
    """The status label of a setting's card (and of the overview's tuning box)."""
    if cell["status"] == "tuned":
        return "tuned"
    if cell["status"] == "searching":
        if cell.get("phase") == "component":
            running = any(f[0] == "running" for f in cell["points"][cell["component"]]["fits"])
            return "search done, component point " + ("running" if running else "queued")
        if cell.get("phase") == "plateau":
            return "1 SD plateau reached, finishing running fits"
        return ("re-running" if cell.get("rerun") else "searching") + ", " + now_text(cell)
    return cell["status"]


SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


# User, Nov 22: "how do we have fractional exponents, since we iterated through 0.01 times powers of 3?" Every search
# does move in whole factors of 3, but from its start, and three families of starts are not 0.01 x 3^n: they come from
# the earlier CC25 tuning (lr_tune, which stepped in factors of 2): TE at context 30 started at 0.02, GDN at 0.08
# (context 15) and 0.005 (context 30), and their causal versions, hybrid parts, larger sizes and the TLS/QUIC searches
# inherit those. Written as 0.01 x 3^n they showed n = -0.4, -0.1, 0.4 and so on. Each rate is now written on its own
# grid, base x 3^n with n whole.
RATE_BASES = (0.01, 0.02, 0.08, 0.005)


def rate_parts(rate):
    """(base, n as text) with rate = base x 3^n and n whole; a rate on none of the known grids keeps base 0.01 and a
    fractional n (1 decimal)."""
    for base in RATE_BASES:
        n = math.log(rate / base) / math.log(3)
        if abs(n - round(n)) < 0.02:
            return base, str(round(n))
    return 0.01, f"{math.log(rate / 0.01) / math.log(3):.1f}"


def rate_power(rate):
    """n of a rate on its grid (see rate_parts), for axis ticks."""
    return rate_parts(rate)[1]


def rate_text(rate):
    """A rate as base x 3^n (user, Nov 20: rates as 0.01 x 3^n; Nov 22: whole n on the rate's own grid). Plain text, for
    hover text."""
    base, n = rate_parts(rate)
    return f"{base:g}×3" + (n.translate(SUPERSCRIPT) if "." not in n else f"^{n}")


def rate_html(rate):
    """The same for page text, with a real superscript."""
    base, n = rate_parts(rate)
    return f'{base:g}×3<sup>{n.replace("-", "−")}</sup>'


def rates_html(rates, long=False):
    """A point's rates for page text, parts in the order of the model's name: "rate 0.01×3⁻¹" or "GDN … · TE … · TCN …"
    (long: "GDN part …, TE part …")."""
    if set(rates) == {"all"}:
        return "rate " + rate_html(rates["all"])
    if long:
        return ", ".join(f"{PART_NAMES[g]} {rate_html(r)}" for g, r in in_name_order(rates.items()))
    # A part's name and its rate stay on one line (no-break space); the line wraps between parts.
    return " · ".join(f"{PART_NAMES[g].removesuffix(' part')}\u00a0{rate_html(r)}" for g, r in in_name_order(rates.items()))


def point_title(cell, exponents, point):
    """Hover text of a learning-rate point (user, Nov 20): every part's rate, validation and test F1 (mean, SD,
    range over the fits), how many fits are done, and whether it is the setting's best."""
    rates = "; ".join(f"{PART_NAMES[g].replace('learning rate', 'rate')} {rate_text(r)} = {r:.3g}" for g, r in in_name_order(point["rates"].items()))
    done = [f for f in point["fits"] if f[0] not in UNFINISHED]
    vals = [f[1] for f in done if f[1] is not None]
    tests = [f[2] for f in done if f[2] is not None]
    lines = [rates, f"fits: {len(done)} of {len(point['fits'])} done"]
    if point.get("stopped"):  # Dec 18: the probe decides this point, so its 15-fit figures are not shown.
        record = point["stopped"]
        lines.append(f"stopped after {len(record['probe_ids'])} fits: probe mean {record['probe_mean']:.4f} (SD {record['probe_sd']:.4f}), "
                     f"below the limit {record['limit']:.4f}")
        vals = []
        tests = []
    if vals:
        lines.append(f"validation F1: {statistics.fmean(vals):.4f} ± {statistics.pstdev(vals):.4f} (range {min(vals):.4f}–{max(vals):.4f})")
    if tests:
        lines.append(f"test F1: {statistics.fmean(tests):.4f} ± {statistics.pstdev(tests):.4f}")
    if exponents == cell["best"]:
        lines.append("best point" + (" (component rates)" if cell.get("search_best") is not None else ""))
    elif exponents == cell.get("search_best"):
        lines.append("search's best (component rates chosen instead)")
    return html.escape("\n".join(lines))


def line_anchor(cell, position, parts):
    """The point whose row a part's line is drawn through (user, Nov 22: "CC25 searched a diagonal grid, so shouldn't
    there be lines?"). Candidates in turn: the reported best; the search's own best (a CC25 component point is one extra
    point, often several steps away from the grid the search explored); the centre the search explored around; the
    start. A tuned setting takes the first whose row (the points differing from it only in this part's rate) has two
    finished points, so every tuned chart with such a row shows a line and the ringed best may sit off it. A setting
    still searching takes the first whose row has two points in any state, so the open circles around the current
    best stay in view."""
    points = cell["points"]
    decision = cell.get("decision") or {}
    centre = tuple(decision["centre"]) if decision.get("centre") is not None else None
    candidates = [a for a in (cell["best"], cell.get("search_best"), centre, (0,) * parts) if a is not None]
    row = lambda anchor, finished: sum(1 for e, p in points.items() if (p["complete"] or not finished)  # noqa: E731
                                       and all(e[i] == anchor[i] for i in range(parts) if i != position))
    for finished in ((True, False) if cell["status"] == "tuned" else (False,)):
        for anchor in candidates:
            if row(anchor, finished) >= 2:
                return anchor
    return candidates[0]


def chart(cell, group, groups, name=None):
    """SVG of mean validation F1 against one part's learning rate. For hybrids the line joins the points that differ
    only in this part's rate from the line's anchor (line_anchor: the best, or the searched grid when the best has no
    neighbours along this part); other tried points are drawn faint, and a best off the line is drawn ringed on its own."""
    W, H, left, right, top, bottom = 232, 156, 44, 12, 16, 34
    position = sorted(groups).index(group)
    points = cell["points"]
    best = cell["best"]
    anchor = line_anchor(cell, position, len(groups))
    on_axis = {e: p for e, p in points.items() if all(e[i] == anchor[i] for i in range(len(e)) if i != position)}
    off_axis = {e: p for e, p in points.items() if e not in on_axis and p["complete"] and e != best}
    logs = sorted({math.log10(p["rates"][group]) for p in points.values()})
    pad = math.log10(3) / 2
    x0, x1 = logs[0] - pad, logs[-1] + pad
    # User, Nov 20 (2:40 AM PST): each chart runs from 0.1 below its lowest mean validation F1 to 1.0 (was 0.9 to 1.0 for
    # every chart, which hid the TLS/QUIC searches on the floor). A failed point (no score) still sits on the floor.
    plotted = [p["mean"] for p in points.values() if p["complete"] and p["mean"] is not None and p["mean"] >= 0]
    y0, y1 = (max(0.0, min(plotted) - 0.1) if plotted else 0.90), 1.00
    tick = 0.05 if y1 - y0 <= 0.25 else 0.1 if y1 - y0 <= 0.6 else 0.2
    ticks = [round(1.0 - k * tick, 2) for k in range(int((1.0 - y0) / tick + 1e-9) + 1)]
    sx = lambda value: left + (math.log10(value) - x0) / (x1 - x0) * (W - left - right)  # noqa: E731
    sy = lambda value: top + (y1 - min(max(value, y0), y1)) / (y1 - y0) * (H - top - bottom)  # noqa: E731
    base = H - bottom
    style = f' class="chart s{SLOT[name]}{" dash" if name in DASHED else ""}"' if name in SLOT else ""
    out = [f'<svg{style} viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(PART_NAMES[group])}: mean validation F1 by learning rate">']
    for value in ticks:
        out.append(f'<line class="grid" x1="{left}" x2="{W - right}" y1="{sy(value):.1f}" y2="{sy(value):.1f}"/>')
        out.append(f'<text class="tick" x="{left - 5}" y="{sy(value) + 3.5:.1f}" text-anchor="end">{value:.2f}</text>')
    out.append(f'<line class="axis" x1="{left}" x2="{W - right}" y1="{base}" y2="{base}"/>')
    rates = sorted({p["rates"][group] for p in points.values()})
    step = max(1, math.ceil(len(rates) / 5))
    for i, rate in enumerate(rates):
        out.append(f'<line class="axis" x1="{sx(rate):.1f}" x2="{sx(rate):.1f}" y1="{base}" y2="{base + 4}"/>')
        if i % step == 0:
            out.append(f'<text class="tick" x="{sx(rate):.1f}" y="{base + 15}" text-anchor="middle">{rate_power(rate)}</text>')
    out.append(f'<text class="label" x="{(left + W - right) / 2:.1f}" y="{H - 4}" text-anchor="middle">{html.escape(PART_NAMES[group])}: n in {rate_parts(rates[0])[0]:g}×3ⁿ</text>')
    for e_off, p in off_axis.items():
        out.append(f'<g class="hit"><circle class="off" cx="{sx(p["rates"][group]):.1f}" cy="{sy(p["mean"]):.1f}" r="2.5"/>'
                   f'<circle cx="{sx(p["rates"][group]):.1f}" cy="{sy(p["mean"]):.1f}" r="7" fill="transparent">'
                   f'<title>{point_title(cell, e_off, p)}</title></circle></g>')
    line = sorted((p for p in on_axis.values() if p["complete"]), key=lambda p: p["rates"][group])
    if len(line) > 1:
        out.append('<polyline class="line" points="' + " ".join(f'{sx(p["rates"][group]):.1f},{sy(p["mean"]):.1f}' for p in line) + '"/>')
    def finished(e, p):
        """A finished point drawn in full: whisker (1 SD), dot, hover text; the best also gets its ring and value."""
        x, y = sx(p["rates"][group]), sy(p["mean"])
        out.append(f'<line class="whisker" x1="{x:.1f}" x2="{x:.1f}" y1="{sy(p["mean"] + p["sd"]):.1f}" y2="{sy(p["mean"] - p["sd"]):.1f}"/>')
        if e == best:
            out.append(f'<circle class="ring" cx="{x:.1f}" cy="{y:.1f}" r="8"/>')
            anchor_side = "end" if x > W - right - 40 else ("start" if x < left + 40 else "middle")
            out.append(f'<text class="value" x="{x:.1f}" y="{y - 11:.1f}" text-anchor="{anchor_side}">{p["mean"]:.4f}</text>')
        out.append(f'<circle class="dot" cx="{x:.1f}" cy="{y:.1f}" r="4"/><circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="10" '
                   f'fill="transparent"><title>{point_title(cell, e, p)}</title></circle>')
        if p["mean"] < y0:  # Below the scale: drawn on the floor with its value.
            out.append(f'<text class="tick" x="{x:.1f}" y="{base - 8}" text-anchor="middle">{p["mean"]:.2f}</text>')

    for e, p in sorted(on_axis.items(), key=lambda item: item[1]["rates"][group]):
        x = sx(p["rates"][group])
        if p["complete"]:
            finished(e, p)
        else:
            # Dec 17 (audit): a point with a fit running now gets a dark ring and a "running" label, so it can be told
            # apart from points that are only queued.
            run = any(f[0] == "running" for f in p["fits"])
            out.append(f'<circle class="open{" run" if run else ""}" cx="{x:.1f}" cy="{base - 9}" r="4"/><circle class="hit" cx="{x:.1f}" cy="{base - 9}" r="10" '
                       f'fill="transparent"><title>{point_title(cell, e, p)}</title></circle>')
            out.append(f'<text class="tick" x="{x:.1f}" y="{base - 17}" text-anchor="middle">{p["done"]}/{p["total"]}</text>')
            if p.get("stopped"):  # Dec 18: stopped after its 5-fit probe; its fits left in the queue are set aside.
                out.append(f'<text class="tick stoplabel" x="{x:.1f}" y="{base - 27}" text-anchor="middle">stopped</text>')
            if run:
                out.append(f'<text class="tick runlabel" x="{x:.1f}" y="{base - 37 if p.get("stopped") else base - 27}" text-anchor="middle">running</text>')
    if best is not None and best not in on_axis:  # The reported best sits off the line: drawn on its own, ringed.
        finished(best, points[best])
    out.append("</svg>")
    return "".join(out)


def card(key, cell):
    name, budget, context = key
    groups = T.final_groups(name)
    if cell["status"] == "paused" and not cell["points"]:
        return ""  # Review, Nov 22: an empty paused card (every 10M one) is left out; the progress grid shows it as paused.
    if cell["status"] == "waiting":
        body = '<p class="empty">Not started yet: its first fits are not queued.</p>'
        chip = '<span class="chip wait">waiting</span>'
    else:
        body = '<div class="charts">' + "".join(chart(cell, group, groups, name) for group in in_name_order(groups)) + "</div>"
        deferred = cell["status"] == "tuned" and (cell["decision"] or {}).get("deferred")
        chip = ('<span class="chip tuned">tuned, finer search left for later</span>' if deferred
                else '<span class="chip tuned">tuned</span>' if cell["status"] == "tuned"
                else f'<span class="chip wait">paused, {len(cell["points"])} points</span>' if cell["status"] == "paused"
                else f'<span class="chip search">{chip_text(cell)}</span>')
    note = ""
    if cell["best"] is not None:
        best = cell["points"][cell["best"]]
        test = f", test F1 {best['test']:.4f}" if best["test"] is not None else ""
        lead = "Best" if cell["status"] == "tuned" else "Best so far"
        note = f'<p class="note">{lead}: {rates_html(best["rates"], long=True)}. Validation F1 {best["mean"]:.4f}{test}.</p>'
        if cell["search_best"] is not None:
            top = cell["points"][cell["search_best"]]
            note += (f'<p class="note">These are the component rates (each part at its base model\'s tuned rate): '
                     f'{cell["decision"].get("component_gap_sd", 0):.2f} SD below the search\'s best (validation F1 {top["mean"]:.4f}), '
                     'within the 2 SD that CC25 allows. A part\'s line runs through the search\'s best where the component point '
                     'has no neighbour along that part.</p>')
        if (cell["decision"] or {}).get("rule") == "limited_grid":
            note += ('<p class="note">CC25 causal rule (user, Nov 20): one round around the start (cTE: the same-size TE\'s rate; hybrids: '
                     'their components\' rates); the search would have continued only if a neighbour beat the start by more than 3 SD.</p>')
        if cell.get("phase") == "component":
            note += ('<p class="note">The search has finished under the rules it ran with. CC25 rule: its component point (each part at '
                     'the same-size base model\'s tuned rate) runs too, and becomes the best if within 2 SD of the search\'s best.</p>')
        if cell.get("phase") == "plateau":
            note += ('<p class="note">CC25 rule: every tried neighbour of the best is within 1 SD of it, so the search has stopped; the '
                     'unfinished points are set aside. Fits that were already running finish, then the component point runs.</p>')
        if cell["status"] == "tuned" and (cell["decision"] or {}).get("rule") == "plateau_1sd":
            note += ('<p class="note">Stopped on a plateau: every tried neighbour of the best is within 1 SD of it'
                     + (f'; {cell["unfinished"]} unfinished points set aside' if cell["unfinished"] else "") + ".</p>")
    if cell.get("rerun") and cell["status"] != "tuned":
        earlier = cell.get("earlier")
        note += ('<p class="note">Being re-run on the 0.01×3ⁿ grid. '
                 + (f'Earlier search on another grid: {rates_html(earlier["rates"], long=True)}, validation F1 {earlier["val"]:.4f}, test F1 {earlier["test"]:.4f}.'
                    if earlier else "Its earlier search, on another grid, had not finished.") + "</p>")
    if cell["xgb"]:
        done = [f for f in cell["xgb"] if f[0] not in UNFINISHED]
        tests = [f[2] for f in done if f[2] is not None]
        note += (f'<p class="note">With XGBoost: {len(done)} of {len(cell["xgb"])} fits done'
                 + (f", test F1 {statistics.fmean(tests):.4f}" if tests else "") + ".</p>")
    return f'<article class="card"><h4>{BUDGET_NAMES[budget]} {chip}</h4>{body}{note}</article>'


def progress_cell(cell):
    decision = cell["decision"] or {}
    if cell["status"] == "tuned":
        best = cell["points"][cell["best"]]
        how = ("; component rates" if cell["search_best"] is not None else "") + ("; stopped on a 1 SD plateau" if decision.get("rule") == "plateau_1sd" else "")
        title = f"tuned{how}: validation F1 {best['mean']:.4f}" + (f", test F1 {best['test']:.4f}" if best["test"] is not None else "")
        return f'<td title="{html.escape(title)}"><span class="chip tuned">✓</span></td>'
    if cell["status"] == "searching":
        running = cell["running_points"]
        text = {"component": "search done", "plateau": "plateau"}.get(
            cell.get("phase"), f"{running} pt{'s' if running != 1 else ''}" if running else "queued" if cell["queued_points"] else "idle")
        style = "search" if running or cell.get("phase") else "wait"  # Grey when none of its fits is running now.
        finished = len(cell["points"]) - cell["unfinished"]
        title = chip_text(cell) + f'; {len(cell["points"])} points tried so far, {finished} finished'
        if cell.get("rerun"):  # Not tuned on the grid yet: marked, with its earlier result in the hover text.
            text = "↻ " + text
            title += " on the 0.01×3ⁿ grid" + (f'; earlier search on another grid: validation F1 {cell["earlier"]["val"]:.4f}, test F1 {cell["earlier"]["test"]:.4f}'
                                              if cell.get("earlier") else "; its earlier search on another grid had not finished")
        return f'<td title="{html.escape(title)}"><span class="chip {style}">{text}</span></td>'
    if cell["status"] == "waiting":
        return '<td title="not started yet"><span class="chip wait">waiting</span></td>'
    return f'<td class="off" title="{html.escape(cell.get("note", "paused"))}">paused</td>'


def progress(data):
    """Tuning progress grid (user, Nov 20): every model, budget and context, and whether its search has finished."""
    head = "".join(f'<th colspan="{len(T.FINAL_BUDGETS)}" class="ctxh">Context {c}</th>' for c in T.FINAL_CONTEXTS)
    sub = "".join(f'<th class="{"ctxh" if i == 0 else ""}">{BUDGET_NAMES[b]}</th>' for c in T.FINAL_CONTEXTS for i, b in enumerate(T.FINAL_BUDGETS))
    rows = []
    for name in ORDER:
        tds = "".join(progress_cell(data["cells"][(name, budget, context)]) for context in T.FINAL_CONTEXTS for budget in T.FINAL_BUDGETS)
        rows.append(f'<tr><th scope="row">{key(name)}{MODEL_NAMES[name]}</th>{tds}</tr>')
    done = sum(1 for c in data["cells"].values() if c["status"] == "tuned")
    active = sum(1 for c in data["cells"].values() if c["status"] != "paused")
    cells = list(data["cells"].values())
    legend = ['<span class="chip tuned">✓</span> tuned', '<span class="chip search">N pts</span> not tuned yet: N rate points have fits running now']
    searching = [c for c in cells if c["status"] == "searching" and not c.get("phase")]
    if any(not c["running_points"] and c["queued_points"] for c in searching):
        legend.append('<span class="chip wait">queued</span> not tuned yet: its fits are waiting for a worker')
    if any(not c["running_points"] and not c["queued_points"] for c in searching):
        legend.append('<span class="chip wait">idle</span> not tuned yet: between rounds, or waiting for a base model')
    reruns = sum(1 for c in cells if c.get("rerun") and c["status"] in ("searching", "waiting"))
    if reruns:
        legend.append('↻ re-run on the 0.01×3ⁿ grid (its earlier search used another grid)')
    if any(c.get("phase") == "component" for c in cells):
        legend.append('<span class="chip search">search done</span> only its component point is still to run')
    if any(c.get("phase") == "plateau" for c in cells):
        legend.append('<span class="chip search">plateau</span> stopped on a 1 SD plateau, running fits are finishing')
    if any(c["status"] == "waiting" for c in cells):
        legend.append('<span class="chip wait">waiting</span> not started yet')
    if any(c["status"] == "paused" for c in cells):
        # Dec 3 (user, Dec 3 2026): "I want to start 10M after context 30 finishes enough to allow GPU spots." 10M runs for three models.
        legend.append("paused: 10M runs only for the settings started so far; GDN, iGDNTE and iGDNcTE on TLS-Year22 and QUIC22 are being tuned at both contexts, and the rest is paused")
        # Dec 2: context 30 runs again; the Nov 24 hold no longer applies.
    left = active - done
    detail = (f"; {left} not tuned yet" + (f" ({reruns} of them re-runs on the 0.01×3ⁿ grid)" if reruns else "")) if left else ""
    return (f'<div class="progress"><h3>Tuning progress <span class="sub">{done} of {active} active settings tuned{detail}</span></h3>'
            '<div class="scroll"><table class="pgrid"><thead><tr><th></th>' + head + '</tr><tr><th>Model</th>' + sub
            + '</tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>'
            '<p class="note pkey">' + "".join(f"<span>{item}</span>" for item in legend) + '<span>Hover a cell for its scores and the points tried so far.</span></p></div>')


def best_of(cell):
    """(test mean, test SD, validation mean, tuned?) of a setting's best complete point, and its with-XGBoost test mean."""
    if cell["best"] is None or cell["points"][cell["best"]]["test"] is None:
        earlier = cell.get("earlier")
        if earlier:  # Re-run not far enough yet: the archived off-grid search's result stands in, marked as such.
            return {"test": earlier["test"], "sd": earlier["test_sd"], "val": earlier["val"], "tuned": False, "rates": earlier["rates"], "xgb": None, "earlier": True}
        return None
    best = cell["points"][cell["best"]]
    done = [f[2] for f in cell["xgb"] if f[0] not in UNFINISHED and f[2] is not None]
    return {"test": best["test"], "sd": best["test_sd"], "val": best["mean"], "tuned": cell["status"] == "tuned", "rates": best["rates"],
            "xgb": statistics.fmean(done) if done and len(done) == len(cell["xgb"]) else None, "earlier": False}


def shown_budgets(data):
    """Budgets with a finished rate on this dataset (either context). An all-empty column (10M while it is paused) is
    left out of the comparison chart and table (review, Nov 22)."""
    found = [b for b in T.FINAL_BUDGETS if any(best_of(data["cells"][(n, b, c)]) for n in T.FINAL_MODELS for c in T.FINAL_CONTEXTS)]
    return found or list(T.FINAL_BUDGETS)


def nice_axis(lowest):
    """(low, step, steps) of a test-F1 axis that ends at 1.00, starts at or below both 0.90 and the lowest value shown,
    and has at most 6 round steps (review, Nov 22: ticks used to fall on values such as 0.5125, labelled 0.51)."""
    target = min(0.90, lowest - 0.005)
    for step in (0.02, 0.05, 0.1, 0.2, 0.25, 0.5):
        low = math.floor(target / step + 1e-9) * step
        steps = round((1.0 - low) / step)
        if steps <= 6:
            return round(low, 2), step, steps
    return 0.0, 0.5, 2


def compare_chart(data, context, budgets=None):
    """Test F1 of each model's best learning rate against the parameter budget (one line per model)."""
    budgets = budgets or shown_budgets(data)
    W, H, left, right, top, bottom = 600, 300, 46, 16, 14, 36
    found = {(name, budget): best_of(data["cells"][(name, budget, context)]) for name in T.FINAL_MODELS for budget in budgets}
    values = [v for b in found.values() if b for v in (b["test"], b["xgb"]) if v is not None]
    if not values:
        return '<p class="empty">No setting has a finished learning rate yet.</p>'
    low, step, steps = nice_axis(min(values))
    high = 1.0
    column = (W - left - right) / len(budgets)
    xs = {budget: left + (i + 0.5) * column for i, budget in enumerate(budgets)}
    sy = lambda value: top + (high - value) / (high - low) * (H - top - bottom)  # noqa: E731
    base = H - bottom
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Test F1 of each model\'s best learning rate by parameter budget, context {context}">']
    for i in range(steps + 1):
        value = round(low + step * i, 2)
        out.append(f'<line class="grid" x1="{left}" x2="{W - right}" y1="{sy(value):.1f}" y2="{sy(value):.1f}"/>')
        out.append(f'<text class="tick" x="{left - 6}" y="{sy(value) + 3.5:.1f}" text-anchor="end">{value:.2f}</text>')
    out.append(f'<line class="axis" x1="{left}" x2="{W - right}" y1="{base}" y2="{base}"/>')
    for budget, x in xs.items():
        out.append(f'<text class="tick" x="{x:.1f}" y="{base + 15}" text-anchor="middle">{BUDGET_NAMES[budget]}</text>')
    out.append(f'<text class="label" x="{(left + W - right) / 2:.1f}" y="{H - 5}" text-anchor="middle">parameter budget</text>')
    spread = min(8.0, column / (len(ORDER) + 4))  # Models side by side within a budget, so markers do not hide each other.
    for position, name in enumerate(ORDER):
        slot = SLOT[name]
        offset = (position - (len(ORDER) - 1) / 2) * spread
        points = [(xs[budget] + offset, found[(name, budget)], budget) for budget in budgets if found[(name, budget)]]
        if len(points) > 1:
            out.append(f'<polyline class="cline s{slot}{" dash" if name in DASHED else ""}" points="' + " ".join(f"{x:.1f},{sy(b['test']):.1f}" for x, b, _ in points) + '"/>')
        for x, b, budget in points:
            y = sy(b["test"])
            state = "earlier search on another grid, being re-run" if b["earlier"] else "tuned" if b["tuned"] else "still searching"
            out.append(f'<line class="cwhisker s{slot}" x1="{x:.1f}" x2="{x:.1f}" y1="{sy(min(high, b["test"] + b["sd"])):.1f}" y2="{sy(max(low, b["test"] - b["sd"])):.1f}"/>')
            out.append(f'<circle class="{"cearlier" if b["earlier"] else "cdot" if b["tuned"] else "copen"} s{slot}" cx="{x:.1f}" cy="{y:.1f}" r="4.5">'
                       f'<title>{MODEL_NAMES[name]}, {BUDGET_NAMES[budget]}: test F1 {b["test"]:.4f}, SD {b["sd"]:.4f} ({state})</title></circle>')
            if b["xgb"] is not None:
                yx = sy(max(low, b["xgb"]))
                out.append(f'<rect class="cxgb s{slot}" x="{x - 3.5:.1f}" y="{yx - 3.5:.1f}" width="7" height="7" transform="rotate(45 {x:.1f} {yx:.1f})">'
                           f'<title>{MODEL_NAMES[name]} with XGBoost, {BUDGET_NAMES[budget]}: test F1 {b["xgb"]:.4f}</title></rect>')
    out.append("</svg>")
    return "".join(out)


def compare_table(data, context, budgets=None):
    budgets = budgets or shown_budgets(data)
    head = "".join(f"<th>{BUDGET_NAMES[b]}</th>" for b in budgets)
    rows = []
    for name in ORDER:
        cells = []
        for budget in budgets:
            b = best_of(data["cells"][(name, budget, context)])
            if not b:
                cells.append('<td class="na">–</td>')
                continue
            text = (f'<span class="score{" earlier" if b["earlier"] else ""}">{b["test"]:.4f} ± {b["sd"]:.4f}'
                    + (" †" if b["earlier"] else "" if b["tuned"] else " *") + "</span>")
            # User, Nov 20: the best learning rates (chosen on validation F1) under each score.
            text += f'<br><span class="sub">{rates_html(b["rates"])}</span>'
            if b["xgb"] is not None:
                text += f'<br><span class="sub">with XGBoost {b["xgb"]:.4f}</span>'
            cells.append(f"<td>{text}</td>")
        rows.append(f'<tr><th scope="row">{key(name)}{MODEL_NAMES[name]}</th>{"".join(cells)}</tr>')
    return (f'<div class="scroll"><table class="ctable"><thead><tr><th>Model</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


COMPARE_NOTE = ('Test F1 at each model\'s best learning rate so far: mean over 15 fits (5 splits × 3 seeds); whisker and ± are one SD. '
                'Filled circle: tuned. Open circle and *: still searching, so the value may change. '
                'Dotted circle and †: not tuned on the 0.01×3ⁿ grid yet; the value is from the earlier search on another rate grid '
                'and stays until the re-run has a result. '
                'Diamond: the same model with XGBoost, shown once all 15 of its fits are done.')
# Dec 2: measured over all finished with-XGBoost fits (page_audit's own computation): the network is 74% to 77% of the label
# (CC25 at 10K up to 87%), and the network plus tree nodes is 74% to 102% of the label (CC25 at 10K up to 105%). The old
# text said 75%, 74% to 100% and up to 105% / 87%, which TLS-Year22 and QUIC22 at 1M (GDNTETCN and GDNcTETCN) exceed.
SIZE_NOTE = ('Budget labels are targets. Networks are within 4% of them, except TETCN and cTETCN at 10K on TLS-Year22 (6% under). '
             'A with-XGBoost model is a network of 74% to 77% of the label plus the tree nodes it actually grows: 74% to 102% of the '
             'label in total, and up to 105% on CC25 at 10K, where the network alone can reach 87%.')


def compare_figure(data, context, caption=None):
    """Chart beside its table (stacked on narrow screens)."""
    budgets = shown_budgets(data)
    paused = [BUDGET_NAMES[b] for b in T.FINAL_BUDGETS if b not in budgets]
    note = f'<p class="note">{" and ".join(paused)} not shown: no finished rate yet.</p>' if paused else ""
    return (f'<figure data-context="{context}">' + (f"<figcaption>{caption}</figcaption>" if caption else "")
            + f'<div class="comparebody"><div class="comparechart">{compare_chart(data, context, budgets)}</div>'
            f'{compare_table(data, context, budgets)}</div>{note}</figure>')


def comparison(data):
    legend = "".join(f'<span>{key(name)}{MODEL_NAMES[name]}</span>' for name in ORDER)
    parts = ['<div class="compare"><h3>Best models by parameter budget</h3>'
             f'<p class="note">{COMPARE_NOTE} {SIZE_NOTE}</p>'
             f'<div class="legend">{legend}</div><div class="comparegrid">']
    for context in T.FINAL_CONTEXTS:
        parts.append(compare_figure(data, context, f"Context {context}"))
    parts.append("</div></div>")
    return "".join(parts)


STATUS_WORDS = {"tuned": "tuned", "searching": "searching", "paused": "paused", "waiting": "not started"}


def table(data):
    rows = []
    for (name, budget, context), cell in sorted(data["cells"].items(), key=lambda kv: (kv[0][2], ORDER.index(kv[0][0]), kv[0][1])):
        if cell["best"] is None:
            # Dec 17 (audit): a setting with fits running but no finished rate yet is listed too, with its best left blank.
            if cell["running_points"]:
                rows.append(f"<tr><td>{MODEL_NAMES[name]}</td><td>{BUDGET_NAMES[budget]}</td><td>{context}</td><td>{STATUS_WORDS[cell['status']]}</td>"
                            f"<td>{len(cell['points'])}</td><td>{cell['running_points']}</td><td>none finished yet</td><td></td><td></td></tr>")
            continue
        best = cell["points"][cell["best"]]
        rows.append(f"<tr><td>{MODEL_NAMES[name]}</td><td>{BUDGET_NAMES[budget]}</td><td>{context}</td><td>{STATUS_WORDS[cell['status']]}</td>"
                    f"<td>{len(cell['points'])}</td><td>{cell['running_points']}</td><td>{rates_html(best['rates'])}</td><td>{best['mean']:.4f}</td>"
                    f"<td>{'' if best['test'] is None else format(best['test'], '.4f')}</td></tr>")
    if not rows:
        return ""
    return ('<details><summary>All best rates so far, both contexts (table)</summary><div class="scroll"><table><thead><tr><th>Model</th><th>Budget</th>'
            '<th>Context</th><th>Status</th><th>Points tried</th><th>Running now</th><th>Best rates</th><th>Validation F1</th><th>Test F1</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div></details>")


def page(found=None):
    """found: a dict that receives each dataset's collect() result, so the overview page is built from the same
    snapshot (review, Nov 22: it used to collect again, a little later)."""
    sections, totals = [], {"ok": 0, "running": 0, "queued": 0, "set aside": 0, "failed": 0}
    tuned = total_cells = reruns = 0
    for dataset in T.FINAL_DATASETS:
        data = collect(dataset)
        if found is not None and data is not None:
            found[dataset] = data
        if data is None:
            sections.append(f'<section data-dataset="{dataset}"><h2>{NAMES[dataset]}</h2><p class="empty">Not started yet.</p></section>')
            continue
        for kind in totals:
            totals[kind] += data["counts"][kind]
        done = sum(1 for c in data["cells"].values() if c["status"] == "tuned")
        active = sum(1 for c in data["cells"].values() if c["status"] != "paused")
        tuned, total_cells = tuned + done, total_cells + active
        reruns += sum(1 for c in data["cells"].values() if c.get("rerun") and c["status"] in ("searching", "waiting"))
        # Dec 2: only the 10M budget is paused now (T.FINAL_PAUSED_BUDGETS; context 30 runs again, see collect()).
        # Dec 3 (user, Dec 3 2026): "I want to start 10M after context 30 finishes enough to allow GPU spots." 10M runs for three models.
        parts = [f'<section data-dataset="{dataset}"><h2>{NAMES[dataset]}</h2><p class="meta">{done} of {active} active settings tuned on the 0.01×3ⁿ grid (10M runs only for the settings started so far; GDN, iGDNTE and iGDNcTE on TLS-Year22 and QUIC22 are being tuned at both contexts, and the rest is paused). Fits: '
                 f'{data["counts"]["ok"]} finished, {data["counts"]["running"]} running, {data["counts"]["queued"]} queued, '
                 f'{data["counts"]["failed"]} failed, {data["counts"]["set aside"]} set aside'
                 + (" (taken out of the queue by a rule or by hand, or cut off when a job was cancelled)" if data["counts"]["set aside"] else "")
                 + f'.</p>{progress(data)}{comparison(data)}{table(data)}']
        for context in T.FINAL_CONTEXTS:
            parts.append(f'<div class="ctx" data-context="{context}"><h3>Tuning, context {context}</h3>')
            for title, names in GROUPS:
                names = [n for n in names if n in T.FINAL_MODELS]
                if names:
                    parts.append(f'<div class="group">{title}</div>')
                for name in names:
                    cards = "".join(card((name, budget, context), data["cells"][(name, budget, context)]) for budget in T.FINAL_BUDGETS)
                    parts.append(f'<div class="model"><div class="modelname">{key(name)}{MODEL_NAMES[name]}</div><div class="cards">{cards}</div></div>')
            parts.append("</div>")
        parts.append("</section>")
        sections.append("".join(parts))
    stamp = stamp_text()
    template = (RESULTS / "final_lr_live.template.html").read_text()
    # Dec 2: only the 10M budget is paused now (was: 10M and the context-30 settings not tuned by Nov 24).
    # Dec 3 (user, Dec 3 2026): 10M runs for three models on TLS-Year22 and QUIC22 (see progress()).
    summary = (f'{tuned} of {total_cells} active settings tuned on the 0.01×3ⁿ grid across the three datasets (10M runs only for the settings started so far; GDN, iGDNTE and iGDNcTE on TLS-Year22 and QUIC22 are being tuned at both contexts, and the rest is paused); '
               f'{total_cells - tuned} not tuned yet, {reruns} of them re-runs of searches that used another grid. Fits: {totals["ok"]} finished, '
               f'{totals["running"]} running, {totals["queued"]} queued, {totals["failed"]} failed, {totals["set aside"]} set aside.')
    return template.replace("<!--STAMP-->", stamp).replace("<!--SUMMARY-->", summary).replace("<!--SECTIONS-->", "".join(sections))


def write():
    found = {}
    fragment = page(found)
    try:  # The overview page (architectures + tuning results) from the same snapshot of the results.
        import final_overview
        final_overview.write(sys.modules[__name__], found)
    except Exception as error:
        print(time.strftime("%F %T"), "overview skipped:", type(error).__name__, error, flush=True)
    try:  # The step-weighting study page (user, Nov 20).
        import step_weights_page
        step_weights_page.write()
    except Exception as error:
        print(time.strftime("%F %T"), "step-weighting page skipped:", type(error).__name__, error, flush=True)
    (RESULTS / "final_lr_live.artifact.html.tmp").write_text(fragment)
    (RESULTS / "final_lr_live.artifact.html.tmp").replace(RESULTS / "final_lr_live.artifact.html")
    full = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            '<meta http-equiv="refresh" content="60"></head><body style="margin:0">' + fragment + "</body></html>")
    (RESULTS / "final_lr_live.html.tmp").write_text(full)
    (RESULTS / "final_lr_live.html.tmp").replace(RESULTS / "final_lr_live.html")


if __name__ == "__main__":
    if "--loop" in sys.argv:
        seconds = int(sys.argv[sys.argv.index("--loop") + 1])
        while True:
            try:
                write()
            except Exception as error:  # A half-written result file: try again next round.
                print(time.strftime("%F %T"), "skipped:", type(error).__name__, error, flush=True)
            time.sleep(seconds)
    write()
    print("wrote", RESULTS / "final_lr_live.html")
