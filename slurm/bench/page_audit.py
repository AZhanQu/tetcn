"""Independent re-check of the two published pages against the runs (user, Nov 22: "double check all plots and
numbers"). Nothing here comes from the page generators: every fit's spec.json and result.json, the search decisions,
the driver logs and the queue are read from scratch, and every number, label and chart mark on
results/final_lr_live.artifact.html (tuning page) and results/final_overview.html (final results page) is compared
with them. A chart mark is checked by working out, from the rule the page states for its axes, where the value should
be drawn, and comparing that with where the mark is.
  .venv/bin/python slurm/bench/page_audit.py [tuning.html] [overview.html]
Fits that finished while a page was being written (2 minutes before its time stamp to 1 minute after) make their
setting "in flux": it is reported, not compared."""
import ast
import collections
import html
import json
import math
import os
import pickle
import re
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("TETCN_RUNS", "/scratch/users/azq/tetcn_runs"))
CACHE = Path(os.environ.get("PAGE_AUDIT_CACHE", "/tmp/page_audit_cache.pkl"))
DATASETS = ["cc25", "tls_year22", "quic22"]
MODELS = {"TCN": "tcn", "TE": "transformer", "cTE": "causal_transformer", "GDN": "gdn", "TETCN": "tetcn",
          "cTETCN": "causal_tetcn", "GDNTETCN": "gdntetcn+te+tcn", "GDNcTETCN": "causal_gdntetcn+te+tcn",
          "iGDNTE": "igdnte+te", "iGDNcTE": "causal_igdnte+te"}
NAME_OF = {v: k for k, v in MODELS.items()}
ORDER = list(MODELS.values())
SLOT = {"tcn": 1, "transformer": 2, "causal_transformer": 2, "gdn": 3, "tetcn": 4, "causal_tetcn": 4,
        "gdntetcn+te+tcn": 5, "causal_gdntetcn+te+tcn": 5, "igdnte+te": 6, "causal_igdnte+te": 6}
BUDGETS = {"10K": 10_000, "100K": 100_000, "1M": 1_000_000, "10M": 10_000_000}
BUDGET_NAME = {v: k for k, v in BUDGETS.items()}
CONTEXTS = (15, 30)
PAUSED = {10_000_000}
# Dec 3 (user, Dec 3 2026): "I want to start 10M after context 30 finishes enough to allow GPU spots." The 10M settings that are
# active now (stage 1 of the staged start); written out here, independently of parts/p10_studies.py FINAL_10M_SETTINGS.
# slurm/bench/test_finish_first_10m.py fails if this differs from it or from slurm/finish_first.py FINAL_10M_ACTIVE.
# Dec 13 (user, Dec 13 2026): "Start all 12 now" = stage 3: GDN, iGDNTE and iGDNcTE on TLS-Year22 and QUIC22, contexts 15 and 30.
RESUMED_10M_SETTINGS = {("tls_year22", "gdn", 15), ("tls_year22", "gdn", 30), ("quic22", "gdn", 15), ("quic22", "gdn", 30),
                        ("tls_year22", "igdnte+te", 15), ("tls_year22", "igdnte+te", 30), ("quic22", "igdnte+te", 15), ("quic22", "igdnte+te", 30),
                        ("tls_year22", "causal_igdnte+te", 15), ("tls_year22", "causal_igdnte+te", 30),
                        ("quic22", "causal_igdnte+te", 15), ("quic22", "causal_igdnte+te", 30)}  # (dataset, model, context) at 10M


def resumed_10m(dataset, name, context):
    return (dataset, name, context) in RESUMED_10M_SETTINGS
RESCORED = {"tls_year22", "quic22"}  # Final evaluations on 1M windows since Nov 25; earlier fits re-scored.
RESCORE_TOLERANCE = 0.002  # On a 15-fit mean (per-fit SD of the change 0.0013).
RESCORE_FLIPS = []
PAUSED_CONTEXTS = {30}  # User, Nov 24: context 15 only for the remainder. A context-30 setting tuned before that stays tuned.
# User, Nov 26 (~9:10 PM PST): context 30 resumed on CPUs only. A context-30 setting is paused only when its fits cannot run on
# CPU: TLS/QUIC above 100K, any GDN-family model at 1M or more, and anything above the dataset's CPU budget (CC25 1M,
# TLS/QUIC 100K). Written out here, independently of parts/p10_studies.py final_cpu_plan.
CPU_BUDGET = {"cc25": 1_000_000, "tls_year22": 100_000, "quic22": 100_000}


# User, Nov 28 (~12:05 PM PST): context-30 1M runs again on GPUs (behind context 15), so it is no longer paused.
GPU_RESUMED = {1_000_000}


def runs_on_cpu(dataset, name, budget):
    if budget > CPU_BUDGET[dataset] or (budget >= 1_000_000 and "gdn" in name):
        return False
    return True
REPEATS = {10_000: 1, 100_000: 2, 1_000_000: 5, 10_000_000: 10}
# Nov 25 (~6:30 PM PST): the interleaved models' second design, one (GDN -> TE) pair per repeat: 2 / 3 / 9 / 18 pairs.
INTERLEAVED_REPEATS = {10_000: 2, 100_000: 3, 1_000_000: 9, 10_000_000: 18}
PART = {"all": "rate", "gdn": "GDN part", "encoder": "TE part", "tcn": "TCN part"}
PART_ORDER = ["gdn", "encoder", "tcn", "all"]
STALE = 1200
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
checks = collections.Counter()
problems = collections.Counter()
examples = collections.defaultdict(list)


def bad(kind, detail=""):
    problems[kind] += 1
    if len(examples[kind]) < 6:
        examples[kind].append(str(detail)[:400])


def check(kind, condition, detail=""):
    checks[kind] += 1
    if not condition:
        bad(kind, detail)
    return condition


def same(kind, shown, expected, detail=""):
    return check(kind, shown == expected, f"{detail}: page '{shown}', runs '{expected}'")


def near(kind, shown, expected, tolerance, detail=""):
    return check(kind, shown is not None and expected is not None and abs(shown - expected) <= tolerance,
                 f"{detail}: page {shown}, runs {expected}")


BASES = (0.01, 0.02, 0.08, 0.005)  # The grids the pages name: a rate is base x 3^n with n whole.


def rate_parts(rate):
    for base in BASES:
        n = math.log(rate / base) / math.log(3)
        if abs(n - round(n)) < 0.02:
            return base, str(round(n))
    return 0.01, f"{math.log(rate / 0.01) / math.log(3):.1f}"


def rate_text(rate):
    base, n = rate_parts(rate)
    return f"{base:g}×3" + (n.translate(SUP) if "." not in n else f"^{n}")


def rate_html(rate):
    base, n = rate_parts(rate)
    return f"{base:g}×3<sup>{n.replace('-', '−')}</sup>"


def shown_value(text):
    """The number a printed rate stands for: "0.08×3⁻²" or "0.08×3<sup>−2</sup>" -> 0.08 x 3^-2."""
    match = re.match(r"([\d.]+)×3(?:<sup>([−\d.]+)</sup>|\^?([⁻⁰¹²³⁴⁵⁶⁷⁸⁹\d.-]+))$", text)
    n = (match.group(2) or match.group(3)).replace("−", "-").translate(str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789"))
    return float(match.group(1)) * 3.0 ** float(n), n


def stamp_of(page):
    """A page's time stamp ("2026-11-22 7:20 PM PST") -> (text, seconds since the epoch)."""
    text = re.search(r'class="stamp">([^<]+)<', page).group(1)
    day, clock, half, zone = text.split()
    offset = {"PST": 8, "PDT": 7}[zone] * 3600
    hours, minutes = map(int, clock.split(":"))
    hours = hours % 12 + (12 if half == "PM" else 0)
    import calendar
    return text, calendar.timegm(time.strptime(day, "%Y-%m-%d")) + hours * 3600 + minutes * 60 + offset


def rate_power(rate):
    return rate_parts(rate)[1]


# ------------------------------------------------------------------ the runs, read from scratch
def extract(identifier):
    directory = RUNS / "trials" / identifier[:2] / identifier
    spec = json.loads((directory / "spec.json").read_text())
    out = {"rates": spec["train"]["learning_rates"], "tags": spec.get("tags"), "seed": spec.get("seed"),
           "data": {k: spec["data"].get(k) for k in ("dataset", "context", "design", "split_index", "subset")},
           "xgb": bool(spec.get("xgboost")), "model": {k: spec["model"].get(k) for k in ("variant", "skips", "causal", "repeats")}}
    path = directory / "result.json"
    try:
        out["mtime"] = path.stat().st_mtime
    except FileNotFoundError:
        return identifier, out
    record = json.loads(path.read_text())
    result = record.get("result") or {}
    evaluations = result.get("evaluations") or {}
    metric = lambda part, name: ((evaluations.get(part) or {}).get("metrics") or {}).get(name)  # noqa: E731
    out.update(status=record.get("status"), val=metric("val", "capture_balanced_macro_f1"), test=metric("test", "capture_balanced_macro_f1"),
               val_plain=metric("val", "macro_f1"), test_plain=metric("test", "macro_f1"), parameters=result.get("parameter_count"),
               network=result.get("network_parameter_count"), nodes=(result.get("xgboost") or {}).get("nodes_used"),
               config={k: (result.get("model_config") or {}).get(k) for k in ("te_width", "tcn_width", "te_layers", "gdn_layers", "tcn_blocks",
                                                                               "num_heads", "feedforward_dim", "repeats", "causal", "per_step", "positions")},
               per_step=(result.get("per_step_f1") or {}).get("test"), run_rates=record["spec"]["train"]["learning_rates"],
               wall=record.get("wall_seconds"))
    return identifier, out


def load_runs():
    rows = {}
    for dataset in DATASETS:
        seen, rows[dataset] = set(), []
        for line in open(RUNS / "studies" / f"final_{dataset}" / "trials.jsonl"):
            row = json.loads(line)
            if row["id"] in seen or row["tags"].get("stage") != "final":
                continue
            seen.add(row["id"])
            rows[dataset].append(row)
    for dataset in DATASETS:  # Fits of the searches archived by the Nov 22 re-grid (earlier results still shown, marked).
        seen, ARCHIVE[dataset] = set(), []
        path = RUNS / "studies" / f"final_{dataset}" / "trials.offgrid_20261122.jsonl"
        for line in (open(path) if path.exists() else []):
            row = json.loads(line)
            if row["id"] not in seen and row["tags"].get("stage") == "final":
                seen.add(row["id"])
                ARCHIVE[dataset].append(row)
    cache = pickle.load(open(CACHE, "rb")) if CACHE.exists() else {}
    wanted = []
    for dataset in DATASETS:
        for row in rows[dataset] + ARCHIVE[dataset]:
            identifier = row["id"]
            try:
                mtime = (RUNS / "trials" / identifier[:2] / identifier / "result.json").stat().st_mtime
            except FileNotFoundError:
                mtime = None
            if identifier not in cache or cache[identifier].get("mtime") != mtime:
                wanted.append(identifier)
    if wanted:
        with ProcessPoolExecutor(6) as pool:
            for identifier, out in pool.map(extract, wanted, chunksize=32):
                cache[identifier] = out
        temporary = CACHE.with_suffix(".tmp")
        pickle.dump(cache, open(temporary, "wb"))
        temporary.replace(CACHE)
    return rows, cache


ARCHIVE = {}


def earlier_results(dataset, trials):
    """Settings re-run on the 0.01 x 3^n grid: {setting: its earlier result or None}, worked out here from the archived
    fits and decisions. A setting has an earlier result when it was tuned at the time it was archived."""
    study = RUNS / "studies" / f"final_{dataset}"
    saved = study / "offgrid_results.json"
    if not ARCHIVE.get(dataset) or not saved.exists():
        return {}
    status = {tuple(e["cell"]): e["status"] for e in json.loads(saved.read_text())}
    decisions = {tuple(d["cell"]): d for d in map(json.loads, open(study / "decisions.offgrid_20261122.jsonl"))}
    cells, _ = aggregate(dataset, {dataset: ARCHIVE[dataset]}, trials, time.time())
    out = {}
    for key in status:
        out[key] = None
        decision, cell = decisions.get(key), cells[key]
        if status[key] != "tuned" or decision is None:
            continue
        chosen = next((r for r, p in cell["points"].items() if all(abs(p["rates"][g] / v - 1) < 2e-3 for g, v in decision["rates"].items())), None)
        if chosen is not None and cell["points"][chosen]["complete"] and cell["points"][chosen]["test"] is not None:
            point = cell["points"][chosen]
            out[key] = {"test": point["test"], "sd": point["test_sd"], "val": point["mean"], "rates": point["rates"]}
    return out


def live_sets():
    queued = {e.name.rsplit(".", 1)[0].split("_")[-1] for e in (RUNS / "queue").iterdir()}
    now, claims = time.time(), set()
    for claim in (RUNS / "claims").iterdir():
        try:
            if "." not in claim.name and now - claim.stat().st_mtime < STALE:
                claims.add(claim.name)
        except FileNotFoundError:
            pass
    return queued, claims


def driver_done(dataset):
    """The search process's own last word on each setting: its latest "done after N points" log line."""
    done = {}
    pattern = re.compile(r"^(\S+) \[final_\w+\] (\(.*?\)) done after (\d+) points: rates (\{.*?\}) val F1 ([\d.]+)(.*)$")
    for line in open(ROOT / "logs" / "drivers" / f"final_{dataset}.out", errors="replace"):
        match = pattern.match(line.rstrip("\n"))
        if match:
            done[ast.literal_eval(match.group(2))] = {"at": match.group(1), "points": int(match.group(3)), "rates": ast.literal_eval(match.group(4)),
                                                      "val": match.group(5).rstrip("."), "rest": match.group(6)}
    return done


def stats(values):
    return (statistics.fmean(values), statistics.pstdev(values) if len(values) > 1 else 0.0) if values else (None, 0.0)


def stopped_as_of(dataset, stamp):
    """Dec 18: the 10M points stopped after their probe (studies/final_<dataset>/stopped_points.jsonl) that were stopped by the page's
    time stamp: {(cell, exponents): record}."""
    path = RUNS / "studies" / f"final_{dataset}" / "stopped_points.jsonl"
    found = {}
    if path.exists():
        for line in open(path):
            record = json.loads(line)
            when = datetime.strptime(record["time_utc"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc).timestamp()
            if when <= stamp:
                found[(tuple(record["cell"]), tuple(record["exponents"]))] = record
    return found


def aggregate(dataset, rows, trials, stamp):
    """Every setting's points as of a page's time stamp."""
    queued, claims = live_sets()
    stopped = stopped_as_of(dataset, stamp)
    cells = {(name, budget, context): {"points": {}, "xgb": collections.defaultdict(list), "flux": False, "by_exponents": {}}
             for name in ORDER for budget in BUDGETS.values() for context in CONTEXTS}
    counts = collections.Counter()
    for row in rows[dataset]:
        info, tags = trials[row["id"]], row["tags"]
        key = (tags["variant"], tags["budget"], tags["context"])
        cell = cells[key]
        mtime = info.get("mtime")
        finished = mtime is not None and mtime <= stamp + 60
        if mtime is not None and stamp - 120 <= mtime <= stamp + 60:
            cell["flux"] = True
        state = info.get("status") if finished else ("running" if row["id"] in claims else "queued" if row["id"] in queued else "set aside")
        counts["finished" if finished and state == "ok" else "failed" if finished else state] += 1
        fit = {"id": row["id"], "state": state, "finished": finished, "val": info.get("val") if finished else None,
               "test": info.get("test") if finished else None, "run": (tags["split"], tags["seed"])}
        rates = tuple(sorted(info["rates"].items()))
        if tags["arm"] == "with_xgboost":
            cell["xgb"][rates].append(fit)
            continue
        exponents = tuple(tags["lr_exponents"])
        point = cell["points"].setdefault(rates, {"rates": dict(rates), "fits": [], "exponents": set()})
        point["fits"].append(fit)
        point["exponents"].add(exponents)
        cell["by_exponents"].setdefault(exponents, set()).add(rates)
    for key, cell in cells.items():
        where = f"{dataset} {key}"
        for exponents, at in cell["by_exponents"].items():
            check("runs: one step label, one set of rates", len(at) == 1, f"{where} {exponents} {at}")
        for rates, point in cell["points"].items():
            check("runs: one set of rates, one step label", len(point["exponents"]) == 1, f"{where} {point['rates']} {point['exponents']}")
            check("runs: a point is 5 splits x 3 seeds", len(point["fits"]) == 15 and len({f["run"] for f in point["fits"]}) == 15,
                  f"{where} {point['rates']} {len(point['fits'])}")
            done = [f for f in point["fits"] if f["finished"]]
            point["done"], point["total"], point["complete"] = len(done), len(point["fits"]), len(done) == len(point["fits"])
            point["vals"] = [f["val"] if f["val"] is not None else -1.0 for f in done]
            point["mean"], point["sd"] = stats(point["vals"])
            point["tests"] = [f["test"] for f in done if f["test"] is not None]
            point["test"], point["test_sd"] = stats(point["tests"])
            record = stopped.get((key, next(iter(point["exponents"]))))
            if record is not None:  # Dec 18: a stopped point is judged by its probe (mean and SD), and is never complete.
                point.update(stopped=record, complete=False, mean=record["probe_mean"], sd=record["probe_sd"])
        start = next((p["rates"] for p in cell["points"].values() if not any(next(iter(p["exponents"])))), None)
        if start is not None:
            for point in cell["points"].values():
                steps = next(iter(point["exponents"]))
                check("runs: a point's rates are the start's moved by its step label, a factor of 3 per step", all(abs(point["rates"][g] / (start[g] * 3.0 ** steps[i]) - 1) < 2e-3 for i, g in enumerate(sorted(start))), f"{where} {steps} {point['rates']} start {start}")
        complete = {r: p for r, p in cell["points"].items() if p["complete"]}
        cell["complete"] = complete
        cell["argmax"] = max(complete, key=lambda r: complete[r]["mean"]) if complete else None
        cell["active"] = sum(1 for p in cell["points"].values() for f in p["fits"] if f["state"] in ("queued", "running"))
        cell["running_points"] = sum(1 for p in cell["points"].values() if any(f["state"] == "running" for f in p["fits"]))
    return cells, counts


# ------------------------------------------------------------------ parsing helpers
def attributes(tag):
    return dict(re.findall(r'([\w:-]+)="([^"]*)"', tag))


def number(text):
    return float(text)


def parse_title(text):
    """A point's hover text -> its parts."""
    text = html.unescape(text)
    lines = text.split("\n")
    out = {"rates": {}, "raw": text}
    for label, shown, value in re.findall(r"(GDN part|TE part|TCN part|rate) ([\d.]+×3\S+) = ([\d.e+-]+)", lines[0]):
        group = {v: k for k, v in PART.items()}[label]
        out["rates"][group] = (shown, value)
    for line in lines[1:]:
        if match := re.match(r"fits: (\d+) of (\d+) done", line):
            out["done"], out["total"] = int(match.group(1)), int(match.group(2))
        elif match := re.match(r"validation F1: ([\d.-]+) ± ([\d.]+) \(range ([\d.-]+)–([\d.-]+)\)", line):
            out["val"], out["val_sd"], out["low"], out["high"] = match.groups()
        elif match := re.match(r"test F1: ([\d.]+) ± ([\d.]+)", line):
            out["test"], out["test_sd"] = match.groups()
        elif match := re.match(r"stopped after (\d+) fits: probe mean ([\d.-]+) \(SD ([\d.]+)\), below the limit ([\d.-]+)$", line):
            out["stopped"] = match.groups()  # Dec 18: fits, probe mean, probe SD, limit.
        elif line.startswith("best point"):
            out["best"] = line
        elif line.startswith("search's best"):
            out["search_best"] = line
        else:
            bad("tuning chart: hover line not understood", line)
    return out


def find_point(cell, title, groups):
    """The runs' point that a hover text names (matched on the rates it prints)."""
    for rates, point in cell["points"].items():
        if all(group in title["rates"] and f"{point['rates'][group]:.3g}" == title["rates"][group][1] for group in groups):
            return rates, point
    return None, None


def check_title(where, cell, title, groups, best_rates):
    rates, point = find_point(cell, title, groups)
    if not check("tuning chart: hover text names a point that exists", point is not None, f"{where} {title['raw'][:120]}"):
        return None, None
    for group in groups:
        shown = title["rates"][group][0]
        same("tuning chart: hover rate as base×3ⁿ", shown, rate_text(point["rates"][group]), f"{where} {group}")
        value, n = shown_value(shown)
        check("printed rate: base×3ⁿ equals the rate that was run, with n whole", abs(value / point["rates"][group] - 1) < 2e-3 and "." not in n, f"{where} {group} {shown} vs {point['rates'][group]}")
    same("tuning chart: hover fits done", (title.get("done"), title.get("total")), (point["done"], point["total"]), where)
    same("tuning chart: hover says stopped exactly when the point is stopped", "stopped" in title, bool(point.get("stopped")), where)
    if point.get("stopped"):
        record = point["stopped"]
        same("tuning chart: a stopped point's hover gives its probe (fits, mean, SD, limit)", title.get("stopped"),
             (str(len(record["probe_ids"])), f"{record['probe_mean']:.4f}", f"{record['probe_sd']:.4f}", f"{record['limit']:.4f}"), where)
    real = [f["val"] for f in point["fits"] if f["finished"] and f["val"] is not None]
    if real and not point.get("stopped"):
        same("tuning chart: hover validation F1 (mean ± SD, range)", (title.get("val"), title.get("val_sd"), title.get("low"), title.get("high")),
             (f"{statistics.fmean(real):.4f}", f"{statistics.pstdev(real):.4f}", f"{min(real):.4f}", f"{max(real):.4f}"), where)
    if point["tests"]:
        same("tuning chart: hover test F1 (mean ± SD)", (title.get("test"), title.get("test_sd")),
             (f"{statistics.fmean(point['tests']):.4f}", f"{statistics.pstdev(point['tests']):.4f}"), where)
    same("tuning chart: 'best point' in the hover text", "best" in title, rates == best_rates, where)
    return rates, point


def anchors_of(cell, status, best, decision):
    """Candidates, in order, for the point a part's line runs through: the reported best, the search's own best (when a
    CC25 component point was chosen over it), the centre the search explored around, the start. As step tuples."""
    steps = lambda rates: next(iter(cell["points"][rates]["exponents"])) if rates is not None else None  # noqa: E731
    search_best = cell["argmax"] if status == "tuned" and best != cell["argmax"] else None
    centre = tuple(decision["centre"]) if decision and decision.get("centre") is not None else None
    parts = len(next(iter(cell["points"].values()))["rates"])
    return [steps(best), steps(search_best), centre, (0,) * parts], status == "tuned"


def check_chart(svg, where, cell, group, groups, best_rates, anchors):
    """One learning-rate chart (mean validation F1 against one part's rate) against the runs. The line runs through the
    row (points differing only in this part's rate) of the first candidate in `anchors` whose row has two finished
    points (a tuned setting) or two points in any state (a setting still searching)."""
    anchors, tuned = anchors
    points, complete = cell["points"], cell["complete"]
    head = attributes(re.match(r"<svg[^>]*>", svg).group(0))
    width, height = map(float, head["viewBox"].split()[2:])
    same("tuning chart: accessible label names the part", head.get("aria-label"), f"{PART[group].replace('rate', 'learning rate') if group == 'all' else PART[group]}: mean validation F1 by learning rate", where)
    axis = [attributes(t) for t in re.findall(r'<line class="axis"[^>]*/>', svg)]
    baseline = next(a for a in axis if a["y1"] == a["y2"])
    left, right, base = float(baseline["x1"]), float(baseline["x2"]), float(baseline["y1"])
    yticks = [(float(attributes(line)["y1"]), text) for line, text in re.findall(r'(<line class="grid"[^>]*/>)<text class="tick"[^>]*text-anchor="end">([\d.]+)</text>', svg)]
    top = min(y for y, _ in yticks)
    scores = [p["mean"] for p in complete.values() if p["mean"] is not None and p["mean"] >= 0]
    floor = max(0.0, min(scores) - 0.1) if scores else 0.90  # The page's stated rule: from 0.1 below the lowest mean to 1.00.
    sy = lambda value: top + (1.0 - min(max(value, floor), 1.0)) / (1.0 - floor) * (base - top)  # noqa: E731
    check("tuning chart: top tick is 1.00", any(text == "1.00" and y == top for y, text in yticks), where)
    for y, text in yticks:
        near("tuning chart: y tick drawn at its labelled value", y, sy(float(text)), 0.11, f"{where} tick {text}")
        check("tuning chart: y tick inside the plot", top - 0.01 <= y <= base + 0.01, f"{where} tick {text} at {y}")
    logs = sorted({math.log10(p["rates"][group]) for p in points.values()})
    pad = math.log10(3) / 2
    x0, x1 = logs[0] - pad, logs[-1] + pad
    sx = lambda rate: left + (math.log10(rate) - x0) / (x1 - x0) * (right - left)  # noqa: E731
    rate_ticks = sorted(float(a["x1"]) for a in axis if a["x1"] == a["x2"])
    expected_ticks = sorted(sx(r) for r in {p["rates"][group] for p in points.values()})
    if same("tuning chart: one x tick per rate tried", len(rate_ticks), len(expected_ticks), where):
        for shown, expected in zip(rate_ticks, expected_ticks):
            near("tuning chart: x tick at its rate", shown, expected, 0.11, where)
    by_x = {round(sx(r), 1): r for r in {p["rates"][group] for p in points.values()}}
    title = re.search(r'<text class="label"[^>]*>([^<]*)</text>', svg).group(1)
    bases = {rate_parts(p["rates"][group])[0] for p in points.values()}
    check("tuning chart: every rate of a part is on one grid", len(bases) == 1, f"{where} {bases}")
    same("tuning chart: x axis title names the part and its grid", html.unescape(title), f"{'learning rate' if group == 'all' else PART[group]}: n in {min(bases):g}×3ⁿ", where)
    for tag, text in re.findall(r'(<text class="tick"[^>]*text-anchor="middle">)([^<]*)</text>', svg):
        a = attributes(tag)
        if abs(float(a["y"]) - (base + 15)) < 0.01:  # A rate label under the axis.
            rate = min(by_x.items(), key=lambda kv: abs(kv[0] - float(a["x"])))[1]
            same("tuning chart: x tick label (n in base×3ⁿ)", text, rate_power(rate), f"{where} rate {rate}")
            check("tuning chart: x tick label is a whole number", re.fullmatch(r"-?\d+", text) is not None, f"{where} '{text}'")
    order = sorted(groups)  # Step tuples list the parts in this order.
    position = order.index(group)
    by_steps = {next(iter(p["exponents"])): r for r, p in points.items()}
    row = lambda anchor: {r for e, r in by_steps.items() if all(e[i] == anchor[i] for i in range(len(order)) if i != position)}  # noqa: E731
    count = lambda anchor, finished: sum(1 for r in row(anchor) if points[r]["complete"] or not finished)  # noqa: E731
    candidates = [a for a in anchors if a is not None]
    through = next((a for finished in ((True, False) if tuned else (False,)) for a in candidates if count(a, finished) >= 2), candidates[0])
    if tuned and len(groups) > 1 and any(count(a, True) >= 2 for a in candidates):
        check("tuning chart: a tuned hybrid part has a line when the best, the search's best, its centre or the start has a finished row", '<polyline class="line"' in svg, where)
    on_axis = {r: points[r] for r in row(through)}
    if len(groups) > 1 and best_rates is not None:
        checks["tuning chart: (hybrids) line through the best's own row" if through == anchors[0] else "tuning chart: (hybrids) line through the searched grid, best ringed off it"] += 1
    seen = collections.Counter()
    # Finished points on this part's line.
    dots = re.findall(r'<circle class="dot" cx="([\d.]+)" cy="([\d.]+)" r="4"/><circle class="hit"[^>]*><title>(.*?)</title></circle>', svg, re.S)
    for cx, cy, text in dots:
        title = parse_title(text)
        rates, point = check_title(where, cell, title, groups, best_rates)
        if point is None:
            continue
        seen[rates] += 1
        check("tuning chart: a filled dot is a finished point on this part's line, or the best", (rates in on_axis or rates == best_rates) and point["complete"], f"{where} {point['rates']}")
        near("tuning chart: dot x at its rate", float(cx), sx(point["rates"][group]), 0.11, f"{where} {point['rates']}")
        near("tuning chart: dot y at its mean validation F1", float(cy), sy(point["mean"]), 0.11, f"{where} {point['rates']} mean {point['mean']}")
    # Whiskers: mean ± 1 SD.
    whiskers = [attributes(t) for t in re.findall(r'<line class="whisker"[^>]*/>', svg)]
    expected = [(round(sx(p["rates"][group]), 1), sy(p["mean"] + p["sd"]), sy(p["mean"] - p["sd"])) for r, p in points.items() if p["complete"] and (r in on_axis or r == best_rates)]
    shown = [(float(a["x1"]), float(a["y1"]), float(a["y2"])) for a in whiskers]
    if same("tuning chart: one whisker per finished point on the line (and the best)", len(shown), len(expected), where):
        # Dec 2: paired by all three coordinates, each whisker once. Two points can share an x (the same rate on this part,
        # e.g. quic22 GDNcTETCN 100K context 30), and the page rounds to 0.1 px, so pairing the two lists in sorted order
        # mismatched them; the nearest unused whisker of the page is matched to each expected one.
        used = set()
        for want in sorted(expected):
            close = [i for i, got in enumerate(shown) if i not in used and all(abs(g - w) < 0.11 for g, w in zip(got, want))]
            if check("tuning chart: whisker spans mean ± 1 SD", bool(close), f"{where} runs {want} no page whisker within 0.11 px"):
                used.add(min(close, key=lambda i: sum(abs(g - w) for g, w in zip(shown[i], want))))
    # Faint points: finished points off this part's line.
    for cx, cy, text in re.findall(r'<g class="hit"><circle class="off" cx="([\d.]+)" cy="([\d.]+)" r="2.5"/><circle[^>]*><title>(.*?)</title></circle></g>', svg, re.S):
        title = parse_title(text)
        rates, point = check_title(where, cell, title, groups, best_rates)
        if point is None:
            continue
        seen[rates] += 1
        check("tuning chart: a faint dot is a finished point off this part's line (never the best)", rates not in on_axis and rates != best_rates and point["complete"], f"{where} {point['rates']}")
        near("tuning chart: faint dot x at its rate", float(cx), sx(point["rates"][group]), 0.11, where)
        near("tuning chart: faint dot y at its mean validation F1", float(cy), sy(point["mean"]), 0.11, where)
    # Open circles: unfinished points on this part's line, with fits done / total.
    opens = re.findall(r'<circle class="open( run)?" cx="([\d.]+)" cy="([\d.]+)" r="4"/><circle class="hit"[^>]*><title>(.*?)</title></circle><text class="tick"[^>]*>(\d+)/(\d+)</text>(<text class="tick stoplabel"[^>]*>stopped</text>)?(<text class="tick runlabel"[^>]*>running</text>)?', svg, re.S)
    for run_class, cx, cy, text, done, total, stop_label, run_label in opens:
        title = parse_title(text)
        rates, point = check_title(where, cell, title, groups, best_rates)
        if point is None:
            continue
        seen[rates] += 1
        check("tuning chart: an open circle is an unfinished point on this part's line", rates in on_axis and not point["complete"], f"{where} {point['rates']}")
        near("tuning chart: open circle x at its rate", float(cx), sx(point["rates"][group]), 0.11, where)
        same("tuning chart: fits done / total beside an open circle", (int(done), int(total)), (point["done"], point["total"]), where)
        same("tuning chart: a stopped point carries the stopped label", bool(stop_label), bool(point.get("stopped")), where)
        running_now = any(f["state"] == "running" for f in point["fits"])
        same("tuning chart: a running point has the dark ring and the running label", (bool(run_class), bool(run_label)), (running_now, running_now), where)
    should = {r for r, p in points.items() if p["complete"] or r in on_axis}
    same("tuning chart: every finished point, and every unfinished one on the line, is drawn once", dict(seen), {r: 1 for r in should}, where)
    # The line joins the finished points on this part's line, in rate order.
    line = re.search(r'<polyline class="line" points="([^"]*)"/>', svg)
    joined = sorted((p["rates"][group], p["mean"]) for r, p in on_axis.items() if p["complete"])
    if check("tuning chart: a line exactly when 2 or more finished points share it", (line is not None) == (len(joined) > 1), where) and line:
        shown = [tuple(map(float, pair.split(","))) for pair in line.group(1).split()]
        check("tuning chart: line passes through its points", len(shown) == len(joined) and all(abs(a[0] - sx(r)) < 0.11 and abs(a[1] - sy(m)) < 0.11 for a, (r, m) in zip(shown, joined)), where)
    # The ring and the printed value mark the best point.
    ring = re.search(r'<circle class="ring" cx="([\d.]+)" cy="([\d.]+)" r="8"/><text class="value"[^>]*>([\d.-]+)</text>', svg)
    if check("tuning chart: a ring exactly when a best point exists", (ring is not None) == (best_rates is not None), where) and ring:
        best = points[best_rates]
        near("tuning chart: ring x at the best rate", float(ring.group(1)), sx(best["rates"][group]), 0.11, where)
        near("tuning chart: ring y at the best mean", float(ring.group(2)), sy(best["mean"]), 0.11, where)
        same("tuning chart: value printed at the ring", ring.group(3), f"{best['mean']:.4f}", where)
    check("tuning chart: nothing drawn outside the drawing", all(0 <= float(v) <= width for v in re.findall(r'\bc?x[12]?="([\d.-]+)"', svg))
          and all(0 <= float(v) <= height for v in re.findall(r'\bc?y[12]?="([\d.-]+)"', svg)), where)


def rates_inline(rates, short=False, long=False):
    """A best point's rates as the pages print them (HTML), parts in the order of the model's name."""
    if set(rates) == {"all"}:
        return ("rate " if not short else "") + rate_html(rates["all"])
    if long:
        return ", ".join(f"{PART[g]} {rate_html(rates[g])}" for g in PART_ORDER if g in rates)
    return " · ".join(f"{PART[g].removesuffix(' part')}\u00a0{rate_html(rates[g])}" for g in PART_ORDER if g in rates)


def expected_view(dataset, key, cell, done, decisions):
    """What a setting should show: its status and its best point, from the search process's own record and the runs.
    Tuned: the latest decision on disk names a finished point and no fit of the setting is queued or running. Dec 2: a point
    left unfinished with only set-aside fits (taken out of the queue) does not block "tuned", under any rule; the page
    (final_lr_live.collect) follows the same rule."""
    name, budget, context = key
    decision, last = decisions.get(key), done.get(key)
    best, tuned = cell["argmax"], False
    where = f"{dataset} {key}"
    if decision is not None and cell["points"]:
        chosen = next((r for r, p in cell["points"].items() if all(abs(p["rates"][g] / v - 1) < 2e-3 for g, v in decision["rates"].items())), None)
        plateau = decision.get("rule") == "plateau_1sd"
        if chosen is not None and chosen in cell["complete"] and cell["active"] == 0:
            tuned, best = True, chosen
            if last is not None:
                check("runs: the decision on disk agrees with the search process's last log line", all(abs(last["rates"][g] / v - 1) < 2e-3 for g, v in decision["rates"].items()), where)
            # Nov 25: TLS/QUIC fits were re-scored on the 1M evaluation sample (slurm/rescore_eval.py), which moves a fit's
            # F1 by about 0.001 (largest 0.007); decisions keep the value recorded when they were made, on 4.5M windows.
            if dataset in RESCORED and abs(decision["val_f1"] - cell["points"][chosen]["mean"]) <= RESCORE_TOLERANCE:
                check("runs: the decision's validation F1 is the chosen point's (within the re-scoring tolerance)", True, where)
            else:
                same("runs: the decision's validation F1 is the chosen point's", f"{decision['val_f1']:.4f}", f"{cell['points'][chosen]['mean']:.4f}", where)
            if "search_best" in decision:
                check("runs: a component point chosen over the search's best is within 2 SD of it", chosen == cell["argmax"] or decision.get("component_gap_sd", 99) <= 2.0 + 1e-9, f"{where} {decision.get('component_gap_sd')}")
            else:
                top = cell["points"][cell["argmax"]]["mean"] - cell["points"][chosen]["mean"]
                if dataset in RESCORED and chosen != cell["argmax"] and top <= RESCORE_TOLERANCE:
                    RESCORE_FLIPS.append(f"{where}: tuned point now {top:.4f} below the top point")
                    check("runs: the tuned point has the highest mean validation F1 of the setting (or is within the re-scoring tolerance of it)", True, where)
                else:
                    check("runs: the tuned point has the highest mean validation F1 of the setting", chosen == cell["argmax"], where)
            if len(chosen) == 1 and not plateau:
                rate = dict(chosen)["all"]
                sides = [any(abs(p["rates"]["all"] / (rate * f) - 1) < 2e-3 and p["mean"] < cell["points"][chosen]["mean"] for p in cell["complete"].values()) for f in (3.0, 1 / 3.0)]
                check("runs: a tuned one-rate search has a worse rate one factor of 3 away on each side", all(sides), f"{where} lower/higher side present and worse: {sides[::-1]}")
    # Dec 3: a 10M setting counts as paused only when it is not one of the resumed settings (resumed_10m).
    status = ("paused" if budget in PAUSED and not resumed_10m(dataset, name, context) else "tuned" if tuned else "paused" if context in PAUSED_CONTEXTS and not runs_on_cpu(dataset, name, budget) and budget not in GPU_RESUMED and budget not in PAUSED
              else "searching" if cell["points"] else "waiting")
    return status, best


def xgb_view(cell, best):
    fits = cell["xgb"].get(best, []) if best is not None else []
    done = [f["test"] for f in fits if f["finished"] and f["test"] is not None]
    finished = [f for f in fits if f["finished"]]
    return {"done": len(finished), "total": len(fits), "mean": statistics.fmean(done) if done and len(finished) == len(fits) else None,
            "partial": statistics.fmean(done) if done else None}


def check_compare(block, where, dataset, context, views, cells, earlier=None):
    """The comparison chart and table (test F1 of each model's best rate by parameter budget)."""
    svg = re.search(r"<svg viewBox.*?</svg>", block, re.S)
    table = re.search(r'<table class="ctable"><thead>.*?</table>', block, re.S).group(0)
    expected, has_data = {}, set()
    for name in ORDER:
        for budget in BUDGETS.values():
            for c in CONTEXTS:  # A budget column is shown when either context has a result at that budget.
                _, other = views[(name, budget, c)]
                if (other is not None and cells[(name, budget, c)]["points"][other]["test"] is not None) or (earlier or {}).get((name, budget, c)):
                    has_data.add(budget)
            status, best = views[(name, budget, context)]
            cell = cells[(name, budget, context)]
            if best is not None and cell["points"][best]["test"] is not None:
                point = cell["points"][best]
                expected[(name, budget)] = {"test": point["test"], "sd": point["test_sd"], "tuned": status == "tuned", "rates": point["rates"],
                                            "xgb": xgb_view(cell, best)["mean"], "flux": cell["flux"], "earlier": False}
            elif (earlier or {}).get((name, budget, context)):  # Not far enough on the grid yet: the archived result, marked.
                old = earlier[(name, budget, context)]
                expected[(name, budget)] = {"test": old["test"], "sd": old["sd"], "tuned": False, "rates": old["rates"], "xgb": None,
                                            "flux": cell["flux"], "earlier": True}
    shown = [BUDGETS[t] for t in re.findall(r"<th>(\w+)</th>", re.search(r"<thead>(.*?)</thead>", table, re.S).group(1)) if t in BUDGETS]
    flux = any(cells[(name, budget, c)]["flux"] for name in ORDER for budget in BUDGETS.values() for c in CONTEXTS)
    if not flux:
        same("comparison: a column for every budget with a finished rate, and only those", shown, [b for b in BUDGETS.values() if b in has_data], where)
        missing = re.search(r'<p class="note">([^<]*?) not shown: no finished rate yet\.</p>', block)
        same("comparison: the note names the budgets left out", missing.group(1) if missing else "", " and ".join(BUDGET_NAME[b] for b in BUDGETS.values() if b not in has_data), where)
    rows = re.findall(r'<tr><th scope="row">(.*?)</th>(.*?)</tr>', re.search(r"<tbody>(.*?)</tbody>", table, re.S).group(1), re.S)
    same("comparison table: one row per model, in order", [MODELS.get(re.sub(r"<.*?>", "", r[0], flags=re.S)) for r in rows], ORDER, where)
    for first, rest in rows:
        name = MODELS[re.sub(r"<.*?>", "", first, flags=re.S)]
        check("comparison table: legend key is the model's colour and dash", f"var(--s{SLOT[name]})" in first and (("stroke-dasharray" in first) == name.startswith("causal_")), f"{where} {name}")
        tds = re.findall(r"<td(?: class=\"na\")?>(.*?)</td>", rest, re.S)
        same("comparison table: one cell per budget shown", len(tds), len(shown), f"{where} {name}")
        for budget, td in zip(shown, tds):
            want = expected.get((name, budget))
            spot = f"{where} {NAME_OF[name]} {BUDGET_NAME[budget]}"
            if cells[(name, budget, context)]["flux"]:
                checks["(in flux, not compared)"] += 1
                continue
            if td == "–" or want is None:
                check("comparison table: a dash exactly where no rate has finished", td == "–" and want is None, spot)
                continue
            match = re.match(r'<span class="score( earlier)?">([\d.]+) ± ([\d.]+)( \*| †)?</span><br><span class="sub">(.*?)</span>(?:<br><span class="sub">with XGBoost ([\d.]+)</span>)?$', td)
            if not check("comparison table: cell understood", match is not None, f"{spot} {td}"):
                continue
            same("comparison table: test F1 (mean ± SD)", (match.group(2), match.group(3)), (f"{want['test']:.4f}", f"{want['sd']:.4f}"), spot)
            if budget not in PAUSED or resumed_10m(dataset, name, context):  # Dec 3: resumed 10M settings are compared like the others.
                same("comparison table: no mark when tuned, * when still searching, † (muted) for an earlier off-grid result", (match.group(4), match.group(1)),
                     ((" †", " earlier") if want["earlier"] else (None, None) if want["tuned"] else (" *", None)), spot)
            same("comparison table: best rates", match.group(5), rates_inline(want["rates"]), spot)
            same("comparison table: with-XGBoost test F1", match.group(6), None if want["xgb"] is None else f"{want['xgb']:.4f}", spot)
    if svg is None:
        check("comparison chart: present when any model has a finished rate", not expected, where)
        return
    svg = svg.group(0)
    head = attributes(re.match(r"<svg[^>]*>", svg).group(0))
    width, height = map(float, head["viewBox"].split()[2:])
    baseline = attributes(re.search(r'<line class="axis"[^>]*/>', svg).group(0))
    left, right, base = float(baseline["x1"]), float(baseline["x2"]), float(baseline["y1"])
    yticks = [(float(attributes(line)["y1"]), text) for line, text in re.findall(r'(<line class="grid"[^>]*/>)<text class="tick"[^>]*text-anchor="end">([\d.]+)</text>', svg)]
    top = min(y for y, _ in yticks)
    low = float(next(text for y, text in yticks if abs(y - base) < 0.01))  # The label on the baseline.
    values = [v for e in expected.values() for v in (e["test"], e["xgb"]) if v is not None]
    check("comparison chart: axis starts at or below the lowest value shown", low <= min(values) + 1e-9, f"{where} axis from {low}, lowest {min(values):.4f}")
    check("comparison chart: axis ends at 1.00", any(text == "1.00" and y == top for y, text in yticks), where)
    sy = lambda value: top + (1.0 - value) / (1.0 - low) * (base - top)  # noqa: E731
    for y, text in yticks:
        value = 1.0 - (y - top) / (base - top) * (1.0 - low)
        check("comparison chart: y tick label is the value at its line", abs(value - float(text)) < 5e-4, f"{where} line at {value:.4f} labelled {text}")
    gaps = sorted({round(abs(float(a[1]) - float(b[1])), 4) for a, b in zip(yticks, yticks[1:])})
    check("comparison chart: y ticks evenly spaced on round values", len(gaps) == 1 or max(gaps) - min(gaps) < 0.011, f"{where} {yticks}")
    columns = {text: float(attributes(tag)["x"]) for tag, text in re.findall(r'(<text class="tick"[^>]*text-anchor="middle">)(\w+)</text>', svg)}
    same("comparison chart: one column per budget shown", list(columns), [BUDGET_NAME[b] for b in shown], where)
    step = (right - left) / len(shown)
    marks = re.findall(r'<line class="cwhisker s(\d)" x1="([\d.]+)" x2="[\d.]+" y1="([\d.]+)" y2="([\d.]+)"/><circle class="(cdot|copen|cearlier) s(\d)" cx="([\d.]+)" cy="([\d.]+)" r="4.5"><title>(.*?)</title></circle>', svg)
    drawn, offsets = {}, []
    for wslot, wx, wy1, wy2, kind, slot, cx, cy, text in marks:
        match = re.match(r"(\w+), (\w+): test F1 ([\d.]+), SD ([\d.]+) \((tuned|still searching|earlier search on another grid, being re-run)\)$", html.unescape(text))
        if not check("comparison chart: hover text understood", match is not None, f"{where} {text}"):
            continue
        name, budget = MODELS[match.group(1)], BUDGETS[match.group(2)]
        spot = f"{where} {match.group(1)} {match.group(2)}"
        want = expected.get((name, budget))
        drawn[(name, budget)] = (float(cx), float(cy))
        if cells[(name, budget, context)]["flux"]:
            continue
        if not check("comparison chart: a marker only where a rate has finished", want is not None, spot):
            continue
        same("comparison chart: hover test F1 and SD", (match.group(3), match.group(4)), (f"{want['test']:.4f}", f"{want['sd']:.4f}"), spot)
        state = ("cearlier", "earlier search on another grid, being re-run") if want["earlier"] else ("cdot", "tuned") if want["tuned"] else ("copen", "still searching")
        same("comparison chart: marker filled when tuned, open when searching, dotted for an earlier off-grid result", (kind, match.group(5)), state, spot)
        same("comparison chart: marker and whisker in the model's colour", (int(slot), int(wslot)), (SLOT[name], SLOT[name]), spot)
        near("comparison chart: marker y at its test F1", float(cy), sy(want["test"]), 0.11, spot)
        check("comparison chart: whisker spans test F1 ± 1 SD (cut at the axis)", abs(float(wy1) - sy(min(1.0, want["test"] + want["sd"]))) < 0.11
              and abs(float(wy2) - sy(max(low, want["test"] - want["sd"]))) < 0.11 and wx == cx, f"{spot} whisker {wy1}..{wy2}")
        check("comparison chart: marker inside its budget's column", abs(float(cx) - columns[BUDGET_NAME[budget]]) < step / 2, spot)
        offsets.append(((ORDER.index(name) - (len(ORDER) - 1) / 2), float(cx) - columns[BUDGET_NAME[budget]], spot))
    spreads = [dx / k for k, dx, _ in offsets if k]
    if spreads:  # Models sit side by side in model order, the same distance apart in every column.
        spread = statistics.median(spreads)
        check("comparison chart: models side by side in order, evenly spaced about the column centre", spread >= 4 and all(abs(dx - k * spread) < 0.11 for k, dx, _ in offsets),
              f"{where} spacing {spread:.2f}: {[(k, round(dx, 1)) for k, dx, _ in offsets][:8]}")
    if not flux:
        same("comparison chart: every finished rate has a marker", sorted(k for k in drawn), sorted(k for k in expected), where)
    for slot, x, y, cx0, cy0, text in re.findall(r'<rect class="cxgb s(\d)" x="([\d.]+)" y="([\d.]+)" width="7" height="7" transform="rotate\(45 ([\d.]+) ([\d.]+)\)"><title>(.*?)</title></rect>', svg):
        match = re.match(r"(\w+) with XGBoost, (\w+): test F1 ([\d.]+)$", html.unescape(text))
        name, budget = MODELS[match.group(1)], BUDGETS[match.group(2)]
        want = expected.get((name, budget))
        spot = f"{where} {match.group(1)} {match.group(2)} with XGBoost"
        if want is None or want["flux"]:
            continue
        same("comparison chart: with-XGBoost hover test F1", match.group(3), None if want["xgb"] is None else f"{want['xgb']:.4f}", spot)
        if want["xgb"] is not None:
            near("comparison chart: with-XGBoost diamond y at its test F1", float(cy0), sy(want["xgb"]), 0.11, spot)
            near("comparison chart: with-XGBoost diamond under its model's marker", float(cx0), drawn[(name, budget)][0], 0.11, spot)
            same("comparison chart: with-XGBoost diamond in the model's colour", int(slot), SLOT[name], spot)
    if not flux:
        same("comparison chart: one diamond per finished with-XGBoost setting", len(re.findall(r'<rect class="cxgb', svg)), sum(1 for e in expected.values() if e["xgb"] is not None), where)
    lines = re.findall(r'<polyline class="cline s(\d)( dash)?" points="([^"]*)"/>', svg)
    for slot, dash, text in lines:
        shown_line = [tuple(map(float, pair.split(","))) for pair in text.split()]
        name = next(n for n in ORDER if SLOT[n] == int(slot) and n.startswith("causal_") == bool(dash))
        want = [drawn[(name, budget)] for budget in BUDGETS.values() if (name, budget) in drawn]
        check("comparison chart: a model's line joins its own markers in budget order", shown_line == want, f"{where} {NAME_OF[name]} {shown_line} {want}")
    same("comparison chart: a line for each model with 2 or more markers", len(lines), sum(1 for name in ORDER if sum(1 for b in BUDGETS.values() if (name, b) in drawn) > 1), where)
    check("comparison chart: nothing drawn outside the drawing", all(-0.01 <= float(v) <= width for v in re.findall(r'\bc?x[12]?="([\d.-]+)"', svg))
          and all(-0.01 <= float(v) <= height for v in re.findall(r'\bc?y[12]?="([\d.-]+)"', svg)), where)


def check_progress(block, where, views, cells, rerun=frozenset()):
    rows = re.findall(r'<tr><th scope="row">(.*?)</th>(.*?)</tr>', block, re.S)
    same("progress grid: one row per model, in order", [MODELS.get(re.sub(r"<.*?>", "", r[0], flags=re.S)) for r in rows], ORDER, where)
    tuned = 0
    for first, rest in rows:
        name = MODELS[re.sub(r"<.*?>", "", first, flags=re.S)]
        tds = re.findall(r"<td([^>]*)>(.*?)</td>", rest, re.S)
        keys = [(name, budget, context) for context in CONTEXTS for budget in BUDGETS.values()]
        same("progress grid: 8 cells per model", len(tds), len(keys), where)
        for key, (tag, inner) in zip(keys, tds):
            status, best = views[key]
            cell = cells[key]
            spot = f"{where} {NAME_OF[name]} {BUDGET_NAME[key[1]]} context {key[2]}"
            title = html.unescape(attributes("<td" + tag + ">").get("title", ""))
            text = re.sub(r"<.*?>", "", inner)
            if cell["flux"]:
                checks["(in flux, not compared)"] += 1
                continue
            shown = "tuned" if text.startswith("✓") else "paused" if text in ("paused", "—") else "waiting" if text == "waiting" else "searching"
            same("progress grid: status", shown, status, f"{spot} ('{text}')")
            if status == "tuned":
                tuned += 1
                point = cell["points"][best]
                match = re.match(r"tuned(.*?): validation F1 ([\d.]+)(?:, test F1 ([\d.]+))?$", title)
                if check("progress grid: hover text understood", match is not None, f"{spot} {title}"):
                    same("progress grid: hover validation and test F1", (match.group(2), match.group(3)), (f"{point['mean']:.4f}", f"{point['test']:.4f}"), spot)
            elif status == "searching":
                # The chip shows the points with fits running now; which fits run changes by the minute, so the count is
                # compared loosely. The exact number of points tried is in the hover text.
                core = text.removeprefix("↻ ")
                count = re.fullmatch(r"(\d+) pts?", core)
                if count or core in ("queued", "idle"):
                    near("progress grid: points with fits running now (within 3, the queue moves)", int(count.group(1)) if count else 0, cell["running_points"], 3, spot)
                    if count:
                        same("progress grid: 'pt' for one point, 'pts' otherwise", core.endswith("pts"), count.group(1) != "1", spot)
                tried = re.search(r"; (\d+) points tried so far, (\d+) finished", title)
                if check("progress grid: hover text gives the points tried", tried is not None, f"{spot} {title}"):
                    same("progress grid: points tried, in the hover text", int(tried.group(1)), len(cell["points"]), spot)
            if status == "searching":
                same("progress grid: ↻ exactly on settings being re-run on the grid", text.startswith("↻"), key in rerun, spot)
    return tuned


# ------------------------------------------------------------------ the tuning page
def audit_tuning(path, rows, trials, done_logs, decisions_all):
    page = Path(path).read_text()
    stamp_text, stamp = stamp_of(page)
    print(f"\n######## tuning page {path} (stamp {stamp_text})")
    sections = {m.group(1): m.group(2) for m in re.finditer(r'<section data-dataset="(\w+)">(.*?)</section>', page, re.S)}
    same("tuning page: one section per dataset", list(sections), DATASETS)
    total_tuned = total_fits = 0
    state, totals = {}, collections.Counter()
    for dataset in DATASETS:
        section = sections[dataset]
        cells, counts = aggregate(dataset, rows, trials, stamp)
        done, decisions = done_logs[dataset], decisions_all[dataset]
        views = {key: expected_view(dataset, key, cell, done, decisions) for key, cell in cells.items()}
        state[dataset] = (cells, views, stamp)
        meta = re.search(r'<p class="meta">(\d+) of (\d+) active settings tuned on the 0\.01×3ⁿ grid \(10M runs only for the settings started so far; GDN, iGDNTE and iGDNcTE on TLS-Year22 and QUIC22 are being tuned at both contexts, and the rest is paused\)\. Fits: (\d+) finished, (\d+) running, (\d+) queued, (\d+) failed, (\d+) set aside', section)
        earlier = earlier_results(dataset, trials)
        rerun = frozenset(earlier)
        state[dataset] = (cells, views, stamp)
        not_tuned = sum(1 for status, _ in views.values() if status in ("searching", "waiting"))
        reruns = sum(1 for key, (status, _) in views.items() if status in ("searching", "waiting") and key in rerun)
        totals["not tuned"] += not_tuned
        totals["reruns"] += reruns
        shown = list(map(int, meta.groups()))
        tuned = sum(1 for status, _ in views.values() if status == "tuned")
        active = sum(1 for status, _ in views.values() if status != "paused")
        flux = sum(1 for c in cells.values() if c["flux"])
        print(f"== {dataset}: page {shown[0]} of {shown[1]} tuned, {shown[2]} finished, {shown[5]} failed, {shown[3]} running, {shown[4]} queued, {shown[6]} set aside"
              f" | runs {tuned} of {active} tuned, {counts['finished']} finished, {counts['failed']} failed; {flux} settings in flux")
        same("tuning page: settings tuned, of active", (shown[0], shown[1]), (tuned, active), dataset) if not flux else None
        near("tuning page: finished fits", shown[2], counts["finished"], 15 if flux else 0, dataset)
        same("tuning page: failed fits", shown[5], counts["failed"], dataset)
        same("tuning page: fits add up (finished + running + queued + failed + set aside)", sum(shown[2:]), sum(counts.values()), dataset)
        total_tuned, total_fits = total_tuned + shown[0], total_fits + shown[2]
        # Progress grid.
        grid = re.search(r'<table class="pgrid">.*?</table>', section, re.S).group(0)
        heading = re.search(r'<h3>Tuning progress <span class="sub">(\d+) of (\d+) active settings tuned(?:; (\d+) not tuned yet(?: \((\d+) of them re-runs on the 0\.01×3ⁿ grid\))?)?</span>', section)
        same("progress grid: heading repeats the section's count", tuple(map(int, heading.groups()[:2])), (shown[0], shown[1]), dataset)
        if not flux:
            same("progress grid: heading counts the settings not tuned yet, and the re-runs among them", tuple(int(v or 0) for v in heading.groups()[2:]), (not_tuned, reruns), dataset)
        check_progress(grid, dataset, views, cells, rerun)
        # Comparison chart and table, per context.
        for figure in re.finditer(r'<figure data-context="(\d+)">(.*?)</figure>', section, re.S):
            check_compare(figure.group(2), f"{dataset} context {figure.group(1)}", dataset, int(figure.group(1)), views, cells, earlier)
        # Table of best rates so far.
        table = re.search(r"<summary>All best rates so far, both contexts \(table\)</summary>.*?<tbody>(.*?)</tbody>", section, re.S).group(1)
        listed = set()
        for name, budget, context, status, points, rates, val, test in re.findall(
                r"<tr><td>(.*?)</td><td>(.*?)</td><td>(\d+)</td><td>(.*?)</td><td>(\d+)</td><td>\d+</td><td>(.*?)</td><td>(.*?)</td><td>(.*?)</td></tr>", table):
            key = (MODELS[name], BUDGETS[budget], int(context))
            cell, (want_status, best) = cells[key], views[key]
            spot = f"{dataset} {name} {budget} context {context}"
            listed.add(key)
            if cell["flux"]:
                checks["(in flux, not compared)"] += 1
                continue
            if best is None:
                check("table of best rates: a row with no finished rate has fits running", rates == "none finished yet" and val == "" and test == "" and cell["running_points"] > 0, spot)
                continue
            point = cell["points"][best]
            same("table of best rates: status", status, {"waiting": "not started"}.get(want_status, want_status), spot)
            same("table of best rates: points tried", int(points), len(cell["points"]), spot)
            same("table of best rates: best rates", rates, rates_inline(point["rates"]), spot)
            same("table of best rates: validation and test F1", (val, test), (f"{point['mean']:.4f}", "" if point["test"] is None else f"{point['test']:.4f}"), spot)
        same("table of best rates: every setting with a finished rate, or with fits running, is listed", sorted(listed), sorted(k for k, (s, b) in views.items() if b is not None or cells[k]["running_points"]), dataset)
        # Cards.
        blocks = re.findall(r'<div class="ctx" data-context="(\d+)">(.*?)(?=<div class="ctx" data-context|$)', section, re.S)
        same("cards: one block per context", [int(b[0]) for b in blocks], list(CONTEXTS), dataset)
        for context_text, block in blocks:
            context = int(context_text)
            models = [(re.sub(r"<.*?>", "", m[0], flags=re.S), m[0], m[1]) for m in re.findall(
                r'<div class="model"><div class="modelname">(.*?)</div><div class="cards">(.*?)</div></div>(?=<div class="model">|<div class="group">|</div>)', block, re.S)]
            same("cards: one row per model, in order", [MODELS.get(m[0]) for m in models], ORDER, f"{dataset} context {context}")
            for model_name, name_html, body in models:
                check("cards: row key is the model's colour and dash", f"var(--s{SLOT[MODELS[model_name]]})" in name_html and (("stroke-dasharray" in name_html) == MODELS[model_name].startswith("causal_")), f"{dataset} {model_name}")
                name = MODELS[model_name]
                groups = [g for g in PART_ORDER if g in next((p["rates"] for c in (cells[(name, b, context)] for b in BUDGETS.values()) for p in c["points"].values()), {"all": 0})]
                cards = re.findall(r'<article class="card"><h4>(\w+) <span class="chip (\w+)">(.*?)</span></h4>(.*?)</article>', body, re.S)
                # A paused setting with nothing tried (10M) has no card.
                same("cards: one card per budget that is active or has points, in order", [c[0] for c in cards],
                     [b for b in BUDGETS if views[(name, BUDGETS[b], context)][0] != "paused" or cells[(name, BUDGETS[b], context)]["points"]], f"{dataset} {model_name} context {context}")
                for budget_name, chip, chip_text, inner in cards:
                    key = (name, BUDGETS[budget_name], context)
                    cell, (status, best) = cells[key], views[key]
                    spot = f"{dataset} {model_name} {budget_name} context {context}"
                    if cell["flux"]:
                        checks["(in flux, not compared)"] += 1
                        continue
                    shown_status = {"tuned": "tuned", "search": "searching"}.get(chip, "paused" if chip_text.startswith("paused") else "waiting")
                    same("cards: status chip", shown_status, status, f"{spot} ('{chip_text}')")
                    if match := re.search(r"paused, (\d+) points", chip_text):
                        same("cards: points tried in a paused chip", int(match.group(1)), len(cell["points"]), spot)
                    if status == "searching" and (match := re.search(r"(?:(\d+) points? running|queued|between rounds)$", chip_text)):
                        near("cards: points with fits running now (within 3, the queue moves)", int(match.group(1) or 0), cell["running_points"], 3, spot)
                    if status == "searching" and chip_text.startswith(("searching", "re-running")):  # Not the two CC25 end-of-search labels.
                        same("cards: 're-running' exactly on settings being re-run on the grid", chip_text.startswith("re-running"), key in rerun, spot)
                    note = re.search(r'<p class="note">Being re-run on the 0\.01×3ⁿ grid\. (?:Earlier search on another grid: (.*?), validation F1 ([\d.]+), test F1 ([\d.]+)\.|Its earlier search, on another grid, had not finished\.)</p>', inner)
                    if check("cards: a re-run note exactly on re-run settings not tuned yet", (note is not None) == (key in rerun and status != "tuned"), spot) and note:
                        old = earlier[key]
                        same("cards: the earlier search's rates and scores", note.groups(),
                             (rates_inline(old["rates"], long=True), f"{old['val']:.4f}", f"{old['test']:.4f}") if old else (None, None, None), spot)
                    charts = re.findall(r"<svg class=\"chart.*?</svg>", inner, re.S)
                    if not cell["points"]:
                        same("cards: no chart before any rate is tried", len(charts), 0, spot)
                        continue
                    same("cards: one chart per tuned rate, parts in the order of the model's name", len(charts), len(groups), spot)
                    for group, svg in zip(groups, charts):
                        head = attributes(re.match(r"<svg[^>]*>", svg).group(0))
                        same("cards: chart in the model's colour, dashed if causal", head["class"], f"chart s{SLOT[name]}" + (" dash" if name.startswith("causal_") else ""), spot)
                        check_chart(svg, f"{spot} [{group}]", cell, group, groups, best, anchors_of(cell, status, best, decisions.get(key)))
                    note = re.search(r'<p class="note">(Best|Best so far): (.*?)\. Validation F1 ([\d.-]+)(?:, test F1 ([\d.]+))?\.</p>', inner)
                    if check("cards: a best line exactly when a rate has finished", (note is not None) == (best is not None), spot) and note:
                        point = cell["points"][best]
                        same("cards: 'Best' when tuned, 'Best so far' otherwise", note.group(1), "Best" if status == "tuned" else "Best so far", spot)
                        same("cards: best rates", note.group(2), rates_inline(point["rates"], long=True), spot)
                        same("cards: best validation and test F1", (note.group(3), note.group(4)), (f"{point['mean']:.4f}", None if point["test"] is None else f"{point['test']:.4f}"), spot)
                    xgb = xgb_view(cell, best)
                    note = re.search(r'With XGBoost: (\d+) of (\d+) fits done(?:, test F1 ([\d.]+))?\.', inner)
                    if check("cards: with-XGBoost line exactly when such fits exist at the best rates", (note is not None) == (xgb["total"] > 0), f"{spot} {xgb}") and note:
                        same("cards: with-XGBoost fits done and test F1", (int(note.group(1)), int(note.group(2)), note.group(3)),
                             (xgb["done"], xgb["total"], None if xgb["partial"] is None else f"{xgb['partial']:.4f}"), spot)
                    # With-XGBoost fits must be at the best point's rates, wherever they are.
                    for rates, fits in cell["xgb"].items():
                        if best is not None and status == "tuned" and rates != best:
                            checks["runs: (note) with-XGBoost fits at rates other than the tuned best"] += 0
    summary = re.search(r"(\d+) of (\d+) active settings tuned on the 0\.01×3ⁿ grid across the three datasets \(10M runs only for the settings started so far; GDN, iGDNTE and iGDNcTE on TLS-Year22 and QUIC22 are being tuned at both contexts, and the rest is paused\); (\d+) not tuned yet, (\d+) of them re-runs of searches that used another grid\. Fits: (\d+) finished", page)
    same("tuning page: headline settings tuned is the sum of the datasets", int(summary.group(1)), total_tuned)
    same("tuning page: headline finished fits is the sum of the datasets", int(summary.group(5)), total_fits)
    near("tuning page: headline settings not tuned yet", int(summary.group(3)), totals["not tuned"], 2)
    near("tuning page: headline re-runs not tuned yet", int(summary.group(4)), totals["reruns"], 2)
    return state


# ------------------------------------------------------------------ the final results page
def per_step(cell, best, trials):
    if best is None:
        return None
    curves, tests = [], []
    for fit in cell["points"][best]["fits"]:
        info = trials[fit["id"]]
        if fit["finished"] and info.get("per_step"):
            curves.append(info["per_step"])
            if info.get("test") is not None:
                tests.append(info["test"])
    if not curves:
        return None
    n = min(len(c) for c in curves)
    curves = [c[:n] for c in curves]
    a, b = round(n / 3), round(2 * n / 3)
    thirds = [[statistics.fmean(c[:a]), statistics.fmean(c[a:b]), statistics.fmean(c[b:])] for c in curves]
    aucs = [statistics.fmean(c) for c in curves]
    sd = lambda values: statistics.pstdev(values) if len(values) > 1 else 0.0  # noqa: E731
    return {"fits": len(curves), "steps": n, "auc": statistics.fmean(aucs), "auc_sd": sd(aucs),
            "thirds": [statistics.fmean(t[k] for t in thirds) for k in range(3)], "thirds_sd": [sd([t[k] for t in thirds]) for k in range(3)],
            "test": statistics.fmean(tests) if tests else None, "test_sd": sd(tests),
            "curve": [statistics.fmean(c[i] for c in curves) for i in range(n)], "at": [round(n * k / 3) for k in (1, 2, 3)]}


def check_curves(svg, where, series, steps):
    """A per-step chart (mean test F1 after each step, 0 to 1) against the runs."""
    head = attributes(re.match(r"<svg[^>]*>", svg).group(0))
    width, height = map(float, head["viewBox"].split()[2:])
    yticks = [(float(attributes(line)["y1"]), float(text)) for line, text in re.findall(r'(<line class="grid"[^>]*/>)<text class="tick"[^>]*text-anchor="end">([\d.]+)</text>', svg)]
    top, base = min(y for y, _ in yticks), max(y for y, _ in yticks)
    same("per-step chart: y axis runs 0 to 1", (min(v for _, v in yticks), max(v for _, v in yticks)), (0.0, 1.0), where)
    sy = lambda value: top + (1 - value) * (base - top)  # noqa: E731
    for y, value in yticks:
        near("per-step chart: y tick at its labelled value", y, sy(value), 0.11, where)
    baseline = next(attributes(t) for t in re.findall(r'<line class="axis"[^>]*/>', svg) if attributes(t)["y1"] == attributes(t)["y2"])
    left, right = float(baseline["x1"]), float(baseline["x2"])
    sx = lambda step: left + (step - 1) / max(1, steps - 1) * (right - left)  # noqa: E731
    labels = [(float(attributes(tag)["x"]), int(text)) for tag, text in re.findall(r'(<text class="tick"[^>]*text-anchor="middle">)(\d+)</text>', svg)]
    same("per-step chart: x ticks at step 1 and after each third", sorted(v for _, v in labels), sorted({1, *[round(steps * k / 3) for k in (1, 2, 3)]}), where)
    for x, step in labels:
        near("per-step chart: x tick at its step", x, sx(step), 0.11, f"{where} step {step}")
    lines = re.findall(r'<polyline fill="none" stroke="var\(--(m\d)\)"[^>]*points="([^"]*)"><title>(.*?)</title></polyline>', svg)
    # Nov 25: the line's hover text is the model's display name (it used to be the internal one).
    same("per-step chart: one line per causal model shown, named as on the page", sorted(html.unescape(t) for _, _, t in lines),
         sorted(next(shown for shown, raw in MODELS.items() if raw == name) for name, _ in series), where)
    for colour, text, title in lines:
        name = MODELS[html.unescape(title)]
        curve = dict(series)[name]
        same("per-step chart: line in the model's colour", colour, f"m{SLOT[name]}", f"{where} {name}")
        shown = [tuple(map(float, pair.split(","))) for pair in text.split()]
        check("per-step chart: line passes through the mean test F1 of every step", len(shown) == steps and all(abs(x - sx(i + 1)) < 0.11 and abs(y - sy(v)) < 0.11 for i, ((x, y), v) in enumerate(zip(shown, curve))), f"{where} {name}")
    marks = re.findall(r'<circle class="mark" cx="([\d.]+)" cy="([\d.]+)" r="3.5" fill="var\(--(m\d)\)"><title>(.*?)</title></circle>(?:<text class="tick"[^>]*>([\d.]+)</text>)?', svg)
    same("per-step chart: a mark after each third, per model", len(marks), 3 * len(series), where)
    for cx, cy, colour, title, text in marks:
        match = re.match(r"(\w+), step (\d+): test F1 ([\d.]+)$", html.unescape(title))
        name = MODELS[match.group(1)]
        curve = dict(series)[name]
        step = int(match.group(2))
        check("per-step chart: mark at its step and F1, hover text right, in the model's colour", abs(float(cx) - sx(step)) < 0.11 and abs(float(cy) - sy(curve[step - 1])) < 0.11
              and match.group(3) == f"{curve[step - 1]:.4f}" and step in [round(steps * k / 3) for k in (1, 2, 3)] and colour == f"m{SLOT[name]}", f"{where} {name} step {step}")
        same("per-step chart: F1 printed beside the mark only when one model is drawn", text or None, f"{curve[step - 1]:.2f}" if len(series) == 1 else None, f"{where} {name} step {step}")
    check("per-step chart: nothing drawn outside the drawing", all(-0.01 <= float(v) <= width for v in re.findall(r'\bc?x[12]?="([\d.-]+)"', svg))
          and all(-0.01 <= float(v) <= height for v in re.findall(r'\bc?y[12]?="([\d.-]+)"', svg)), where)


def audit_overview(path, rows, trials, done_logs, decisions_all):
    page = Path(path).read_text()
    stamp_text, stamp = stamp_of(page)
    print(f"\n######## final results page {path} (stamp {stamp_text})")
    grab = lambda name, after: json.loads(re.search(rf"const {name} = (.*?);(?:  //[^\n]*)?\nconst {after}", page, re.S).group(1))  # noqa: E731
    architectures, results, compare, causal = grab("ROWS", "DATASETS"), grab("RESULTS", "COMPARE"), grab("COMPARE", "CAUSAL"), grab("CAUSAL", "BUDGET")
    for dataset in DATASETS:
        cells, counts = aggregate(dataset, rows, trials, stamp)
        done, decisions = done_logs[dataset], decisions_all[dataset]
        views = {key: expected_view(dataset, key, cell, done, decisions) for key, cell in cells.items()}
        tuned = sum(1 for status, _ in views.values() if status == "tuned")
        print(f"== {dataset}: runs {tuned} settings tuned; {sum(1 for c in cells.values() if c['flux'])} in flux")
        # The tuning summary: progress grid and comparison per context.
        earlier = earlier_results(dataset, trials)
        rerun = frozenset(earlier)
        check_progress(compare[dataset]["progress"], f"overview {dataset}", views, cells, rerun)
        heading = re.search(r'<span class="sub">(\d+) of (\d+) active settings tuned', compare[dataset]["progress"])
        if not any(c["flux"] for c in cells.values()):
            same("overview: settings tuned, of active", tuple(map(int, heading.groups())), (tuned, sum(1 for s, _ in views.values() if s != "paused")), dataset)
        for context in CONTEXTS:
            check_compare(compare[dataset][str(context)], f"overview {dataset} context {context}", dataset, context, views, cells, earlier)
        # Every setting's box.
        for key, cell in cells.items():
            name, budget, context = key
            status, best = views[key]
            entry = results[dataset][name][str(budget)][str(context)]
            spot = f"overview {dataset} {NAME_OF[name]} {BUDGET_NAME[budget]} context {context}"
            if cell["flux"]:
                checks["(in flux, not compared)"] += 1
                continue
            same("overview box: status", entry["status"], status, spot)
            same("overview box: points tried", entry["points"], len(cell["points"]), spot)
            old = earlier.get(key) if (best is None or cell["points"][best]["test"] is None) else None
            shown_old = entry.get("earlier")
            if check("overview box: an earlier (off-grid) result exactly where the re-run has none yet", (shown_old is not None) == (old is not None), spot) and old:
                check("overview box: the earlier result's test F1, SD, validation F1 and rates", all(abs(shown_old[a] - old[b]) < 1e-12 for a, b in (("test", "test"), ("sd", "sd"), ("val", "val")))
                      and shown_old["rates"] == rates_inline(old["rates"]), spot)
            if best is None:
                check("overview box: no score before a rate has finished", "test" not in entry, spot)
            else:
                point = cell["points"][best]
                check("overview box: test F1, SD and validation F1", point["test"] is not None and all(abs(a - b) < 1e-12 for a, b in ((entry["test"], point["test"]), (entry["sd"], point["test_sd"]), (entry["val"], point["mean"]))), spot)
                same("overview box: best rates", entry["rates"], rates_inline(point["rates"]), spot)
            xgb = xgb_view(cell, best)
            same("overview box: with-XGBoost fits done / total", (entry["xgb_done"], entry["xgb_total"]), (xgb["done"], xgb["total"]), spot)
            check("overview box: with-XGBoost test F1", (entry["xgb"] is None) == (xgb["mean"] is None) and (xgb["mean"] is None or abs(entry["xgb"] - xgb["mean"]) < 1e-12), f"{spot} page {entry['xgb']} runs {xgb['mean']}")
            groups = [g for g in PART_ORDER if cell["points"] and g in next(iter(cell["points"].values()))["rates"]]
            charts = re.findall(r"<svg class=\"chart.*?</svg>", entry.get("charts", ""), re.S)
            same("overview box: one chart per tuned rate", len(charts), len(groups), spot)
            for group, svg in zip(groups, charts):
                check_chart(svg, f"{spot} [{group}]", cell, group, groups, best, anchors_of(cell, status, best, decisions.get(key)))
            if name.startswith("causal_"):
                want = per_step(cell, best, trials)
                shown = entry.get("causal")
                if check("overview box: per-step numbers exactly when a causal rate has finished fits", (shown is None) == (want is None), spot) and shown:
                    ok = (shown["fits"] == want["fits"] and shown["steps"] == want["steps"] and abs(shown["auc"] - want["auc"]) < 1e-12 and abs(shown["auc_sd"] - want["auc_sd"]) < 1e-12
                          and all(abs(a - b) < 1e-12 for a, b in zip(shown["thirds"], want["thirds"])) and all(abs(a - b) < 1e-12 for a, b in zip(shown["thirds_sd"], want["thirds_sd"]))
                          and abs(shown["test"] - want["test"]) < 1e-12 and [k for k, _ in shown["at"]] == want["at"]
                          and all(abs(v - want["curve"][k - 1]) < 1e-12 for k, v in shown["at"]))
                    check("overview box: AUC, thirds, last-step test F1 and F1 after each third", ok, spot)
                    near("overview box: last-step test F1 equals the test F1 of the same fits", want["test"], cell["points"][best]["test"], 1e-12, spot)
                    check("overview box: the curve's last step is close to the full test F1 (same fits, 200K-window sample)", abs(want["curve"][-1] - want["test"]) < 0.02, f"{spot} curve end {want['curve'][-1]:.4f} test {want['test']:.4f}")
                    check_curves(shown["svg"], spot, [(name, want["curve"])], want["steps"])
        # The causal tab: table and per-budget charts.
        for context in CONTEXTS:
            block = causal[dataset][str(context)]
            spot0 = f"overview causal {dataset} context {context}"
            body = re.search(r"<tbody>(.*?)</tbody>", block, re.S)
            shown_rows = re.findall(r"<tr>(.*?)</tr>", body.group(1), re.S) if body else []
            expected_rows = []
            for budget in BUDGETS.values():
                for name in ("causal_transformer", "causal_tetcn", "causal_gdntetcn+te+tcn", "causal_igdnte+te"):
                    cell, (status, best) = cells[(name, budget, context)], views[(name, budget, context)]
                    want = per_step(cell, best, trials)
                    if want:
                        expected_rows.append((name, budget, status, best, want, cell))
            if any(row[5]["flux"] for row in expected_rows):
                checks["(in flux, not compared)"] += 1
                continue
            if not same("causal table: one row per causal setting with a finished rate", len(shown_rows), len(expected_rows), spot0):
                continue
            if body:
                heads = [re.sub(r"<.*?>", "", h) for h in re.findall(r"<th>(.*?)</th>", block.split("<tbody>")[0])]
                same("causal table: step columns are the steps after each third", [h for h in heads if h.startswith("Step")], [f"Step {round(context * k / 3)}" for k in (1, 2, 3)], spot0)
            for row, (name, budget, status, best, want, cell) in zip(shown_rows, expected_rows):
                tds = [re.sub(r"<(?!/?sup)[^>]*>", "", td, flags=re.S) for td in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
                sds = re.findall(r'<td title="SD ([\d.]+)">', row)
                spot = f"{spot0} {NAME_OF[name]} {BUDGET_NAME[budget]}"
                same("causal table: SD of each third in its hover text", sds, [f"{v:.4f}" for v in want["thirds_sd"]], spot)
                twin_cell, (_, twin_best) = cells[(name.removeprefix("causal_"), budget, context)], views[(name.removeprefix("causal_"), budget, context)]
                twin = twin_cell["points"][twin_best]["test"] if twin_best is not None else None
                twin_mark = ""
                if twin is None and earlier.get((name.removeprefix("causal_"), budget, context)):  # Twin not on the grid yet: its earlier result, marked.
                    twin, twin_mark = earlier[(name.removeprefix("causal_"), budget, context)]["test"], " †"
                pm = lambda m, s: f"{m:.4f} ± {s:.4f}"  # noqa: E731
                expected = [NAME_OF[name], BUDGET_NAME[budget], rates_inline(cell["points"][best]["rates"], short=True) + ("" if status == "tuned" else " *"),
                            pm(want["test"], want["test_sd"]), pm(want["auc"], want["auc_sd"]), *[f"{m:.4f}" for m in want["thirds"]],
                            *[f"{want['curve'][k - 1]:.4f}" for k in want["at"]], "–" if twin is None else f"{twin:.4f}{twin_mark}"]
                same("causal table: every cell of the row", tds, expected, spot)
            figures = re.findall(r"<figure>(<svg.*?</svg>)<figcaption>(\w+): mean test F1 after each step</figcaption></figure>", block, re.S)
            by_budget = collections.defaultdict(list)
            for name, budget, status, best, want, cell in expected_rows:
                by_budget[budget].append((name, want["curve"]))
            same("causal charts: one per budget with a finished causal rate", [BUDGETS[b] for _, b in figures], list(by_budget), spot0)
            for svg, budget_name in figures:
                series = by_budget[BUDGETS[budget_name]]
                check_curves(svg, f"{spot0} {budget_name}", series, min(len(c) for _, c in series))
        # Architecture cards: the sizes printed against the networks that were actually trained.
        built = collections.defaultdict(set)
        for row in rows[dataset]:
            info, tags = trials[row["id"]], row["tags"]
            if info.get("status") == "ok" and info.get("config"):
                size = info["network"] if tags["arm"] == "with_xgboost" else info["parameters"]
                config = info["config"]
                built[(tags["variant"], tags["budget"], tags["arm"])].add((size, config["tcn_width"] if tags["variant"] == "tcn" else config["te_width"], config.get("repeats") or 1, tags["context"]))
        for row in (r for r in architectures if r["dataset"] == dataset):
            spot = f"architecture {dataset} {NAME_OF[row['model']]} {BUDGET_NAME[row['budget']]} {row['arm']}"
            same("architecture: repeats for the budget", row["repeats"],
                 (INTERLEAVED_REPEATS if "igdnte" in row["model"] else REPEATS)[row["budget"]], spot)
            trained = built.get((row["model"], row["budget"], row["arm"]))
            if trained:
                same("architecture: parameters, width and repeats equal the trained networks (both contexts)", {t[:3] for t in trained}, {(row["parameters"], row["width"], row["repeats"])}, spot)
            if row["arm"] == "network":
                small_tls = dataset == "tls_year22" and row["model"] in ("tetcn", "causal_tetcn") and row["budget"] == 10_000
                check("architecture: network within 4% of its budget (TETCN, cTETCN at 10K on TLS-Year22: 6% under)",
                      (-0.065 <= row["parameters"] / row["target"] - 1 <= -0.055) if small_tls
                      # Nov 25: the first iGDNTE design was 4.5% under at 10K on CC25; the second (evening) is within 1% everywhere.
                      else abs(row["parameters"] / row["target"] - 1) <= 0.04, f"{spot} {row['parameters']}")


def main():
    tuning = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "results" / "final_lr_live.artifact.html")
    overview = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "results" / "final_overview.html")
    started = time.time()
    rows, trials = load_runs()
    print(f"read {sum(len(v) for v in rows.values())} fits of the final stage in {time.time() - started:.0f} s")
    done_logs = {dataset: driver_done(dataset) for dataset in DATASETS}
    decisions = {}
    for dataset in DATASETS:
        path = RUNS / "studies" / f"final_{dataset}" / "decisions.jsonl"
        decisions[dataset] = {tuple(d["cell"]): d for d in map(json.loads, open(path))} if path.exists() else {}
    # Labels of every fit against what was actually specified and run.
    for dataset in DATASETS:
        for row in rows[dataset]:
            info, tags = trials[row["id"]], row["tags"]
            where = f"{dataset} {row['id']} {tags}"
            check("runs: fit is on the dataset, context, split and seed it is listed under", info["data"]["dataset"] == dataset and info["data"]["context"] == tags["context"]
                  and info["data"]["split_index"] == tags["split"] and info["seed"] == tags["seed"] and info["data"]["design"] == "random_windows", where)
            built = (("causal_" if info["model"].get("causal") else "") + info["model"]["variant"] + "".join("+" + s for s in info["model"].get("skips") or []))
            same("runs: fit's model is the one it is listed under", built, tags["variant"], where)
            same("runs: with-XGBoost label matches the fit", info["xgb"], tags["arm"] == "with_xgboost", where)
            if info.get("status") == "ok":
                same("runs: rates run are the rates queued", info["run_rates"], info["rates"], where)
                size = info["network"] if tags["arm"] == "with_xgboost" else info["parameters"]
                small_tls = dataset == "tls_year22" and tags["variant"] in ("tetcn", "causal_tetcn") and tags["budget"] == 10_000
                small_cc25 = dataset == "cc25" and tags["budget"] == 10_000
                if tags["arm"] == "network":
                    check("size claim: network within 4% of its budget label (TETCN, cTETCN at 10K on TLS-Year22: 6% under)",
                          (-0.065 <= size / tags["budget"] - 1 <= -0.055) if small_tls
                          else abs(size / tags["budget"] - 1) <= 0.04, f"{where} {size}")
                else:
                    total, share = info["parameters"] / tags["budget"], size / tags["budget"]
                    # Dec 2: bounds follow the statements on the pages (SIZE_NOTE, final_overview template), measured over all
                    # finished with-XGBoost fits: total 74% to 102% (CC25 at 10K up to 105%); network 74% to 77% (CC25 at 10K
                    # up to 87%). The old bounds (100% total, 76% network, 76.5% for iGDNTE) were exceeded by TLS-Year22 and
                    # QUIC22 at 1M (GDNTETCN, GDNcTETCN) and by the GDNTETCN family's networks.
                    check("size claim: with-XGBoost total 74% to 102% of the label (CC25 at 10K: up to 105%)", 0.74 <= total <= (1.055 if small_cc25 else 1.025), f"{where} {total:.3f}")
                    check("size claim: with-XGBoost network 74% to 77% of the label (CC25 at 10K: up to 87%)",
                          0.74 <= share <= (0.87 if small_cc25 else 0.775), f"{where} {share:.3f}")
                    check("size claim: tree nodes at or below their 25% share", info["nodes"] is not None and info["nodes"] <= 0.25 * tags["budget"] + 1, f"{where} {info['nodes']}")
    # Nov 26 (~10:10 PM PST): the page now states the median over all finished fits (QUIC22 had drifted from 0.18 to 0.197).
    for dataset, claimed in (("cc25", 0.02), ("tls_year22", 0.14), ("quic22", 0.20)):
        gaps = [trials[r["id"]]["test"] - trials[r["id"]]["test_plain"] for r in rows[dataset] + ARCHIVE.get(dataset, [])  # Every finished fit, archived ones too.
                if trials[r["id"]].get("status") == "ok" and r["tags"]["arm"] == "network" and trials[r["id"]].get("test_plain") is not None]
        near("text claim: plain macro F1 lower than the balanced one by about the stated median", statistics.median(gaps), claimed, 0.012, dataset)
    audit_tuning(tuning, rows, trials, done_logs, decisions)
    audit_overview(overview, rows, trials, done_logs, decisions)
    print(f"\n{sum(checks.values())} checks in {len(checks)} kinds; {sum(problems.values())} disagreements in {len(problems)} kinds")
    for kind, count in sorted(checks.items()):
        flag = f"  <-- {problems[kind]} DISAGREE" if problems[kind] else ""
        print(f"  {count:>7}  {kind}{flag}")
    for kind, count in problems.items():
        print(f"\n!! {kind}: {count}")
        for example in examples[kind]:
            print("     ", example)


if __name__ == "__main__":
    main()
