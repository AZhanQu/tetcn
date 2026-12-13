"""Audit of the live learning-rate page's labels against the runs themselves (user, Nov 17).
Reads a snapshot of the published page and, independently of the page generator, every fit's spec.json and
result.json. Reports every disagreement.  .venv/bin/python slurm/bench/page_label_audit.py <snapshot.html>"""
import collections
import html
import json
import re
import statistics
import sys
import time
from pathlib import Path

RUNS = Path("/scratch/users/azq/tetcn_runs")
DATASETS = ["cc25", "tls_year22", "quic22"]
MODELS = {"TCN": "tcn", "TE": "transformer", "GDN": "gdn", "TETCN": "tetcn", "GDNTETCN with skips": "gdntetcn+te+tcn"}
BUDGETS = {"10K": 10_000, "100K": 100_000, "1M": 1_000_000, "10M": 10_000_000}
REPEATS = {10_000: 1, 100_000: 2, 1_000_000: 5, 10_000_000: 10}
problems = collections.Counter()
examples = collections.defaultdict(list)


def bad(kind, detail):
    problems[kind] += 1
    if len(examples[kind]) < 4:
        examples[kind].append(detail)


def rate_text(rate):
    text = f"{rate:.2g}"
    if "e" in text:
        m, e = text.split("e")
        text = f"{m}e{int(e)}"
    return text


page = Path(sys.argv[1]).read_text()
sections = {m.group(1): m.group(2) for m in re.finditer(r'<section data-dataset="(\w+)">(.*?)</section>', page, re.S)}
snapshot_time = time.mktime(time.strptime(re.search(r'class="stamp">([^<]+) UTC', page).group(1), "%Y-%m-%d %H:%M")) - time.timezone

for dataset in DATASETS:
    section = sections[dataset]
    # ---------------- independent read of the runs
    cells = collections.defaultdict(lambda: {"points": collections.defaultdict(list), "xgb": []})
    counts = collections.Counter()
    seen = set()
    for line in open(RUNS / "studies" / f"final_{dataset}" / "trials.jsonl"):
        row = json.loads(line)
        if row["id"] in seen or row["tags"].get("stage") != "final":
            continue
        seen.add(row["id"])
        directory = RUNS / "trials" / row["id"][:2] / row["id"]
        spec = json.loads((directory / "spec.json").read_text())
        tags, data, model, train = row["tags"], spec["data"], spec["model"], spec["train"]
        key = (tags["variant"], tags["budget"], tags["context"])
        where = f"{dataset} {key} {row['id']}"
        # Labels of the fit against what was actually specified.
        # A fit can be listed under a new step number when its setting's starting rate changed before it began
        # (the one-size-down rule); the rate itself is what the page plots and is checked below.
        if {k: v for k, v in spec["tags"].items() if k != "lr_exponents"} != {k: v for k, v in tags.items() if k != "lr_exponents"}:
            bad("study tags differ from the fit's own tags", where)
        elif spec["tags"] != tags: bad("(note) step number relabelled after a start change; rates unaffected", where)
        if data["dataset"] != dataset: bad("fit is on another dataset", where)
        if data["context"] != tags["context"]: bad("context label differs from the fit's context", where)
        if data["design"] != "random_windows": bad("fit is not on random windows", where)
        if data["split_index"] != tags["split"] or spec["seed"] != tags["seed"]: bad("split or seed label differs", where)
        built = model["variant"] + "".join("+" + skip for skip in model.get("skips", []))  # The label spells the skips out.
        if built != tags["variant"]: bad("model label differs from the model built", f"{where} built {built}")
        if "gdn" in tags["variant"] and "te" in tags["variant"] and model.get("gdn_layers") != 9: bad("GDN hybrid does not have 9 GDN layers per repeat", where)
        if tags["variant"] == "gdn" and model.get("gdn_layers", 2) != 2: bad("base GDN does not have 2 layers per repeat", f"{where} {model.get('gdn_layers')}")
        if model.get("repeats", 1) != REPEATS[tags["budget"]]: bad("repeat count does not match the budget", f"{where} repeats {model.get('repeats')}")
        fourier = model.get("fourier_features") or []
        expected = [] if tags["variant"] == "tcn" else ([1, 2] if dataset == "cc25" else [2])
        if list(fourier) != expected: bad("size encoding differs from the plan", f"{where} {fourier}")
        if tags["variant"] != "tcn" and tags["variant"] != "gdn" and model.get("te_layers") != 3: bad("TE layers per repeat is not 3", f"{where} {model.get('te_layers')}")
        if train.get("weight_decay") != 1e-4: bad("weight decay is not 1e-4", where)
        if dataset != "cc25" and train.get("epoch_val_max") != 50_000: bad("per-epoch validation sample is not 50K", where)
        with_xgb = tags["arm"] == "with_xgboost"
        if with_xgb != bool(spec.get("xgboost")): bad("XGBoost label differs from the fit", where)
        if (data.get("subset", "outer") == "stack") != with_xgb: bad("XGBoost arm not on its held-out inner split", f"{where} {data.get('subset')}")
        result_path = directory / "result.json"
        record = json.loads(result_path.read_text()) if result_path.exists() and result_path.stat().st_mtime < snapshot_time else None
        status = "unfinished" if record is None else record.get("status")
        counts["ok" if status == "ok" else ("unfinished" if record is None else "failed")] += 1
        val = test = None
        if record is not None and status == "ok":
            result = record["result"]
            val = result["evaluations"]["val"]["metrics"]["capture_balanced_macro_f1"]
            test = result["evaluations"]["test"]["metrics"]["capture_balanced_macro_f1"]
            size = result["parameter_count"]
            if not with_xgb and not 0.96 * tags["budget"] <= size <= 1.04 * tags["budget"]:
                bad("network parameter count outside 96-104% of the budget label", f"{where} {size}")
            if with_xgb:
                network, nodes = result["network_parameter_count"], result["xgboost"]["nodes_used"]
                if network + nodes != size or size > 1.06 * tags["budget"]: bad("with-XGBoost size wrong or above the budget", f"{where} {size}")
                if not 0.70 <= network / tags["budget"] <= 0.80: bad("(note) with-XGBoost network is not 70-80% of the budget", f"{where} {network}")
            if record["spec"]["train"]["learning_rates"] != train["learning_rates"]: bad("rates run differ from rates queued", where)
        if with_xgb:
            cells[key]["xgb"].append((status, val, test))
        else:
            cells[key]["points"][tuple(tags["lr_exponents"])].append((status, val, test, json.dumps(train["learning_rates"], sort_keys=True), (tags["split"], tags["seed"])))
    summary = {}
    for key, cell in cells.items():
        complete = {}
        for exponents, fits in cell["points"].items():
            where = f"{dataset} {key} {exponents}"
            if len({f[3] for f in fits}) != 1: bad("one point holds fits at different rates", where)
            if len(fits) != 15 or len({f[4] for f in fits}) != 15: bad("point is not 5 splits x 3 seeds", f"{where} {len(fits)}")
            if all(f[0] == "ok" for f in fits):
                complete[exponents] = (statistics.fmean(f[1] for f in fits), statistics.fmean(f[2] for f in fits),
                                       statistics.pstdev(f[2] for f in fits), json.loads(fits[0][3]))
        # Rates must move by a factor of 3 per step.
        rates = {e: json.loads(f[0][3]) for e, f in cell["points"].items()}
        zero = rates.get((0,) * len(next(iter(rates))))
        if zero:
            groups = sorted(zero)
            for e, r in rates.items():
                for i, g in enumerate(groups):
                    if abs(r[g] / (zero[g] * 3.0 ** e[i]) - 1) > 0.002: bad("rate is not start x 3^step", f"{dataset} {key} {e} {r} start {zero}")
        best = max(complete, key=lambda e: complete[e][0]) if complete else None
        # The stopping rule, applied here from scratch: every neighbour of the best (one part at a time; for
        # hybrids also the diagonal ones) has all fits done and is not better.
        tuned = False
        if best is not None and len(complete) == len(cell["points"]):
            k = len(best)
            import itertools
            neighbours = [tuple(b + d for b, d in zip(best, delta)) for delta in itertools.product((-1, 0, 1), repeat=k) if any(delta)]
            tuned = all(n in complete for n in neighbours)
            if k > 1 and not tuned:
                # Hybrids from Nov 18: done when some point has all its neighbours run and the best is within 1 SD
                # (of the best point's 15 validation scores) of it.
                spread = statistics.pstdev(f[1] for f in cell["points"][best])
                for c in complete:
                    around = [tuple(b + d for b, d in zip(c, delta)) for delta in itertools.product((-1, 0, 1), repeat=k) if any(delta)]
                    if all(n in complete for n in around) and complete[best][0] - complete[c][0] <= spread:
                        tuned = True
        xgb = [f[2] for f in cell["xgb"] if f[0] == "ok"]
        summary[key] = {"best": best, "complete": complete, "points": len(cell["points"]), "tuned": tuned,
                        "xgb": statistics.fmean(xgb) if xgb and len(xgb) == len(cell["xgb"]) else None, "xgb_n": (len(xgb), len(cell["xgb"]))}
    # ---------------- the page
    meta = re.search(r'<p class="meta">(\d+) of (\d+) active settings tuned \(10M is paused\)\. Fits: (\d+) finished, (\d+) running, (\d+) queued, (\d+) failed', section)
    page_tuned, page_cells, page_ok, page_running, page_queued, page_failed = map(int, meta.groups())
    truly = sum(1 for s in summary.values() if s["tuned"])
    truly_active = sum(1 for k, s in summary.items() if s["tuned"] and k[1] < 10_000_000)
    print(f"\n== {dataset}: page says {page_tuned} of {page_cells} tuned, {page_ok} finished, {page_failed} failed"
          f" | runs: {truly} settings meet the stopping rule ({truly_active} at 1M and below), {counts['ok']} finished, {counts['failed']} failed")
    if page_ok != counts["ok"]: bad("finished-fit count differs", f"{dataset} page {page_ok} runs {counts['ok']}")
    table = re.search(r"<summary>Table of best rates so far</summary>.*?<tbody>(.*?)</tbody>", section, re.S).group(1)
    rows = re.findall(r"<tr><td>(.*?)</td><td>(.*?)</td><td>(\d+)</td><td>(.*?)</td><td>(\d+)</td><td>(.*?)</td><td>(.*?)</td><td>(.*?)</td></tr>", table)
    checked = 0
    for name, budget, context, status, points, rates, val, test in rows:
        key = (MODELS[html.unescape(name)], BUDGETS[budget], int(context))
        s = summary[key]
        where = f"{dataset} {key}"
        checked += 1
        if s["best"] is None:
            bad("page shows a best where the runs have none", where); continue
        mean_val, mean_test, _, best_rates = s["complete"][s["best"]]
        expect = ", ".join(f"{g} {rate_text(r)}" if g != "all" else rate_text(r) for g, r in sorted(best_rates.items()))
        if html.unescape(rates) != expect: bad("best rate on the page differs from the runs", f"{where} page '{rates}' runs '{expect}'")
        if val != f"{mean_val:.4f}": bad("validation F1 on the page differs from the runs", f"{where} page {val} runs {mean_val:.4f}")
        if test != f"{mean_test:.4f}": bad("test F1 on the page differs from the runs", f"{where} page {test} runs {mean_test:.4f}")
        if int(points) != s["points"]: bad("point count differs", f"{where} page {points} runs {s['points']}")
        if key[1] == 10_000_000:
            if status != "paused": bad("10M setting not labelled paused", where)
        elif (status == "tuned") != s["tuned"]:
            bad("'tuned' label differs from the stopping rule", f"{where} page '{status}', rule met: {s['tuned']}, points {s['points']}, complete {len(s['complete'])}")
    print(f"   table rows checked: {checked}")
    # Comparison tables (test F1 by budget, per context).
    compared = 0
    for figure in re.finditer(r'<figure data-context="(\d+)">(.*?)</figure>', section, re.S):
        context = int(figure.group(1))
        body = re.search(r"<tbody>(.*?)</tbody>", figure.group(2), re.S).group(1)
        for row in re.findall(r"<tr>(.*?)</tr>", body, re.S):
            tds = re.findall(r"<td>(.*?)</td>", row, re.S)
            name = MODELS[html.unescape(re.sub(r"<.*?>", "", tds[0]))]
            for budget, td in zip(BUDGETS.values(), tds[1:]):
                s = summary.get((name, budget, context))
                where = f"{dataset} {(name, budget, context)}"
                if td == "n/a":
                    if s and s["best"] is not None: bad("comparison shows n/a where the runs have a best", where)
                    continue
                compared += 1
                m = re.match(r"([\d.]+) ± ([\d.]+)( \*)?(?:<br><span class=\"sub\">with XGBoost ([\d.]+)</span>)?", td)
                mean_val, mean_test, sd_test, _ = s["complete"][s["best"]]
                if m.group(1) != f"{mean_test:.4f}" or m.group(2) != f"{sd_test:.4f}": bad("comparison test F1 differs from the runs", f"{where} page {m.group(1)} ± {m.group(2)} runs {mean_test:.4f} ± {sd_test:.4f}")
                if budget < 10_000_000 and (m.group(3) is None) != s["tuned"]: bad("comparison 'finished' marker differs from the stopping rule", where)
                page_xgb = m.group(4)
                if (page_xgb is None) != (s["xgb"] is None) or (page_xgb and page_xgb != f"{s['xgb']:.4f}"):
                    bad("with-XGBoost value differs from the runs", f"{where} page {page_xgb} runs {s['xgb']} {s['xgb_n']}")
    print(f"   comparison cells checked: {compared}")
    # Cards: the order on the page is context, model, budget; each chip and chart labels are checked.
    for block in re.finditer(r'<div class="ctx" data-context="(\d+)">(.*?)(?=<div class="ctx"|$)', section, re.S):
        context = int(block.group(1))
        for model_block in re.finditer(r'<div class="modelname">(.*?)</div><div class="cards">(.*?)</div></div>(?=<div class="model"|</div>)', block.group(2), re.S):
            name = MODELS[html.unescape(model_block.group(1))]
            cards = re.findall(r'<article class="card"><h4>(\w+) <span class="chip (\w+)">.*?</article>', model_block.group(2), re.S)
            if [c[0] for c in cards] != list(BUDGETS): bad("cards out of budget order", f"{dataset} {name} {context} {[c[0] for c in cards]}")
            for budget_name, chip in cards:
                s = summary.get((name, BUDGETS[budget_name], context))
                rule = bool(s and s["tuned"])
                if BUDGETS[budget_name] == 10_000_000:
                    if chip != "wait": bad("10M card not labelled paused", f"{dataset} {(name, budget_name, context)} {chip}")
                elif (chip == "tuned") != rule: bad("card chip differs from the stopping rule", f"{dataset} {(name, budget_name, context)} chip '{chip}', rule met: {rule}")
                if chip == "wait" and s and s["points"] and BUDGETS[budget_name] < 10_000_000: bad("card says waiting but fits exist", f"{dataset} {(name, budget_name, context)}")
print("\n==== disagreements")
for kind, n in problems.most_common():
    print(f"{n:5d}  {kind}")
    for e in examples[kind]:
        print("        ", e)
if not problems:
    print("none")
