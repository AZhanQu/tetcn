"""Re-grid of the final experiments onto 0.01 x 3^n (user, Nov 22, 7:50 PM PST: "I want you to rerun the affected
settings on 0.01x3^n. However, please use the data from these runs to inform the best point to start from. Use your
judgement but do not deviate from 0.01x3^n. Additionally, align what hasn't started, again using your judgement from
these runs.").

Affected: every setting (dataset, model, budget, context) with a learning-rate point off the grid. Those are the
searches that grew from the earlier CC25 tuning's 0.02 (TE at context 30), 0.08 (GDN at context 15) and 0.005 (GDN at
context 30): TE, cTE, GDN and all four hybrids at context 30, and GDN, GDNTETCN, GDNcTETCN at context 15.

  plan    print each affected setting's new start and why (changes nothing)
  apply   with the three drivers and finish_first stopped: for every affected setting
          - move its rows out of trials.jsonl, decisions.jsonl and extra_points.jsonl into *.offgrid_20261122.jsonl
            (full copies of the three files are kept as *.before_regrid_20261122.jsonl);
          - write its new start to grid_starts.jsonl as whole steps n of 0.01 x 3^n per part;
          - save its earlier result (tuned settings: rates, validation and test F1) to offgrid_results.json for the pages;
          - move the queue entries of its fits that nobody has begun to <runs>/queue_offgrid_20261122. Fits that are
            running are left to finish (user, Nov 18: do not cancel runs).

New start of a setting, from its own off-grid results: take the best finished point (highest mean validation F1 over
its 15 fits). A part whose rate is on the grid keeps it. A part off the grid has two grid rates either side of its
best rate, one below and one above. Validation F1 at each is read off the straight line (in log rate) between the best
point and its neighbour on that side, a factor of 3 away along that part; the start is the one with the higher F1. A
side whose neighbour was never run is not used when the other side was (no start beyond the rates that were tried);
with neither neighbour, the nearer grid rate. A setting with no finished point gets no start here: the driver starts
it from the usual rules, taking a part's tuned rate where it has been re-tuned and otherwise that part's start on
record here, snapped to the grid.
  PAGE_AUDIT_CACHE=<file>.pkl .venv/bin/python slurm/final_regrid.py plan|apply"""
import collections
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
import page_audit as A  # noqa: E402  (the independent reader of the fits)

TAG = "offgrid_20261122"
BACKUP = "before_regrid_20261122"
RUNS = A.RUNS


def steps(rate):
    return math.log(rate / 0.01) / math.log(3)


def on_grid(rate):
    return abs(steps(rate) - round(steps(rate))) < 0.01


def new_start(cell, tuned=True):
    """({part: whole steps n}, {part: how it was chosen}) from a setting's off-grid results, or (None, reason).
    A search that had not finished counts only if its best point was already bracketed: every neighbour one factor of 3
    away along each part run. Otherwise the search was still moving (TLS TE 1M context 30 was walking down from 0.18
    and had reached 0.06, far above where it was heading), and its best so far says little about the optimum."""
    complete = cell["complete"]
    if not complete:
        return None, "no finished point: started from the usual rules"
    reference = complete[cell["argmax"]]
    groups = sorted(reference["rates"])
    by_steps = {next(iter(p["exponents"])): p for p in cell["points"].values()}
    at = next(iter(reference["exponents"]))
    if not tuned:
        around = [by_steps.get(at[:i] + (at[i] + d,) + at[i + 1:]) for i in range(len(groups)) for d in (-1, 1)]
        if not all(p is not None and p["complete"] for p in around):
            return None, "its unfinished search had not bracketed its best yet: started from the usual rules"
    chosen, why = {}, {}
    for i, group in enumerate(groups):
        x = steps(reference["rates"][group])
        if abs(x - round(x)) < 0.01:
            chosen[group], why[group] = round(x), "on the grid already"
            continue
        below, above = (by_steps.get(at[:i] + (at[i] + d,) + at[i + 1:]) for d in (-1, 1))
        f0 = reference["mean"]
        fl, fh = (p["mean"] if p is not None and p["complete"] else None for p in (below, above))
        low, high = math.floor(x), math.ceil(x)  # The grid rates either side of the best.
        at_low = f0 + (fl - f0) * (x - low) if fl is not None else None
        at_high = f0 + (fh - f0) * (high - x) if fh is not None else None
        best_rate = f"{reference['rates'][group]:.4g}"
        if at_low is None and at_high is None:
            chosen[group], why[group] = round(x), f"nearest grid rate to the best {best_rate} (no neighbour along this part was run)"
        elif at_high is None:
            chosen[group], why[group] = low, f"grid rate below the best {best_rate} (F1 about {at_low:.4f}); nothing above the best was tried"
        elif at_low is None:
            chosen[group], why[group] = high, f"grid rate above the best {best_rate} (F1 about {at_high:.4f}); nothing below the best was tried"
        else:
            chosen[group] = high if at_high > at_low else low
            why[group] = (f"best {best_rate} (F1 {f0:.4f}); read off the lines to its neighbours: about {at_low:.4f} at {0.01 * 3.0 ** low:.4g} "
                          f"and {at_high:.4f} at {0.01 * 3.0 ** high:.4g}")
    return chosen, why


def plan():
    rows, trials = A.load_runs()
    out = {}
    for dataset in A.DATASETS:
        cells, _ = A.aggregate(dataset, rows, trials, time.time())
        done = A.driver_done(dataset)
        path = RUNS / "studies" / f"final_{dataset}" / "decisions.jsonl"
        decisions = {tuple(d["cell"]): d for d in map(json.loads, open(path))} if path.exists() else {}
        out[dataset] = {}
        for key, cell in cells.items():
            if not cell["points"] or all(on_grid(r) for p in cell["points"].values() for r in p["rates"].values()):
                continue
            status, best = A.expected_view(dataset, key, cell, done, decisions)
            chosen, why = new_start(cell, tuned=status == "tuned")
            entry = {"status": status, "points": len(cell["points"]), "finished_points": len(cell["complete"]), "steps": chosen, "why": why}
            if best is not None:
                point = cell["points"][best]
                entry["earlier"] = {"rates": point["rates"], "val": point["mean"], "test": point["test"], "test_sd": point["test_sd"],
                                    "xgb": A.xgb_view(cell, best)["mean"], "tuned": status == "tuned"}
            if cell["argmax"] is not None:
                entry["reference"] = cell["points"][cell["argmax"]]["rates"]
            out[dataset][key] = entry
    return out


def show(found):
    for dataset, cells in found.items():
        informed = sum(1 for e in cells.values() if e["steps"])
        print(f"\n== {dataset}: {len(cells)} affected settings; {informed} get a start from their own results, {len(cells) - informed} wait for the usual rules")
        for key, entry in sorted(cells.items(), key=lambda kv: (kv[0][2], kv[0][1], A.ORDER.index(kv[0][0]))):
            name, budget, context = key
            label = f"{A.NAME_OF[name]:10} {A.BUDGET_NAME[budget]:>4} ctx{context}  {entry['status']:9} {entry['finished_points']:>2}/{entry['points']:<2} points"
            if not entry["steps"]:
                print(f"   {label}  -> {entry['why']}")
                continue
            old = ", ".join(f"{g} {r:.4g}" for g, r in sorted(entry["reference"].items()))
            new = ", ".join(f"{g} 0.01x3^{n} = {0.01 * 3.0 ** n:.4g}" for g, n in sorted(entry["steps"].items()))
            print(f"   {label}  best at {old}  ->  start {new}")


def drivers_running():
    listing = subprocess.run(["ps", "-u", os.environ.get("USER", "azq"), "-o", "args="], capture_output=True, text=True).stdout
    # Only the processes themselves (a python command), not a shell whose command line mentions them.
    return [line for line in listing.splitlines() if line.split()[:1] and "python" in line.split()[0].rsplit("/", 1)[-1]
            and (" study final_" in line or "finish_first.py" in line)]


def split_file(path, affected, cell_of):
    """Move the lines of affected settings out of a .jsonl file; returns (kept, moved) counts."""
    if not path.exists():
        return 0, 0
    shutil.copy2(path, path.with_name(f"{path.stem}.{BACKUP}.jsonl"))
    kept, moved = [], []
    for line in open(path):
        if not line.strip():
            continue
        (moved if cell_of(json.loads(line)) in affected else kept).append(line if line.endswith("\n") else line + "\n")
    with open(path.with_name(f"{path.stem}.{TAG}.jsonl"), "a") as archive:
        archive.writelines(moved)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(kept))
    temporary.replace(path)
    return len(kept), len(moved)


def apply():
    running = drivers_running()
    if running:
        sys.exit("stop the drivers and finish_first first:\n  " + "\n  ".join(running))
    found = plan()
    show(found)
    queue = collections.defaultdict(list)
    for entry in (RUNS / "queue").iterdir():
        parts = entry.name.split("_", 2)
        if len(parts) == 3 and entry.name.endswith(".json"):
            queue[parts[2].rsplit(".", 1)[0]].append(entry)
    aside = RUNS / f"queue_{TAG}"
    aside.mkdir(exist_ok=True)
    now = time.time()
    for dataset, cells in found.items():
        study = RUNS / "studies" / f"final_{dataset}"
        affected = set(cells)
        archived_ids = [json.loads(line)["id"] for line in open(study / "trials.jsonl")
                        if (lambda t: (t["variant"], t["budget"], t["context"]))(json.loads(line)["tags"]) in affected]
        kept, moved = split_file(study / "trials.jsonl", affected, lambda row: (row["tags"]["variant"], row["tags"]["budget"], row["tags"]["context"]))
        decisions = split_file(study / "decisions.jsonl", affected, lambda row: tuple(row["cell"]))
        extra = split_file(study / "extra_points.jsonl", affected, lambda row: tuple(row["cell"]))
        with open(study / "grid_starts.jsonl", "a") as out:
            for key, entry in cells.items():
                if entry["steps"]:
                    out.write(json.dumps({"cell": list(key), "steps": entry["steps"], "source": "informed", "from_best": entry["reference"],
                                          "why": entry["why"]}) + "\n")
        (study / "offgrid_results.json").write_text(json.dumps(
            [{"cell": list(key), "status": e["status"], "points": e["points"], **({"earlier": e["earlier"]} if "earlier" in e else {})} for key, e in cells.items()]))
        taken = left_running = finished = 0
        for identifier in dict.fromkeys(archived_ids):
            if (RUNS / "trials" / identifier[:2] / identifier / "result.json").exists():
                finished += 1
                continue
            claim = RUNS / "claims" / identifier
            try:
                live = now - claim.stat().st_mtime < A.STALE
            except FileNotFoundError:
                live = False
            if live:
                left_running += 1
                continue
            for entry in queue.get(identifier, []):
                try:
                    os.rename(entry, aside / entry.name)
                except FileNotFoundError:
                    pass
            taken += 1
        print(f"{dataset}: trials.jsonl kept {kept} rows, archived {moved}; decisions kept {decisions[0]}, archived {decisions[1]}; "
              f"extra points kept {extra[0]}, archived {extra[1]}; archived fits: {finished} finished, {left_running} running (left to finish), "
              f"{taken} not begun (queue entries moved to {aside.name})")


def from_archive():
    """The same plan, worked out from the archived off-grid searches (after apply has run)."""
    import pickle
    cache = pickle.load(open(A.CACHE, "rb")) if A.CACHE.exists() else {}
    out = {}
    for dataset in A.DATASETS:
        study = RUNS / "studies" / f"final_{dataset}"
        saved = {tuple(e["cell"]): e for e in json.loads((study / "offgrid_results.json").read_text())}
        seen, rows = set(), []
        for line in open(study / f"trials.{TAG}.jsonl"):
            row = json.loads(line)
            if row["id"] not in seen and row["tags"].get("stage") == "final":
                seen.add(row["id"])
                rows.append(row)
        for row in rows:  # Fits that finished since the cache was written.
            identifier = row["id"]
            try:
                mtime = (RUNS / "trials" / identifier[:2] / identifier / "result.json").stat().st_mtime
            except FileNotFoundError:
                mtime = None
            if identifier not in cache or cache[identifier].get("mtime") != mtime:
                cache[identifier] = A.extract(identifier)[1]
        cells, _ = A.aggregate(dataset, {dataset: rows}, cache, time.time())
        out[dataset] = {}
        for key, entry in saved.items():
            cell = cells[key]
            chosen, why = new_start(cell, tuned=entry["status"] == "tuned")
            item = {"status": entry["status"], "points": len(cell["points"]), "finished_points": len(cell["complete"]), "steps": chosen, "why": why}
            if cell["argmax"] is not None:
                item["reference"] = cell["points"][cell["argmax"]]["rates"]
            out[dataset][key] = item
    return out


def redo():
    """Take back the starts written so far and write them again from the archive (Nov 22, 8 PM PST: the first pass gave
    a start to settings whose unfinished search had not bracketed its best). Only settings with no new fit begun."""
    if drivers_running():
        sys.exit("stop the drivers and finish_first first")
    found = from_archive()
    show(found)
    queue = collections.defaultdict(list)
    for entry in (RUNS / "queue").iterdir():
        parts = entry.name.split("_", 2)
        if len(parts) == 3 and entry.name.endswith(".json"):
            queue[parts[2].rsplit(".", 1)[0]].append(entry)
    aside = RUNS / "queue_regrid_redo_20261122"
    aside.mkdir(exist_ok=True)
    now = time.time()
    for dataset, cells in found.items():
        study = RUNS / "studies" / f"final_{dataset}"
        lines = [line for line in open(study / "trials.jsonl") if line.strip()]
        begun = set()
        for line in lines:
            row = json.loads(line)
            key = (row["tags"]["variant"], row["tags"]["budget"], row["tags"]["context"])
            if key in cells:
                claim = RUNS / "claims" / row["id"]
                try:
                    live = now - claim.stat().st_mtime < A.STALE
                except FileNotFoundError:
                    live = False
                if live or (RUNS / "trials" / row["id"][:2] / row["id"] / "result.json").exists():
                    begun.add(key)
        kept, removed = [], []
        for line in lines:
            row = json.loads(line)
            key = (row["tags"]["variant"], row["tags"]["budget"], row["tags"]["context"])
            (removed if key in cells and key not in begun else kept).append(line)
        for line in removed:
            for entry in queue.get(json.loads(line)["id"], []):
                try:
                    os.rename(entry, aside / entry.name)
                except FileNotFoundError:
                    pass
        with open(study / "trials.regrid_redo_removed.jsonl", "a") as out:
            out.writelines(removed)
        temporary = study / "trials.jsonl.tmp"
        temporary.write_text("".join(kept))
        temporary.replace(study / "trials.jsonl")
        record = study / "grid_starts.jsonl"
        old = [json.loads(line) for line in open(record)] if record.exists() else []
        shutil.copy2(record, study / "grid_starts.first_pass_20261122.jsonl")
        with open(record, "w") as out:
            for line in old:  # A setting with a fit begun keeps the start it began with.
                if tuple(line["cell"]) in begun:
                    out.write(json.dumps(line) + "\n")
            for key, entry in cells.items():
                if entry["steps"] and key not in begun:
                    out.write(json.dumps({"cell": list(key), "steps": entry["steps"], "source": "informed", "from_best": entry["reference"],
                                          "why": entry["why"]}) + "\n")
        informed = sum(1 for key, e in cells.items() if e["steps"] and key not in begun)
        print(f"{dataset}: {len(removed)} unbegun new rows taken back; {len(begun)} settings had begun and keep their start; {informed} starts written from the archive")


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        show(plan())
    elif sys.argv[1:] == ["apply"]:
        apply()
    elif sys.argv[1:] == ["archive-plan"]:
        show(from_archive())
    elif sys.argv[1:] == ["redo"]:
        redo()
    else:
        sys.exit(__doc__)
