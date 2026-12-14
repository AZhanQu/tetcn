"""User, Nov 30: hybrids search one part at a time, no diagonal points. Takes the queued fits of points the one-part rule
does not need out of the queue (moved to <runs>/queue_diagonal_20261130, not deleted). Fits already running are left.
Only hybrids not decided under an older rule. Usage: drop_diagonal_points.py [--apply]"""
import sys, json, os, time, collections
sys.path.insert(0, "/home/users/azq/tetcn")
import tetcn as T
R = T.RUNS_ROOT; apply = "--apply" in sys.argv; now = time.time()
HYB = [m for m in T.FINAL_MODELS if m not in T.FINAL_BASE]
aside = R / "queue_diagonal_20261130"
entries = collections.defaultdict(list)
for name in os.listdir(R / "queue"):
    p = name.split("_", 2)
    if len(p) == 3 and p[1] != "remote": entries[p[2][:-5]].append(name)  # Dec 13 (coord): a `remote` marker is never moved.
moved = {}
for ds in T.FINAL_DATASETS:
    study = T.Study(f"final_{ds}", priority=100)
    older = {tuple(d["cell"]) for d in map(json.loads, open(study.directory / "decisions.jsonl")) if d.get("rule") != "one_part_cycle"}
    for key, pts in T._final_existing_points(study).items():
        key = (key[0], key[1], int(key[2]))
        if key[0] not in HYB or key in older: continue
        done = {e: ids for e, ids in pts.items() if all((T.trial_dir(i) / "result.json").exists() for i in ids)}
        scores = {}
        for e, ids in done.items():
            v = [T._val_f1(i) for i in ids]; scores[e] = -1.0 if None in v else sum(v) / len(v)
        order = T.final_cycle_order(key[0]); zero = (0,) * len(order)
        need = T.final_cycle_need(scores, order)
        row = collections.Counter()
        for e, ids in pts.items():
            if e in done or e in need: continue
            # Keep one-part neighbours of the best point so far: the rule is likely to ask for them next.
            centre = max(scores, key=scores.get) if scores else zero
            if sum(a != b for a, b in zip(e, centre)) <= 1: continue
            for i in ids:
                if (T.trial_dir(i) / "result.json").exists(): row["done"] += 1; continue
                claim = R / "claims" / i
                if claim.exists() and now - claim.stat().st_mtime < 1200: row["running (left)"] += 1; continue
                row["taken out"] += 1; moved[i] = [ds, *key, list(e)]
                if apply:
                    aside.mkdir(exist_ok=True)
                    for name in entries.get(i, []):
                        try: os.rename(R / "queue" / name, aside / name)
                        except FileNotFoundError: pass
            row["points"] += 1
        if row: print(ds, key, "needed now:", sorted(need - set(done)), dict(row))
print("fits taken out" if apply else "fits that would be taken out", len(moved))
if apply and moved:
    json.dump(moved, open(aside / f"_fits_{int(now)}.json", "w"))
