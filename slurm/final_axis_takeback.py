"""Nov 22, 6 PM PST (user: finish all fits as soon as possible): GDN hybrids at 100K and up now search one part at a
time (final_axis_only in p10). Their queued diagonal points that no fit has begun are taken back: queue entries move to
<runs>/queue_axis_takeback_20261122, the rows leave the study's trial list (backup trials.before_axis_only_20261122.jsonl).
Kept: every point with a fit begun (result, log or live claim), the points the new rule wants next from the complete
points, and on CC25 the component point (every part at its base model's tuned rate).
Run with the drivers stopped: .venv/bin/python slurm/final_axis_takeback.py [apply]"""
import collections
import math
import shutil
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

apply = len(sys.argv) > 1 and sys.argv[1] == "apply"
hold = T.RUNS_ROOT / "queue_axis_takeback_20261122"
entries = collections.defaultdict(list)
for entry in (T.RUNS_ROOT / "queue").iterdir():
    if entry.name.endswith(".json") and entry.name.count("_") >= 2:
        entries[entry.name.rsplit(".", 1)[0].split("_")[-1]].append(entry)
now = time.time()


def begun(identifier):
    directory = T.trial_dir(identifier)
    claim = T.RUNS_ROOT / "claims" / identifier
    return ((directory / "result.json").exists() or (directory / "log.txt").exists()
            or (claim.exists() and now - claim.stat().st_mtime < T.STALE_CLAIM_SECONDS))


total = 0
for dataset in ("cc25", "tls_year22", "quic22"):
    directory = T.RUNS_ROOT / "studies" / f"final_{dataset}"
    path = directory / "trials.jsonl"
    rows = list(T.read_jsonl(path))
    decisions = {}
    if (directory / "decisions.jsonl").exists():
        for line in T.read_jsonl(directory / "decisions.jsonl"):
            decisions[tuple(line["cell"])] = line
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in rows:
        tags = row["tags"]
        if tags.get("stage") != "final" or tags.get("arm", "network") != "network" or "lr_exponents" not in tags:
            continue
        key = (tags["variant"], tags["budget"], tags["context"])
        if T.final_axis_only(key[0], key[1]) and key not in decisions:
            cells[key][tuple(tags["lr_exponents"])].append(row["id"])
    drop = set()
    for key, points in sorted(cells.items()):
        scores, spreads, live = {}, {}, set()
        for exponents, ids in points.items():
            if all((T.trial_dir(i) / "result.json").exists() for i in ids):
                values = [T._val_f1(i) for i in ids]
                scores[exponents] = -1.0 if None in values else sum(values) / len(values)
                spreads[exponents] = 0.0 if None in values else statistics.pstdev(values)
            if any(begun(i) for i in ids):
                live.add(exponents)
        keep = set(live)
        complete = {e: s for e, s in scores.items()}
        if complete:
            move = T.final_hybrid_step(complete, spreads, axis_only=True)
            if move[0] == "want":
                keep |= set(move[1])
        else:
            zero = next(iter(points))
            zero = (0,) * len(zero)
            keep |= {zero, *T._axis_neighbours(zero)}
        if dataset in T.FINAL_COMPONENT_DATASETS:
            zero_ids = points.get((0,) * len(next(iter(points))), [])
            if zero_ids:
                start = T.read_json(T.trial_dir(zero_ids[0]) / "spec.json")["train"]["learning_rates"]
                steps = []
                for group in sorted(start):
                    base = decisions.get((T.final_base_of(key[0], group), key[1], key[2]))
                    if base is None:
                        steps = None
                        break
                    steps.append(round(math.log(base["rates"]["all"] / start[group], 3)))
                if steps is not None:
                    keep.add(tuple(steps))
        gone = [e for e in points if e not in keep and not any(begun(i) for i in points[e])]
        n = sum(len(points[e]) for e in gone)
        print(f"{dataset} {key}: {len(points)} points ({len(scores)} complete, {len(live)} begun); "
              f"{'taking back' if apply else 'would take back'} {len(gone)} points / {n} fits")
        for e in gone:
            drop |= set(points[e])
    total += len(drop)
    if apply and drop:
        hold.mkdir(exist_ok=True)
        for identifier in drop:
            for entry in entries.get(identifier, []):
                try:
                    shutil.move(str(entry), str(hold / entry.name))
                except FileNotFoundError:
                    pass
            (T.trial_dir(identifier) / "queued").unlink(missing_ok=True)
        backup = path.with_name("trials.before_axis_only_20261122.jsonl")
        if not backup.exists():
            backup.write_text(path.read_text())
        temporary = path.with_suffix(".tmp")
        temporary.write_text("".join(T.canonical_json(row) + "\n" for row in rows if row["id"] not in drop))
        temporary.replace(path)
print(f"{total} unbegun fits {'taken back' if apply else 'would be taken back'}")
