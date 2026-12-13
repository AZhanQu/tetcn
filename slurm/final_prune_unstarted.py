"""One-off (user, Nov 15): settings above the smallest budget whose fits have not started yet are taken out of
the queue so the driver can start them again from the new rule (the same model's best rates one size down).
No Slurm job is touched; fits that are running or finished are left alone, and so is every setting with one.
Run with the drivers stopped: .venv/bin/python slurm/final_prune_unstarted.py [apply]"""
import collections
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

apply = len(sys.argv) > 1 and sys.argv[1] == "apply"
entries = collections.defaultdict(list)
for folder in ("queue", "queue_paused_10m"):
    for entry in (T.RUNS_ROOT / folder).iterdir():
        if entry.name.endswith(".json"):
            entries[entry.name.split("_")[2][:-5]].append(entry)
for dataset in T.FINAL_DATASETS:
    path = T.RUNS_ROOT / "studies" / f"final_{dataset}" / "trials.jsonl"
    rows = list(T.read_jsonl(path))
    cells = collections.defaultdict(list)
    for row in rows:
        tags = row["tags"]
        cells[(tags["variant"], tags["budget"], tags["context"])].append(row["id"])

    def begun(identifier):
        directory = T.trial_dir(identifier)
        claim = T.RUNS_ROOT / "claims" / identifier
        return ((directory / "result.json").exists() or (directory / "log.txt").exists()
                or (claim.exists() and time.time() - claim.stat().st_mtime < T.STALE_CLAIM_SECONDS))

    drop = set()
    for key, identifiers in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        if key[1] == T.FINAL_BUDGETS[0] or any(begun(i) for i in set(identifiers)):
            continue
        drop |= set(identifiers)
        print(f"{dataset}: {key} not started, {len(set(identifiers))} queued fits removed from the queue")
    if apply and drop:
        for identifier in drop:
            for entry in entries.get(identifier, []):
                entry.unlink(missing_ok=True)
            (T.trial_dir(identifier) / "queued").unlink(missing_ok=True)
        keep = [row for row in rows if row["id"] not in drop]
        path.with_suffix(".before_prune_20261115.jsonl").write_text(path.read_text())
        temporary = path.with_suffix(".tmp")
        temporary.write_text("".join(T.canonical_json(row) + "\n" for row in keep))
        temporary.replace(path)
    print(f"{dataset}: {len(drop)} fits in {'removed' if apply else 'would be removed from'} the trial list; {len(rows) - (len([r for r in rows if r['id'] in drop]))} rows kept")
