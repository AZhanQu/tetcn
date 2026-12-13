"""Dry run of the within-1-SD rule for hybrids (user, Nov 18): what each hybrid setting does under it, and which
queued points have not started and are no longer wanted.  .venv/bin/python slurm/final_1sd_dryrun.py [apply]
With apply (drivers stopped): removes those unstarted points from the queue and the trial list. Running and
finished fits, and every point with at least one started fit, are left alone. No Slurm job is touched."""
import collections
import statistics
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

apply = len(sys.argv) > 1 and sys.argv[1] == "apply"
entries = collections.defaultdict(list)
for entry in (T.RUNS_ROOT / "queue").iterdir():
    if entry.name.endswith(".json"):
        entries[entry.name.split("_")[2][:-5]].append(entry)


def begun(identifier):
    directory = T.trial_dir(identifier)
    claim = T.RUNS_ROOT / "claims" / identifier
    return ((directory / "result.json").exists() or (directory / "log.txt").exists()
            or (claim.exists() and time.time() - claim.stat().st_mtime < T.STALE_CLAIM_SECONDS))


for dataset in T.FINAL_DATASETS:
    study = T.Study(f"final_{dataset}", priority=100)
    path = study.directory / "trials.jsonl"
    drop = set()
    for key, points in sorted(T._final_existing_points(study).items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        if key[0] in T.FINAL_BASE or key[1] in T.FINAL_PAUSED_BUDGETS:
            continue
        if not any(begun(i) for ids in points.values() for i in ids):
            print(f"{dataset} {key}: not started; left as it is ({len(points)} points queued)")
            continue
        scores, spreads, partial, unstarted = {}, {}, [], []
        for exponents, ids in points.items():
            values = [T._val_f1(i) if (T.trial_dir(i) / "result.json").exists() else "open" for i in ids]
            if "open" not in values:
                scores[exponents] = -1.0 if None in values else statistics.fmean(values)
                spreads[exponents] = 0.0 if None in values else statistics.pstdev(values)
            elif any(begun(i) for i in ids):
                partial.append(exponents)
            else:
                unstarted.append(exponents)
        move = T.final_hybrid_step(scores, spreads)
        old_best = max(scores, key=scores.get)
        if move[0] == "done":
            _, best, centre = move
            text = (f"DONE on finished points: best {best} {scores[best]:.4f} (SD {spreads[best]:.4f}); explored centre {centre} {scores[centre]:.4f}")
            unwanted = unstarted
        else:
            text = f"continues: {len(move[1])} points wanted, of which {len([w for w in move[1] if w in points])} already queued or running"
            unwanted = [e for e in unstarted if e not in move[1]]
        fits = sum(len(points[e]) for e in unwanted)
        print(f"{dataset} {key}: {len(scores)} points finished, {len(partial)} in progress, {len(unstarted)} not started | {text} | "
              f"unstarted points no longer wanted: {len(unwanted)} ({fits} fits)")
        for exponents in unwanted:
            drop |= set(points[exponents])
    print(f"{dataset}: {len(drop)} unstarted fits {'removed' if apply else 'would be removed'}")
    if apply and drop:
        rows = list(T.read_jsonl(path))
        for identifier in drop:
            for entry in entries.get(identifier, []):
                entry.unlink(missing_ok=True)
            (T.trial_dir(identifier) / "queued").unlink(missing_ok=True)
        path.with_suffix(".before_1sd_20261118.jsonl").write_text(path.read_text())
        temporary = path.with_suffix(".tmp")
        temporary.write_text("".join(T.canonical_json(row) + "\n" for row in rows if row["id"] not in drop))
        temporary.replace(path)
