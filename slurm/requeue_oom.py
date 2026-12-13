"""Dec 3 (item 2b): list, and with --apply requeue, the final-stage fits whose result.json has status "oom" (out of GPU memory after
the worker's retries). Without --apply it changes nothing. With --apply, for each listed 10M fit that is not claimed by a running
worker and has no entry in queue/:
  - result.json and every result.oom.*.json of the trial are MOVED (never deleted) into requeued_oom_<UTC stamp>/ in the trial folder;
  - the trial's `queued` marker is removed, and the pipeline's own enqueue (parts/p8_trials.py) writes a new queue entry with the
    fit's own device class and priority 990 (context 15) or 991 (context 30), so a worker claims it and the driver sees it waiting.
Non-10M fits are listed only: their priority is not decided here.

  .venv/bin/python slurm/requeue_oom.py [--runs-root DIR] [--apply]
--runs-root defaults to the live runs root (tetcn.RUNS_ROOT); tests use a throwaway folder."""
import argparse
import datetime
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--runs-root", help="runs root to read and (with --apply) change (default: the live one)")
parser.add_argument("--apply", action="store_true", help="requeue the listed 10M fits (default: list only)")
args = parser.parse_args()
if args.runs_root:
    T.RUNS_ROOT = Path(args.runs_root).resolve()
root = T.RUNS_ROOT
queue = root / "queue"
print(f"runs root: {root}   mode: {'APPLY' if args.apply else 'list only (no changes)'}")

candidates, seen = [], set()
for dataset in T.FINAL_DATASETS:
    path = root / "studies" / f"final_{dataset}" / "trials.jsonl"
    if not path.exists():
        continue
    for row in T.read_jsonl(path):
        tags = row["tags"]
        if tags.get("stage") not in ("final", T.FINAL_STEM_STAGE) or row["id"] in seen:
            continue
        seen.add(row["id"])
        result = T.trial_dir(row["id"]) / "result.json"
        if result.exists() and T.read_json(result).get("status") == "oom":
            candidates.append((dataset, tags, row["id"]))

print(f"final-stage fits with status oom: {len(candidates)}")
actions = 0
for dataset, tags, identifier in candidates:
    folder = T.trial_dir(identifier)
    spec = T.read_json(folder / "spec.json")
    device = (spec.get("resources") or {}).get("device")
    budget, context = tags["budget"], int(tags["context"])
    point = tags.get("lr_exponents")
    label = f"{dataset} {tags['variant']} {budget:,} context {context} point {point} {identifier} class {device}"
    claim = root / "claims" / identifier
    if claim.exists() and (datetime.datetime.now().timestamp() - claim.stat().st_mtime) < T.STALE_CLAIM_SECONDS:
        print(f"  REFUSED (claimed by a running worker): {label}")
        continue
    if queue.exists() and any(entry.name.endswith(f"_{identifier}.json") for entry in queue.iterdir()):
        print(f"  REFUSED (an entry is already in queue/): {label}")
        continue
    if budget != 10_000_000:
        print(f"  listed only (budget is not 10M; priority not decided here): {label}")
        continue
    priority = 990 if context == 15 else 991
    clean = {k: v for k, v in spec.items() if k not in ("id", "queued_utc")}  # Checked before anything changes.
    if T.trial_id({**clean, "pipeline_version": T.PIPELINE_VERSION}) != identifier:
        print(f"  REFUSED (its spec does not hash to this trial id): {label}")
        continue
    if not args.apply:
        print(f"  would requeue (10M, priority {priority}): {label}")
        continue
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sub = folder / f"requeued_oom_{stamp}"
    sub.mkdir()
    moved = []
    for path in [folder / "result.json", *sorted(folder.glob("result.oom.*.json"))]:
        if path.exists():
            os.rename(path, sub / path.name)
            moved.append(path.name)
    (folder / "queued").unlink(missing_ok=True)
    spec.pop("id", None)
    spec.pop("queued_utc", None)
    returned = T.enqueue(spec, priority=priority)
    assert returned == identifier, (returned, identifier)
    entry = queue / f"{priority:03d}_{device}_{identifier}.json"
    print(f"  REQUEUED: {label}; moved {moved} to {sub.name}/; new entry {entry.name}")
    actions += 1
print(f"done: {actions} requeued" if args.apply else f"listed: {len(candidates)} (dry run; nothing changed)")
