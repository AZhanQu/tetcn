"""Archive the first iGDNTE design (user, Nov 25 ~6:15 PM PST: "Lets switch all of them over to ((GDN x1) -> TE) x1 with an
Attention Residual at the end ... Let's archive current results and set this as our model for training.").

The first design (3 GDN layers -> 1 Transformer layer, three times per repeat, one attention residual per repeat) and the
second (1 GDN layer -> 1 Transformer layer per repeat, 2 / 3 / 9 repeats at 10K / 100K / 1M, one attention residual at the
end; parts/p10_studies.py FINAL_INTERLEAVED_*) share the names igdnte+te and causal_igdnte+te. Their trial ids differ (the
model spec differs), so the second design's searches start fresh once the first one's rows are out of the way.

  plan    count what would move (changes nothing)
  apply   with the three drivers and finish_first stopped: for every setting of igdnte+te and causal_igdnte+te (both arms)
          - move its rows out of trials.jsonl, decisions.jsonl, extra_points.jsonl and grid_starts.jsonl into
            *.igdnte_v1_20261125.jsonl (full copies of the four files kept as *.before_igdnte_v2_20261125.jsonl), so the new
            searches start from the usual rules (gdn <- GDN's tuned rate, encoder <- TE's, or cTE's for the causal twin);
          - move the queue entries of its fits that nobody has begun (queue/ and queue_paused_xgboost_20261125/) to
            <runs>/queue_igdnte_v1_20261125. Fits that are running are left to finish (user, Nov 23: do not cancel runs);
            their results land in their own folders and nothing reads them.
  .venv/bin/python slurm/final_igdnte_archive.py plan|apply"""
import collections
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RUNS = Path(os.environ.get("TETCN_RUNS", "/scratch/users/azq/tetcn_runs"))
DATASETS = ("cc25", "tls_year22", "quic22")
NAMES = {"igdnte+te", "causal_igdnte+te"}
TAG, BACKUP = "igdnte_v1_20261125", "before_igdnte_v2_20261125"
STALE = 300  # A claim touched within 5 minutes is a running fit (workers touch theirs every minute).
FILES = {"trials.jsonl": lambda row: row["tags"]["variant"], "decisions.jsonl": lambda row: row["cell"][0],
         "extra_points.jsonl": lambda row: row["cell"][0], "grid_starts.jsonl": lambda row: row["cell"][0]}


def drivers_running():
    listing = subprocess.run(["ps", "-u", os.environ.get("USER", "azq"), "-o", "args="], capture_output=True, text=True).stdout
    return [line for line in listing.splitlines() if line.split()[:1] and "python" in line.split()[0].rsplit("/", 1)[-1]
            and (" study final_" in line or "finish_first.py" in line)]


def split(path, write):
    """(kept, moved) line counts of a study file; with write, moves the iGDNTE lines into the archive file."""
    if not path.exists():
        return 0, 0
    kept, moved = [], []
    for line in open(path):
        if line.strip():
            (moved if FILES[path.name](json.loads(line)) in NAMES else kept).append(line if line.endswith("\n") else line + "\n")
    if write and moved:
        shutil.copy2(path, path.with_name(f"{path.stem}.{BACKUP}.jsonl"))
        with open(path.with_name(f"{path.stem}.{TAG}.jsonl"), "a") as archive:
            archive.writelines(moved)
        temporary = path.with_suffix(".jsonl.tmp")
        temporary.write_text("".join(kept))
        temporary.replace(path)
    return len(kept), len(moved)


def main(write):
    if write and drivers_running():
        sys.exit("stop the drivers and finish_first first:\n  " + "\n  ".join(drivers_running()))
    entries = collections.defaultdict(list)
    for folder in ("queue", "queue_paused_xgboost_20261125"):
        if (RUNS / folder).exists():
            for entry in os.scandir(RUNS / folder):
                parts = entry.name.split("_", 2)
                if len(parts) == 3 and entry.name.endswith(".json"):
                    entries[parts[2][:-5]].append(Path(entry.path))
    aside = RUNS / f"queue_{TAG}"
    if write:
        aside.mkdir(exist_ok=True)
    now = time.time()
    for dataset in DATASETS:
        study = RUNS / "studies" / f"final_{dataset}"
        ids = list(dict.fromkeys(json.loads(line)["id"] for line in open(study / "trials.jsonl")
                                 if line.strip() and json.loads(line)["tags"]["variant"] in NAMES))
        counts = {name: split(study / name, write) for name in FILES}
        finished = running = queued = moved = 0
        for identifier in ids:
            if (RUNS / "trials" / identifier[:2] / identifier / "result.json").exists():
                finished += 1
                continue
            try:
                live = now - (RUNS / "claims" / identifier).stat().st_mtime < STALE
            except FileNotFoundError:
                live = False
            if live:
                running += 1
                continue
            queued += 1
            for entry in entries.get(identifier, []):
                if write:
                    try:
                        os.rename(entry, aside / entry.name)
                    except FileNotFoundError:
                        continue
                moved += 1
        print(f"{dataset}: " + "; ".join(f"{name} keeps {k}, {'archived' if write else 'would archive'} {m}" for name, (k, m) in counts.items())
              + f" | fits: {finished} finished, {running} running (left to finish), {queued} not begun"
              + f" ({moved} queue entries {'moved to ' + aside.name if write else 'to move'})")


if __name__ == "__main__":
    if sys.argv[1:] not in (["plan"], ["apply"]):
        sys.exit(__doc__)
    main(sys.argv[1] == "apply")
