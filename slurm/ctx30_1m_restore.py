"""Nov 28 (~12:10 PM PST), user: "Let's unpause 1M on GPUs but keep it behind context 15 in priority." Context-30 1M fits
already in the trial lists (each setting's first round, queued before the Nov 24 pause) have their GPU entries in held
folders while their "queued" markers stay, so the drivers will not recreate them. For every unfinished context-30 1M
network fit of the current trial lists with no entry in queue/, one GPU-class entry is moved back from
queue_paused_ctx30_20261124 (preferred), queue_regrid_redo_20261122 or queue_restarted_1m_bases. Other duplicates stay
where they are. finish_first re-ranks them (950-989, behind all context-15 work).
  .venv/bin/python slurm/ctx30_1m_restore.py [--apply]"""
import collections
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

R = T.RUNS_ROOT
FOLDERS = ["queue_paused_ctx30_20261124", "queue_regrid_redo_20261122", "queue_restarted_1m_bases"]
live = set()
for name in os.listdir(R / "queue"):
    parts = name.split("_", 2)
    if len(parts) == 3 and parts[1].startswith("gpu"):  # A GPU entry already live (CPU entries of CC25's CPU-capable fits stay too).
        live.add(parts[2].rsplit(".", 1)[0])
held = collections.defaultdict(list)
for folder in FOLDERS:
    for name in sorted(os.listdir(R / folder)):
        parts = name.split("_", 2)
        if len(parts) == 3 and parts[1].startswith("gpu") and name.endswith(".json"):
            held[parts[2].rsplit(".", 1)[0]].append(R / folder / name)
plan, missing, counts = [], collections.Counter(), collections.Counter()
for dataset in ("cc25", "tls_year22", "quic22"):
    seen = set()
    for row in T.read_jsonl(R / "studies" / f"final_{dataset}" / "trials.jsonl"):
        t, i = row["tags"], row["id"]
        if i in seen or t.get("stage") != "final" or t.get("context") != 30 or t.get("budget") != 1_000_000 or t.get("arm") != "network":
            continue
        seen.add(i)
        if (T.trial_dir(i) / "result.json").exists() or i in live:
            continue
        if held.get(i):
            plan.append(held[i][0])
            counts[(dataset, t["variant"], held[i][0].parent.name)] += 1
        else:
            missing[(dataset, t["variant"])] += 1
for key, n in sorted(counts.items()):
    print(n, key)
print("to move:", len(plan), "| unfinished with no entry anywhere (the driver queues these itself if wanted):", dict(missing))
if "--apply" in sys.argv:
    moved = 0
    for path in plan:
        try:
            os.rename(path, R / "queue" / path.name)
            moved += 1
        except FileNotFoundError:
            pass
    print("moved", moved)
