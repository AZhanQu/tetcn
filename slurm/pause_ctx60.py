"""Keeps lr_wide_cc25 context-60 fits paused (user request, Nov 10): every 30 s, moves any queue entry for a
context-60 lr_wide trial into queue_paused_ctx60/. A restarted driver re-queues its unfinished points, so this
runs alongside it. Stop by pid; resume = move the entries back into queue/.
Run on the login node: nohup .venv/bin/python slurm/pause_ctx60.py >> logs/pause_ctx60.log 2>&1 &"""
import json, os, time
from datetime import datetime, timezone

R = os.environ["TETCN_RUNS"]
trials, paused = f"{R}/studies/lr_wide_cc25/trials.jsonl", f"{R}/queue_paused_ctx60"
os.makedirs(paused, exist_ok=True)
ctx60, size = set(), -1
while True:
    if os.path.getsize(trials) != size:
        size = os.path.getsize(trials)
        ctx60 = {d["id"] for d in map(json.loads, open(trials)) if d["tags"]["context"] == 60}
    moved = 0
    for name in os.listdir(f"{R}/queue"):
        if name.split("_", 2)[-1].rsplit(".", 1)[0] in ctx60:
            try:
                os.rename(f"{R}/queue/{name}", f"{paused}/{name}")
                moved += 1
            except FileNotFoundError:
                pass  # Claimed by a worker meanwhile.
    if moved:
        print(f"{datetime.now(timezone.utc):%F %T} paused {moved} entries", flush=True)
    time.sleep(30)
