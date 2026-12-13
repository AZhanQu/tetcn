"""GPU queue-wait tracker (user, Nov 23, 1:10 AM PST: "track how long GPU jobs wait dependent on how long they are
expected to run"). Slurm does not work on rice-04, so this reads logs/drivers/slurm_snapshot.txt, which the keeper on
rice-02 rewrites every 5 minutes (fields: id|name|state|partition|cpus|gres|elapsed|left|reason|nodes). For every job
it records when it was first seen PENDING, when first seen RUNNING, its time limit (elapsed + left) and the pending
reasons seen; logs/drivers/gpu_wait.csv gets one row per job once it starts (or leaves the queue unstarted).
Wait times are good to about 5 minutes (the snapshot interval); a job submitted and started between two snapshots
shows a wait of 0. All partitions are tracked; the summary groups by partition and time limit.
Run on rice-04: setsid nohup .venv/bin/python slurm/gpu_wait_tracker.py --loop 120 >> logs/drivers/gpu_wait_tracker.out 2>&1 < /dev/null &
Summary: .venv/bin/python slurm/gpu_wait_tracker.py --summary"""
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "logs/drivers/slurm_snapshot.txt"
STATE = ROOT / "logs/drivers/gpu_wait_state.json"
CSV = ROOT / "logs/drivers/gpu_wait.csv"
FIELDS = ["job", "name", "partition", "gres", "limit_hours", "first_pending_utc", "first_running_utc", "wait_hours",
          "outcome", "reasons"]


def hours(text):
    """Slurm duration ([D-]HH:MM:SS, MM:SS, UNLIMITED) in hours; None if unreadable."""
    text = text.strip()
    if not text or text in ("UNLIMITED", "NOT_SET", "INVALID"):
        return None
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
    parts = [int(p) for p in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return days * 24 + h + m / 60 + s / 3600


def read_snapshot():
    lines = SNAPSHOT.read_text().splitlines()
    header = lines[0].split()
    taken = datetime.strptime(f"{header[1]} {header[2]}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    jobs = {}
    for line in lines[1:]:
        f = line.split("|")
        if len(f) < 10:
            continue
        elapsed, left = hours(f[6]), hours(f[7])
        limit = (elapsed or 0) + left if left is not None else None
        jobs[f[0]] = dict(name=f[1], state=f[2], partition=f[3], gres=f[5], limit=limit, reason=f[8])
    return taken, jobs


def step():
    taken, jobs = read_snapshot()
    state = json.loads(STATE.read_text()) if STATE.exists() else {"last": None, "jobs": {}}
    if state["last"] == taken.isoformat():
        return 0
    rows = []
    for job, info in jobs.items():
        rec = state["jobs"].setdefault(job, dict(name=info["name"], partition=info["partition"], gres=info["gres"],
                                                  limit=info["limit"], pending=None, running=None, reasons=[], done=False))
        if info["limit"] is not None:
            rec["limit"] = info["limit"]
        if info["state"] == "PENDING":
            rec["pending"] = rec["pending"] or taken.isoformat()
            if info["reason"] and info["reason"] not in rec["reasons"]:
                rec["reasons"].append(info["reason"])
        elif info["state"] == "RUNNING" and rec["running"] is None:
            rec["running"] = taken.isoformat()
    for job, rec in state["jobs"].items():
        if rec["done"]:
            continue
        gone = job not in jobs
        if rec["running"] is not None or gone:
            # Jobs already running when tracking began have no pending sighting: their wait is unknown.
            if rec["pending"] is not None:
                wait = ((datetime.fromisoformat(rec["running"]) - datetime.fromisoformat(rec["pending"])).total_seconds() / 3600
                        if rec["running"] else None)
                rows.append(dict(job=job, name=rec["name"], partition=rec["partition"], gres=rec["gres"],
                                 limit_hours=round(rec["limit"], 2) if rec["limit"] else "",
                                 first_pending_utc=rec["pending"], first_running_utc=rec["running"] or "",
                                 wait_hours=round(wait, 2) if wait is not None else "",
                                 outcome="started" if rec["running"] else "left queue unstarted",
                                 reasons=";".join(rec["reasons"])))
            rec["done"] = True
    if rows:
        new = not CSV.exists()
        with open(CSV, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            if new:
                writer.writeheader()
            writer.writerows(rows)
    state["last"] = taken.isoformat()
    STATE.write_text(json.dumps(state))
    return len(rows)


def summary():
    if not CSV.exists():
        print("no finished waits yet")
    else:
        rows = list(csv.DictReader(open(CSV)))
        groups = {}
        for r in rows:
            if r["wait_hours"] == "":
                continue
            groups.setdefault((r["partition"], r["limit_hours"]), []).append(float(r["wait_hours"]))
        print("partition  limit_h  jobs  median_wait_h  max_wait_h")
        for (part, limit), waits in sorted(groups.items()):
            waits.sort()
            print(f"{part:9s}  {limit:>7s}  {len(waits):4d}  {waits[len(waits) // 2]:13.2f}  {waits[-1]:10.2f}")
    if STATE.exists():
        state = json.loads(STATE.read_text())
        now = datetime.now(timezone.utc)
        waiting = [(j, r) for j, r in state["jobs"].items() if not r["done"] and r["pending"] and not r["running"]]
        for job, rec in waiting:
            print(f"still pending: {job} {rec['partition']} limit {rec['limit']} h, "
                  f"{(now - datetime.fromisoformat(rec['pending'])).total_seconds() / 3600:.2f} h so far ({';'.join(rec['reasons'])})")


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary()
    elif "--loop" in sys.argv:
        seconds = int(sys.argv[sys.argv.index("--loop") + 1])
        while True:
            try:
                n = step()
                if n:
                    print(time.strftime("%F %T"), f"{n} jobs recorded", flush=True)
            except Exception as error:
                print(time.strftime("%F %T"), "skipped:", type(error).__name__, error, flush=True)
            time.sleep(seconds)
    else:
        print(step(), "jobs recorded")
