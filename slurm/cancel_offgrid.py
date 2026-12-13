"""Cancel the Slurm jobs that are still running fits archived by the Nov 22 re-grid (user, Nov 22, 8:25 PM PST: "Yes,
cancel the 122 off-grid results"). Works out, at the time it is run, which worker process runs which fit (worker status
files and live claims), and which Slurm job each worker process belongs to (the host, pid and job number recorded in a
result that process wrote earlier). A job is cancelled as a whole; the keeper submits a replacement, which takes
on-grid fits.
  .venv/bin/python slurm/cancel_offgrid.py            show the plan (changes nothing)
  .venv/bin/python slurm/cancel_offgrid.py --yes      scancel the jobs running only off-grid fits
  .venv/bin/python slurm/cancel_offgrid.py --yes --mixed   also jobs that run on-grid fits beside off-grid ones
                                                           (those on-grid fits start again from the queue)
Needs a node where Slurm works (rice-02); rice-04's Slurm client is down."""
import collections
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

RUNS = Path("/scratch/users/azq/tetcn_runs")
DATASETS = ["cc25", "tls_year22", "quic22"]
STALE = 1200


def rows(path):
    return [json.loads(line) for line in open(path) if line.strip()] if path.exists() else []


def main():
    now = time.time()
    listed, archived = set(), set()
    for dataset in DATASETS:
        study = RUNS / "studies" / f"final_{dataset}"
        listed |= {row["id"] for row in rows(study / "trials.jsonl")}
        archived |= {row["id"] for row in rows(study / "trials.offgrid_20261122.jsonl")}
    archived -= listed
    live = set()
    for claim in (RUNS / "claims").iterdir():
        try:
            if "." not in claim.name and now - claim.stat().st_mtime < STALE:
                live.add(claim.name)
        except FileNotFoundError:
            pass
    workers = {}  # (host, pid) -> (trial, kind of fit)
    for entry in os.scandir(RUNS / "workers"):
        try:
            status = json.load(open(entry.path))
        except Exception:
            continue
        if status.get("state") == "running" and status.get("trial") in live:
            host, pid = entry.name[:-5].rsplit("_", 1)
            trial = status["trial"]
            workers[(host, int(pid))] = (trial, "off-grid" if trial in archived else "on-grid" if trial in listed else "other")
    # The job of each worker process: from the newest result that process wrote.
    wanted, job_of = set(workers), {}
    registry = RUNS / "registry.jsonl"
    with open(registry, "rb") as stream:
        stream.seek(max(0, registry.stat().st_size - 60_000_000))
        stream.readline()
        recent = [json.loads(line) for line in stream if line.strip()]
    hosts = {host for host, _ in wanted}
    for item in reversed(recent):
        if not wanted - set(job_of):
            break
        if item.get("host") not in hosts:
            continue
        identifier = item["id"]
        try:
            head = open(RUNS / "trials" / identifier[:2] / identifier / "result.json", errors="replace").read(60_000)
        except FileNotFoundError:
            continue
        environment = head[head.find('"environment"'):]
        pid, job = re.search(r'"pid":\s*(\d+)', environment), re.search(r'"slurm_job_id":\s*"(\d+)"', environment)
        if pid and job and (item["host"], int(pid.group(1))) in wanted:
            job_of.setdefault((item["host"], int(pid.group(1))), job.group(1))
    # A worker that has not finished a fit yet has no record: it belongs to the job of the processes started with it
    # (the four or six processes of a job are started together, so their pids are within a few of each other).
    guessed = 0
    for key in sorted(wanted - set(job_of)):
        near = [(abs(key[1] - pid), job) for (host, pid), job in job_of.items() if host == key[0] and abs(key[1] - pid) <= 8]
        if near:
            job_of[key] = min(near)[1]
            guessed += 1
    jobs = collections.defaultdict(collections.Counter)
    for key, (trial, kind) in workers.items():
        jobs[job_of.get(key, "unknown")][kind] += 1
    pure = sorted(job for job, c in jobs.items() if job != "unknown" and c["off-grid"] and not c["on-grid"] and not c["other"])
    mixed = sorted(job for job, c in jobs.items() if job != "unknown" and c["off-grid"] and (c["on-grid"] or c["other"]))
    count = lambda names, kind: sum(jobs[j][kind] for j in names)  # noqa: E731
    print(f"running fits: {sum(1 for _, k in workers.values() if k == 'off-grid')} off-grid (archived), "
          f"{sum(1 for _, k in workers.values() if k == 'on-grid')} on-grid, {sum(1 for _, k in workers.values() if k == 'other')} other")
    print(f"jobs running only off-grid fits: {len(pure)} jobs, {count(pure, 'off-grid')} fits")
    print(f"jobs running both: {len(mixed)} jobs, {count(mixed, 'off-grid')} off-grid and {count(mixed, 'on-grid') + count(mixed, 'other')} other fits")
    print(f"off-grid fits whose job could not be found: {jobs['unknown']['off-grid']}  (job taken from a neighbouring process for {guessed} workers)")
    chosen = pure + (mixed if "--mixed" in sys.argv else [])
    if "--yes" not in sys.argv:
        print("\nnothing cancelled. To cancel:  .venv/bin/python slurm/cancel_offgrid.py --yes" + ("  (add --mixed for the jobs running both)" if mixed else ""))
        print("jobs:", " ".join(chosen))
        return
    if not chosen:
        print("no job to cancel")
        return
    done = subprocess.run(["scancel", *chosen], capture_output=True, text=True)
    print(f"scancel {' '.join(chosen)} -> exit {done.returncode} {done.stderr.strip()[:300]}")


if __name__ == "__main__":
    main()
