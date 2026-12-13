"""Turn the CPU workers over to the new build without draining the GPU workers (user, Nov 25 ~6:50 PM PST: "Can drain CPU
workers. Tell GPU workers to prioritize other fits").

The drain file (<runs>/drain) stops every worker of a code build, and the builds the CPU jobs run (d2cedbdc3f6f, 7fb5b28a98e8)
also run on GPU jobs (2021058; 2020507 and 2021035). So instead, while any CPU job that started before this loop is still
running, every sweep moves the queue entries that those old CPU workers accept (cpu, cpuv2 ... cpuv11, any*, and the plain
gpu, gpuv2, gpuv3 classes CPU workers also take) to <runs>/queue_cpu_turnover_20261125, where no worker looks. Old CPU workers
finish the fit they are running, find nothing they accept, and exit after their 30-minute idle limit; their jobs end and the
keeper submits new CPU jobs on the current build, which also take class v12 (the redesigned iGDNTE). GPU workers never take
CPU classes, so they are untouched. Nothing running is stopped (user, Nov 23: "Please do not cancel any runs").
When no running tetcn-cpu job started before the loop began (read from logs/drivers/slurm_snapshot.txt, which the keeper
rewrites every round), the entries are moved back into queue/ and the loop exits. Drivers keep writing new entries; every
sweep catches those too.
  setsid nohup .venv/bin/python slurm/cpu_turnover.py --loop 120 >> logs/drivers/cpu_turnover.out 2>&1 < /dev/null &
  .venv/bin/python slurm/cpu_turnover.py --restore     (put everything back now)"""
import datetime as D
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("TETCN_RUNS", "/scratch/users/azq/tetcn_runs"))
QUEUE, ASIDE = RUNS / "queue", RUNS / "queue_cpu_turnover_20261125"
SNAPSHOT = ROOT / "logs/drivers/slurm_snapshot.txt"
STATE = ROOT / "logs/drivers/cpu_turnover.start"
# Nov 25 ~9:15 PM PST: rye-02's network-filesystem client hangs every worker there in the worker-status scan (state D,
# lookup_slow; a fresh process on the node blocks in _gpu_workers_waiting), so its old workers can never claim again and
# its jobs never end before their time limit. Jobs on these nodes are not waited for.
HUNG_NODES = {"rye-02"}
OLD_CPU_CLASSES = {"cpu", "cpuv2", "cpuv4", "cpuv5", "cpuv6", "cpuv7", "cpuv8", "cpuv9", "cpuv10", "cpuv11",
                   "any", "anyv2", "anyv3", "gpu", "gpuv2", "gpuv3"}


def hours(text):
    text = text.strip()
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
    parts = [int(p) for p in text.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return days * 24 + parts[0] + parts[1] / 60 + parts[2] / 3600


def old_cpu_jobs(start):
    """Running tetcn-cpu jobs that began before `start` (UTC datetime), from the keeper's latest snapshot."""
    lines = SNAPSHOT.read_text().splitlines()
    head = lines[0].split()
    taken = D.datetime.strptime(f"{head[1]} {head[2]}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=D.timezone.utc)
    if taken < start:
        return None  # No snapshot since the loop began: do not decide yet.
    old = []
    for line in lines[1:]:
        f = line.split("|")
        if len(f) >= 10 and f[1] == "tetcn-cpu" and f[2] == "RUNNING" and f[9].strip() not in HUNG_NODES \
                and taken - D.timedelta(hours=hours(f[6])) < start:
            old.append(f[0])
    return old


def move(source, target, keep):
    moved = 0
    target.mkdir(exist_ok=True)
    for entry in os.scandir(source):
        parts = entry.name.split("_", 2)
        if len(parts) == 3 and entry.name.endswith(".json") and keep(parts[1]):
            try:
                os.rename(entry.path, target / entry.name)
                moved += 1
            except FileNotFoundError:
                pass
    return moved


def main():
    if "--restore" in sys.argv:
        print(time.strftime("%F %T"), "restored", move(ASIDE, QUEUE, lambda cls: True), flush=True)
        return
    if not STATE.exists():
        STATE.write_text(D.datetime.now(D.timezone.utc).isoformat())
    start = D.datetime.fromisoformat(STATE.read_text().strip())
    seconds = int(sys.argv[sys.argv.index("--loop") + 1]) if "--loop" in sys.argv else 0
    while True:
        try:
            old = old_cpu_jobs(start)
            if old == []:
                back = move(ASIDE, QUEUE, lambda cls: True)
                print(time.strftime("%F %T"), f"no CPU job from before {start:%H:%M}Z is running: {back} entries moved back; done", flush=True)
                return
            hidden = move(QUEUE, ASIDE, lambda cls: cls in OLD_CPU_CLASSES)
            print(time.strftime("%F %T"), f"old CPU jobs running: {'?' if old is None else len(old)}; {hidden} entries set aside this sweep", flush=True)
        except Exception as error:  # A half-written snapshot or a raced rename: try again next sweep.
            print(time.strftime("%F %T"), "skipped:", type(error).__name__, error, flush=True)
        if not seconds:
            return
        time.sleep(seconds)


if __name__ == "__main__":
    main()
