"""Move slow large-dataset fits from CPU workers to GPU jobs while GPU time is available.

CPU workers take GPU-class trials when no GPU worker is idle (GPU jobs may wait for days), but a
TLS/QUIC/TimeSeries24 hybrid fit takes 15-25 h on CPU against well under an hour on an L40S. While a
GPU job with enough time left is running, this keeps GPU_SLOTS large fits per GPU job queued or
running on the GPU: it stops the CPU fits with the most training time left, frees their claims and
renames their queue entries to the "gpuonly" class (GPU workers take those first). Entries it moved
go back to the "gpu" class when no GPU job has time left. Run on the login node:
nohup .venv/bin/python slurm/gpu_takeover.py >> logs/gpu_takeover.log 2>&1 &
"""
import glob
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone

RUNS = os.environ.get("TETCN_RUNS", "/scratch/users/azq/tetcn_runs")
DATASETS = {"quic22", "tls_year22", "timeseries24"}
GPU_SLOTS = 8                 # Large fits kept on (or queued for) each running GPU job.
MIN_GPU_HOURS = 2.5           # GPU workers stop taking trials 1.5 h before their job ends.
MIN_REMAINING_HOURS = 2.0     # Only move CPU fits with at least this much training left.
STATE = f"{RUNS}/gpu_takeover_moved.json"
STAMP = re.compile(r"^(\S+Z) epoch (\d+)", re.M)


def log(message):
    print(f"{datetime.now():%F %T} {message}", flush=True)


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "") + "Z"


def parse_time(text):
    return datetime.fromisoformat(text.rstrip("Z")).replace(tzinfo=timezone.utc).timestamp()


def ssh(host, command):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, command],
                          capture_output=True, text=True, timeout=60).stdout.strip()


def hours(limit):
    days, _, rest = limit.rpartition("-")
    parts = [int(p) for p in rest.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return (int(days) if days else 0) * 24 + parts[0] + parts[1] / 60 + parts[2] / 3600


def gpu_jobs_with_time():
    out = subprocess.run(["squeue", "-u", os.environ.get("USER", "azq"), "-p", "gpu", "-t", "R", "-h", "-o", "%i %L %j"],
                         capture_output=True, text=True).stdout.split("\n")
    # The solo job's GPU is not shared: leave it out of slot and memory accounting.
    jobs = [(hours(line.split()[1]), line.split()[0]) for line in out if line.strip() and "gpusolo" not in line]
    return [job for left, job in sorted(jobs, reverse=True) if left >= MIN_GPU_HOURS]


def queue_entry(trial):
    found = glob.glob(f"{RUNS}/queue/*_{trial}.json")
    return found[0] if found else None


def large_fits():
    """(trial, worker status path, status, spec, log text) for every running large-dataset fit: a fresh
    (heartbeated) claim, and of the worker files naming the trial the one that started it last (status
    files of killed workers still say running)."""
    latest = {}
    for path in glob.glob(f"{RUNS}/workers/*.json"):
        try:
            status = json.load(open(path))
            fresh = time.time() - os.stat(f"{RUNS}/claims/{status['trial']}").st_mtime < 1200
        except (OSError, ValueError, KeyError):
            continue
        if status.get("state") == "running" and fresh and status.get("since", "") > latest.get(status["trial"], ("",))[0]:
            latest[status["trial"]] = (status.get("since", ""), path, status)
    for _, path, status in latest.values():
        try:
            directory = f"{RUNS}/trials/{status['trial'][:2]}/{status['trial']}"
            spec = json.load(open(f"{directory}/spec.json"))
            text = open(f"{directory}/log.txt").read()
        except (OSError, ValueError, KeyError):
            continue
        if spec.get("kind") == "fit" and spec["data"]["dataset"] in DATASETS and not os.path.exists(f"{directory}/result.json"):
            yield status["trial"], path, status, spec, text


CPU_EVAL_HOURS = {"quic22": 4.5, "tls_year22": 4.5}  # Final evaluation of a 4.5M-window subsample on CPU.


def remaining_hours(trial, spec, text):
    directory = f"{RUNS}/trials/{trial[:2]}/{trial}"
    if os.path.exists(f"{directory}/history.csv") and os.path.exists(f"{directory}/checkpoint.pt"):
        # Training done, evaluating: a GPU worker resumes from the checkpoint and evaluates in minutes.
        elapsed = (time.time() - os.stat(f"{directory}/checkpoint.pt").st_mtime) / 3600
        return max(0.0, CPU_EVAL_HOURS.get(spec["data"]["dataset"], 0.0) - elapsed)
    starts = re.findall(r"^(\S+Z) start on", text, re.M)
    if not starts:
        return 0.0
    start = parse_time(starts[-1])
    epochs = [(parse_time(t), int(e)) for t, e in STAMP.findall(text) if parse_time(t) >= start]
    total = spec["train"]["epochs"]
    if not epochs:
        return total * (time.time() - start) / 3600  # Not one epoch yet: a lower bound per epoch.
    stamp, epoch = epochs[-1]
    return (total - epoch) * (stamp - start) / epoch / 3600


def safe_to_stop(host, pid):
    """The Slurm job and its other work survive stopping this process (it is not the last live child
    of a job that also runs srun steps). Returns (safe, job)."""
    info = ssh(host, f"pp=$(ps -o ppid= -p {pid}); echo $(tr '\\0' '\\n' < /proc/{pid}/environ 2>/dev/null | grep ^SLURM_JOB_ID= | cut -d= -f2);"
                     f" ps --ppid $pp -o stat=,pid= | grep -v '^Z' | grep -vc ' {pid}$'").split("\n")
    if len(info) < 2 or not info[0]:
        return False, None
    job, siblings = info[0], int(info[1] or 0)
    if siblings:
        return True, job
    steps = subprocess.run(["squeue", "-s", "-j", job, "-h", "-o", "%i"], capture_output=True, text=True).stdout.split()
    return not [s for s in steps if not s.endswith((".batch", ".extern"))], job


def load_moved():
    try:
        return set(json.load(open(STATE)))
    except (OSError, ValueError):
        return set()


MAX_OOM_TRIES = 8  # A model that runs out of memory this often counts as too large for the GPU...
MAX_OOM_RECORDS = 400  # ...counting only tries that got past MIN_OOM_SECONDS (a worker on a full GPU fails
MIN_OOM_SECONDS = 120  # each trial it takes within seconds), but never more than MAX_OOM_RECORDS in all.
RETRY_PRIORITY = 20  # Requeued out-of-memory trials run before the grid batches they hold up.


HOPELESS_GIB = float("inf")  # Was 8: CC25 TCNTE at context 2430 (11.3 GiB attention) does fit a nearly empty GPU.  # A single allocation this large (CC25 attention at context 2430 asks for 11.3 GiB) is the
# model, not a crowded GPU: such out-of-memory results are final (the grid scores the fit 0, as for any failure).
ALLOCATION = re.compile(r"Tried to allocate ([0-9.]+) GiB")


OWN_MEMORY = re.compile(r"this process has ([0-9.]+) GiB memory in use")
TOO_LARGE_GIB = 30.0  # The fit's own process already held this much when it ran out: it cannot fit a 44 GiB GPU.


GPU_CAPACITY = re.compile(r"total capacity of ([0-9.]+) GiB")


def too_large(record):
    """The fit's own memory plus the allocation it failed on exceed the whole GPU."""
    error = record.get("error", "")
    own, asked, total = OWN_MEMORY.search(error), re.search(r"Tried to allocate ([0-9.]+) (GiB|MiB)", error), GPU_CAPACITY.search(error)
    if not (own and asked and total):
        return False
    asked_gib = float(asked.group(1)) / (1024 if asked.group(2) == "MiB" else 1)
    return float(own.group(1)) >= TOO_LARGE_GIB and float(own.group(1)) + asked_gib > float(total.group(1))


def oversized(record):
    found = ALLOCATION.search(record.get("error", ""))
    return bool(found) and float(found.group(1)) >= HOPELESS_GIB


def finalize_oversized():
    """Queued trials whose latest out-of-memory record is oversized get that record as their result."""
    for entry in glob.glob(f"{RUNS}/queue/*.json"):
        trial = os.path.basename(entry).split("_", 2)[2][:-5]
        directory = f"{RUNS}/trials/{trial[:2]}/{trial}"
        records = sorted(glob.glob(f"{directory}/result.oom.*.json"), key=lambda p: int(p.split(".")[-2]))
        if not records or fresh_claim(trial) or os.path.exists(f"{directory}/result.json"):
            continue
        try:
            found = [r for r in (json.load(open(p)) for p in records) if oversized(r) or too_large(r)]
            spec = json.load(open(f"{directory}/spec.json"))
        except (OSError, ValueError):
            continue
        if not found:  # Any try that got as far as the oversized allocation shows the model cannot fit.
            continue
        record = found[-1]
        record["status"] = "oom"
        record["too_large"] = too_large(record)
        with open(f"{directory}/result.json", "w") as stream:
            json.dump(record, stream)
        summary = {"id": trial, "kind": spec["kind"], "status": "oom", "dataset": spec.get("data", {}).get("dataset"),
                   "seconds": round(record.get("wall_seconds", 0), 2), "host": record.get("environment", {}).get("host"),
                   "device": "cuda", "finished_utc": utc_now()}
        with open(f"{RUNS}/registry.jsonl", "a") as stream:
            stream.write(json.dumps(summary) + "\n")
        os.unlink(entry)
        with open(f"{directory}/log.txt", "a") as stream:
            stream.write(f"{utc_now()} final: out of GPU memory with a {ALLOCATION.search(record['error']).group(1)} GiB allocation (too large for a GPU)\n")
        log(f"final out-of-memory result for {trial} (oversized allocation)")


def retry_gpu_ooms(jobs):
    """Out-of-memory results on a GPU are mostly an artifact of eight processes sharing it: keep each
    record as result.oom.<n>.json and put the trial back in the queue as class "gpuonly", so it runs
    again in one of the regular GPU worker slots (a fit whose training finished only re-evaluates its
    checkpoint), up to MAX_OOM_TRIES times. (Running retries as extra srun steps on the GPU with the
    most free memory overloaded the GPUs and set off a cascade of further out-of-memory results.)"""
    seen = set()
    for line in open(f"{RUNS}/registry.jsonl"):
        if '"oom"' not in line and '"failed"' not in line:
            continue
        trial = json.loads(line)["id"]
        if trial in seen:
            continue
        seen.add(trial)
        directory = f"{RUNS}/trials/{trial[:2]}/{trial}"
        try:
            record = json.load(open(f"{directory}/result.json"))
        except (OSError, ValueError):
            continue
        oom = record.get("status") == "oom" or (record.get("status") == "failed" and any(text in record.get("error", "") for text in ("out of memory", "ALLOC_FAILED")))
        records = glob.glob(f"{directory}/result.oom.*.json")
        tries = len(records)
        earlier = [json.load(open(path)) for path in records]
        real = sum(1 for r in earlier if r.get("wall_seconds", 0) >= MIN_OOM_SECONDS)
        if oom and record.get("device") == "cuda" and too_large(record) and not record.get("too_large"):
            record["too_large"] = True  # Final; the grid marks a point whose fits all end this way infeasible.
            with open(f"{directory}/result.json", "w") as stream:
                json.dump(record, stream)
            with open(f"{directory}/log.txt", "a") as stream:
                stream.write(f"{utc_now()} final: out of GPU memory with {OWN_MEMORY.search(record['error']).group(1)} GiB held by the fit itself (too large for the GPU)\n")
            log(f"final out-of-memory result for {trial} (the fit alone needs more than the GPU)")
            continue
        if record.get("too_large"):
            continue
        if fresh_claim(trial):
            continue  # The worker still holds the trial: it deletes its queue entry after writing the result, and
            # would delete a requeued entry of the same name too (that stranded several fits).
        if not oom or record.get("device") != "cuda" or any(oversized(r) for r in earlier + [record]) or real >= MAX_OOM_TRIES or tries >= MAX_OOM_RECORDS or queue_entry(trial):
            continue
        os.rename(f"{directory}/result.json", f"{directory}/result.oom.{tries}.json")
        with open(f"{RUNS}/queue/{RETRY_PRIORITY:03d}_gpuonly_{trial}.json", "w") as stream:
            json.dump({"id": trial, "device": "gpuonly", "priority": RETRY_PRIORITY}, stream)
        with open(f"{directory}/log.txt", "a") as stream:
            stream.write(f"{utc_now()} requeued for a GPU worker after running out of GPU memory (try {tries + 1})\n")
        log(f"requeued {trial} (ran out of GPU memory, try {tries + 1}) as gpuonly")


GPU_FIRST = {"quic22", "tls_year22"}  # Hybrid fits are 15-25x faster on a GPU than on CPU.
ROUTED_PRIORITY = 31
RELEASED = f"{RUNS}/gpu_takeover_released.json"  # QUIC/TLS fits handed back to idle CPU workers.
CPU_CLASSES = ("cpu", "cpuv2", "any", "anyv2", "anyv3", "gpu", "gpuv2", "gpuv3")
CPU_BACKLOG = 12  # Keep at least this many unclaimed trials CPU workers can take.
CPU_MAX_CC25_CONTEXT = 810  # CC25 fits with this context or longer run on GPUs only (TCNTE at 810: 10.6 h CPU vs 0.34 h GPU).
GRID_PRIORITY = {"quic22": 32, "tls_year22": 33}  # 30 + DATASET_PRIORITY in tetcn.py.


def fresh_claim(trial):
    """Claimed by a live worker: its heartbeat touches the claim every minute. Five minutes (not the workers'
    20-minute takeover) lets a dead worker's GPU-only fit be routed before a CPU worker can take it over."""
    try:
        return time.time() - os.stat(f"{RUNS}/claims/{trial}").st_mtime < 300
    except FileNotFoundError:
        return False


def release_to_cpu(moved, released):
    """With the GPU partition crowded, the routed QUIC/TLS backlog takes days on the GPUs while CPU
    workers run out of other work. Hand them queued QUIC/TLS fits (slow on CPU, but better than idle)
    whenever fewer than CPU_BACKLOG unclaimed trials are left that a CPU worker can take."""
    backlog, routed = 0, []
    for entry in sorted(glob.glob(f"{RUNS}/queue/*.json")):
        prefix, cls, rest = os.path.basename(entry).split("_", 2)
        trial = rest[:-5]
        if fresh_claim(trial):
            continue
        if cls in CPU_CLASSES:
            backlog += 1
        elif cls in ("gpuonly", "gpuhold") and int(prefix) == ROUTED_PRIORITY and trial in moved:
            routed.append((entry, prefix, rest, trial))
    for entry, prefix, rest, trial in routed[:max(0, CPU_BACKLOG - backlog)]:
        try:
            dataset = json.load(open(f"{RUNS}/trials/{trial[:2]}/{trial}/spec.json"))["data"]["dataset"]
        except (OSError, ValueError, KeyError):
            continue
        if dataset not in GRID_PRIORITY:
            continue
        os.rename(entry, f"{RUNS}/queue/{GRID_PRIORITY[dataset]:03d}_gpuv3_{rest}")
        moved.discard(trial)
        released.add(trial)
        log(f"CPU workers short of work: {trial} ({dataset}) released to class gpuv3")


def route_queued_to_gpu(moved, released=frozenset(), quic_tls=True):
    """Queue priorities put every TimeSeries24 fit before any QUIC/TLS fit, so with a deep TimeSeries24
    queue the QUIC/TLS grids stall. While GPU time is available, queued QUIC/TLS fits go to the GPU
    workers ("gpuonly", which they take first) and the CPU workers keep TimeSeries24."""
    for entry in glob.glob(f"{RUNS}/queue/*.json"):
        prefix, cls, rest = os.path.basename(entry).split("_", 2)
        trial = rest[:-5]
        if cls not in ("gpu", "gpuv2", "gpuv3") and not (cls == "gpuonly" and int(prefix) > ROUTED_PRIORITY):
            continue
        if fresh_claim(trial) or trial in released:  # A stale claim (its worker was killed) does not count.
            continue
        try:
            data = json.load(open(f"{RUNS}/trials/{trial[:2]}/{trial}/spec.json"))["data"]
        except (OSError, ValueError, KeyError):
            continue
        dataset = data["dataset"]
        if dataset == "cc25" and data["context"] >= CPU_MAX_CC25_CONTEXT and cls != "gpuonly":
            # ~30x faster on a GPU; at context 2430 two on one 4-fit CPU job also exceed its 36G memory.
            os.rename(entry, f"{RUNS}/queue/{prefix}_gpuonly_{rest}")
            moved.add(trial)
        elif dataset in GPU_FIRST and quic_tls:
            # Workers sort by priority before class: take the TimeSeries24 grid priority (31; "gpuonly"
            # sorts before "gpuv2"), so GPU workers run these after CC25 but before TimeSeries24.
            os.rename(entry, f"{RUNS}/queue/{min(int(prefix), ROUTED_PRIORITY):03d}_gpuonly_{rest}")
            moved.add(trial)


GPU_MEMORY_BUDGET_GB = 40.0  # Per running GPU job (an L40S has 44 GiB usable).
SPECS = {}


def gpu_memory_gb(trial):
    """Rough training memory of a fit on a GPU: about 2.5 float32 attention matrices (batch x heads x context^2)
    per Transformer layer, plus ~2 GB (CC25 TCNTE at context 810: 6 layers ~24 GB, 1 layer ~7-10 GB measured)."""
    if trial not in SPECS:
        try:
            SPECS[trial] = json.load(open(f"{RUNS}/trials/{trial[:2]}/{trial}/spec.json"))
        except (OSError, ValueError):
            return 2.0
    spec = SPECS[trial]
    model, context = spec.get("model") or {}, (spec.get("data") or {}).get("context") or 0
    attention = 128 * (model.get("num_heads") or 0) * context ** 2 * 4 / 2 ** 30
    layers = model.get("te_layers") or 0
    # TCN activations: ~10 float32 tensors of batch x context x width per block (CC25 TCN at context 810,
    # width 295, 12 blocks measured 18 GB; erring high only holds a fit back).
    tcn = 10 * 128 * context * (model.get("tcn_width") or 0) * (model.get("tcn_blocks") or 0) * 4 / 2 ** 30
    # Measured on L40S: light fits 0.5-2 GB; CC25 TCNTE at context 810 ~7-10 GB (1 layer), ~24 GB (6 layers).
    heavy = 3.0 if layers and attention >= 0.1 else 0.0
    return min(36.0, 1.5 + heavy + 2.5 * layers * attention + tcn)  # 2-layer context-2430 TCNTE fits in 44 GB.


def admit_by_memory(jobs, moved):
    """Eight workers share each GPU, and several long-context attention fits on one GPU exhaust its memory
    (the rest then fail and retry for hours). Hold queued memory-heavy fits (class "gpuhold", which no
    worker takes) so that the estimated memory of running plus takeable GPU fits stays within budget;
    release them, in queue order, as memory frees up. Changes only when fits run, not what they compute."""
    running_jobs = [line for line in subprocess.run(["squeue", "-u", os.environ.get("USER", "azq"), "-p", "gpu", "-t", "R", "-h", "-o", "%i %j"],
                                                     capture_output=True, text=True).stdout.split("\n") if line.strip() and "gpusolo" not in line]
    budget = GPU_MEMORY_BUDGET_GB * max(len(jobs), len(running_jobs))  # Jobs near their end still hold their GPU.
    used = 0.0
    for path in glob.glob(f"{RUNS}/workers/*.json"):
        try:
            status = json.load(open(path))
        except (OSError, ValueError):
            continue
        if status.get("kind") == "gpu" and status.get("state") == "running" and fresh_claim(status.get("trial", "")):
            used += gpu_memory_gb(status["trial"])
    open_entries, held = [], []
    for entry in sorted(glob.glob(f"{RUNS}/queue/*.json")):
        prefix, cls, rest = os.path.basename(entry).split("_", 2)
        trial = rest[:-5]
        if fresh_claim(trial) or cls not in ("gpuonly", "gpuhold"):
            continue
        need = gpu_memory_gb(trial)
        if need < HEAVY_GB:
            continue
        if need >= HUGE_GB:  # Needs most of a GPU: only the solo GPU job runs it.
            os.rename(entry, f"{RUNS}/queue/{prefix}_gpuhuge_{rest}")
            moved.add(trial)
            continue
        (held if cls == "gpuhold" else open_entries).append((entry, prefix, rest, trial, need))
    # Takeable heavy entries count as committed: keep the first ones that fit, hold the rest. At most one
    # fit that needs most of a GPU is open at a time, so it cannot block the fits that do fit beside others.
    huge = 0
    for entry, prefix, rest, trial, need in open_entries:
        if used + need <= budget and (need < HUGE_GB or not huge):
            used += need
            huge += need >= HUGE_GB
        else:
            os.rename(entry, f"{RUNS}/queue/{prefix}_gpuhold_{rest}")
            moved.add(trial)
    for entry, prefix, rest, trial, need in held:
        if (used + need <= budget or used == 0) and (need < HUGE_GB or not huge):
            os.rename(entry, f"{RUNS}/queue/{prefix}_gpuonly_{rest}")
            used += need
            huge += need >= HUGE_GB
    feed_solo()
    waiting = bool(open_entries or held or glob.glob(f"{RUNS}/queue/*_gpuhuge_*.json"))
    CC25_FOCUS["on"] = waiting
    limit_light_fits(len(running_jobs), cc25_waiting=waiting, moved=moved, cc25_open=bool(open_entries) or bool(
        [e for e in glob.glob(f"{RUNS}/queue/0[23]0_gpuonly_*.json") if not fresh_claim(os.path.basename(e).split("_", 2)[2][:-5])]))
    timeseries_off_gpu(waiting)


LIGHT_SLOTS = 0  # GPU slots per job QUIC/TLS may fill while CC25 GPU fits wait (user, Oct 28: focus compute on CC25).
CC25_FOCUS = {"on": False}  # Set each sweep: CC25 GPU fits are waiting.


def timeseries_off_gpu(focus):
    """While CC25 GPU fits wait, queued TimeSeries24 fits (and QUIC/TLS fits released to CPUs) run on CPU workers only (class "cpu", which GPU
    workers do not take); afterwards they go back to "gpuv3", which both take. Running fits are untouched."""
    for entry in glob.glob(f"{RUNS}/queue/*.json"):
        prefix, cls, rest = os.path.basename(entry).split("_", 2)
        trial = rest[:-5]
        if (cls not in ("gpu", "gpuv2", "gpuv3", "anyv3") if focus else cls != "cpu") or fresh_claim(trial):
            continue
        gpu_memory_gb(trial)  # Caches the spec.
        if (SPECS.get(trial, {}).get("data") or {}).get("dataset") not in ("timeseries24", "quic22", "tls_year22"):
            continue  # QUIC/TLS fits handed to CPU workers (class gpuv3) were also being taken by GPU workers.
        os.rename(entry, f"{RUNS}/queue/{prefix}_{'cpu' if focus else 'gpuv3'}_{rest}")


def limit_light_fits(n_jobs, cc25_waiting, moved, cc25_open=False):
    """Keep GPU slots free for CC25: while heavy CC25 fits wait, only LIGHT_SLOTS per GPU job may run
    QUIC/TLS fits; the rest of their queue is held (class "gpuhold") and released once CC25 catches up."""
    running = 0
    for path in glob.glob(f"{RUNS}/workers/*.json"):
        try:
            status = json.load(open(path))
        except (OSError, ValueError):
            continue
        trial = status.get("trial", "")
        if status.get("kind") == "gpu" and status.get("state") == "running" and fresh_claim(trial):
            gpu_memory_gb(trial)  # Caches the spec.
            if (SPECS.get(trial, {}).get("data") or {}).get("dataset") in GPU_FIRST:
                running += 1
    idle = 0  # Idle GPU workers exit after an hour and end their job: never leave them without work.
    for path in glob.glob(f"{RUNS}/workers/oat-*.json"):
        try:
            status = json.load(open(path))
        except (OSError, ValueError):
            continue
        if status.get("kind") == "gpu" and status.get("state") == "idle" and time.time() - os.stat(path).st_mtime < 600:
            idle += 1
    if cc25_waiting:
        # No QUIC/TLS for idle workers while CC25 fits wait: they fill the memory those fits need (Oct 29). An idle
        # worker may exit after an hour, but the job lives while its CC25 fits run, and memory caps those anyway.
        idle = 0
    room = max(idle, LIGHT_SLOTS * n_jobs - running) if cc25_waiting else 10 ** 9
    for entry in sorted(glob.glob(f"{RUNS}/queue/{ROUTED_PRIORITY:03d}_gpu*_*.json")):
        prefix, cls, rest = os.path.basename(entry).split("_", 2)
        trial = rest[:-5]
        if cls not in ("gpuonly", "gpuhold") or fresh_claim(trial):
            continue
        gpu_memory_gb(trial)
        if (SPECS.get(trial, {}).get("data") or {}).get("dataset") not in GPU_FIRST:
            continue
        if room > 0:
            room -= 1
            if cls == "gpuhold":
                os.rename(entry, f"{RUNS}/queue/{prefix}_gpuonly_{rest}")
        elif cls == "gpuonly":
            os.rename(entry, f"{RUNS}/queue/{prefix}_gpuhold_{rest}")
            moved.add(trial)


HEAVY_GB = 4.0  # Fits estimated below this are never held.
HUGE_GB = 30.0  # Fits needing most of a GPU (CC25 TCNTE at context 2430).


def feed_solo(any_size=False):
    """The solo GPU takes the next held heavy fit whenever it has no context-2430 fit waiting (any GPU-only
    fit, heavy or not, when no shared GPU job is running: nothing else could run it)."""
    if any(not fresh_claim(os.path.basename(e).split("_", 2)[2][:-5]) for e in glob.glob(f"{RUNS}/queue/*_gpuhuge_*.json")):
        return
    for entry in sorted(glob.glob(f"{RUNS}/queue/*_gpu*_*.json")):
        prefix, cls, rest = os.path.basename(entry).split("_", 2)
        if cls in ("gpuhold", "gpuonly") and not fresh_claim(rest[:-5]) and (any_size or gpu_memory_gb(rest[:-5]) >= HEAVY_GB):
            os.rename(entry, f"{RUNS}/queue/{prefix}_gpuhuge_{rest}")
            return


def solo_running():
    return "tetcn-gpusolo" in subprocess.run(["squeue", "-u", os.environ.get("USER", "azq"), "-t", "R", "-h", "-o", "%j"],
                                             capture_output=True, text=True).stdout.split()


def ensure_solo_job():
    """Keep one solo GPU job (workers that take only class "gpuhuge") submitted while such fits wait."""
    if not glob.glob(f"{RUNS}/queue/*_gpuhuge_*.json"):
        return
    names = subprocess.run(["squeue", "-u", os.environ.get("USER", "azq"), "-h", "-o", "%j"],
                           capture_output=True, text=True).stdout.split()
    if "tetcn-gpusolo" in names:
        return
    out = subprocess.run(["sbatch", "--job-name=tetcn-gpusolo", "--export=ALL,TETCN_GPU_SOLO=1,PROCS=1,IDLE=240",
                          "/home/users/azq/tetcn/slurm/gpu_worker.sbatch"], capture_output=True, text=True)
    log(f"submitted solo GPU job for context-2430 fits: {out.stdout.strip()} {out.stderr.strip()}")
    # Let it start before this account's other pending GPU jobs (users may only lower their own priority).
    pending = subprocess.run(["squeue", "-u", os.environ.get("USER", "azq"), "-p", "gpu", "-t", "PD", "-h", "-o", "%i %j"],
                             capture_output=True, text=True).stdout.split("\n")
    for line in pending:
        if line.strip() and "gpusolo" not in line:
            subprocess.run(["scontrol", "update", f"jobid={line.split()[0]}", "nice=10"], capture_output=True)


def sweep():
    moved = load_moved()
    jobs = gpu_jobs_with_time()
    finalize_oversized()
    ensure_solo_job()
    if jobs:
        retry_gpu_ooms(jobs)
    if not jobs:  # No GPU time: send entries this script moved back to the shared class.
        solo = solo_running()  # Heavy fits (10 h on CPU, and too big for a CPU job) then wait for the solo GPU.
        if solo:
            route_queued_to_gpu(moved, quic_tls=False)  # Long-context CC25 fits still go to GPU classes only.
            feed_solo(any_size=True)
        heavy = lambda path: gpu_memory_gb(os.path.basename(path).split("_", 2)[2][:-5]) >= HEAVY_GB
        for entry in glob.glob(f"{RUNS}/queue/*_gpuhold_*.json"):
            heavy(entry)  # Caches the spec.
            data = SPECS.get(os.path.basename(entry).split("_", 2)[2][:-5], {}).get("data") or {}
            if data.get("dataset") == "cc25" and (data.get("context") or 0) >= CPU_MAX_CC25_CONTEXT:
                continue
            if not (solo and heavy(entry)):
                os.rename(entry, entry.replace("_gpuhold_", "_gpuonly_"))
        for trial in sorted(moved):
            entry = queue_entry(trial)
            if solo and entry and heavy(entry):
                continue
            gpu_memory_gb(trial)  # Caches the spec.
            data = SPECS.get(trial, {}).get("data") or {}
            if data.get("dataset") == "cc25" and (data.get("context") or 0) >= CPU_MAX_CC25_CONTEXT:
                continue  # GPU-only by policy (the driver queues these as "gpuonly"); they wait for a GPU.
            if entry and "_gpuonly_" in entry and not os.path.exists(f"{RUNS}/claims/{trial}"):
                prefix, _, rest = os.path.basename(entry).split("_", 2)
                try:
                    dataset = json.load(open(f"{RUNS}/trials/{trial[:2]}/{trial}/spec.json"))["data"]["dataset"]
                except (OSError, ValueError, KeyError):
                    dataset = None
                if int(prefix) == ROUTED_PRIORITY and dataset in GRID_PRIORITY:
                    prefix = f"{GRID_PRIORITY[dataset]:03d}"  # Undo route_queued_to_gpu's priority.
                os.rename(entry, f"{RUNS}/queue/{prefix}_gpuv3_{rest}")  # Non-CC25 fits need v3 workers.
                log(f"no GPU time left: {trial} back to class gpuv3")
                moved.discard(trial)
        json.dump(sorted(moved), open(STATE, "w"))
        return
    try:
        released = set(json.load(open(RELEASED)))
    except (OSError, ValueError):
        released = set()
    route_queued_to_gpu(moved, released)
    release_to_cpu(moved, released)
    admit_by_memory(jobs, moved)
    json.dump(sorted(t for t in released if queue_entry(t)), open(RELEASED, "w"))
    running = list(large_fits())
    on_gpu = sum(1 for _, _, status, _, _ in running if status.get("kind") == "gpu")
    waiting = sum(1 for p in glob.glob(f"{RUNS}/queue/*_gpuonly_*.json")
                  if not os.path.exists(f"{RUNS}/claims/{p.rsplit('_', 1)[1][:-5]}"))
    deficit = GPU_SLOTS * len(jobs) - on_gpu - waiting
    if CC25_FOCUS["on"]:  # GPU slots are kept for CC25: no QUIC/TLS/TimeSeries24 fit is moved off a CPU.
        json.dump(sorted(moved), open(STATE, "w"))
        return
    candidates = sorted(((remaining_hours(trial, spec, text), trial, path, spec) for trial, path, status, spec, text in running
                         if status.get("kind") != "gpu"), reverse=True)
    for left, trial, path, spec in candidates:
        directory = f"{RUNS}/trials/{trial[:2]}/{trial}"
        evaluating = os.path.exists(f"{directory}/history.csv") and os.path.exists(f"{directory}/checkpoint.pt")
        if left < MIN_REMAINING_HOURS or (deficit <= 0 and not evaluating):
            continue  # Evaluations take minutes on a GPU, so they move even when the GPU slots are full.
        entry = queue_entry(trial)
        if not entry:
            continue
        host, pid = os.path.basename(path)[:-5].rsplit("_", 1)
        safe, job = safe_to_stop(host, pid)
        if not safe:
            continue
        prefix, cls, rest = os.path.basename(entry).split("_", 2)
        os.rename(entry, f"{RUNS}/queue/{prefix}_gpuonly_{rest}")
        ssh(host, f"kill -TERM {pid}")
        time.sleep(2)
        try:
            os.unlink(f"{RUNS}/claims/{trial}")
        except FileNotFoundError:
            pass
        with open(path, "w") as stream:
            json.dump({"state": "exited", "at": utc_now(), "reason": "moved to GPU"}, stream)
        with open(f"{RUNS}/trials/{trial[:2]}/{trial}/log.txt", "a") as stream:
            stream.write(f"{utc_now()} moved to a GPU worker (CPU run stopped, {left:.1f} h of training left)\n")
        moved.add(trial)
        deficit -= 1
        log(f"moved {trial} ({spec['data']['dataset']} {spec['model']['variant']}, {left:.1f} h left on CPU) from {host}:{pid} job {job}")
    json.dump(sorted(moved), open(STATE, "w"))


if __name__ == "__main__":
    while True:
        try:
            sweep()
        except Exception as error:  # Keep sweeping; report and retry next time.
            log(f"ERROR {type(error).__name__}: {error}")
        time.sleep(60)
