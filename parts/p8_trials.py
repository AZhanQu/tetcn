

# --------------------------------------------------------------------------- trials, queue and workers
#
# RUNS_ROOT/
#   trials/<id[:2]>/<id>/   spec.json, result.json, log.txt, history.csv, checkpoint.pt, predictions.npz;
#                           queued (marker: has a queue entry), result.oom.<n>.json / result.gpulost.<n>.json (kept retries)
#   queue/<priority>_<device class>_<id>.json   pending trials (priority: lower runs first)
#   claims/<id>                     held by the worker running it (heartbeat = mtime)
#   registry.jsonl                  one line per finished trial (all studies)
#   studies/<study>/trials.jsonl    which trials a study asked for, with its tags
#   workers/<host>_<pid>.json       worker status
#   drain                           code hashes (or "all") whose workers finish and exit
#   gpu_roles/next_small*           hands the 10K/100K role to the next GPU worker
#   gpu_reservations/               memory reserved by starting 10M fits
# A trial's id is the SHA-256 of its spec (without tags), so a fit requested by two
# studies runs once and both read the same record.

PIPELINE_VERSION = "tetcn-py-1"
STALE_CLAIM_SECONDS = 1200
OOM_RETRIES = 8            # GPU out-of-memory results kept as result.oom.<n>.json before one counts.
OOM_BACKOFF_SECONDS = 120  # A worker whose trial ran out of GPU memory waits this long before the next.
GPU_LOST_RETRIES = 2       # Failures with the GPU itself unusable, kept as result.gpulost.<n>.json before one counts.
# GPU sharing (user, Nov 25: "let the 6 fits on GPU run simultaneously"): a GPU job starts NVIDIA's MPS service for its
# GPU, so its worker processes run on the GPU at the same time instead of taking turns. On while this file holds "1";
# read when a job starts, so it applies to jobs that start later. If the service cannot be started or a test client
# cannot use it, the job runs exactly as before.
GPU_SHARING_SWITCH = CODE_PATH.parent / "logs" / "drivers" / "gpu_mps"


def _gpu_alive():
    try:
        import torch
        torch.zeros(8, device="cuda").sum().item()
        return True
    except Exception:
        return False


def _mps_control(command, environment, timeout=30):
    import subprocess
    return subprocess.run(["nvidia-cuda-mps-control"], input=command + "\n", env=environment, capture_output=True, text=True,
                          timeout=timeout)


def stop_gpu_sharing(sharing, log=print):
    try:
        _mps_control("quit", {**os.environ, **sharing}, timeout=60)
        log("GPU sharing (MPS) stopped")
    except Exception as error:
        log(f"GPU sharing (MPS) did not stop cleanly: {type(error).__name__}: {error}")


def start_gpu_sharing(log=print):
    """Start MPS for this job's GPU. Returns the environment variables its clients need, or {} when sharing is switched
    off or does not work here (the workers then run as before)."""
    import shutil
    import subprocess
    sharing = {}
    try:
        if not GPU_SHARING_SWITCH.exists() or GPU_SHARING_SWITCH.read_text().strip()[:1] != "1":
            return {}
        if shutil.which("nvidia-cuda-mps-control") is None:
            log("GPU sharing (MPS): nvidia-cuda-mps-control not found; running without it")
            return {}
        base = Path(f"/tmp/tetcn_mps_{os.environ.get('SLURM_JOB_ID', os.getpid())}")  # One per job: two jobs may share a node.
        sharing = {"CUDA_MPS_PIPE_DIRECTORY": str(base / "pipe"), "CUDA_MPS_LOG_DIRECTORY": str(base / "log")}
        for folder in sharing.values():
            os.makedirs(folder, exist_ok=True)
        environment = {**os.environ, **sharing}
        started = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=environment, capture_output=True, text=True, timeout=60)
        if started.returncode != 0:
            log(f"GPU sharing (MPS): the service did not start (exit {started.returncode}: {started.stderr.strip()[-200:]}); running without it")
            return {}
        check = subprocess.run([sys.executable, "-c", "import torch; print(float((torch.ones(8, device='cuda') * 2).sum()))"],
                               env=environment, capture_output=True, text=True, timeout=300)
        servers = _mps_control("get_server_list", environment).stdout.split()
        server_log = base / "log" / "server.log"
        served = bool(servers) or (server_log.exists() and "NEW CLIENT" in server_log.read_text(errors="replace"))
        if check.returncode != 0 or "16.0" not in check.stdout or not served:
            log(f"GPU sharing (MPS): the test client failed (exit {check.returncode}, served {served}: {check.stderr.strip()[-200:]}); running without it")
            stop_gpu_sharing(sharing, log)
            return {}
        log(f"GPU sharing (MPS) on for this job: {base}")
        return sharing
    except Exception as error:
        log(f"GPU sharing (MPS) not started ({type(error).__name__}: {error}); running without it")
        if sharing:
            stop_gpu_sharing(sharing, log)
        return {}


def wait_for_workers(children, sharing, log=print):
    """Wait for a GPU job's worker processes while watching the sharing service: if it stops answering for five minutes
    the workers are stopped (their fits stay queued), because they could otherwise hang until the job's time limit."""
    environment, misses = {**os.environ, **sharing}, 0
    try:
        while any(child.poll() is None for child in children):
            time.sleep(60)
            try:
                alive = _mps_control("get_server_list", environment).returncode == 0
            except Exception:
                alive = False
            misses = 0 if alive else misses + 1
            if misses >= 5:
                log("GPU sharing (MPS) stopped answering; stopping the workers (their fits stay queued)")
                for child in children:
                    if child.poll() is None:
                        child.terminate()
                break
        return max(child.wait() for child in children)
    finally:
        stop_gpu_sharing(sharing, log)


def trial_id(spec):
    return spec_hash({k: v for k, v in spec.items() if k not in ("tags", "resources", "priority")})


def trial_dir(identifier):
    return RUNS_ROOT / "trials" / identifier[:2] / identifier


def trial_result(identifier):
    path = trial_dir(identifier) / "result.json"
    return read_json(path) if path.exists() else None


def default_resources(spec):
    kind = spec["kind"]
    if kind in ("logistic", "stack", "periodic", "prepare"):
        return {"device": "cpu"}
    data, model = spec["data"], spec["model"]
    cost = model.get("_parameters", 0) * data["context"]
    small = data["dataset"] == "cc25" and cost <= 200_000 * 30
    device = "any" if small else "gpu"
    # Anchored inputs need pipeline v2; non-CC25 fits need v3 (subsampled final evaluation, resume from a
    # finished training). Workers older than that do not accept those classes.
    if data["dataset"] != "cc25":
        return {"device": device + "v3"}
    if data["context"] >= 810:  # ~30x faster on a GPU, and at context 2430 too big for a CPU job's memory.
        return {"device": "gpuonly"}
    return {"device": device + "v2" if data.get("anchored") else device}


def enqueue(spec, priority=50):
    spec = {**spec, "pipeline_version": PIPELINE_VERSION}
    identifier = trial_id(spec)
    directory = trial_dir(identifier)
    if (directory / "result.json").exists():
        return identifier
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / "spec.json").exists():
        write_json(directory / "spec.json", {**spec, "id": identifier, "queued_utc": utc_now()})
    resources = spec.get("resources") or default_resources(spec)
    queue = RUNS_ROOT / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    marker = directory / "queued"
    if not marker.exists():  # One queue entry per trial; the marker avoids scanning the queue.
        entry = queue / f"{int(priority):03d}_{resources['device']}_{identifier}.json"
        write_json(entry, {"id": identifier, "device": resources["device"], "priority": int(priority)})
        marker.write_text(entry.name, encoding="utf-8")
    return identifier


def _peek(path):
    try:
        return path.read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return ""


def _claim(identifier):
    claims = RUNS_ROOT / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    path = claims / identifier
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return path
    except FileExistsError:
        try:
            with open(path, "rb") as opened:  # Dec 20: the age from the open file, so a network file system revalidates it.
                stale = time.time() - os.fstat(opened.fileno()).st_mtime > STALE_CLAIM_SECONDS
            if stale:
                os.rename(path, path.with_name(f"{identifier}.stale.{uuid.uuid4().hex}"))  # Only one renamer wins.
                os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return path
        except (FileNotFoundError, FileExistsError):
            pass
        return None


def run_trial(identifier, device_name, threads):
    """Execute one claimed trial and write its result record (never raises for trial errors)."""
    import torch
    directory = trial_dir(identifier)
    spec = read_json(directory / "spec.json")
    log_path = directory / "log.txt"

    def log(message):
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(f"{utc_now()} {message}\n")

    environment = environment_record()
    log(f"start on {environment['host']} device={device_name} threads={threads} code={CODE_SHA256[:12]}")
    torch.set_num_threads(threads)
    device = torch.device(device_name)
    record = {"id": identifier, "spec": spec, "environment": environment, "device": device_name, "started_utc": utc_now()}
    started = time.perf_counter()
    try:
        kind = spec["kind"]
        if kind == "fit":
            outcome = fit_and_evaluate(spec, directory, device, log)
        elif kind == "logistic":
            outcome = run_logistic(spec, directory, threads, log)
        elif kind == "stack":
            outcome = run_stack(spec, directory, threads, log)
        elif kind == "periodic":
            outcome = run_periodic(spec, directory, threads, log)
        elif kind == "prepare":
            outcome = run_prepare(spec, directory, threads, log)
        else:
            raise ValueError(f"Unknown trial kind {kind!r}.")
        record.update(status="ok" if outcome.get("evaluations") else "no_valid_epoch", result=outcome)
    except FitPaused as pause:  # Dec 20: not a result; the trial stays queued and another job continues it.
        log(f"paused: {pause}; left in the queue")
        gc.collect()
        record["status"] = "paused"
        return record
    except torch.cuda.OutOfMemoryError as error:
        record.update(status="oom", error=str(error)[:2000])
    except Exception as error:  # Recorded, not retried: a failed configuration is a result.
        record.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        if any(text in record["error"] for text in ("out of memory", "ALLOC_FAILED")):
            record["status"] = "oom"
    record["wall_seconds"] = time.perf_counter() - started
    record["finished_utc"] = utc_now()
    earlier = len(list(directory.glob("result.oom.*.json")))
    if record["status"] == "oom" and device.type == "cuda" and earlier < OOM_RETRIES:
        # Mostly an artifact of a shared GPU: keep the record and leave the trial queued for another try.
        write_json(directory / f"result.oom.{earlier}.json", record)
        log(f"ran out of GPU memory in {record['wall_seconds']:.1f} s (try {earlier + 1}); left in the queue")
        torch.cuda.empty_cache()
        gc.collect()
        record["status"] = "oom_retry"
        return record
    lost = len(list(directory.glob("result.gpulost.*.json")))
    if record["status"] == "failed" and device.type == "cuda" and lost < GPU_LOST_RETRIES and not _gpu_alive():
        # The GPU, or the sharing service this job reaches it through, stopped working: that is not a result of this
        # configuration. Keep the record, leave the trial queued, and let this worker stop (Nov 25).
        write_json(directory / f"result.gpulost.{lost}.json", record)
        log(f"GPU unusable after {record['wall_seconds']:.1f} s (try {lost + 1}): {record['error'][:200]}; left in the queue")
        record["status"] = "gpu_lost"
        return record
    write_json(directory / "result.json", record)
    if record["status"] in ("ok", "no_valid_epoch"):  # Dec 20: the saved training state is no longer needed (a failure keeps it).
        (directory / "resume.pt").unlink(missing_ok=True)
    log(f"finished status={record['status']} in {record['wall_seconds']:.1f} s")
    summary = {"id": identifier, "kind": spec["kind"], "status": record["status"], "dataset": spec.get("data", {}).get("dataset"),
               "seconds": round(record["wall_seconds"], 2), "host": environment["host"], "device": device_name,
               "finished_utc": record["finished_utc"]}
    if record["status"] == "ok" and "val" in record["result"]["evaluations"]:
        summary["val_capture_balanced_macro_f1"] = record["result"]["evaluations"]["val"]["metrics"]["capture_balanced_macro_f1"]
    append_jsonl(RUNS_ROOT / "registry.jsonl", summary)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return record


def _slurm_hours_left():
    """Hours until this Slurm job's time limit (inf outside Slurm or when unknown)."""
    import subprocess
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return math.inf
    try:
        left = subprocess.run(["squeue", "-h", "-j", job, "-o", "%L"], capture_output=True, text=True, timeout=60).stdout.strip()
        days, _, clock = left.rpartition("-")
        parts = [int(p) for p in clock.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        return (int(days or 0) * 24) + parts[0] + parts[1] / 60 + parts[2] / 3600
    except (OSError, ValueError, subprocess.SubprocessError):
        return math.inf


# Dec 20 2026: GPU memory (GB) of one 10M network fit by (hybrid, context), as nvidia-smi shows it in mid-training (GDN 3.2 and 5.4,
# hybrids 8.4 and 10.6 GiB at contexts 15 and 30), rounded up. The formula below gave 8.9, 17.8, 6.9 and 13.9, which left
# GPU workers idle until they exited.
TENM_MEASURED_GB = {(False, 15): 3.5, (False, 30): 5.7, (True, 15): 8.9, (True, 30): 11.1}


def _fit_need_gb(spec):
    """Rough training memory of a fit in GB (the estimate _fits_this_gpu checks). Dec 3: moved out of _fits_this_gpu unchanged."""
    model, context = spec.get("model") or {}, (spec.get("data") or {}).get("context") or 0
    tags = spec.get("tags") or {}
    if tags.get("budget") == 10_000_000 and tags.get("arm") == "network":
        measured = TENM_MEASURED_GB.get(({"gdn": False, "igdnte+te": True, "causal_igdnte+te": True}.get(tags.get("variant")), context))
        if measured is not None:
            return measured
    attention = 128 * (model.get("num_heads") or 0) * context ** 2 * 4 / 2 ** 30
    repeats = model.get("repeats") or 1  # Final-experiment models repeat the whole stage chain.
    need = 2.5 * (model.get("te_layers") or 0) * repeats * attention
    batch = int((spec.get("train") or {}).get("micro_batch", 128))  # Micro-batched fits hold one micro-batch at a time.
    need = need * batch / 128
    need += 10 * batch * context * (model.get("tcn_width") or 0) * (model.get("tcn_blocks") or 0) * repeats * 4 / 2 ** 30  # TCN activations.
    if "gdn" in (model.get("variant") or ""):  # Recurrent states kept for backward (H x K x V = width^2 / 2).
        need += 4 * batch * context * (model.get("te_width") or 0) ** 2 / 2 * (model.get("gdn_layers") or model.get("te_layers") or 0) * repeats * 4 / 2 ** 30
    return need


def _fits_this_gpu(identifier):
    """Rough training memory of a fit (about 2.5 float32 attention matrices per Transformer layer, plus ~4 GB;
    CC25 TCNTE at context 810 measured 7-24 GB) against this GPU's free memory, shared by several workers."""
    import torch
    try:
        spec = read_json(trial_dir(identifier) / "spec.json")
    except (OSError, ValueError):
        return True
    need = _fit_need_gb(spec)
    if need < 3:
        return True
    free, _ = torch.cuda.mem_get_info()
    return need + 4 <= free / 2 ** 30


# Dec 3 (user, Dec 3 2026): guards for the 10M fits, which the GPU worker claim loop checks in addition to the memory check above.
# Every guard falls back to today's behaviour (no guard) on any error, and logs that once per process.
TENM_BUDGET = 10_000_000
TENM_HOURS_FILE = Path(__file__).resolve().parent / "logs" / "drivers" / "gpu_10m_hours"  # Two numbers: hours for context 15, then 30.
TENM_DEFAULT_HOURS = {15: 30.0, 30: 36.0}  # Used when the file is missing or unreadable.
TENM_MIN_HOURS = 1.0  # Dec 20: a 10M fit saves its state when its job ends and a later job continues it, so no 6.5/12.5 h wait (the hours file is still read by old jobs).
TENM_MIN_GB = 3.0                # A fit estimated at least this much is reserved on its GPU (F2).
RESERVATION_SECONDS = 900        # A reservation older than this is ignored (its process is gone, or the fit is long over).
RESERVATION_FOLDER = "gpu_reservations"  # Next to the claims folder, in the runs root.
_GUARD_WARNED = set()


def _guard_warn(label, error):
    if label not in _GUARD_WARNED:
        _GUARD_WARNED.add(label)
        print(utc_now(), f"10M guard '{label}' fell back to today's behaviour: {type(error).__name__}: {error}", flush=True)


def _spec_budget_context(identifier):
    """(budget or None, context) of a queued fit, from its spec's tags (None for fits without a budget tag)."""
    spec = read_json(trial_dir(identifier) / "spec.json")
    return (spec.get("tags") or {}).get("budget"), (spec.get("data") or {}).get("context") or 0


def _tenm_hours_pair():
    """(hours for context 15, hours for context 30) of a 10M fit: logs/drivers/gpu_10m_hours, else TENM_DEFAULT_HOURS."""
    try:
        first, second = (float(value) for value in TENM_HOURS_FILE.read_text().split()[:2])
        return first, second
    except (OSError, ValueError):
        return TENM_DEFAULT_HOURS[15], TENM_DEFAULT_HOURS[30]


def tenm_waits(budget, context, hours_left, hours_pair):
    """F1 decision (pure): True when a fit of this budget and context must wait for a job with more hours left."""
    if budget is None or budget < TENM_BUDGET:
        return False
    return hours_left < (hours_pair[0] if context == 15 else hours_pair[1])


def _tenm_time_short(identifier, hours_left):
    """F1: True when this 10M fit should wait for a job with more hours left (hours_left as the CPU check computes it)."""
    try:
        budget, context = _spec_budget_context(identifier)
        return tenm_waits(budget, context, hours_left, (TENM_MIN_HOURS, TENM_MIN_HOURS))
    except Exception as error:
        _guard_warn("time", error)
        return False


_PROBES = {}  # id -> seed-42 fit? (a fit's seed never changes)


def _is_probe(name):
    identifier = Path(name).stem.split("_")[2]
    if identifier not in _PROBES:
        try:
            _PROBES[identifier] = (read_json(trial_dir(identifier) / "spec.json").get("tags") or {}).get("seed") == 42
        except (OSError, ValueError):
            return False
    return _PROBES[identifier]


def _is_tenm(identifier):
    """True for a queued fit whose spec says budget 10M. Any error: False (today's behaviour)."""
    try:
        budget, _ = _spec_budget_context(identifier)
        return budget is not None and budget >= TENM_BUDGET
    except Exception as error:
        _guard_warn("is_tenm", error)
        return False


def _fits_with_reservations(need_gb, free_gb, reserved_gb):
    """F2 arithmetic: the same margin as _fits_this_gpu, with the other live reservations on this GPU taken out of the free memory."""
    return need_gb + 4 <= free_gb - reserved_gb


def _reserved_gb(folder, gpu, own_pid, now):
    """GB reserved on this GPU by other processes: records younger than RESERVATION_SECONDS whose pid is not own_pid."""
    total = 0.0
    if not folder.exists():
        return total
    for path in folder.glob("*.json"):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if record.get("gpu") != gpu or record.get("pid") == own_pid:
            continue
        if now - float(record.get("time", 0)) > RESERVATION_SECONDS:
            continue
        total += float(record.get("gb", 0))
    return total


def _reserve_gpu(identifier):
    """F2: for a 10M fit, reserve its estimated GB on this GPU, then recheck free memory with the other reservations counted.
    Returns None (no reservation: not a 10M fit, or any error), the reservation's path (the fit runs; release it when it
    ends), or False (it does not fit now: release nothing, skip the fit)."""
    import torch
    own = None
    try:
        budget, _ = _spec_budget_context(identifier)
        if budget is None or budget < TENM_BUDGET:
            return None
        need = _fit_need_gb(read_json(trial_dir(identifier) / "spec.json"))
        if need < TENM_MIN_GB:
            return None
        folder = RUNS_ROOT / RESERVATION_FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        # Dec 3 (item 3a): keyed on the Slurm job (or the host) and the device: processes of one job sharing a GPU share the key.
        gpu = f"{os.environ.get('SLURM_JOB_ID') or socket.gethostname()}:{torch.cuda.current_device()}"
        now = time.time()
        own = folder / f"{gpu.replace(':', '_')}_{os.getpid()}_{identifier}.json"
        write_json(own, {"gpu": gpu, "gb": round(need, 3), "time": now, "pid": os.getpid(), "id": identifier}, indent=None)
        free = torch.cuda.mem_get_info()[0] / 2 ** 30
        if _fits_with_reservations(need, free, _reserved_gb(folder, gpu, os.getpid(), now)):
            return own
        own.unlink(missing_ok=True)
        return False
    except Exception as error:
        if own is not None:
            own.unlink(missing_ok=True)
        _guard_warn("memory", error)
        return None


def _release_gpu(reservation):
    try:
        reservation.unlink(missing_ok=True)
    except OSError as error:
        _guard_warn("release", error)


def _cpu_hours(identifier):
    """Estimated CPU hours of a trial (resources.cpu_hours, set by the hybrid sweep); 0 if unknown."""
    try:
        return float((read_json(trial_dir(identifier) / "spec.json").get("resources") or {}).get("cpu_hours") or 0)
    except (OSError, ValueError):
        return 0.0


def _gpu_workers_waiting():
    """True when some GPU worker reported itself idle in the last couple of minutes."""
    now = time.time()
    for entry in os.scandir(RUNS_ROOT / "workers"):
        try:
            if now - entry.stat().st_mtime > 120:
                continue
            status = read_json(Path(entry.path))
        except (OSError, ValueError):
            continue
        if status.get("kind") == "gpu" and status.get("state") == "idle":
            return True
    return False


def _cpu_trained(name):
    """Dec 20: True for the queue entry (file name) of a CPU-begun 10M fit (class gpuv16) whose training is complete: a GPU only evaluates it."""
    _, cls, rest = name.split("_", 2)
    return cls == "gpuv16" and (trial_dir(rest[:-5]) / "checkpoint.pt").exists()


def _reclass(identifier, cls):
    """Dec 20: renames the fit's queue entry to class `cls` and returns its path, or None (no entry, a remote one, or it kept moving).
    finish_first renames entries too (new priorities), so a rename that finds its entry gone lists again, up to 5 times. The fit
    keeps exactly one entry (others are removed), and its `queued` marker follows the name."""
    for _ in range(5):
        found = sorted((RUNS_ROOT / "queue").glob(f"*_{identifier}.json"))
        if not found or any(p.name.split("_")[1] == "remote" for p in found):
            return None
        target = found[0].with_name(f"{found[0].name.split('_')[0]}_{cls}_{identifier}.json")
        try:
            os.replace(found[0], target)
        except FileNotFoundError:
            continue
        for extra in found[1:]:
            extra.unlink(missing_ok=True)
        (trial_dir(identifier) / "queued").write_text(target.name, encoding="utf-8")
        return target
    return None


def worker_loop(kind, threads, idle_exit_minutes=30, deadline_hours=46.0):
    """Claim and run queued trials until the queue stays empty or the job deadline nears."""
    import torch
    device_name = "cuda" if kind == "gpu" else "cpu"
    if kind == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU worker without a visible GPU.")
    # CPU workers also take GPU-designated trials, but only after all CPU-suited work (GPU jobs may wait
    # for days on a shared cluster); the device used is recorded in every result.
    # "gpuonly" trials were moved off CPU workers to run on a GPU; no CPU worker takes them.
    # v4 classes (Oct 30): fits needing ModelConfig.pool / micro-batching / strict context; older workers ignore them.
    # v8 (Nov 20): causal final-experiment fits (ModelConfig causal / positions / per_step); older workers ignore them.
    # v9 (Nov 20): fits with a step-weighting scheme (train.step_weights) and per-step F1 curves.
    # v10 (Nov 20): the softsign step weighting (the causal models' scheme).
    # v11 (Nov 25): the interleaved GDN hybrids (variant "igdnte"); workers started before that code ignore them.
    # v12 (Nov 25, ~6:30 PM PST): the interleaved models' second design (ModelConfig.attnres_final); older workers ignore them.
    # v14 (Dec 18, user: bf16 check): fits whose train spec names a precision ("bf16" or explicit "fp32"). A worker started
    # before this code ignores the field and would store a float32 result under a bf16 id, so only GPU workers built
    # from this code take the class; CPU workers never do.
    # v15/v16 (Dec 20): 10M fits that have begun. v15: begun on a GPU, only GPU workers continue it. v16: begun on a CPU job
    # (TETCN_CPU_10M), a CPU or a GPU continues it (a GPU makes it v15). Workers started before this code do not list them.
    accepted = {"gpu": ("gpuv16", "gpuv15", "gpuv14", "gpuv13", "gpuv12", "gpuv11", "gpuv10", "gpuv9", "gpuv8", "gpuv7", "gpuv6", "gpuv5", "gpuv4", "gpu", "any", "gpuv2", "anyv2", "gpuv3", "anyv3", "gpuonly"),
                "cpu": ("cpuv13", "cpuv12", "cpuv11", "cpuv10", "cpuv9", "cpuv8", "cpuv7", "cpuv6", "cpuv5", "cpuv4", "cpu", "cpuv2", "any", "anyv2", "anyv3", "gpu", "gpuv2", "gpuv3")}[kind]
    preferred = {"gpu": ("gpuv16", "gpuv15", "gpuv14", "gpuv13", "gpuv12", "gpuv11", "gpuv10", "gpuv9", "gpuv8", "gpuv7", "gpuv6", "gpuv5", "gpuv4", "gpuonly", "gpu", "gpuv2", "gpuv3"), "cpu": ("cpuv13", "cpuv12", "cpuv11", "cpuv10", "cpuv9", "cpuv8", "cpuv7", "cpuv6", "cpuv5", "cpuv4", "cpu", "cpuv2", "any", "anyv2", "anyv3")}[kind]
    if kind == "gpu" and os.environ.get("TETCN_GPU_SOLO"):
        # A GPU job reserved for fits that need most of a GPU (class "gpuhuge"); no other worker takes them.
        accepted = preferred = ("gpuhuge",)
    status_kind = "gpusolo" if kind == "gpu" and os.environ.get("TETCN_GPU_SOLO") else kind  # Not counted as an idle GPU worker.
    cpu_tenm = kind == "cpu" and bool(os.environ.get("TETCN_CPU_10M"))
    if cpu_tenm:  # Dec 20 (user: CPU jobs for the 10M fits too): only 10M fits, from the back of the GPU order (see below).
        accepted = preferred = ("gpuv16", "gpuv12", "gpuv7")
        status_kind = "cpu10m"  # Not "cpu": no other code treats it as an ordinary CPU worker.
    if kind == "gpu" and os.environ.get("TETCN_GPU_DEDICATED"):
        # User, Nov 19: one GPU worker kept for the 10K and 100K fits on TLS and QUIC (queue class "gpusec").
        # Workers started before this class existed do not know it, so only a dedicated worker takes these entries.
        accepted = preferred = (os.environ["TETCN_GPU_DEDICATED"],)
        status_kind = "gpudedicated"
    queue = RUNS_ROOT / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    (RUNS_ROOT / "workers").mkdir(parents=True, exist_ok=True)  # A CPU worker scans it before any status file is written.
    # User, Nov 20: the next GPU worker to start runs the 10K/100K fits (queue class "gpusmall", in the order of work,
    # cheapest first) for as long as any are queued, then ordinary GPU work. One worker takes the role by renaming
    # a marker <runs>/gpu_roles/next_small* (create one per worker process to hand the role on again).
    small_role = False
    if kind == "gpu" and not os.environ.get("TETCN_GPU_SOLO") and not os.environ.get("TETCN_GPU_DEDICATED"):
        # One marker per worker process (a GPU job runs two): next_small, next_small_2, ...
        for marker in sorted((RUNS_ROOT / "gpu_roles").glob("next_small*")) if (RUNS_ROOT / "gpu_roles").exists() else []:
            try:
                marker.rename(marker.with_name(f"small_taken_{socket.gethostname()}_{os.getpid()}"))
            except FileNotFoundError:
                continue  # Another worker took this one.
            small_role, status_kind = True, "gpusmall"
            print(f"{utc_now()} GPU worker {os.getpid()} dedicated to the 10K/100K queue (gpusmall)", flush=True)
            break
    status_path = RUNS_ROOT / "workers" / f"{socket.gethostname()}_{os.getpid()}.json"
    began, idle_since, done = time.time(), None, 0
    deadline_hours = min(deadline_hours, _slurm_hours_left() - 1.5)  # Stop taking trials well before the job ends.
    current = {"claim": None}

    def heartbeat():
        while True:
            claim = current["claim"]
            if claim is not None:
                try:
                    os.utime(claim)
                except FileNotFoundError:
                    pass
            time.sleep(60)

    threading.Thread(target=heartbeat, daemon=True).start()
    gpu_lost, paused_ids = False, set()
    while time.time() - began < deadline_hours * 3600:
        drain = RUNS_ROOT / "drain"  # Lines of code hashes (or "all"): workers running that code finish and exit.
        if drain.exists() and ({"all", CODE_SHA256} & set(drain.read_text().split())):
            break
        # Names are <priority>_<device>_<id>.json; preferred device classes first, then priority.
        allowed = accepted
        if kind == "cpu" and not cpu_tenm and _gpu_workers_waiting():  # Leave GPU-class trials to idle GPU workers (a CPU 10M job takes none of them).
            allowed = preferred
        small_waiting = False
        if small_role:
            small = [p for p in os.scandir(queue) if p.name.endswith(".json") and p.name.split("_")[1] == "gpusmall"]
            small_waiting = bool(small)
            if small_waiting:
                allowed = ("gpusmall",)
        entries = [p for p in os.scandir(queue) if p.name.endswith(".json") and p.name.split("_")[1] in allowed]
        entries.sort(key=lambda p: (0 if p.name.split("_")[1] in preferred else 1, p.name.split("_")[0], p.name))
        if kind == "gpu":  # Dec 20: a CPU-trained fit that only needs its evaluation goes first (its rank is at the back); stable.
            entries.sort(key=lambda p: not _cpu_trained(p.name))
        if cpu_tenm:  # Fits begun on a CPU first, then the lowest rank (highest number): what the GPUs reach last. 960-981 holds the 10M ranks.
            entries = [p for p in entries if "960" <= p.name[:3] <= "981"]
            entries.sort(key=lambda p: p.name, reverse=True)
            # Then seed 42: the stop rule decides on a rate's five seed-42 fits, so the other fits of a stopped rate are never started.
            entries.sort(key=lambda p: (p.name.split("_")[1] != "gpuv16", not _is_probe(p.name), -int(p.name[:3])))
        claimed = False
        tenm_refused = False  # Dec 3 (item 3b): set by the first refusal of a 10M fit in this pass.
        cpu_held, asked = None, 0  # Dec 20: the claim of a CPU-held fit this GPU worker could take over; CPU-held fits already asked.
        for entry in entries:
            entry = Path(entry.path)
            item = {"id": entry.stem.split("_")[2]}
            if item["id"] in paused_ids:
                continue
            if tenm_refused and device_name == "cuda" and _is_tenm(item["id"]):  # Dec 3 (item 3b): skip the rest of this pass.
                continue
            try:
                held = RUNS_ROOT / "claims" / item["id"]
                if time.time() - held.stat().st_mtime < STALE_CLAIM_SECONDS:
                    if device_name == "cuda" and entry.name.split("_")[1] == "gpuv16":
                        text = _peek(held)
                        asked += text == "yield"  # Fits already asked, over all GPU workers: those CPU jobs are saving already.
                        if cpu_held is None and text == "cpu" and _fits_this_gpu(item["id"]):
                            cpu_held = held
                    continue  # Running elsewhere (a stale claim is taken over by _claim).
            except FileNotFoundError:
                pass
            if (trial_dir(item["id"]) / "result.json").exists():
                entry.unlink(missing_ok=True)
                continue
            hours_left = deadline_hours + 1.5 - (time.time() - began) / 3600
            if cpu_tenm:  # Dec 20: 10M fits only, not trained yet; a packed context-30 epoch can take 2.5 h, so 5 h left is the least.
                if hours_left < 5 or not _is_tenm(item["id"]) or (trial_dir(item["id"]) / "checkpoint.pt").exists():
                    continue
            elif device_name == "cpu" and _cpu_hours(item["id"]) * 1.3 > hours_left:
                continue  # Would not finish before this job's time limit; a younger job takes it.
            # Dec 20: time before memory, so a fit too long for this job never ends the pass for shorter fits (item 3b below).
            if device_name == "cuda" and _tenm_time_short(item["id"], hours_left):  # Dec 3 (F1): 10M fits need hours left.
                continue
            if device_name == "cuda" and not os.environ.get("TETCN_GPU_SOLO") and not _fits_this_gpu(item["id"]):
                tenm_refused = tenm_refused or (_is_tenm(item["id"]) and not _cpu_trained(entry.name))  # Dec 3 (item 3b): a 10M refusal ends 10M attempts in this pass (not a CPU-trained fit's: it needs little).
                continue  # Another worker, on a GPU with room, will take it.
            claim = _claim(item["id"])
            if claim is None:
                continue
            reservation = _reserve_gpu(item["id"]) if device_name == "cuda" else None  # Dec 3 (F2): 10M fits only.
            if reservation is False:
                tenm_refused = tenm_refused or not _cpu_trained(entry.name)  # Dec 3 (item 3b): no more 10M attempts in this pass.
                claim.unlink(missing_ok=True)
                continue
            if (device_name == "cuda" and not os.environ.get("TETCN_GPU_SOLO") or cpu_tenm) and _is_tenm(item["id"]):
                # Dec 20: the class says where the fit has begun (see v15/v16 above); the claim says who holds it.
                entry = _reclass(item["id"], "gpuv16" if cpu_tenm else "gpuv15")
                if entry is None:
                    claim.unlink(missing_ok=True)
                    if reservation:
                        _release_gpu(reservation)
                    continue
                if cpu_tenm:
                    claim.write_text("cpu")  # A GPU worker with nothing to run writes "yield" over it (below).
            current["claim"] = claim
            write_json(status_path, {"state": "running", "trial": item["id"], "since": utc_now(), "done": done, "kind": status_kind})
            try:
                retry, outcome = False, None
                if not (trial_dir(item["id"]) / "result.json").exists():
                    outcome = run_trial(item["id"], device_name, threads)["status"]
                    retry = outcome in ("oom_retry", "gpu_lost", "paused")
                    if outcome == "paused" and cpu_tenm and _peek(claim) == "yield" and not (trial_dir(item["id"]) / "checkpoint.pt").exists():
                        _reclass(item["id"], "gpuv15")  # Dec 20: a GPU asked for it: from now on only GPU workers list it.
                    done += 1
                if not retry:
                    entry.unlink(missing_ok=True)
            finally:
                current["claim"] = None
                claim.unlink(missing_ok=True)
                if reservation:  # Dec 3 (F2): a 10M fit's reservation ends with the fit.
                    _release_gpu(reservation)
            claimed = True
            if outcome == "gpu_lost":
                gpu_lost = True  # This process can no longer use the GPU: stop serving (the trial stays queued).
            elif outcome == "paused":  # Dec 20: saved and released (entry kept); this job takes another fit, not this one again.
                paused_ids.add(item["id"])
            elif retry:
                time.sleep(OOM_BACKOFF_SECONDS)  # Let the GPU's other processes finish or shrink first.
            break
        if not claimed and cpu_held is not None and asked < 4 and not tenm_refused:  # Dec 20: up to 4 asks (one per GPU job); this GPU has nothing to run: the CPU job saves at its next epoch end, then a GPU takes over.
            try:
                with open(cpu_held, "r+", encoding="utf-8") as stream:
                    if stream.read() == "cpu":
                        stream.seek(0)
                        stream.write("yield")
            except OSError:
                pass  # The claim is gone (no file is made): the CPU job has ended.
        if gpu_lost:
            break
        if claimed:
            idle_since = None
            continue
        idle_since = idle_since or time.time()
        if small_waiting:  # 10K/100K fits are queued but running elsewhere: keep the slot for them.
            idle_since = time.time()
        write_json(status_path, {"state": "idle", "since": utc_now(), "done": done, "kind": status_kind})
        if time.time() - idle_since > idle_exit_minutes * 60:
            break
        time.sleep(20)
    write_json(status_path, {"state": "exited", "at": utc_now(), "done": done, "kind": status_kind})


_KNOWN = {}  # study -> (trials.jsonl size, its (id, tags) pairs), see ensure.


def ensure(specs, study, priority=50, wait=True, poll_seconds=30):
    """Queue the specs that have no result yet and (optionally) wait for all of them.

    `specs` are dicts with an optional "tags" entry (recorded in the study's trial list).
    Returns the result records in input order.
    """
    identifiers = []
    study_list = RUNS_ROOT / "studies" / study / "trials.jsonl"
    size = study_list.stat().st_size if study_list.exists() else 0
    cached = _KNOWN.get(study)
    if cached and cached[0] == size:
        known = cached[1]
    else:  # Re-read only when another process appended: a driver calls this once per fit (27k times for lr_wide).
        known = {(r["id"], canonical_json(r.get("tags", {}))) for r in read_jsonl(study_list)}
    for spec in specs:
        identifier = enqueue(spec, priority=priority)
        identifiers.append(identifier)
        key = (identifier, canonical_json(spec.get("tags", {})))
        if key not in known:
            append_jsonl(study_list, {"id": identifier, "tags": spec.get("tags", {}), "added_utc": utc_now()})
            known.add(key)
    _KNOWN[study] = (study_list.stat().st_size if study_list.exists() else 0, known)
    if not wait:
        return identifiers
    pending = set(identifiers)
    last_report = 0
    while True:
        pending = {i for i in pending if not (trial_dir(i) / "result.json").exists()}
        if not pending:
            break
        if time.time() - last_report > 600:
            print(f"[{study}] waiting for {len(pending)} of {len(identifiers)} trials", flush=True)
            last_report = time.time()
        time.sleep(poll_seconds)
    return [trial_result(i) for i in identifiers]
