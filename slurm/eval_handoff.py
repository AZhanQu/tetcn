"""Hand TLS/QUIC trials that finished training on pre-v3 code over to v3 workers.

Pre-v3 workers score the full 43M-window test sets (about a day on CPU). When such a worker has
finished training (history.csv and checkpoint.pt written), this kills that worker process, frees
the claim so a v3 worker resumes from the checkpoint with the subsampled evaluation, and starts a
v3 worker in the freed slot of the same Slurm job. Run on the login node every few minutes:
nohup .venv/bin/python slurm/eval_handoff.py >> logs/eval_handoff.log 2>&1 &
"""
import glob
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone

RUNS = os.environ.get("TETCN_RUNS", "/scratch/users/azq/tetcn_runs")
CODE = "/home/users/azq/tetcn/tetcn.py"
PY = "/home/users/azq/tetcn/.venv/bin/python"
DATASETS = {"quic22", "tls_year22"}
V3_WORKERS = {"8b08f1cdb254"}  # Code prefixes with the v3 evaluation; the current file is added each sweep.


def log(message):
    print(f"{datetime.now():%F %T} {message}", flush=True)


def current_prefix():
    import hashlib
    return hashlib.sha256(open(CODE, "rb").read()).hexdigest()[:12]


def ssh(host, command):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, command],
                          capture_output=True, text=True, timeout=60).stdout.strip()


def sweep():
    V3_WORKERS.add(current_prefix())
    for path in glob.glob(f"{RUNS}/workers/*.json"):
        try:
            status = json.load(open(path))
        except (OSError, ValueError):
            continue
        if status.get("state") != "running":
            continue
        trial = status["trial"]
        directory = f"{RUNS}/trials/{trial[:2]}/{trial}"
        try:
            spec = json.load(open(f"{directory}/spec.json"))
            text = open(f"{directory}/log.txt").read()
        except (OSError, ValueError):
            continue
        if spec.get("kind") != "fit" or spec["data"]["dataset"] not in DATASETS or os.path.exists(f"{directory}/result.json"):
            continue
        if not (os.path.exists(f"{directory}/history.csv") and os.path.exists(f"{directory}/checkpoint.pt")):
            continue
        codes = re.findall(r"code=(\w+)", text)
        if not codes or codes[-1] in V3_WORKERS:
            continue
        host, pid = os.path.basename(path)[:-5].rsplit("_", 1)
        job = ssh(host, f"tr '\\0' '\\n' < /proc/{pid}/environ 2>/dev/null | grep ^SLURM_JOB_ID= | cut -d= -f2")
        if not job:
            continue  # Process already gone; its claim goes stale and a v3 worker resumes the trial.
        ssh(host, f"kill -TERM {pid}")
        time.sleep(2)
        try:
            os.unlink(f"{RUNS}/claims/{trial}")
        except FileNotFoundError:
            pass
        with open(path, "w") as stream:
            json.dump({"state": "exited", "at": datetime.now(timezone.utc).isoformat().replace("+00:00", "") + "Z", "reason": "eval handoff"}, stream)
        with open(f"{directory}/log.txt", "a") as stream:
            stream.write(f"{datetime.now(timezone.utc).isoformat().replace("+00:00", "")}Z handed over to a v3 worker for the subsampled evaluation\n")
        out = f"/home/users/azq/tetcn/logs/overlap/{job}.handoff.{trial[:8]}.out"
        subprocess.Popen(["srun", f"--jobid={job}", "--overlap", "-N1", "-n1", "-c2", "--mem=0", "env", "OMP_NUM_THREADS=2",
                          "MKL_NUM_THREADS=2", PY, CODE, "worker", "--kind", "cpu", "--processes", "1", "--threads", "2",
                          "--idle-exit-minutes", "60"], stdout=open(out, "w"), stderr=subprocess.STDOUT,
                         start_new_session=True)
        log(f"handed over {trial} ({spec['data']['dataset']} {spec.get('tags', {}).get('variant')}) from {host}:{pid} job {job}")


if __name__ == "__main__":
    while True:
        try:
            sweep()
        except Exception as error:  # Keep sweeping; report and retry next time.
            log(f"ERROR {type(error).__name__}: {error}")
        time.sleep(300)
