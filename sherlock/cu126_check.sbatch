#!/bin/bash
#SBATCH --job-name=tetcn-cu126check
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --nice=10000
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/users/%u/tetcn/logs/%x-%j.out
# cu126 comparison check (coord 0005): the 6 fits of checks/cu126/specs.json in a throwaway run folder, one GPU worker
# (1 process: the GPUs are exclusive-process, coord 0012), results gzipped for the coord branch. GPU-class fits only
# (00bcb9d3 is CPU-class, coord 0012). Usage (from ~/TETCN): sbatch -C <feature> sherlock/cu126_check.sbatch GPU [TAG [ID...]]
#   sbatch -C GPU_MEM:11GB sherlock/cu126_check.sbatch 2080ti      sbatch -C GPU_MEM:24GB sherlock/cu126_check.sbatch 3090
#   TAG names a fresh run folder (default GPU); IDs restrict to those fits (e.g. a rerun of failed ones).
set -euo pipefail
GPU=$1 TAG=${2:-$1}
shift; shift || true
export CHECK_IDS="$*"
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
export TETCN_SIF=$GROUP_HOME/azq/tetcn/tetcn-py3.12.3-cu126.sif
export TETCN_RUNS=$SCRATCH/tetcn/check_cu126_$TAG
mkdir -p "$TETCN_RUNS"/{queue,claims,workers}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
SPECS=$HOME/TETCN-coord/checks/cu126/specs.json
$PY - "$SPECS" <<'PY'
import json, os, sys
sys.path.insert(0, ".")
import tetcn
bad = 0
ids = os.environ["CHECK_IDS"].split()
for entry in json.load(open(sys.argv[1])):
    if not entry["spec"].get("resources", {}).get("device", "gpu").startswith("gpu") or (ids and entry["id"] not in ids):
        continue
    spec = {k: v for k, v in entry["spec"].items() if k not in ("id", "queued_utc")}
    got = tetcn.enqueue(spec, priority=500)
    print("enqueued", got, "expected", entry["id"], "OK" if got == entry["id"] else "MISMATCH", flush=True)
    bad += got != entry["id"]
sys.exit(1 if bad else 0)
PY
$PY $CODE worker --kind gpu --processes 1 --threads 4 --idle-exit-minutes 5
OUT=$SCRATCH/tetcn/check_cu126_results/$GPU
mkdir -p "$OUT"
$PY - "$SPECS" "$OUT" <<'PY'
import gzip, json, os, shutil, sys
sys.path.insert(0, ".")
import tetcn
ids = os.environ["CHECK_IDS"].split()
for entry in json.load(open(sys.argv[1])):
    if not entry["spec"].get("resources", {}).get("device", "gpu").startswith("gpu") or (ids and entry["id"] not in ids):
        continue
    src = tetcn.trial_dir(entry["id"]) / "result.json"
    if src.exists():
        with open(src, "rb") as f, gzip.open(f"{sys.argv[2]}/{entry['id']}.json.gz", "wb") as g:
            shutil.copyfileobj(f, g)
        print("result", entry["id"], flush=True)
    else:
        print("NO RESULT", entry["id"], flush=True)
PY
