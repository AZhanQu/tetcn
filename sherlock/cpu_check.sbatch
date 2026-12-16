#!/bin/bash
#SBATCH --job-name=tetcn-cpucheck
#SBATCH --partition=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/users/%u/tetcn/logs/%x-%j.out
# CPU-class check fit(s) from checks/cu126/specs.json (coord 0012: 00bcb9d3; doubles as the bridge's CPU check), in the
# exact cu130 image, throwaway run folder, one worker process; results gzipped for checks/cu126/results/cpu/.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
export TETCN_RUNS=$SCRATCH/tetcn/check_cpu
mkdir -p "$TETCN_RUNS"/{queue,claims,workers}
SPECS=$HOME/TETCN-coord/checks/cu126/specs.json
OUT=$SCRATCH/tetcn/check_cu126_results/cpu
mkdir -p "$OUT"
$PY - "$SPECS" <<'PY'
import json, sys
sys.path.insert(0, ".")
import tetcn
bad = 0
for entry in json.load(open(sys.argv[1])):
    if not entry["spec"].get("resources", {}).get("device", "").startswith("cpu"):
        continue
    spec = {k: v for k, v in entry["spec"].items() if k not in ("id", "queued_utc")}
    got = tetcn.enqueue(spec, priority=500)
    print("enqueued", got, "expected", entry["id"], "OK" if got == entry["id"] else "MISMATCH", flush=True)
    bad += got != entry["id"]
sys.exit(1 if bad else 0)
PY
$PY $CODE worker --kind cpu --processes 1 --threads "$SLURM_CPUS_PER_TASK" --idle-exit-minutes 5
$PY - "$SPECS" "$OUT" <<'PY'
import gzip, json, shutil, sys
sys.path.insert(0, ".")
import tetcn
for entry in json.load(open(sys.argv[1])):
    if not entry["spec"].get("resources", {}).get("device", "").startswith("cpu"):
        continue
    src = tetcn.trial_dir(entry["id"]) / "result.json"
    if src.exists():
        with open(src, "rb") as f, gzip.open(f"{sys.argv[2]}/{entry['id']}.json.gz", "wb") as g:
            shutil.copyfileobj(f, g)
        print("result", entry["id"], flush=True)
    else:
        print("NO RESULT", entry["id"], flush=True)
PY
