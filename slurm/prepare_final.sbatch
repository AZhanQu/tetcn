#!/bin/bash
#SBATCH --job-name=tetcn-prep
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/home/users/azq/tetcn/logs/prepare_final_%j.out
# Context-15 scalers of the TLS and QUIC splits (the pools hold 30 packets; 15 is a prefix), for the final experiments.
source /home/users/azq/tetcn/slurm/env.sh
cd /home/users/azq/tetcn
$PY - <<'PYEOF'
import json, sys
sys.path.insert(0, "/home/users/azq/tetcn")
import tetcn as T
for dataset in ("tls_year22", "quic22"):
    out = T.run_prepare({"data": {"dataset": dataset, "context": 15}}, None, 8, print)
    print(dataset, "feasible", out.get("feasible"), "problems", out.get("problems"), flush=True)
    T.SplitData(dataset, 15, "temporal", 0)
    print(dataset, "context 15 ready", flush=True)
PYEOF
