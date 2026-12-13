#!/bin/bash
#SBATCH --job-name=tetcn-audit
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/leakage_audit_%j.out
# Leakage audit of the final experiments' splits (user, Nov 20): sbatch slurm/leakage_audit.sbatch
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$TETCN_HOME"
for d in cc25 tls_year22 quic22; do echo "== $d $(date -u)"; $PY slurm/bench/leakage_audit.py $d; done
