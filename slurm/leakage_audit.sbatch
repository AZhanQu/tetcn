#!/bin/bash
#SBATCH --job-name=tetcn-audit
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/home/users/azq/tetcn/logs/leakage_audit_%j.out
# Leakage audit of the final experiments' splits (user, Nov 20): sbatch slurm/leakage_audit.sbatch
source /home/users/azq/tetcn/slurm/env.sh
cd /home/users/azq/tetcn
for d in cc25 tls_year22 quic22; do echo "== $d $(date -u)"; $PY slurm/bench/leakage_audit.py $d; done
