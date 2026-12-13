#!/bin/bash
#SBATCH --job-name=tetcn-flowseq
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=/home/users/azq/tetcn/logs/flowseq_build_%j.out
# Stage 2 of the flow-sequence TLS/QUIC datasets, then the random-window leakage audit.
source /home/users/azq/tetcn/slurm/env.sh
cd /home/users/azq/tetcn
$PY slurm/flowseq/build.py "$DATASET" && $PY slurm/bench/leak_audit_rw.py "${DATASET}_flows"
