#!/bin/bash
#SBATCH --job-name=tetcn-flowseq
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/flowseq_build_%j.out
# Stage 2 of the flow-sequence TLS/QUIC datasets, then the random-window leakage audit.
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$TETCN_HOME"
$PY slurm/flowseq/build.py "$DATASET" && $PY slurm/bench/leak_audit_rw.py "${DATASET}_flows"
