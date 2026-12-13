#!/bin/bash
#SBATCH --job-name=tetcn-audit
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/leak_audit_rw_%j.out
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$TETCN_HOME"
$PY slurm/bench/leak_audit_rw.py "$DATASET"
