#!/bin/bash
#SBATCH --job-name=tetcn-smoke
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=logs/smoke_final_%j.out
# End-to-end smoke test of the final-experiment fits: sbatch --export=ALL,DATASET=cc25 slurm/smoke_final.sbatch
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$TETCN_HOME"
$PY slurm/bench/smoke_final.py "${DATASET:-cc25}" ${EVALMAX:-} ${FIRST:-}
