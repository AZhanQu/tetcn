#!/bin/bash
#SBATCH --job-name=tetcn-valcheck
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/val_subsample_check_%j.out
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$TETCN_HOME"
$PY slurm/bench/val_subsample_check.py "$DATASET"
