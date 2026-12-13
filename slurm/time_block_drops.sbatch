#!/bin/bash
#SBATCH --job-name=tetcn-tb
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/time_block_drops_%j.out
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
cd "$TETCN_HOME"
$PY slurm/bench/time_block_drops.py "$DATASET"
