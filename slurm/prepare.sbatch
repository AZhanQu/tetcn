#!/bin/bash
#SBATCH --job-name=tetcn-prep
#SBATCH --partition=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch slurm/prepare.sbatch DATASET [CONTEXT] [--anchors]
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
$PY $CODE prepare --dataset "$1" --context "${2:-30}" $3
