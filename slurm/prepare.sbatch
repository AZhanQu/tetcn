#!/bin/bash
#SBATCH --job-name=tetcn-prep
#SBATCH --partition=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/users/azq/tetcn/logs/%x-%j.out
# Usage: sbatch slurm/prepare.sbatch DATASET [CONTEXT] [--anchors]
source /home/users/azq/tetcn/slurm/env.sh
$PY $CODE prepare --dataset "$1" --context "${2:-30}" $3
