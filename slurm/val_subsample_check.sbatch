#!/bin/bash
#SBATCH --job-name=tetcn-valcheck
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/users/azq/tetcn/logs/val_subsample_check_%j.out
source /home/users/azq/tetcn/slurm/env.sh
cd /home/users/azq/tetcn
$PY slurm/bench/val_subsample_check.py "$DATASET"
