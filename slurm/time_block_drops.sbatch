#!/bin/bash
#SBATCH --job-name=tetcn-tb
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/home/users/azq/tetcn/logs/time_block_drops_%j.out
source /home/users/azq/tetcn/slurm/env.sh
cd /home/users/azq/tetcn
$PY slurm/bench/time_block_drops.py "$DATASET"
