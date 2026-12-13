#!/bin/bash
#SBATCH --job-name=tetcn-driver
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/users/azq/tetcn/logs/%x-%j.out
# Study drivers only queue trials and wait; they are restartable (finished trials are reused).
source /home/users/azq/tetcn/slurm/env.sh
$PY $CODE study "${1:-all}"
