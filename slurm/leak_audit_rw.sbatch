#!/bin/bash
#SBATCH --job-name=tetcn-audit
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/home/users/azq/tetcn/logs/leak_audit_rw_%j.out
source /home/users/azq/tetcn/slurm/env.sh
cd /home/users/azq/tetcn
$PY slurm/bench/leak_audit_rw.py "$DATASET"
