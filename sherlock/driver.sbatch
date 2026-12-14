#!/bin/bash
#SBATCH --job-name=tetcn-driver
#SBATCH --partition=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
# Study drivers only queue trials and wait; they are restartable (finished trials are reused).
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
$PY $CODE study "${1:-all}"
