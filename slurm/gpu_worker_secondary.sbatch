#!/bin/bash
#SBATCH --job-name=tetcn-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
# User, Nov 19: one GPU worker dedicated to the 10K and 100K fits on TLS-Year22 and QUIC22 (queue class "gpusec").
# Same job name as the other GPU workers so the keeper counts it among the four GPU jobs and its yield rules apply.
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
export TETCN_GPU_DEDICATED=gpusec
$PY $CODE worker --kind gpu --processes "${PROCS:-6}" --threads 2 --idle-exit-minutes "${IDLE:-720}"
