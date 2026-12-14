#!/bin/bash
#SBATCH --job-name=tetcn-gpu
#SBATCH --partition=gpu
#SBATCH -G 1
# Sherlock: only the 11 GB RTX 2080 Ti and 24 GB RTX 3090 nodes (4 GPUs, 32 CPUs, 256 GB each), so TETCN never
# competes with Cascade for the >=40 GB GPUs. CUDA 13 (torch 2.14.1) needs compute capability 7.5 or newer, which both have.
#SBATCH -C "GPU_MEM:11GB|GPU_MEM:24GB"
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --nice=10000
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
# One L40S shared by several worker processes (small models leave most of a GPU idle).
# Time limit 2 days (the partition maximum; was 12 h until Nov 16): a worker stops taking fits 1.5 h before its
# limit and then gives up its GPU, and the replacement job waited hours in the queue each time.
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# User, Nov 22 (optimise GPU against CPU): the number of fits sharing the GPU is read from a file when the job starts,
# so it can change without touching the keeper. Measured on 10K/100K fits: 6 sharing gives 1.5-1.9x the fits per hour
# of 2; 1M GDN hybrids ran no slower with 2 than alone. Remove the file to return to the keeper's value.
PROCS_FILE=$TETCN_HOME/logs/drivers/gpu_procs
if [ -r "$PROCS_FILE" ]; then
    N=$(tr -dc '0-9' < "$PROCS_FILE" | head -c 2)
    if [ -n "$N" ] && [ "$N" -ge 1 ] && [ "$N" -le 8 ]; then PROCS=$N; fi
fi
echo "worker processes: ${PROCS:-8}"
$PY $CODE worker --kind gpu --processes "${PROCS:-8}" --threads 2 --idle-exit-minutes "${IDLE:-60}"
