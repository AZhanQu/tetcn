#!/bin/bash
#SBATCH --job-name=tetcn-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/users/azq/tetcn/logs/%x-%j.out
# One L40S shared by several worker processes (small models leave most of a GPU idle).
# Time limit 2 days (the partition maximum; was 12 h until Nov 16): a worker stops taking fits 1.5 h before its
# limit and then gives up its GPU, and the replacement job waited hours in the queue each time.
source /home/users/azq/tetcn/slurm/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# User, Nov 22 (optimise GPU against CPU): the number of fits sharing the GPU is read from a file when the job starts,
# so it can change without touching the keeper. Measured on 10K/100K fits: 6 sharing gives 1.5-1.9x the fits per hour
# of 2; 1M GDN hybrids ran no slower with 2 than alone. Remove the file to return to the keeper's value.
PROCS_FILE=/home/users/azq/tetcn/logs/drivers/gpu_procs
if [ -r "$PROCS_FILE" ]; then
    N=$(tr -dc '0-9' < "$PROCS_FILE" | head -c 2)
    if [ -n "$N" ] && [ "$N" -ge 1 ] && [ "$N" -le 8 ]; then PROCS=$N; fi
fi
echo "worker processes: ${PROCS:-8}"
$PY $CODE worker --kind gpu --processes "${PROCS:-8}" --threads 2 --idle-exit-minutes "${IDLE:-60}"
