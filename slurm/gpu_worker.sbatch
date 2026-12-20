#!/bin/bash
#SBATCH --job-name=tetcn-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=oat-01
#SBATCH --cpus-per-task=18
#SBATCH --mem=72G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
# Dec 17: 18 CPUs / 72G (was 16 / 120G, which the gpu partition's MaxMemPerCPU=4000 inflated to 31 CPUs; peak RSS with 6 fits
# 55 GB; Slurm's start estimate was 5 h sooner).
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
# Dec 19: idle exit 60 -> 300 min. A worker that found no GPU memory free for 60 min exited for good, which left 13 of 18
# workers on 3 jobs; a 10M context-15 fit takes about 4.2 h, so a blocked worker now outlasts it. Cost: up to 5 h idle at the very end.
$PY $CODE worker --kind gpu --processes "${PROCS:-8}" --threads 2 --idle-exit-minutes "${IDLE:-300}"
