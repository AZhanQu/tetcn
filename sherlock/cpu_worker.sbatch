#!/bin/bash
#SBATCH --job-name=tetcn-cpu
#SBATCH --partition=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
# CPU workers take small CC25 fits, baselines, XGBoost combiners and data preparation.
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
# Nov 23 (user): worker processes per CPU job from logs/drivers/cpu_procs when present (1-8), overriding the keeper's
# PROCS (then 4, now 3): with 4 processes in a 36 GB job the kernel OOM-killed single workers (47 of 152 in 14 h) and the
# job ran on with fewer. Delete the file to go back to the keeper's number. Read at job start, so it applies to new jobs only.
PROCS_FILE=$TETCN_HOME/logs/drivers/cpu_procs
if [ -r "$PROCS_FILE" ]; then
    N=$(tr -dc '0-9' < "$PROCS_FILE" | head -c 2)
    if [ -n "$N" ] && [ "$N" -ge 1 ] && [ "$N" -le 8 ]; then PROCS=$N; fi
fi
echo "worker processes: ${PROCS:-16}"
$PY $CODE worker --kind cpu --processes "${PROCS:-16}" --threads 2 --idle-exit-minutes "${IDLE:-60}"
