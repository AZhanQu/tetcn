#!/bin/bash
#SBATCH --job-name=tetcn-coord-bridge
#SBATCH --partition=normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/users/%u/tetcn/logs/%x-%j.out
# One bridge run for at most 46 h (CONTINUE.md section 7 step 6), WITHOUT the self-queued successor of
# slurm/coord_bridge.sbatch: a person renews it (Sherlock policy prefers a human in the loop over indefinite job chains).
# Stop claims early: touch $TETCN_RUNS/coord_bridge/stop. Submit from ~/TETCN.
set -u
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
: "${TETCN_RUNS:?}" "${TETCN_DATA:?}"
exec $PY slurm/coord_bridge.py run --max-hours 46
