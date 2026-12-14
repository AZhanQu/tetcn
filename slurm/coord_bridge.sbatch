#!/bin/bash
#SBATCH --job-name=tetcn-coord-bridge
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/coord_bridge_%j.out
# Submit from the repository root: sbatch $COORD_BRIDGE_SBATCH_ARGS slurm/coord_bridge.sbatch   (e.g. COORD_BRIDGE_SBATCH_ARGS="-p normal")
set -u
source slurm/env.sh
: "${TETCN_RUNS:?}" "${TETCN_DATA:?}"
# One successor waits in the queue; --dependency=singleton starts it only after this job ends, so at most one runs.
if [ "$(squeue -h -u "$USER" -n tetcn-coord-bridge -t PD | wc -l)" -eq 0 ]; then
  sbatch ${COORD_BRIDGE_SBATCH_ARGS:-} --dependency=singleton slurm/coord_bridge.sbatch
fi
exec $PY slurm/coord_bridge.py run --max-hours 46
