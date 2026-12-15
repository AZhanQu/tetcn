#!/bin/bash
#SBATCH --job-name=tetcn-bridge-once
#SBATCH --partition=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/users/%u/tetcn/logs/%x-%j.out
# One bridge pass (CONTINUE.md section 7, step 5): init, then run --once, then status. No long-running bridge.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
$PY slurm/coord_bridge.py init && $PY slurm/coord_bridge.py run --once; rc=$?
$PY slurm/coord_bridge.py status
exit $rc
