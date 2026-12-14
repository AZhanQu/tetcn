#!/bin/bash
#SBATCH --job-name=tetcn-tests
#SBATCH --partition=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/users/%u/tetcn/logs/%x-%j.out
# tests/run_all.sh in the image. TMPDIR must be outside the checkout (the coord tests' clones); node-local /tmp is.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
export TMPDIR=/tmp/tetcn-tests-$SLURM_JOB_ID OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
PY=$PY tests/run_all.sh
