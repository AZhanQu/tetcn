#!/bin/bash
#SBATCH --job-name=tetcn-build
#SBATCH --partition=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/%u/tetcn/logs/%x-%j.out
# Builds the TETCN container (Python 3.12.3 + exact requirements.txt) into $GROUP_HOME. Submit from ~/TETCN.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export APPTAINER_TMPDIR=$L_SCRATCH_JOB/tmp APPTAINER_CACHEDIR=$SCRATCH/tetcn/cache/apptainer
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
VARIANT=${1:-}  # "" = exact image (CPU), "-cu126" = GPU image
OUT=$GROUP_HOME/azq/tetcn/tetcn-py3.12.3$VARIANT.sif
apptainer build --fakeroot --mksquashfs-args "-processors $SLURM_CPUS_PER_TASK" "$L_SCRATCH_JOB/tetcn.sif" sherlock/tetcn$VARIANT.def
apptainer exec "$L_SCRATCH_JOB/tetcn.sif" python -m pip freeze | grep -vi '^pip=' > "$L_SCRATCH_JOB/freeze.txt"
diff <(sort -f requirements.txt) <(sort -f "$L_SCRATCH_JOB/freeze.txt") && echo "FREEZE MATCHES requirements.txt"
cp "$L_SCRATCH_JOB/tetcn.sif" "$OUT.tmp" && mv "$OUT.tmp" "$OUT"
ls -l "$OUT"
