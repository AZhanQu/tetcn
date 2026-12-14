#!/bin/bash
#SBATCH --job-name=tetcn-build
#SBATCH --partition=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/%u/tetcn/logs/%x-%j.out
# Builds the TETCN container (Python 3.12.3 + exact requirements.txt) into $GROUP_HOME. Submit from ~/TETCN.
# `apptainer build` runs mksquashfs under proot, which segfaults (exit 139) on this image (jobs 55848730-55856754,
# Dec 14). So: build a sandbox, squash it with mksquashfs directly (-all-root does what proot is there for), and
# assemble the SIF with `apptainer sif`. The image is installed only after the freeze, import and git checks pass.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export APPTAINER_TMPDIR=$L_SCRATCH_JOB/tmp APPTAINER_CACHEDIR=$SCRATCH/tetcn/cache/apptainer
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
VARIANT=${1:-}  # "" = exact image (CPU), "-cu126" = GPU image
DEF=sherlock/tetcn$VARIANT.def
OUT=$GROUP_HOME/azq/tetcn/tetcn-py3.12.3$VARIANT.sif
SB=$L_SCRATCH_JOB/sandbox SQ=$L_SCRATCH_JOB/rootfs.squashfs SIF=$L_SCRATCH_JOB/tetcn.sif
apptainer build --fakeroot --sandbox "$SB" "$DEF"
/usr/libexec/apptainer/bin/mksquashfs "$SB" "$SQ" -noappend -comp gzip -all-root -no-progress -processors "$SLURM_CPUS_PER_TASK"
apptainer sif new "$SIF"
apptainer sif add --datatype 1 --groupid 1 --filename deffile "$SIF" "$DEF"
apptainer sif add --datatype 4 --partfs 1 --parttype 2 --partarch 2 --groupid 1 "$SIF" "$SQ"
apptainer sif list "$SIF"
apptainer exec "$SIF" python -m pip freeze | grep -vi '^pip=' > "$L_SCRATCH_JOB/freeze.txt"
diff <(sort -f requirements.txt) <(sort -f "$L_SCRATCH_JOB/freeze.txt") && echo "FREEZE MATCHES requirements.txt"
apptainer exec "$SIF" python -c "import torch, numpy, xgboost, sklearn, pandas; print(torch.__version__, numpy.__version__, xgboost.__version__)"
apptainer exec "$SIF" git --version
apptainer exec "$SIF" ssh -V
cp "$SIF" "$OUT.tmp" && mv "$OUT.tmp" "$OUT"
ls -l "$OUT"
