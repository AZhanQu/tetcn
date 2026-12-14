#!/bin/bash
# Sherlock: run Python inside the TETCN container (exact FarmShare versions; host glibc 2.17 is too old for the wheels).
# The host environment passes through (TETCN_*, SLURM_*, OMP_*, CUDA_VISIBLE_DEVICES); module-set Python paths do not.
unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD
export APPTAINERENV_PATH=/usr/local/bin:/usr/bin:/bin APPTAINERENV_LD_LIBRARY_PATH=/.singularity.d/libs
exec apptainer exec --nv "${TETCN_SIF:-/home/groups/darve/azq/tetcn/tetcn-py3.12.3.sif}" python "$@"
