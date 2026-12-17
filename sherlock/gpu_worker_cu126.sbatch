#!/bin/bash
#SBATCH --job-name=tetcn-gpu
#SBATCH --partition=gpu
#SBATCH -G 1
# V100 workers in the validated cu126 image (coord 0019: TLS/QUIC check fits within 0.001 of FarmShare). The default
# cu130 image cannot run on Sherlock's 550 driver (CUDA <= 12.4, coord 0002), and Sherlock GPUs are exclusive-process,
# so one worker process per job (coord 0012). V100 only, never the >= 40 GB cards Cascade uses. 16 GB is enough for a
# 10M fit (8.9 GB estimate + 4 GB margin). Add GPU_SKU:RTX_3090 only after the 3090 cu126 check passes.
#SBATCH -C "GPU_SKU:V100_SXM2|GPU_SKU:V100_PCIE|GPU_SKU:V100S_PCIE"
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --nice=10000
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
# The cu126 build sits next to the default image named in sherlock/site.env (machine-local, not in git).
export TETCN_SIF="${TETCN_SIF%.sif}-cu126.sif"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "worker processes: 1, image $(basename "$TETCN_SIF")"
# A worker leaves after an hour with nothing to take, so these jobs end once the queued fits are done.
$PY $CODE worker --kind gpu --processes 1 --threads 2 --idle-exit-minutes "${IDLE:-60}"
