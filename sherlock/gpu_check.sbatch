#!/bin/bash
#SBATCH --job-name=tetcn-gpucheck
#SBATCH --partition=gpu
#SBATCH -G 1
#SBATCH -C "GPU_MEM:11GB|GPU_MEM:24GB"
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --nice=10000
#SBATCH --output=/scratch/users/%u/tetcn/logs/%x-%j.out
# Does the container's torch 2.14.1 (CUDA 13) run on a small GPU node? Driver, device, a matmul, MPS binary.
source "$SLURM_SUBMIT_DIR/slurm/env.sh"
export TETCN_SIF=${GPU_SIF:-$TETCN_SIF}; echo "image: $TETCN_SIF"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
$PY -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); x=torch.randn(2048,2048,device="cuda"); print("matmul ok", float((x@x).sum().isfinite()))'
which nvidia-cuda-mps-control || echo "no MPS binary on host"
