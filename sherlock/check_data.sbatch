#!/bin/bash
#SBATCH --job-name=tetcn-checkdata
#SBATCH --partition=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/users/%u/tetcn/logs/%x-%j.out
# tests/check_data.py in the image, plus sha256 of each final-study pool for comparison with FarmShare.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
for ds in cc25 tls_year22 quic22; do sha256sum "$TETCN_DATA/derived/$ds/context30/"{X,y}.npy | sed "s|$TETCN_DATA/||"; done
$PY tests/check_data.py
