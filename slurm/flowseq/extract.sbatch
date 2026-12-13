#!/bin/bash
#SBATCH --job-name=tetcn-flowseq
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/users/azq/tetcn/logs/flowseq_extract_%j.out
# Stage 1 of the flow-sequence TLS/QUIC datasets: sbatch --export=ALL,DATASET=quic22 slurm/flowseq/extract.sbatch
source /home/users/azq/tetcn/slurm/env.sh
cd /home/users/azq/tetcn
$PY slurm/flowseq/extract.py "$DATASET" 12
