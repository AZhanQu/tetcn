#!/bin/bash
#SBATCH --job-name=tetcn-cpu10m
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
# Dec 20 (user: use CPU jobs for the 10M fits too). One 10M fit at a time, 4 threads, from the back of the GPU order. When the job
# nears its end, or a GPU worker with nothing to run asks for the fit, the fit saves its state and another job continues it; a
# fit whose training is complete is left to a GPU worker for the evaluation. Started by slurm/cpu10m_keeper.sh. The job name is
# not tetcn-cpu: the live final_keeper counts that name as its own ordinary CPU workers (and would stop submitting them).
source "${TETCN_HOME:-$SLURM_SUBMIT_DIR}/slurm/env.sh"
export TETCN_CPU_10M=1
$PY $CODE worker --kind cpu --processes 1 --threads 4 --idle-exit-minutes 10
