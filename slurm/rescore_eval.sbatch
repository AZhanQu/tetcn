#!/bin/bash
#SBATCH --job-name=tetcn-rescore
#SBATCH --partition=normal
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --output=/home/users/azq/tetcn/logs/%x-%j.out
# Re-score finished TLS/QUIC fits on the 1M final-evaluation sample (user, Nov 25). No model is run.
# The job name starts with "tetcn-" on purpose: slurm/final_keeper.sh cancels workers for other jobs of the user.
# ARGS: extra arguments; WORKERS: processes. Example for three small jobs that start sooner than one large one:
#   sbatch --cpus-per-task=10 --mem=40G --export=ALL,WORKERS=9,ARGS="--shard 0 --shards 3" slurm/rescore_eval.sbatch
source /home/users/azq/tetcn/slurm/env.sh
cd /home/users/azq/tetcn
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY slurm/rescore_eval.py run --workers ${WORKERS:-30} ${ARGS}
