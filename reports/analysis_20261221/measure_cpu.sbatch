#!/bin/bash
#SBATCH --job-name=tetcn-measure --partition=normal --cpus-per-task=4 --mem=16000M --time=00:40:00 --array=0-13%7
#SBATCH --exclude=oat-[01-06] --output=/home/users/azq/tetcn_stage_10m_all/out/measure_cpu_%a.txt
# PROPOSED, not submitted. The shape of slurm/cpu10m_worker.sbatch (4 CPUs, 16000M, TETCN_CPU_10M=1), one model and context per
# array task, so a task killed for memory names the model that does not fit (no JSON line, "oom_kill" in sacct).
source /home/users/azq/tetcn/slurm/env.sh; export CUDA_VISIBLE_DEVICES= TETCN_CPU_10M=1
V=(tcn transformer causal_transformer tetcn causal_tetcn gdntetcn+te+tcn causal_gdntetcn+te+tcn)
$PY /home/users/azq/tetcn_stage_10m_all/measure.py ${V[$((SLURM_ARRAY_TASK_ID / 2))]} $((15 + 15 * (SLURM_ARRAY_TASK_ID % 2))) tls_year22; echo "exit $?"
