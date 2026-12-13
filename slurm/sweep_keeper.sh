#!/bin/bash
# Keeps Slurm workers submitted for the TCN sweep (Oct 30) while it runs. Replaces watchdog.sh for this
# stage (the watchdog would also restart the paused grid drivers). QoS: 512 CPUs per user including GPU
# jobs (32 each): 35 CPU jobs (10 CPUs each) + 4 GPU jobs = 478.
# Run on the login node: nohup slurm/sweep_keeper.sh >> logs/sweep_keeper.log 2>&1 &
source /home/users/azq/tetcn/slurm/env.sh
cd /home/users/azq/tetcn
CPU_JOBS=${CPU_JOBS:-35}
GPU_JOBS=${GPU_JOBS:-4}
STUDY=${STUDY:-tcn_sweep_cc25}  # context_sweep_cc25 (Oct 31) uses CPU_CLASS=cpuv5.
CPU_CLASS=${CPU_CLASS:-cpuv4}
BAD_NODES=${BAD_NODES:-barley-03,barley-04}  # Jobs there fail within seconds without output (Oct 30).
log() { echo "$(date '+%F %T') $*"; }
while true; do
    if grep -q '"sweep complete"' $TETCN_RUNS/studies/$STUDY/milestones.jsonl 2>/dev/null; then
        log "sweep complete; keeper exiting"; exit 0
    fi
    if [ "$(ls $TETCN_RUNS/queue | wc -l)" -gt 0 ]; then
        cpu=$(squeue -u $USER -h -n tetcn-cpu | wc -l)
        # CPU jobs only while CPU-class fits wait unclaimed (the rest of the sweep is GPU-only).
        cpu_work=$(cd $TETCN_RUNS/queue && for f in *_${CPU_CLASS}_*.json; do [ -e "$f" ] || continue; t=${f##*_}; t=${t%.json}; [ -e $TETCN_RUNS/claims/$t ] || echo x; done | wc -l)
        [ "$cpu_work" -gt 0 ] || cpu=$CPU_JOBS
        for ((i = cpu; i < CPU_JOBS; i++)); do
            sbatch --exclude=${BAD_NODES} --cpus-per-task=8 --mem=36G --export=ALL,PROCS=4 slurm/cpu_worker.sbatch > /dev/null && log "submitted cpu worker"
        done
        gpu=$(squeue -u $USER -h -n tetcn-gpu | wc -l)
        for ((i = gpu; i < GPU_JOBS; i++)); do
            sbatch --export=ALL,PROCS=2 slurm/gpu_worker.sbatch > /dev/null && log "submitted gpu worker (2 processes)"
        done
    fi
    for job in $(sacct -u $USER -n -X -S now-15minutes -s F,OOM,NF -o JobID,JobName%20 | awk '$2 ~ /tetcn-(cpu|gpu)/ {print $1}'); do
        [ -f logs/drivers/seen_$job ] || { log "ALERT worker job $job ended $(sacct -j $job -n -X -o State | tr -d ' ')"; touch logs/drivers/seen_$job; }
    done
    sleep 300
done
