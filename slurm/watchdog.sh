#!/bin/bash
# Keeps the experiment running: resubmits Slurm workers, restarts crashed drivers (at most
# 3 times each), and starts each extra dataset's drivers once its pool is prepared.
# Run on the login node: nohup slurm/watchdog.sh > logs/watchdog.log 2>&1 &
source /home/users/azq/tetcn/slurm/env.sh
cd /home/users/azq/tetcn
CPU_JOBS=${CPU_JOBS:-35}    # 10-CPU workers. QoS: 512 CPUs per user INCLUDING GPU jobs (32 each): 35 leaves room for 4+1 GPU jobs (was 47, which kept GPU jobs pending on QOSMaxCpuPerUserLimit)
GPU_JOBS=${GPU_JOBS:-9}     # 8 on the gpu partition + 1 on normal (QoS: 4 + 1 GPUs running)
mkdir -p logs/drivers

log() { echo "$(date '+%F %T') $*"; }

queued() { ls "$TETCN_RUNS/queue" 2>/dev/null | wc -l; }

start_driver() {  # name, TETCN_DATASETS, study
    local name=$1 datasets=$2 study=$3
    local pidfile=logs/drivers/$name.pid exitfile=logs/drivers/$name.exit countfile=logs/drivers/$name.restarts
    if [ -f "$pidfile" ] && kill -0 "$(cat $pidfile)" 2>/dev/null; then return; fi
    if [ -f "$exitfile" ] && [ "$(cat $exitfile)" = "0" ]; then return; fi   # Finished normally.
    local restarts=$(cat $countfile 2>/dev/null || echo 0)
    if [ "$restarts" -ge 4 ]; then
        [ -f logs/drivers/$name.gaveup ] || { log "ALERT driver $name failed $restarts times; not restarting"; touch logs/drivers/$name.gaveup; }
        return
    fi
    [ -f "$exitfile" ] && log "ALERT driver $name exited with $(cat $exitfile); restarting"
    echo $((restarts + 1)) > $countfile
    rm -f "$exitfile"
    ( TETCN_DATASETS=$datasets nice -n 10 $PY $CODE study $study >> logs/drivers/$name.out 2>&1; echo $? > "$exitfile" ) &
    echo $! > "$pidfile"
    log "started driver $name (study $study, datasets $datasets)"
}

adopt() {  # Record drivers started by hand before the watchdog existed.
    local name=$1 pattern=$2
    local pid=$(pgrep -f "$pattern" | head -1)
    [ -n "$pid" ] && [ ! -f logs/drivers/$name.pid ] && { echo $pid > logs/drivers/$name.pid; echo 1 > logs/drivers/$name.restarts; log "adopted $name pid $pid"; }
}
adopt repro_cc25 "tetcn.py study repro"
adopt reverse_cc25 "tetcn.py study reverse"
adopt grid_cc25 "tetcn.py study grid"

while true; do
    # Drivers. Adopted drivers have no exit file; if their process is gone, look for completion.
    for name in repro_cc25 reverse_cc25 grid_cc25; do
        pid=$(cat logs/drivers/$name.pid 2>/dev/null)
        if [ -n "$pid" ] && ! kill -0 $pid 2>/dev/null && [ ! -f logs/drivers/$name.exit ]; then
            case $name in
                repro_cc25) grep -q "reproduction complete" $TETCN_RUNS/studies/repro_cc25/milestones.jsonl 2>/dev/null && echo 0 > logs/drivers/$name.exit || echo 1 > logs/drivers/$name.exit ;;
                reverse_cc25) grep -q "cc25 reversed model done" $TETCN_RUNS/studies/reverse/milestones.jsonl 2>/dev/null && echo 0 > logs/drivers/$name.exit || echo 1 > logs/drivers/$name.exit ;;
                *) echo 1 > logs/drivers/$name.exit ;;
            esac
        fi
    done
    start_driver repro_cc25 cc25 repro
    start_driver reverse_cc25 cc25 reverse
    start_driver grid_cc25 cc25 grid
    for dataset in timeseries24 quic22 tls_year22; do
        if [ -f "$TETCN_DATA/derived/$dataset/context30/info.json" ] && [ -f "$TETCN_DATA/derived/$dataset/context30/splits/time_blocks_4/info.json" ]; then
            start_driver reverse_$dataset $dataset reverse
            start_driver grid_$dataset $dataset grid
        fi
    done
    # Workers: keep the allowed number submitted while there is work (or drivers still running).
    if [ "$(queued)" -gt 0 ] || pgrep -f "tetcn.py study" > /dev/null; then
        cpu=$(squeue -u $USER -h -n tetcn-cpu | wc -l)
        for ((i = cpu; i < CPU_JOBS; i++)); do
            sbatch --cpus-per-task=8 --mem=36G --export=ALL,PROCS=4 slurm/cpu_worker.sbatch > /dev/null && log "submitted cpu worker"
        done
        gpu=$(squeue -u $USER -h -n tetcn-gpu | wc -l)
        for ((i = gpu; i < GPU_JOBS; i++)); do
            if [ $(squeue -u $USER -h -n tetcn-gpu -p normal | wc -l) -lt 1 ]; then
                sbatch -p normal slurm/gpu_worker.sbatch > /dev/null && log "submitted gpu worker (normal)"
            else
                sbatch slurm/gpu_worker.sbatch > /dev/null && log "submitted gpu worker"
            fi
        done
    fi
    # Worker jobs that died with an error.
    for job in $(sacct -u $USER -n -X -S now-15minutes -s F,OOM,NF,TO -o JobID,JobName%20 | awk '$2 ~ /tetcn-(cpu|gpu)/ {print $1}'); do
        [ -f logs/drivers/seen_$job ] || { log "ALERT worker job $job ended $(sacct -j $job -n -X -o State | tr -d ' ')"; touch logs/drivers/seen_$job; }
    done
    sleep 300
done
