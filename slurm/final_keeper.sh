#!/bin/bash
# Keeps Slurm workers submitted for the final experiments (studies final_cc25, final_tls_year22, final_quic22)
# until all three are complete. User, Nov 12: use the CPU cores the user's other jobs leave free (512 per user),
# and GPUs only when the other jobs are not asking for them.
# Settings are re-read every round from logs/drivers/final_keeper.conf (the defaults at the top of the loop, and BAD_NODES);
# slurm/final_keeper.conf.example holds the file FarmShare uses.
# Run on a login node: setsid nohup slurm/final_keeper.sh >> logs/final_keeper.log 2>&1 < /dev/null &
source "$(dirname "$(readlink -f "$0")")/env.sh"
cd "$TETCN_HOME"
mkdir -p logs/drivers
export USER=${USER:-$(id -un)}  # Nov 30: with USER unset every squeue came back empty and the keeper flooded the queue.
log() { echo "$(date -u '+%F %T') $*"; }
# Nov 22: the Slurm client is down on rice-04, where the Claude sessions run. Every round the user's job list is
# written to logs/drivers/slurm_snapshot.txt on the shared disk so it can be read there. Read-only: nothing is run
# from files, and the only settings taken from disk are those in final_keeper.conf.
snapshot() {
    {
        echo "snapshot $(date -u '+%F %T') UTC from $(hostname), keeper pid $$"
        squeue -r -u $USER -h -o "%i|%j|%T|%P|%C|%b|%M|%L|%r|%N"
    } > logs/drivers/slurm_snapshot.tmp 2>&1
    mv -f logs/drivers/slurm_snapshot.tmp logs/drivers/slurm_snapshot.txt
}
echo $$ > logs/drivers/final_keeper.pid
log "keeper started on $(hostname), pid $$"
while true; do
    CPU_LIMIT=512; GPU_MAX=4; CPU_JOBS_MAX=48; CORES_PER_CPU_JOB=10; GPU_JOB_CORES=32  # FarmShare charges a GPU job 32 cores (gpu_worker.sbatch asks for 16).
    CPU_PARTITION=normal; GPU_PARTITION=gpu; CPU_JOB_ARGS="--cpus-per-task=8 --mem=36G"
    [ -f logs/drivers/final_keeper.conf ] && source logs/drivers/final_keeper.conf
    complete=0
    for study in final_cc25 final_tls_year22 final_quic22; do
        grep -q '"sweep complete"' $TETCN_RUNS/studies/$study/milestones.jsonl 2>/dev/null && complete=$((complete + 1))
    done
    [ $complete -eq 3 ] && { log "all three studies complete; keeper exiting"; exit 0; }
    if squeue -u $USER -h >/dev/null 2>&1 && [ "$(ls $TETCN_RUNS/queue | wc -l)" -gt 0 ]; then
        # Cores and GPUs the user's other jobs hold or wait for (pending ones too, so they are never crowded out).
        other_cores=$(squeue -r -u $USER -h -o "%j %C" | awk '$1 !~ /^tetcn-/ {s += $2} END {print s + 0}')
        other_gpus=$(squeue -r -u $USER -h -o "%j %b" | awk '$1 !~ /^tetcn-/ && $2 ~ /gpu/' | wc -l)
        gpu_target=$((GPU_MAX - other_gpus)); [ $gpu_target -lt 0 ] && gpu_target=0
        gpu=$(squeue -u $USER -h -n tetcn-gpu | wc -l)
        # Yield GPUs: the gpu partition allows 4 jobs per user, so the user's other GPU jobs wait while TETCN
        # holds all four. Cancel the newest TETCN GPU workers above the target (their fits are re-queued).
        if [ "$gpu" -gt "$gpu_target" ] && [ "$other_gpus" -gt 0 ]; then
            ids=$(squeue -u $USER -h -n tetcn-gpu -o "%i %S" | sort -k2 -r | head -$((gpu - gpu_target)) | awk '{print $1}')
            [ -n "$ids" ] && scancel $ids && log "YIELD cancelled $(echo $ids | wc -w) gpu workers: other jobs ask for $other_gpus GPUs"
            sleep 20
            gpu=$(squeue -u $USER -h -n tetcn-gpu | wc -l)
        fi
        gpu_work=$(ls $TETCN_RUNS/queue | grep -cE '_gpuv[0-9]+_')  # Nov 22: v9/v10 (causal) counted too; Nov 25: every versioned class (v11, v12 = the interleaved models), so a new class needs no edit here.
        [ "$gpu_work" -gt 0 ] || gpu_target=0
        for ((i = gpu; i < gpu_target; i++)); do
            # PROCS=6 is the fallback; gpu_worker.sbatch takes the number from logs/drivers/gpu_procs when that file exists.
            sbatch -p $GPU_PARTITION --export=ALL,PROCS=6 slurm/gpu_worker.sbatch > /dev/null && log "submitted gpu worker ($(cat logs/drivers/gpu_procs 2>/dev/null || echo 6) processes)"
        done
        # Yield: if one of the user's other jobs waits on the per-user core limit, cancel the newest TETCN CPU
        # workers to make room (their fits are re-queued once their claims go stale). Nov 13: another array job
        # submitted after the allowance was full waited 2 hours.
        blocked=$(squeue -r -u $USER -h -t PD -o "%j %C %r" | awk '$1 !~ /^tetcn-/ && $3 == "QOSMaxCpuPerUserLimit" {s += $2} END {print s + 0}')
        if [ "$blocked" -gt 0 ]; then
            n=$(( (blocked + CORES_PER_CPU_JOB - 1) / CORES_PER_CPU_JOB ))
            ids=$(squeue -u $USER -h -n tetcn-cpu -t R -o "%i %S" | sort -k2 -r | head -$n | awk '{print $1}')
            [ -n "$ids" ] && scancel $ids && log "YIELD cancelled $(echo $ids | wc -w) cpu workers: other jobs wait for $blocked cores"
            sleep 30
        fi
        # A TETCN GPU worker waiting on the core limit is worth more than CPU workers (1M fits run about 15x
        # faster on a GPU): cancel the newest CPU workers needed to fit it (Nov 14).
        gpu_blocked=$(squeue -r -u $USER -h -n tetcn-gpu -t PD -o "%C %r" | awk '$2 == "QOSMaxCpuPerUserLimit" {s += $1} END {print s + 0}')
        if [ "$gpu_blocked" -gt 0 ]; then
            used=$(squeue -r -u $USER -h -t R -o "%C" | awk '{s += $1} END {print s + 0}')
            need=$(( gpu_blocked - (CPU_LIMIT - used) ))
            if [ $need -gt 0 ]; then
                n=$(( (need + CORES_PER_CPU_JOB - 1) / CORES_PER_CPU_JOB ))
                ids=$(squeue -u $USER -h -n tetcn-cpu -t R -o "%i %S" | sort -k2 -r | head -$n | awk '{print $1}')
                [ -n "$ids" ] && scancel $ids && log "cancelled $(echo $ids | wc -w) cpu workers so a waiting gpu worker fits under the core limit"
                sleep 30
            fi
        fi
        tetcn_other=$(squeue -u $USER -h -o "%j %C" | awk '$1 ~ /^tetcn-/ && $1 != "tetcn-cpu" {s += $2} END {print s + 0}')
        room=$(( (CPU_LIMIT - other_cores - tetcn_other - (gpu_target > gpu ? (gpu_target - gpu) * GPU_JOB_CORES : 0)) / CORES_PER_CPU_JOB ))
        [ $room -gt $CPU_JOBS_MAX ] && room=$CPU_JOBS_MAX
        cpu=$(squeue -u $USER -h -n tetcn-cpu | wc -l)
        # CPU jobs only while CPU-class fits wait unclaimed.
        cpu_work=$(cd $TETCN_RUNS/queue && for f in *_cpuv[0-9]*_*.json; do [ -e "$f" ] || continue; t=${f##*_}; t=${t%.json}; [ -e $TETCN_RUNS/claims/$t ] || echo x; done | wc -l)
        want=$(( (cpu_work + 3) / 4 + cpu )); [ $want -gt $room ] && want=$room
        for ((i = cpu; i < want; i++)); do
            sbatch -p $CPU_PARTITION ${BAD_NODES:+--exclude=$BAD_NODES} $CPU_JOB_ARGS --export=ALL,PROCS=3 slurm/cpu_worker.sbatch > /dev/null && log "submitted cpu worker ($((i + 1)) of $want; other jobs hold $other_cores cores, $other_gpus GPU jobs)"
        done
    fi
    for job in $(sacct -u $USER -n -X -S now-15minutes -E now -s F,OOM,NF -o JobID,JobName%20 | awk '$2 ~ /tetcn-(cpu|gpu)/ {print $1}'); do
        [ -f logs/drivers/seen_$job ] || { log "ALERT worker job $job ended $(sacct -j $job -n -X -o State | tr -d ' ')"; touch logs/drivers/seen_$job; }
    done
    snapshot
    sleep 300
done
