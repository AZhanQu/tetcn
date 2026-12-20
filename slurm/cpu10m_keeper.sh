#!/bin/bash
# Dec 20 (user: use CPU jobs for the 10M fits too). Keeps slurm/cpu10m_worker.sbatch jobs submitted while unclaimed 10M fits wait.
# Every 300 s: N from logs/drivers/cpu_10m_jobs (the one setting; missing or 0 = none), BAD_NODES from final_keeper.conf. Up to 10
# jobs a round, never more than N jobs, one per waiting fit not already awaited by a pending job, and never past 448 cores for the
# user (the limit is 512; the rest stays for GPU workers and the other project).
# Yield (as final_keeper.sh does for tetcn-cpu): a pending job of the user's other work waiting on a per-user limit makes this keeper
# cancel just enough of its newest jobs and submit none that round; a cancelled fit loses at most one epoch.
# Stops submitting when 10 or more of its jobs failed in the last hour (ALERT in the log).
export USER=$(id -un)
source "$(dirname "$(readlink -f "$0")")/env.sh"
cd "$TETCN_HOME"
log() { echo "$(date -u '+%F %T') $*"; }
exec 8> logs/drivers/cpu10m_keeper.lock  # One keeper at a time (the supervisor starts daemons with fd 9 closed, fd 8 is this lock's).
flock -n 8 || { log "another cpu10m keeper holds the lock; exiting"; exit 0; }
echo $$ > logs/drivers/cpu10m_keeper.pid
log "cpu10m keeper started on $(hostname), pid $$"

round() {
    BAD_NODES=barley-03,barley-04
    [ -f logs/drivers/final_keeper.conf ] && source logs/drivers/final_keeper.conf
    N=$(cat logs/drivers/cpu_10m_jobs 2>/dev/null | tr -dc '0-9' | head -c 3); N=${N:-0}
    jobs=$(squeue -r -u $USER -h -o "%i|%j|%T|%C|%r") || { log "squeue failed; round skipped"; return 0; }
    # One listing; every count below comes from it. An unreadable line (not 5 fields) skips the round.
    echo "$jobs" | awk -F'|' 'NF != 5 && NF > 0 {bad = 1} END {exit bad}' || { log "squeue listing unreadable; round skipped"; return 0; }
    have=$(echo "$jobs" | awk -F'|' '$2 == "tetcn-cpu10m"' | wc -l)
    pending=$(echo "$jobs" | awk -F'|' '$2 == "tetcn-cpu10m" && $3 == "PENDING"' | wc -l)
    used=$(echo "$jobs" | awk -F'|' '{s += $4} END {print s + 0}')
    # Others waiting on a per-user limit: cores (QOSMaxCpuPerUserLimit) or job count (QOSMaxJobsPerUserLimit).
    blocked_cores=$(echo "$jobs" | awk -F'|' '$2 !~ /^tetcn-cpu(10m)?$/ && $3 == "PENDING" && $5 == "QOSMaxCpuPerUserLimit" {s += $4} END {print s + 0}')
    blocked_jobs=$(echo "$jobs" | awk -F'|' '$2 !~ /^tetcn-cpu(10m)?$/ && $3 == "PENDING" && $5 == "QOSMaxJobsPerUserLimit"' | wc -l)
    if [ $((blocked_cores + blocked_jobs)) -gt 0 ]; then
        n=$(( (blocked_cores + 3) / 4 )); [ $blocked_jobs -gt $n ] && n=$blocked_jobs
        # All pending ones (they hold no cores) and the n newest running ones; this also runs with N = 0, to give cores back.
        ids=$(echo "$jobs" | awk -F'|' '$2 == "tetcn-cpu10m" && $3 == "PENDING" {print $1}')
        ids="$ids $(echo "$jobs" | awk -F'|' '$2 == "tetcn-cpu10m" && $3 == "RUNNING" {print $1}' | sort -rn | head -$n)"
        [ -n "${ids// /}" ] && scancel $ids && log "YIELD cancelled $(echo $ids | wc -w) cpu10m jobs: other jobs wait for $blocked_cores cores / $blocked_jobs job slots"
        return 0
    fi
    [ "$N" -gt 0 ] || return 0
    failed=$(sacct -u $USER -n -X -S now-1hours -E now -s F,OOM,NF -o JobName%20 2>/dev/null) || { log "sacct failed; round skipped"; return 0; }
    if [ "$(echo "$failed" | grep -c 'tetcn-cpu10m')" -ge 10 ]; then log "ALERT 10 or more cpu10m jobs failed in the last hour; none submitted"; return 0; fi
    # Unclaimed 10M fits a CPU job may take (class gpuv16/12/7, rank 960-981, no checkpoint yet), as worker_loop picks them.
    work=$($PY - <<'PYEOF'
import json, os
runs, n = os.environ["TETCN_RUNS"], 0
for name in os.listdir(runs + "/queue"):
    p = name.split("_", 2)
    if len(p) != 3 or p[1] not in ("gpuv16", "gpuv12", "gpuv7") or not "960" <= p[0] <= "981":
        continue
    i, folder = p[2][:-5], f"{runs}/trials/{p[2][:2]}/{p[2][:-5]}"
    if os.path.exists(f"{runs}/claims/{i}") or os.path.exists(f"{folder}/checkpoint.pt"):
        continue
    try:
        n += (json.load(open(f"{folder}/spec.json")).get("tags") or {}).get("budget") == 10_000_000
    except (OSError, ValueError):
        pass
print(n)
PYEOF
)
    new=$(( work - pending )); [ $((N - have)) -lt $new ] && new=$((N - have)); [ $new -gt 10 ] && new=10
    for ((i = 0; i < new; i++)); do
        [ $((used + 4)) -le 448 ] || break
        sbatch --exclude="oat-[01-06],$BAD_NODES" slurm/cpu10m_worker.sbatch > /dev/null && used=$((used + 4)) && log "submitted cpu10m worker ($((have + i + 1)) of at most $N; $work unclaimed 10M fits, $used cores)"
    done
}

while true; do
    round
    sleep 300 8>&-  # A killed keeper's sleep must not hold the lock.
done
