#!/bin/bash
# Compact hourly summary of the final experiments: status, tuned settings since the last driver restart,
# settings tuned since a given UTC time (arg 1, e.g. 2026-11-16T19:19), extended searches, keeper events.
source "$(dirname "$(readlink -f "$0")")/env.sh"
cd "$TETCN_HOME"
export USER=${USER:-$(id -un)}
SINCE=${1:-0000}
S=$(mktemp)
slurm/final_status.sh > $S 2>&1; sed -n 1,7p $S
squeue -r -u $USER -h -o "%j %T" | sort | uniq -c; squeue -u $USER -h -t PD -o "%j %r" | sort | uniq -c
grep "^== \|failures" $S | cut -c1-300; rm -f $S
for d in cc25 tls_year22 quic22; do
  n=$(grep -n "\] 0 of 30 active settings tuned" logs/drivers/final_$d.out | tail -1 | cut -d: -f1)
  echo "$d tuned since driver restart: $(tail -n +$n logs/drivers/final_$d.out | grep "done after" | awk -F'] ' '{print $2}' | sort -u | wc -l); tracebacks $(tail -n +$n logs/drivers/final_$d.out | grep -c Traceback)"
  tail -n +$n logs/drivers/final_$d.out | grep "done after" | awk -v s="$SINCE" '$1 > s' | awk -F'] ' '{print "   new: " $2}' | sort -u | cut -c1-185
done
grep -E "ALERT|YIELD|cancelled" logs/final_keeper.log | tail -1; tail -1 logs/final_keeper.log
squeue -u $USER -h -n tetcn-gpu -o "%.10i %.8T %.10M %.11l" | tr '\n' ';'; echo
$PY - <<'EOF'
import json, tetcn as T, statistics, collections
for ds in T.FINAL_DATASETS:
    p=T.RUNS_ROOT/"studies"/f"final_{ds}"/"extra_points.jsonl"
    if not p.exists(): continue
    pts=collections.defaultdict(lambda: collections.defaultdict(list))
    for r in T.read_jsonl(T.RUNS_ROOT/"studies"/f"final_{ds}"/"trials.jsonl"):
        t=r["tags"]
        if t["stage"]!="final" or t["arm"]!="network": continue
        pts[(t["variant"],t["budget"],t["context"])][tuple(t["lr_exponents"])].append(T._val_f1(r["id"]) if T.trial_result(r["id"]) else None)
    for x in map(json.loads, open(p)):
        k=tuple(x["cell"]); e=tuple(x["exponents"]); v=pts[k].get(e,[]); done=[a for a in v if a is not None]
        comp={ee:statistics.fmean(vv) for ee,vv in pts[k].items() if None not in vv and len(vv)==15}
        best=max(comp,key=comp.get) if comp else None
        print("extra",ds,k,e,f"{len(done)}/{len(v)}",(round(statistics.fmean(done),4) if len(done)==15 and v else ""),"| best",best,round(comp[best],4) if best else "", "points",len(pts[k]))
EOF
