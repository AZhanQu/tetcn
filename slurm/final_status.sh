#!/bin/bash
# One-shot status of the final experiments (processes, jobs, tuned settings, every learning-rate point, run times).
cd /home/users/azq/tetcn
date -u
for f in final_cc25 final_tls_year22 final_quic22 final_keeper final_lr_live; do p=$(cat logs/drivers/$f.pid 2>/dev/null); [ -n "$p" ] && echo "$f pid=$p alive=$(ps -p $p -o pid= 2>/dev/null | wc -l)"; done
echo "page age $(( $(date +%s) - $(stat -c %Y results/final_lr_live.artifact.html) )) s"
squeue -u $USER -h -o "%j %T %C" | awk '{a[$1" "$2]++; c[$1" "$2]+=$3} END{for(k in a) print k, a[k], "jobs", c[k], "cores"}'
squeue -u $USER -h -t PD -o "%j %r" | sort | uniq -c
grep ALERT logs/final_keeper.log | tail -3; tail -1 logs/final_keeper.log
for d in cc25 tls_year22 quic22; do [ -f logs/drivers/final_$d.out ] && grep "done after" logs/drivers/final_$d.out | cut -c29-200; done
sacct -j 1977680,1977681 -X -n -o JobID,State,Elapsed
grep -E "RESULT|SMOKE|Traceback|Error" logs/smoke_final_1977680.out logs/smoke_final_1977681.out | cut -c1-230
.venv/bin/python - <<'EOF'
import tetcn as T, collections
for ds in T.FINAL_DATASETS:
    path=T.RUNS_ROOT/"studies"/f"final_{ds}"/"trials.jsonl"
    if not path.exists(): continue
    c=collections.Counter(); ex=[]; secs=collections.defaultdict(list)
    pts=collections.defaultdict(lambda: collections.defaultdict(list)); xgb=collections.defaultdict(list)
    for r in T.read_jsonl(path):
        rec=T.trial_result(r["id"]); t=r["tags"]
        st=rec["status"] if rec else ("running" if (T.trial_dir(r["id"])/"log.txt").exists() else "queued")
        c[st]+=1
        key=(t["budget"],t["variant"],t["context"])
        ev=(rec.get("result") or {}).get("evaluations") or {} if rec else {}
        test=((ev.get("test") or {}).get("metrics") or {}).get("capture_balanced_macro_f1")
        if t["stage"]=="final" and t["arm"]=="network":
            spec=T.read_json(T.trial_dir(r["id"])/"spec.json")
            pts[key][tuple(sorted(spec["train"]["learning_rates"].items()))].append((st,T._val_f1(r["id"]) if rec else None,test))
        else:
            xgb[key+(t["arm"] if t["stage"]=="final" else "horizon",)].append((st,test,((rec or {}).get("result") or {}).get("xgboost",{}).get("nodes_used")))
        if rec and st=="ok": secs[(t["variant"],t["budget"],t["arm"],rec["device"])].append(rec["wall_seconds"])
        if rec and st!="ok" and len(ex)<3: ex.append((t,(rec.get("error") or "")[:500]))
    print("==",ds,dict(c))
    for key,v in sorted(pts.items()):
        row=[]
        for rates,fits in sorted(v.items(), key=lambda kv: kv[0]):
            done=[f for f in fits if f[0] not in("running","queued")]
            r="/".join(f"{x[1]:g}" for x in rates)
            if len(done)==len(fits):
                vals=[f[1] if f[1] is not None else -1 for f in done]; tests=[f[2] for f in done if f[2] is not None]
                row.append(f"{r}: {sum(vals)/len(vals):.4f} (test {sum(tests)/max(1,len(tests)):.4f})")
            else: row.append(f"{r}: {len(done)}/{len(fits)}")
        print(key," | ".join(row))
    for key,v in sorted(xgb.items()):
        done=[f for f in v if f[0] not in("running","queued")]; tests=[f[1] for f in done if f[1] is not None]; nodes=[f[2] for f in done if f[2]]
        print("extra",key,f"{len(done)}/{len(v)}",(f"test {sum(tests)/len(tests):.4f}" if tests else ""),(f"nodes {min(nodes)}-{max(nodes)}" if nodes else ""))
    for k,v in sorted(secs.items()): print("minutes/fit",k,round(sum(v)/len(v)/60,1),len(v))
    print("failures:",ex)
EOF
