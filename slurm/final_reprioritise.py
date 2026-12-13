"""Re-number the queue entries of unfinished final-experiment fits to the order of work the user set on Nov 19
(all of CC25; then on TLS/QUIC: 10K, 100K individual models, 100K hybrids, 1M individual, 1M hybrids).
Only queue file names change; no Slurm job is touched and running fits carry on.
Run with the drivers stopped: .venv/bin/python slurm/final_reprioritise.py [apply]"""
import collections
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

apply = len(sys.argv) > 1 and sys.argv[1] == "apply"
queue = T.RUNS_ROOT / "queue"
entries = collections.defaultdict(list)
for entry in queue.iterdir():
    parts = entry.name.split("_")
    if entry.name.endswith(".json") and parts[1] in ("cpuv7", "gpuv7"):
        entries[parts[2][:-5]].append(entry)
changed, kept, summary = 0, 0, collections.Counter()
for dataset in T.FINAL_DATASETS:
    seen = set()
    for row in T.read_jsonl(T.RUNS_ROOT / "studies" / f"final_{dataset}" / "trials.jsonl"):
        identifier, tags = row["id"], row["tags"]
        if identifier in seen or identifier not in entries or tags["budget"] in T.FINAL_PAUSED_BUDGETS:
            continue
        seen.add(identifier)
        if (T.trial_dir(identifier) / "result.json").exists():
            continue
        base = tags["variant"] in T.FINAL_BASE
        special = tags.get("stage") == "final_horizon" or tags["arm"] == "with_xgboost"
        asked = ((400, 499) if base else (900, 999)) if special else ((100, 399) if base else (500, 899))
        low, high = T.final_band(dataset, tags, asked)
        minutes, cpu_ok = T.final_cpu_plan(dataset, tags)
        cpu_priority = low + int((high - low) * min(1.0, math.log1p(minutes) / math.log1p(T.HYBRID_CPU_LIMIT)))
        gpu_priority = high - (cpu_priority - low)
        wanted = {f"{gpu_priority:03d}_gpuv7_{identifier}.json": ("gpuv7", gpu_priority)}
        if cpu_ok:
            wanted[f"{cpu_priority:03d}_cpuv7_{identifier}.json"] = ("cpuv7", cpu_priority)
        have = {e.name for e in entries[identifier]}
        if have == set(wanted):
            kept += 1
            continue
        changed += 1
        summary[(dataset, tags["budget"], "individual" if base else "hybrid", f"{low}-{high}")] += 1
        if apply:
            for name, (device, priority) in wanted.items():
                T.write_json(queue / name, {"id": identifier, "device": device, "priority": priority})
            for entry in entries[identifier]:
                if entry.name not in wanted:
                    entry.unlink(missing_ok=True)
            main = next(n for n, (d, _) in wanted.items() if d == ("cpuv7" if cpu_ok else "gpuv7"))
            (T.trial_dir(identifier) / "queued").write_text(main, encoding="utf-8")
            T.final_secondary_entry(dataset, identifier, tags)
for key, count in sorted(summary.items()):
    print(key, count)
print(f"{changed} fits {'re-numbered' if apply else 'would be re-numbered'}; {kept} already in order")
