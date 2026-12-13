"""One-off (Nov 13, user: larger fits on free CPUs): give already-queued final-experiment fits that are now
CPU-eligible a CPU queue entry beside their GPU one, and record the CPU-time estimate in their spec.
Run on the login node after the drivers are restarted: .venv/bin/python slurm/final_cpu_twins.py"""
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

queue = T.RUNS_ROOT / "queue"
have_cpu = {p.name.split("_")[2][:-5] for p in queue.iterdir() if "_cpuv7_" in p.name}
added = {}
for dataset in T.FINAL_DATASETS:
    path = T.RUNS_ROOT / "studies" / f"final_{dataset}" / "trials.jsonl"
    seen = set()
    for row in (T.read_jsonl(path) if path.exists() else []):
        identifier, tags = row["id"], row["tags"]
        if identifier in seen or identifier in have_cpu:
            continue
        seen.add(identifier)
        directory = T.trial_dir(identifier)
        if (directory / "result.json").exists() or (T.RUNS_ROOT / "claims" / identifier).exists():
            continue
        name, budget = tags["variant"], tags["budget"]
        minutes = T.final_cpu_minutes(name, budget) * (1 if dataset == "cc25" else 8) * tags.get("length", 1)
        ok = budget <= T.FINAL_CPU_BUDGET[dataset] and minutes <= T.HYBRID_CPU_LIMIT and (dataset == "cc25" or name in T.FINAL_BASE or budget <= T.FINAL_CPU_HYBRID_BUDGET)
        if not ok:
            continue
        base = name in T.FINAL_BASE
        if tags.get("stage") == "final_horizon" or tags["arm"] == "with_xgboost":
            band = (400, 499) if base else (900, 999)
        else:
            band = (100, 399) if base else (500, 899)
        low, high = {"cc25": band, "tls_year22": (950, 974), "quic22": (975, 999)}[dataset]
        priority = low + int((high - low) * min(1.0, math.log1p(minutes) / math.log1p(T.HYBRID_CPU_LIMIT)))
        spec = T.read_json(directory / "spec.json")
        spec["resources"] = {**(spec.get("resources") or {}), "cpu_hours": round(minutes / 60, 2)}
        T.write_json(directory / "spec.json", spec)
        T.write_json(queue / f"{priority:03d}_cpuv7_{identifier}.json", {"id": identifier, "device": "cpuv7", "priority": priority})
        added[(dataset, name, budget)] = added.get((dataset, name, budget), 0) + 1
for key, count in sorted(added.items()):
    print(key, count)
print("added", sum(added.values()), "CPU entries")
