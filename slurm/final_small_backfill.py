"""One-off (user, Nov 20): give every waiting 10K/100K fit of the final experiments a "gpusmall" queue entry, at the
priority of its ordinary CPU entry (same band and cost formula as final_small_entry). Drivers add these entries for
new fits; fits queued before the change need this backfill. Run: .venv/bin/python slurm/final_small_backfill.py [apply]"""
import collections
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

apply = len(sys.argv) > 1 and sys.argv[1] == "apply"
queue = T.RUNS_ROOT / "queue"
cpu_priority, small = {}, set()
for entry in queue.iterdir():
    parts = entry.name.rsplit(".", 1)[0].split("_")
    if parts[1] == T.FINAL_SMALL_CLASS:
        small.add(parts[2])
    elif parts[1].startswith("cpu"):
        cpu_priority[parts[2]] = min(int(parts[0]), cpu_priority.get(parts[2], 999))
added = collections.Counter()
for dataset in T.FINAL_DATASETS:
    seen = set()
    for row in T.read_jsonl(T.RUNS_ROOT / "studies" / f"final_{dataset}" / "trials.jsonl"):
        identifier, tags = row["id"], row["tags"]
        if identifier in seen or tags.get("budget", 0) > 100_000 or identifier in small or identifier not in cpu_priority:
            continue
        seen.add(identifier)
        if (T.trial_dir(identifier) / "result.json").exists():
            continue
        priority = cpu_priority[identifier]
        if apply:
            T.write_json(queue / f"{priority:03d}_{T.FINAL_SMALL_CLASS}_{identifier}.json",
                         {"id": identifier, "device": T.FINAL_SMALL_CLASS, "priority": priority})
        added[(dataset, tags["budget"], tags["variant"])] += 1
for key, count in sorted(added.items()):
    print(key, count)
print(sum(added.values()), "gpusmall entries", "added" if apply else "to add")
