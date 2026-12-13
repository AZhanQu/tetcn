"""Review of finished base-model learning-rate searches for stops that may be noise (user, Nov 16).
A search stops when the best rate has a worse rate one step on each side. Here each of those two neighbours is
compared with the best fit by fit (same split and seed, 15 pairs): if the neighbour is not worse by at least two
standard errors, the stop on that side is "weak" and the next rate in that direction is proposed.
  .venv/bin/python slurm/final_review_stops.py          report only
  .venv/bin/python slurm/final_review_stops.py apply    also write studies/final_<dataset>/extra_points.jsonl"""
import collections
import json
import math
import statistics
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

apply = len(sys.argv) > 1 and sys.argv[1] == "apply"
report = []
for dataset in T.FINAL_DATASETS:
    study = T.RUNS_ROOT / "studies" / f"final_{dataset}"
    if not (study / "trials.jsonl").exists():
        continue
    cells = collections.defaultdict(lambda: collections.defaultdict(dict))
    for row in T.read_jsonl(study / "trials.jsonl"):
        tags = row["tags"]
        if tags.get("stage") != "final" or tags.get("arm") != "network" or tags["variant"] not in T.FINAL_BASE:
            continue
        if tags["budget"] in T.FINAL_PAUSED_BUDGETS:
            continue
        cells[(tags["variant"], tags["budget"], tags["context"])][tags["lr_exponents"][0]][(tags["split"], tags["seed"])] = T._val_f1(row["id"])
    proposals = []
    for key, points in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        complete = {e: fits for e, fits in points.items() if len(fits) == 15 and None not in fits.values()}
        if len(complete) < len(points) or len(complete) < 3:
            continue  # Still searching.
        means = {e: statistics.fmean(f.values()) for e, f in complete.items()}
        best = max(means, key=means.get)
        if best - 1 not in means or best + 1 not in means:
            continue
        for side in (-1, 1):
            neighbour = best + side
            differences = [complete[best][pair] - complete[neighbour][pair] for pair in complete[best]]
            mean, error = statistics.fmean(differences), statistics.stdev(differences) / math.sqrt(len(differences))
            weak = mean < 2 * error and mean < 0.01  # A collapse (diverged fits) is not a weak stop, however noisy.
            beyond = best + 2 * side
            row = {"dataset": dataset, "cell": list(key), "best_step": best, "best_f1": round(means[best], 4),
                   "side": "lower" if side < 0 else "higher", "neighbour_f1": round(means[neighbour], 4),
                   "difference": round(mean, 4), "standard_error": round(error, 4), "weak_stop": weak,
                   "next_step_done": beyond in means, "next_step_f1": round(means[beyond], 4) if beyond in means else None}
            report.append(row)
            if weak and beyond not in points:
                proposals.append({"cell": list(key), "exponents": [beyond]})
    print(f"{dataset}: {len(proposals)} extra points proposed")
    if apply and proposals:
        path = study / "extra_points.jsonl"
        have = {(tuple(d["cell"]), tuple(d["exponents"])) for d in map(json.loads, open(path))} if path.exists() else set()
        with open(path, "a") as stream:
            for p in proposals:
                if (tuple(p["cell"]), tuple(p["exponents"])) not in have:
                    stream.write(json.dumps(p) + "\n")
for row in report:
    if row["weak_stop"]:
        print(row["dataset"], row["cell"], "best", row["best_f1"], row["side"], "neighbour", row["neighbour_f1"],
              f"diff {row['difference']} +- {row['standard_error']}", "| next step:", row["next_step_f1"] if row["next_step_done"] else "NOT RUN")
out = Path(__file__).resolve().parents[1] / "results" / "final_review_stops.json"
out.write_text(json.dumps(report, indent=1))
print(len(report), "stop sides checked;", sum(r["weak_stop"] for r in report), "weak;", sum(r["weak_stop"] and not r["next_step_done"] for r in report), "weak and not yet extended")
