"""Table of the TCN sweep (CC25, time blocks and random windows): every grid point with its model, the runs
finished so far and their validation/test scores. Writes results/tcn_sweep_table.{md,csv} and the per-fit
results/tcn_sweep_fits.csv. With --loop it rewrites them every hour (and after the sweep finishes, stops).
Run on the login node: nohup .venv/bin/python slurm/sweep_table.py --loop >> logs/sweep_table.log 2>&1 &
"""
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RUNS = os.environ.get("TETCN_RUNS", "/scratch/users/azq/tetcn_runs")
OUT = Path(__file__).resolve().parents[1] / "results"
STUDY = f"{RUNS}/studies/tcn_sweep_cc25"
DESIGNS = ["time_blocks", "random_windows", "temporal"]
MAX_CONTEXT = {"time_blocks": 120, "random_windows": 60, "temporal": 240}  # Mostly-real input (Oct 31).


def load():
    trials = {}
    for line in open(f"{STUDY}/trials.jsonl"):
        item = json.loads(line)
        trials[item["id"]] = item["tags"]
    fits = []
    for trial, tags in trials.items():
        directory = f"{RUNS}/trials/{trial[:2]}/{trial}"
        spec = json.load(open(f"{directory}/spec.json"))
        if tags["context"] > MAX_CONTEXT[tags["design"]]:
            continue  # Stopped (Oct 31): input mostly padding at these contexts.
        isolation = None if tags["design"] == "temporal" else "strict"
        if tags["context"] > 30 and (spec["data"].get("isolated_context") != isolation or spec["model"].get("pool") != "masked_mean"):
            continue  # Superseded (Oct 30): strict isolation (random designs), full-receptive-field depth, masked pooling.
        row = {"trial": trial, "design": tags["design"], "context": tags["context"], "target_parameters": tags["target_parameters"],
               "seed": tags["seed"], "parameters": spec["model"]["_parameters"], "tcn_width": spec["model"]["tcn_width"],
               "tcn_blocks": spec["model"]["tcn_blocks"], "micro_batch": spec["train"]["micro_batch"], "status": "queued"}
        if os.path.exists(f"{RUNS}/claims/{trial}") and time.time() - os.stat(f"{RUNS}/claims/{trial}").st_mtime < 300:
            row["status"] = "running"
        try:
            record = json.load(open(f"{directory}/result.json"))
        except (OSError, ValueError):
            record = None
        if record:
            row["status"] = record["status"]
            row["device"] = record.get("device")
            result = record.get("result") or {}
            row.update(best_epoch=result.get("best_epoch"), epochs_run=result.get("epochs_run"),
                       fit_minutes=round((result.get("fit_seconds") or 0) / 60, 1))
            for part in ("val", "test"):
                metrics = ((result.get("evaluations") or {}).get(part) or {}).get("metrics") or {}
                row[f"{part}_loss"] = metrics.get("loss")
                row[f"{part}_f1"] = metrics.get("capture_balanced_macro_f1")
                row[f"{part}_f1_wo_kaiji"] = metrics.get("capture_balanced_macro_f1_without_kaiji")
        fits.append(row)
    return fits


def summary(values):
    values = [v for v in values if v is not None]
    if not values:
        return ""
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}"


def write(fits):
    os.makedirs(OUT, exist_ok=True)
    keys = list(dict.fromkeys(k for row in fits for k in row))
    with open(f"{OUT}/tcn_sweep_fits.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(sorted(fits, key=lambda r: (r["design"], r["context"], r["target_parameters"], r["seed"])))
    points = {}
    for row in fits:
        points.setdefault((row["design"], row["context"], row["target_parameters"]), []).append(row)
    table = []
    for (design, context, target), rows in sorted(points.items()):
        ok = [r for r in rows if r["status"] == "ok"]
        state = f"{len(ok)}/3 done" + (f", {sum(r['status'] == 'running' for r in rows)} running" if any(r["status"] == "running" for r in rows) else "")
        bad = [r["status"] for r in rows if r["status"] not in ("ok", "queued", "running")]
        if bad:
            state += f", {len(bad)} {'/'.join(sorted(set(bad)))}"
        table.append({"design": design, "context": context, "target_parameters": target, "parameters": rows[0]["parameters"],
                      "tcn_blocks": rows[0]["tcn_blocks"], "tcn_width": rows[0]["tcn_width"], "micro_batch": rows[0]["micro_batch"], "runs": state,
                      "val_loss": summary([r.get("val_loss") for r in ok]), "val_f1": summary([r.get("val_f1") for r in ok]),
                      "test_f1": summary([r.get("test_f1") for r in ok]),
                      "test_f1_wo_kaiji": summary([r.get("test_f1_wo_kaiji") for r in ok]),
                      "best_epoch": f"{statistics.mean([r['best_epoch'] for r in ok if r.get('best_epoch')]):.1f}" if ok else "",
                      "fit_minutes": f"{statistics.mean([r['fit_minutes'] for r in ok]):.1f}" if ok else ""})
    with open(f"{OUT}/tcn_sweep_table.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    done = sum(1 for r in fits if r["status"] == "ok")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"# TCN context × size sweep, CC25 (updated {now})", "",
             f"**{done} of {len(fits)} fits done** ({sum(1 for r in fits if r['status'] == 'running')} running). "
             "TCN with depth for a receptive field covering the context (4 to 11 blocks) and width set by the parameter target; contexts above 30 average only over real flows; AdamW, constant LR 0.03, weight decay 1e-4; early stopping "
             "on validation loss (patience 5, at most 300 epochs of 8,192 sampled windows); split 0; seeds 42, 43, 44; "
             "contexts above 30 use strict partition isolation (context flows only from the window's own partition; the rest is padding). Metric: capture-balanced macro F1 (mean ± SD over finished runs).", ""]
    for design in DESIGNS:
        lines += [f"## {design.replace('_', ' ').capitalize()}", "", "### Test macro F1 (mean over runs) by context and size step", ""]
        lines.append("| Context | ×1 | ×2 | ×4 | ×8 | ×16 |")
        lines.append("|---|---|---|---|---|---|")
        for context in sorted({c for d, c, _ in points if d == design}):
            cells = []
            for row in [t for t in table if t["design"] == design and t["context"] == context]:
                cells.append(row["test_f1"].split(" ")[0] if row["test_f1"] else "…")
            lines.append(f"| {context} | " + " | ".join(cells) + " |")
        lines += ["", "### All points", "",
                  "| Context | Target params | Params | Blocks | Width | Micro-batch | Runs | Val loss | Val F1 | Test F1 | Test F1 w/o Kaiji | Best epoch | Minutes/fit |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in [t for t in table if t["design"] == design]:
            lines.append(f"| {row['context']} | {row['target_parameters']:,} | {row['parameters']:,} | {row['tcn_blocks']} | {row['tcn_width']} | {row['micro_batch']} | "
                         f"{row['runs']} | {row['val_loss']} | {row['val_f1']} | {row['test_f1']} | {row['test_f1_wo_kaiji']} | "
                         f"{row['best_epoch']} | {row['fit_minutes']} |")
        lines.append("")
    lines.append("Size step ×k means target parameters = 4,096 × (context / 15) × k. Per-fit details: `tcn_sweep_fits.csv`.")
    with open(f"{OUT}/tcn_sweep_table.md", "w") as stream:
        stream.write("\n".join(lines) + "\n")
    return done, len(fits)


if __name__ == "__main__":
    while True:
        done, total = write(load())
        print(f"{datetime.now():%F %T} table updated: {done}/{total} fits done", flush=True)
        finished = os.path.exists(f"{STUDY}/milestones.jsonl") and "sweep complete" in open(f"{STUDY}/milestones.jsonl").read()
        if "--loop" not in sys.argv or finished:
            break
        time.sleep(3600)
