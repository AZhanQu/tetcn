"""Table of the context x size sweep (CC25) for TCN, Transformer encoder (TE) and Gated DeltaNet (GDN), trained
with AdamW and warmup + linear decay to convergence (Oct 31). Writes results/context_sweep_table.{md,csv} and
the per-fit results/context_sweep_fits.csv. With --loop it rewrites them every hour until the sweep finishes.
Run on the login node: nohup .venv/bin/python slurm/context_table.py --loop >> logs/context_table.log 2>&1 &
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
# The converged 120-epoch sweep by default; the 60-epoch reference run with
# CONTEXT_STUDY=context_sweep_cc25 CONTEXT_PREFIX=context_sweep_60ep.
STUDY = f"{RUNS}/studies/{os.environ.get('CONTEXT_STUDY', 'context_sweep_120ep_cc25')}"
PREFIX = os.environ.get("CONTEXT_PREFIX", "context_sweep")
VARIANTS = [("tcn", "TCN"), ("transformer", "TE"), ("gdn", "GDN")]
GROUPS = None  # Per-architecture tables: (file label, variants); None = one per variant.
DESCRIPTION = ("Peak LR: TCN 0.03, TE 0.01, GDN 0.01. TCN depth covers the context (4 to 6 blocks), width set by the "
               "parameter target; TE and GDN have 2 layers, 4 heads, feed-forward 4 × width, width (multiple of 4) set by the target.")
SHAPE_NOTE = "Shape: blocks × width (TCN) or layers × width (TE/GDN)."
if "hybrid" in STUDY:
    # Hybrid sweep (Nov 1): 4 hybrids x every subset of stage-level skips around the later stages.
    NAMES = {"tetcn": "TETCN", "tcnte": "TCNTE", "gdntetcn": "GDNTETCN", "gdntcnte": "GDNTCNTE"}
    STAGE = {"te": "TE", "tcn": "TCN", "gdn": "GDN"}
    ORDER = {"tetcn": ["te", "tcn"], "tcnte": ["tcn", "te"], "gdntetcn": ["gdn", "te", "tcn"], "gdntcnte": ["gdn", "tcn", "te"]}
    VARIANTS, GROUPS = [], []
    for base, later in ((b, o[1:]) for b, o in ORDER.items()):
        members = []
        for mask in range(2 ** len(later)):
            skips = [stage for i, stage in enumerate(later) if mask >> i & 1]
            label = NAMES[base] + (", skip " + " + ".join(STAGE[x] for x in skips) if skips else ", no skip")
            VARIANTS.append((base + "".join(f"+{x}" for x in skips), label))
            members.append(VARIANTS[-1])
        GROUPS.append((NAMES[base], members))
    DESCRIPTION = ("Peak LR per part: TCN 0.03, TE 0.01, GDN 0.01. One shared width (multiple of 4) for every stage, set by the "
                   "parameter target; TE and GDN parts have 2 layers, 4 heads, feed-forward 4 × width; TCN depth covers the "
                   "context (4 to 6 blocks). A skip around a stage adds its input to its output (x + stage(x)), on top of the "
                   "residual connections inside each stage.")
    SHAPE_NOTE = "Shape: shared width; TCN blocks."
DESIGNS = ["time_blocks", "random_windows", "temporal"]


def history_stats(directory):
    """Convergence of a finished fit: relative change of the training loss over its last 10 epochs."""
    try:
        rows = list(csv.DictReader(open(f"{directory}/history.csv")))
    except OSError:
        return {}
    losses = [float(r["train_loss"]) for r in rows]
    if len(losses) < 11:
        return {}
    return {"train_loss_final": losses[-1], "train_loss_change_last10": (losses[-1] - losses[-11]) / losses[-11]}


def load():
    fits = []
    for line in open(f"{STUDY}/trials.jsonl"):
        item = json.loads(line)
        trial, tags = item["id"], item["tags"]
        directory = f"{RUNS}/trials/{trial[:2]}/{trial}"
        spec = json.load(open(f"{directory}/spec.json"))
        model = spec["model"]
        row = {"trial": trial, "variant": tags["variant"], "design": tags["design"], "context": tags["context"],
               "target_parameters": tags["target_parameters"], "seed": tags["seed"], "parameters": model["_parameters"],
               "shape": (f"{model['tcn_blocks']}x{model['tcn_width']}" if tags["variant"] == "tcn" else f"2x{model['te_width']}"
                         if tags["variant"] in ("transformer", "gdn") else f"w {model['te_width']}, {model['tcn_blocks']} blocks"),
               "learning_rate": spec["train"]["learning_rates"].get("all") or " / ".join(f"{k} {v}" for k, v in spec["train"]["learning_rates"].items()), "micro_batch": spec["train"]["micro_batch"], "epochs": spec["train"]["epochs"], "status": "queued"}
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
            row.update(history_stats(directory))
        fits.append(row)
    return fits


def summary(values, digits=4):
    values = [v for v in values if v is not None]
    if not values:
        return ""
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{statistics.mean(values):.{digits}f} ± {statistics.stdev(values):.{digits}f}"


def write(fits):
    os.makedirs(OUT, exist_ok=True)
    order = {v: i for i, (v, _) in enumerate(VARIANTS)}
    keys = list(dict.fromkeys(k for row in fits for k in row))
    with open(f"{OUT}/{PREFIX}_fits.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(sorted(fits, key=lambda r: (order[r["variant"]], r["design"], r["context"], r["target_parameters"], r["seed"])))
    points = {}
    for row in fits:
        points.setdefault((row["variant"], row["design"], row["context"], row["target_parameters"]), []).append(row)
    table = []
    for (variant, design, context, target), rows in sorted(points.items(), key=lambda kv: (order[kv[0][0]], kv[0][1:])):
        ok = [r for r in rows if r["status"] == "ok"]
        state = f"{len(ok)}/3 done" + (f", {sum(r['status'] == 'running' for r in rows)} running" if any(r["status"] == "running" for r in rows) else "")
        bad = [r["status"] for r in rows if r["status"] not in ("ok", "queued", "running")]
        if bad:
            state += f", {len(bad)} {'/'.join(sorted(set(bad)))}"
        table.append({"variant": variant, "design": design, "context": context, "target_parameters": target, "parameters": rows[0]["parameters"],
                      "shape": rows[0]["shape"], "learning_rate": rows[0]["learning_rate"], "micro_batch": rows[0]["micro_batch"], "runs": state,
                      "val_loss": summary([r.get("val_loss") for r in ok]), "val_f1": summary([r.get("val_f1") for r in ok]),
                      "test_f1": summary([r.get("test_f1") for r in ok]),
                      "test_f1_wo_kaiji": summary([r.get("test_f1_wo_kaiji") for r in ok]),
                      "best_epoch": f"{statistics.mean([r['best_epoch'] for r in ok if r.get('best_epoch')]):.1f}" if ok else "",
                      "train_loss_change_last10": summary([r.get("train_loss_change_last10") for r in ok], 3),
                      "fit_minutes": f"{statistics.mean([r['fit_minutes'] for r in ok]):.1f}" if ok else ""})
    with open(f"{OUT}/{PREFIX}_table.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    done = sum(1 for r in fits if r["status"] == "ok")
    # The unified table, and one per architecture (user, Oct 31).
    markdown(fits, points, table, VARIANTS, f"{OUT}/{PREFIX}_table.md")
    for label, members in GROUPS or [(label, [(variant, label)]) for variant, label in VARIANTS]:
        markdown([r for r in fits if r["variant"] in dict(members)], points, table, members,
                 f"{OUT}/{PREFIX}_table_{label.lower()}.md")
    return done, len(fits)


def markdown(fits, points, table, variants, path):
    done = sum(1 for r in fits if r["status"] == "ok")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    families = {label.split(",")[0] for _, label in variants}
    title = ", ".join(label for _, label in variants) if len(variants) <= 3 else (families.pop() if len(families) == 1 else "hybrids")
    lines = [f"# Context × size sweep, CC25: {title} (updated {now})", "",
             f"**{done} of {len(fits)} fits done** ({sum(1 for r in fits if r['status'] == 'running')} running). "
             f"AdamW (weight decay 1e-4), 1 warmup epoch then linear decay to 0 over {fits[0]['epochs']} epochs of 8,192 sampled windows; "
             f"checkpoint = lowest validation loss. {DESCRIPTION} Contexts above 30 pool over real flows only and, for random "
             "designs, use strict partition isolation. Split 0; seeds 42, 43, 44. Metric: capture-balanced macro F1 "
             f"(mean ± SD over finished runs). {SHAPE_NOTE}", ""]
    for design in DESIGNS:
        lines += [f"## {design.replace('_', ' ').capitalize()}", "", "### Test macro F1 (mean of seeds) by context and size step", "",
                  "| Model | Context | ×1 | ×2 | ×4 | ×8 | ×16 |", "|---|---|---|---|---|---|---|"]
        for variant, label in variants:
            for context in sorted({c for v, d, c, _ in points if v == variant and d == design}):
                cells = [row["test_f1"].split(" ")[0] if row["test_f1"] else "…"
                         for row in table if row["variant"] == variant and row["design"] == design and row["context"] == context]
                lines.append(f"| {label} | {context} | " + " | ".join(cells) + " |")
        lines += ["", "### All points", "",
                  "| Model | Context | Target params | Params | Shape | Micro-batch | Runs | Val loss | Val F1 | Test F1 | Test F1 w/o Kaiji | Best epoch | Train-loss change, last 10 epochs | Minutes/fit |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in [t for t in table if t["design"] == design and t["variant"] in dict(variants)]:
            lines.append(f"| {dict(VARIANTS)[row['variant']]} | {row['context']} | {row['target_parameters']:,} | {row['parameters']:,} | {row['shape']} | "
                         f"{row['micro_batch']} | {row['runs']} | {row['val_loss']} | {row['val_f1']} | {row['test_f1']} | "
                         f"{row['test_f1_wo_kaiji']} | {row['best_epoch']} | {row['train_loss_change_last10']} | {row['fit_minutes']} |")
        lines.append("")
    lines.append(f"Size step ×k means target parameters = 4,096 × (context / 15) × k. Per-fit details: `{PREFIX}_fits.csv`.")
    with open(path, "w") as stream:
        stream.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    while True:
        done, total = write(load())
        print(f"{datetime.now():%F %T} table updated: {done}/{total} fits done", flush=True)
        finished = os.path.exists(f"{STUDY}/milestones.jsonl") and "sweep complete" in open(f"{STUDY}/milestones.jsonl").read()
        if "--loop" not in sys.argv or finished:
            break
        time.sleep(3600)
