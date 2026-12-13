"""Edge rule of the step-weighting study (user, Nov 20): once every queued point of a (model, dataset, context, scheme)
has all its fits, if the best point by mean validation F1 is the lowest or highest Transformer rate tried, queue the next
point one factor of 3 further out (hybrids: only the Transformer part moves; GDN and TCN stay fixed), with the same fits
(15 for the causal TE, 6 for the hybrids). Repeats until the best point has a tried rate on both sides.
Run on a login node: setsid nohup .venv/bin/python slurm/step_weights_edges.py --loop 300 >> logs/step_weights_edges.log 2>&1 &"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

STUDY = "stepweights_causal10k"
BUDGET, BAND = 10_000, (50, 69)
HELD_CONTEXTS = set()  # User: context 15 first; context 30 from Nov 20, 2 AM PST (QUIC22, then TLS-Year22).
HELD_DATASETS = {"cc25"}  # User, 11:55 PM PST: CC25 keeps the results it has; no more CC25 points.
# User, Nov 20 (11:30 PM PST): "see if TE and cTE have the same rates" on TLS-Year22 and QUIC22: uniform cTE runs first
# on every CPU (priority 1), its edge points too.
FRONT = {("causal_transformer", "tls_year22", "uniform"), ("causal_transformer", "quic22", "uniform")}


def te_index(name):
    groups = T.final_groups(name.removeprefix(T.FINAL_CAUSAL))
    return sorted(groups).index("all" if groups == ["all"] else "encoder")


def sweep(study):
    path = T.RUNS_ROOT / "studies" / STUDY / "trials.jsonl"
    cells, seen = {}, set()
    for row in T.read_jsonl(path):
        tags = row["tags"]
        if row["id"] in seen or tags["context"] in HELD_CONTEXTS:
            continue
        seen.add(row["id"])
        spec = T.read_json(T.trial_dir(row["id"]) / "spec.json")
        if spec["data"]["dataset"] in HELD_DATASETS:
            continue
        key = (tags["variant"], spec["data"]["dataset"], tags["context"], tags["step_weights"])
        point = cells.setdefault(key, {}).setdefault(tuple(tags["lr_exponents"]),
                                                     {"rates": spec["train"]["learning_rates"], "ids": [], "runs": set()})
        point["ids"].append(row["id"])
        point["runs"].add((tags["split"], tags["seed"]))
    queued = 0
    for (name, dataset, context, scheme), points in sorted(cells.items()):
        scores = {}
        for exponents, point in points.items():
            values = [T._val_f1(i) if (T.trial_dir(i) / "result.json").exists() else None for i in point["ids"]]
            if None in values:
                break  # A point still running: wait for the whole round.
            scores[exponents] = sum(values) / len(values)
        else:
            position = te_index(name)
            steps = sorted(e[position] for e in points)
            best = max(scores, key=scores.get)
            if best[position] not in (steps[0], steps[-1]):
                continue  # Interior: this scheme's scan is settled.
            direction = -1 if best[position] == steps[0] else 1
            new = tuple(e + direction if i == position else e for i, e in enumerate(best))
            if new in points:
                continue
            centre_exponents = next(iter(points))
            centre = points[centre_exponents]["rates"]  # Rates = centre x 3^(exponents - its exponents).
            base = {g: centre[g] / T.FINAL_LR_STEP ** e for g, e in zip(sorted(centre), centre_exponents)}
            rates = T.final_rates(base, new)
            runs = sorted(points[best]["runs"])
            minutes = T.final_cpu_minutes(name, BUDGET) * (1 if dataset == "cc25" else 8)
            for run in runs:
                spec = T.final_spec(dataset, name, BUDGET, context, rates, run, "network", exponents=new,
                                    stage="step_weights", step_weights=scheme)
                spec["tags"]["step_weights"] = scheme
                spec["tags"]["edge_rule"] = True
                # User, Nov 20 (midnight PST): QUIC22 first, TLS-Year22 confirms: uniform cTE 1 (QUIC) / 40 (TLS),
                # the rest of the study 10-29 (QUIC) / 50-69 (TLS).
                if context == 30:
                    band = (70, 79) if dataset == "quic22" else (80, 89)
                elif (name, dataset, scheme) in FRONT:
                    band = (1, 1) if dataset == "quic22" else (40, 40)
                else:
                    band = (10, 29) if dataset == "quic22" else BAND
                identifier = T._queue_both(study, spec, minutes, True, band, version="v9")
                T.final_small_entry(identifier, spec["tags"], minutes, band)
                queued += 1
            print(f"{time.strftime('%F %T')} {name} {dataset} ctx{context} {scheme}: best {best} (val {scores[best]:.4f}) at the "
                  f"edge of {steps}; queued {new} = {rates} ({len(runs)} fits)", flush=True)
    return queued


if __name__ == "__main__":
    study = T.Study(STUDY, priority=100)
    if "--loop" in sys.argv:
        seconds = int(sys.argv[sys.argv.index("--loop") + 1])
        while True:
            try:
                sweep(study)
            except Exception as error:  # A half-written result: try again next round.
                print(time.strftime("%F %T"), "skipped:", type(error).__name__, error, flush=True)
            time.sleep(seconds)
    print(sweep(study), "fits queued")
