"""Is a 50,000-flow validation sample as good as the 500,000 used now for per-epoch model selection on TLS/QUIC?
(user, Nov 13). For random-window split 0 of each dataset: class coverage and per-class counts of the
class-stratified samples, and, for every finished final-experiment fit with saved validation predictions,
macro F1 on the full evaluation sample (4.5M) against the 500K and 50K samples.
Run: .venv/bin/python slurm/bench/val_subsample_check.py tls_year22|quic22"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from sklearn.metrics import f1_score
import tetcn as T

dataset = sys.argv[1]
pool, _ = T.resolve_pool(dataset, 30)
y = np.asarray(pool.y)
classes = len(pool.class_names)
out = {"dataset": dataset, "classes": classes, "splits": {}, "fits": []}
samples = {}
for split in T.FINAL_SPLITS:
    val = np.load(pool.split_dir("random_windows", split) / "outer_val.npy")
    labels = y[val]
    kept = T.stratified_subsample(labels, T.EVAL_MAX)          # The 4.5M evaluation sample (positions into val).
    row = {"validation_flows": int(len(val))}
    for size in (500_000, 50_000):
        pick = T.stratified_subsample(labels, size)
        counts = np.bincount(labels[pick], minlength=classes)
        full = np.bincount(labels, minlength=classes) / len(labels)
        share = counts / counts.sum()
        row[str(size)] = {"flows": int(len(pick)), "classes_present": int((counts > 0).sum()),
                          "per_class_min": int(counts.min()), "per_class_median": int(np.median(counts)),
                          "classes_with_fewer_than_10": int((counts < 10).sum()), "classes_with_fewer_than_30": int((counts < 30).sum()),
                          "max_abs_share_difference": float(np.abs(share - full).max())}
        samples[(split, size)] = pick
    samples[(split, "kept")] = kept
    out["splits"][split] = row
    print("SPLIT", split, json.dumps(row), flush=True)
# Agreement of the selection metric on finished fits (validation predictions are saved for the 4.5M sample).
study = T.RUNS_ROOT / "studies" / f"final_{dataset}" / "trials.jsonl"
rows = []
for item in (T.read_jsonl(study) if study.exists() else []):
    record = T.trial_result(item["id"])
    path = T.trial_dir(item["id"]) / "predictions.npz"
    if not record or record.get("status") != "ok" or not path.exists():
        continue
    with np.load(path) as saved:
        if "val_predicted" not in saved:
            continue
        predicted = saved["val_predicted"]
    split = item["tags"]["split"]
    val = np.load(pool.split_dir("random_windows", split) / "outer_val.npy")
    labels = y[val]
    kept = samples[(split, "kept")]
    if len(predicted) != len(kept):
        continue
    truth = labels[kept]
    scores = {"full": f1_score(truth, predicted, average="macro", labels=np.arange(classes), zero_division=0)}
    for size in (500_000, 50_000):
        inside = np.isin(kept, samples[(split, size)])  # Flows of the smaller sample that are in the evaluated sample.
        # Both samples are class-stratified draws with the same seed; where they differ, draw from the evaluated flows.
        pick = np.flatnonzero(inside) if inside.sum() >= 0.9 * size else T.stratified_subsample(truth, size)
        scores[str(size)] = f1_score(truth[pick], predicted[pick], average="macro", labels=np.arange(classes), zero_division=0)
    rows.append({"variant": item["tags"]["variant"], "budget": item["tags"]["budget"], "context": item["tags"]["context"],
                 "exponents": item["tags"].get("lr_exponents"), "split": split, **{k: round(float(v), 5) for k, v in scores.items()}})
out["fits"] = rows
if rows:
    full = np.array([r["full"] for r in rows])
    for size in ("500000", "50000"):
        other = np.array([r[size] for r in rows])
        out[f"agreement_{size}"] = {"fits": len(rows), "mean_abs_difference": float(np.abs(other - full).mean()),
                                    "max_abs_difference": float(np.abs(other - full).max()),
                                    "correlation": float(np.corrcoef(full, other)[0, 1]) if len(rows) > 2 else None}
        print("AGREEMENT", size, json.dumps(out[f"agreement_{size}"]), flush=True)
(Path(__file__).resolve().parents[2] / "results" / f"val_subsample_check_{dataset}.json").write_text(json.dumps(out, indent=1))
print("CHECK DONE", dataset, flush=True)
