"""Train/validation/test leakage audit of the final experiments' random-window splits (user, Nov 20).
For every dataset and split: (1) partitions are disjoint and the stacking inner split lies inside outer train;
(2) scalers were fitted on the training partition; (3) CC25 (anchored): no series row (flow) is read by windows of
two partitions at contexts 15 and 30; (4) exact-duplicate inputs shared between partitions (the same 30x3 PPI
vector, or the same CC25 window, appearing in train and in val/test), with how many carry a different label.
Run in a Slurm job: .venv/bin/python slurm/bench/leakage_audit.py <dataset>"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tetcn as T

dataset = sys.argv[1]
anchored = dataset in T.ANCHORED_DATASETS
pool = T.Pool(dataset, T.BASE_SHAPE["context"]) if anchored else T.resolve_pool(dataset, 30)[0]
y = np.asarray(pool.y)
report = {"dataset": dataset, "windows": int(len(y)), "splits": []}


def row_hashes(X, steps, chunk=2_000_000):
    """64-bit polynomial hash of the `steps` steps of each window a model reads (exact bits): the first ones, or the
    last ones on an anchored dataset, whose context ends at the anchor (AnchoredSource.gather)."""
    window = slice(-steps, None) if anchored else slice(steps)
    out = np.empty(len(X), dtype=np.uint64)
    for start in range(0, len(X), chunk):
        block = np.ascontiguousarray(X[start:start + chunk, window]).view(np.uint16).reshape(min(chunk, len(X) - start), -1)
        h = np.full(len(block), 1469598103934665603, dtype=np.uint64)
        for column in range(block.shape[1]):
            h = (h ^ block[:, column].astype(np.uint64)) * np.uint64(1099511628211)
        out[start:start + chunk] = h
    return out


hashes = {steps: row_hashes(pool.X, steps) for steps in (15, 30)}
if anchored:
    store = T.anchor_store_dir(pool)
    end_row, start_row = np.load(store / "end_row.npy"), np.load(store / "start_row.npy")

for index in T.FINAL_SPLITS:
    d = pool.split_dir(T.FINAL_DESIGN, index)
    part = {n: np.load(d / f"outer_{n}.npy") for n in ("train", "val", "test")}
    inner = {n: np.load(d / f"stack_{n}.npy") for n in ("train", "val", "meta")}
    entry = {"split": index, "sizes": {k: int(len(v)) for k, v in part.items()}}
    names = list(part)
    entry["outer_disjoint"] = all(len(np.intersect1d(part[a], part[b])) == 0 for i, a in enumerate(names) for b in names[i + 1:])
    entry["inner_inside_train"] = all(np.isin(v, part["train"]).all() for v in inner.values())
    entry["inner_disjoint"] = all(len(np.intersect1d(inner[a], inner[b])) == 0 for a, b in (("train", "val"), ("train", "meta"), ("val", "meta")))
    scaler = json.loads((d / f"scaler_s{30}.json").read_text())
    stack_scaler = json.loads((d / f"stack_scaler_s{30}.json").read_text())
    entry["scaler_fit"] = [scaler.get("fit_partition"), stack_scaler.get("fit_partition")]
    if anchored:
        for steps in (15, 30):
            rows = {}
            for name, idx in part.items():
                r = (end_row[idx][:, None] + np.arange(-steps + 1, 1)[None, :])
                r = r[r >= start_row[idx][:, None]]
                rows[name] = np.unique(r)
            entry[f"shared_series_rows_ctx{steps}"] = {f"{a}-{b}": int(len(np.intersect1d(rows[a], rows[b])))
                                                      for i, a in enumerate(names) for b in names[i + 1:]}
    for steps in (15, 30):
        h = hashes[steps]
        train_h = np.unique(h[part["train"]])
        for name in ("val", "test"):
            idx = part[name]
            dup = np.isin(h[idx], train_h)
            n_dup = int(dup.sum())
            # Duplicates whose training copies carry a different label (inputs that cannot be told apart).
            if n_dup:
                th, tl = h[part["train"]], y[part["train"]]
                order = np.argsort(th, kind="stable")
                th, tl = th[order], tl[order]
                pos = np.searchsorted(th, h[idx][dup])
                same = tl[pos] == y[idx][dup]  # first training copy's label
            entry[f"exact_dup_in_train_ctx{steps}_{name}"] = {
                "windows": n_dup, "share": round(n_dup / len(idx), 4),
                "first_train_copy_same_label": round(float(same.mean()), 4) if n_dup else None}
    report["splits"].append(entry)
    print(json.dumps(entry), flush=True)
out = Path(__file__).resolve().parents[2] / "results" / f"leakage_audit_{dataset}.json"
out.write_text(json.dumps(report, indent=1))
print("wrote", out)
