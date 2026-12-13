"""Leakage audit of the random-window splits used by the final experiments (contexts 15 and 30).
Run in a Slurm job: .venv/bin/python slurm/bench/leak_audit_rw.py cc25|tls_year22|quic22
Writes results/leak_audit_rw_<dataset>.json and prints one JSON line per check."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import tetcn as T

dataset = sys.argv[1]
anchored = dataset in T.ANCHORED_DATASETS
pool, _ = T.resolve_pool(dataset, 30)
meta, y = pool.metadata, np.asarray(pool.y)
n = len(meta)
out = {"dataset": dataset, "windows": n, "features": pool.info["feature_columns"], "splits": {}}


def say(name, value):
    print(json.dumps({name: value}), flush=True)


# ---- Input hashes of every window at 15 and 30 steps (exactly the values a model sees before scaling).
rng = np.random.default_rng(12345)
if anchored:
    store = T.anchor_store_dir(pool)
    series = np.load(store / "series.npy", mmap_mode="r")
    end_row, start_row = np.load(store / "end_row.npy"), np.load(store / "start_row.npy")


def window_block(rows, steps):
    if not anchored:
        return np.asarray(pool.X[rows][:, :steps])
    positions = end_row[rows][:, None] + np.arange(-steps + 1, 1)[None, :]
    padded = positions < start_row[rows][:, None]
    values = np.asarray(series[np.maximum(positions, 0).ravel()]).reshape(len(rows), steps, -1).copy()
    values[padded] = 0
    return values


hashes = {}
for steps in (15, 30):
    width = window_block(np.arange(2), steps).reshape(2, -1).view(np.uint8).shape[1]
    weights = rng.integers(1, 2 ** 63, size=width, dtype=np.uint64) | np.uint64(1)
    h = np.empty(n, dtype=np.uint64)
    for a in range(0, n, 1_000_000):
        rows = np.arange(a, min(n, a + 1_000_000))
        block = np.ascontiguousarray(window_block(rows, steps)).reshape(len(rows), -1).view(np.uint8)
        with np.errstate(over="ignore"):
            h[a:a + len(rows)] = (block.astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)
    hashes[steps] = h
    say(f"distinct_inputs_share_s{steps}", round(len(np.unique(h)) / n, 4))

# ---- Base windows must not share flows (CC25): each series row belongs to at most one window's last 30 flows.
if anchored:
    positions = end_row[:, None] + np.arange(-29, 1)[None, :]
    valid = positions >= start_row[:, None]
    rows_used = positions[valid]
    out["series_rows_in_two_windows"] = int(len(rows_used) - len(np.unique(rows_used)))
    out["windows_shorter_than_30_flows"] = int((~valid.all(axis=1)).sum())
    say("series_rows_in_two_windows", out["series_rows_in_two_windows"])

dependency = pd.factorize(meta["dependency_id"].to_numpy())[0].astype(np.int64)
starts = meta["window_start_ns"].to_numpy(np.int64)
ends = meta["window_last_flow_end_ns"].to_numpy(np.int64)
order = np.lexsort((starts, dependency))
dep_sorted, start_sorted, end_sorted = dependency[order], starts[order], ends[order]

for index in T.FINAL_SPLITS:
    directory = pool.split_dir("random_windows", index)
    info = T.read_json(directory / "info.json")
    part = {name: np.load(directory / f"{name}.npy") for name in
            ("outer_train", "outer_val", "outer_test", "stack_train", "stack_val", "stack_meta")}
    code = np.full(n, -1, dtype=np.int8)
    overlap = 0
    for c, name in enumerate(("outer_train", "outer_val", "outer_test")):
        overlap += int((code[part[name]] >= 0).sum())
        code[part[name]] = c
    inner = np.full(n, -1, dtype=np.int8)
    inner_overlap = 0
    for c, name in enumerate(("stack_train", "stack_val", "stack_meta")):
        inner_overlap += int((inner[part[name]] >= 0).sum())
        inner[part[name]] = c
    result = {
        "outer_overlap": overlap, "unassigned": int((code < 0).sum()), "inner_overlap": inner_overlap,
        "inner_outside_outer_train": int(((inner >= 0) & (code != 0)).sum()),
        "duplicate_indices": int(sum(len(v) - len(np.unique(v)) for v in part.values())),
        "classes_per_partition": {name: int(len(np.unique(y[v]))) for name, v in part.items()}, "classes": len(pool.class_names),
        "scalers": {}, "shares": {name: round(len(part[name]) / n, 4) for name in ("outer_train", "outer_val", "outer_test")},
    }
    for path in sorted(directory.glob("*scaler_s*.json")):
        scaler = T.read_json(path)
        steps = int(path.stem.split("_s")[-1])
        source = part["stack_train" if path.name.startswith("stack") else "outer_train"]
        result["scalers"][path.name] = {"fit_partition": scaler["fit_partition"],
                                        "steps_match_training_windows": scaler["n_training_steps"] == len(source) * steps}
    # Exact duplicate inputs: validation/test windows whose input also occurs in training (and with which label).
    for steps in (15, 30):
        h = hashes[steps]
        train = part["outer_train"]
        train_sorted = np.sort(h[train])
        key = h * np.uint64(1009) + y.astype(np.uint64)  # Input and label together.
        train_keys = np.sort(key[train])
        for name in ("outer_val", "outer_test"):
            rows = part[name]
            pos = np.clip(np.searchsorted(train_sorted, h[rows]), 0, len(train_sorted) - 1)
            same_input = train_sorted[pos] == h[rows]
            pos = np.clip(np.searchsorted(train_keys, key[rows]), 0, len(train_keys) - 1)
            same_both = train_keys[pos] == key[rows]
            result[f"{name}_input_also_in_train_s{steps}"] = round(float(same_input.mean()), 5)
            result[f"{name}_input_and_label_also_in_train_s{steps}"] = round(float(same_both.mean()), 5)
    # Same source: dependency (CC25: capture/flow pair series; TLS/QUIC: address pair) also present in training.
    result["val_dependency_seen_in_train"] = round(float(np.load(directory / "seen_val.npy").mean()), 4)
    result["test_dependency_seen_in_train_or_val"] = round(float(np.load(directory / "seen_test.npy").mean()), 4)
    # Time adjacency: nearest training window of the same dependency, as a gap in seconds (0 if they overlap).
    code_sorted = code[order]
    is_train = code_sorted == 0
    position = np.arange(n)
    prev_train = np.maximum.accumulate(np.where(is_train, position, -1))
    next_train = np.minimum.accumulate(np.where(is_train, position, n)[::-1])[::-1]
    gap = np.full(n, np.inf)
    ok = (prev_train >= 0) & (dep_sorted[np.maximum(prev_train, 0)] == dep_sorted)
    gap[ok] = np.maximum(0, start_sorted[ok] - end_sorted[prev_train[ok]]) / 1e9
    ok = (next_train < n) & (dep_sorted[np.minimum(next_train, n - 1)] == dep_sorted)
    gap[ok] = np.minimum(gap[ok], np.maximum(0, start_sorted[next_train[ok]] - end_sorted[ok]) / 1e9)
    for c, name in ((1, "val"), (2, "test")):
        g = gap[code_sorted == c]
        result[f"{name}_train_window_same_source_within"] = {f"{s}s": round(float((g <= s).mean()), 4) for s in (1, 60, 600, 3600)}
        result[f"{name}_time_overlaps_train_window_same_source"] = round(float((g == 0).mean()), 4)
    out["splits"][index] = result
    say(f"split_{index}", result)

path = Path(__file__).resolve().parents[2] / "results" / f"leak_audit_rw_{dataset}.json"
path.write_text(json.dumps(out, indent=1))
print("AUDIT DONE", path)
