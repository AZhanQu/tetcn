"""Flow-sequence versions of CESNET-TLS-Year22 and CESNET-QUIC22 (user, Nov 12): stage 2.
Builds dataset "<dataset>_flows" in CC25's layout from the stage-1 shards: a step is a flow
[packets, bytes, bytes per packet, duration, time since the previous flow of the same source] (log1p), a
window is 30 consecutive flows of one source (an address pair) inside one temporal partition, non-overlapping,
at most MAX_WINDOWS per source and partition (as CC25 caps benign sources). The label is the application of
the window's last flow. Also writes the series store for fixed-anchor contexts (15, 30) and the five
random-window splits. Mirrors build_flow_windows / build_cc25_anchor_store in parts/p2_cc25.py.
Run in a Slurm job: .venv/bin/python slurm/flowseq/build.py tls_year22|quic22"""
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import tetcn as T

WINDOW = 30
MAX_WINDOWS = 20         # Per source and partition (CC25: benign max_windows_per_dependency = 20).
MIN_PER_PARTITION = 10   # A class is kept when every temporal partition has this many windows (as the packet pools).
HASH_KEY = "tetcnflowseq0001"


def chosen(pair, partition, count):
    seed = int.from_bytes(hashlib.sha256(f"{HASH_KEY}|{int(pair)}|{partition}".encode()).digest()[:8], "little")
    return np.sort(np.random.default_rng(seed).choice(count, size=MAX_WINDOWS, replace=False))


def main(source):
    dataset = f"{source}_flows"
    packet_pool, _ = T.resolve_pool(source, 30)
    bounds = packet_pool.info["partition_bounds_ns"]
    shards = sorted((T.DERIVED_ROOT / dataset / "shards").glob("*.parquet"))
    table = pd.concat([pd.read_parquet(path) for path in shards], ignore_index=True)
    table["app"] = table["app"].astype(str)
    print(f"{dataset}: {len(table):,} flows from {len(shards)} daily files", flush=True)
    # Temporal partitions exactly as the packet pool: validation = final 20% of the training period after a gap.
    gap = T.CC25_CONFIG["gap_seconds"] * T.NS_PER_SECOND
    first = table["t_first_ns"].to_numpy(np.int64)
    train = table["publisher_split"].eq("train").to_numpy()
    code = np.full(len(table), -1, dtype=np.int8)
    code[train & (first < bounds["validation_start"] - gap)] = 0
    code[train & (first >= bounds["validation_start"])] = 1
    code[~train] = 2
    table = table.loc[code >= 0].assign(partition=code[code >= 0])
    table = table.sort_values(["partition", "pair_id", "t_first_ns", "flow_id"], kind="stable").reset_index(drop=True)
    pair, part = table["pair_id"].to_numpy(np.int64), table["partition"].to_numpy(np.int8)
    first = table["t_first_ns"].to_numpy(np.int64)
    last = table["t_last_ns"].to_numpy(np.int64)
    packets = table["packets"].to_numpy(np.float64)
    volume = table["bytes"].to_numpy(np.float64)
    values = np.stack([packets, volume, volume / np.maximum(packets, 1.0),
                       np.maximum(table["duration_s"].to_numpy(np.float64), 0.0),
                       np.r_[0.0, np.maximum(np.diff(first), 0) / T.NS_PER_SECOND]], axis=1).astype(np.float32)
    apps = table["app"].to_numpy(dtype=object)
    del table
    change = np.r_[True, (pair[1:] != pair[:-1]) | (part[1:] != part[:-1]), True]
    boundaries = np.flatnonzero(change)
    sizes = np.diff(boundaries) - 1  # Usable flows: the first flow of a segment has no predecessor in its partition.
    eligible = np.flatnonzero(sizes >= WINDOW)
    print(f"segments {len(sizes):,}, with at least {WINDOW} usable flows {len(eligible):,}", flush=True)
    index_rows, end_rows, start_rows, series_parts, series_rows, capped = [], [], [], [], 0, 0
    for segment in eligible:
        start, stop = boundaries[segment], boundaries[segment + 1]
        usable = stop - start - 1
        offsets = np.arange(0, usable - WINDOW + 1, WINDOW, dtype=np.int64)
        if len(offsets) > MAX_WINDOWS:
            offsets = offsets[chosen(pair[start], part[start], len(offsets))]
            capped += 1
        index_rows.append(start + 1 + offsets)
        series_parts.append((start + 1, stop))
        end_rows.append(series_rows + offsets + WINDOW - 1)
        start_rows.append(np.full(len(offsets), series_rows, dtype=np.int64))
        series_rows += usable
    window_first = np.concatenate(index_rows)
    end, start_row = np.concatenate(end_rows), np.concatenate(start_rows)
    index = window_first[:, None] + np.arange(WINDOW)[None, :]
    labels_app = apps[index[:, -1]]
    same = (apps[index] == labels_app[:, None]).mean(axis=1)
    purity = {"windows_with_one_application": round(float((same == 1).mean()), 4),
              "mean_share_of_flows_with_the_label": round(float(same.mean()), 4)}
    window_part = part[window_first]
    counts = pd.crosstab(pd.Series(labels_app, name="app"), pd.Series(window_part, name="partition")).reindex(columns=[0, 1, 2], fill_value=0)
    kept = sorted(app for app in counts.index[(counts >= MIN_PER_PARTITION).all(axis=1)] if app in set(packet_pool.class_names))
    keep = np.isin(labels_app, kept)
    print(f"windows {len(index):,} ({capped:,} sources capped at {MAX_WINDOWS}); label purity {purity}; classes kept {len(kept)} of "
          f"{len(packet_pool.class_names)} in the packet dataset; windows kept {int(keep.sum()):,}", flush=True)
    # Series store: usable flows of every windowed segment (all windows, kept or not, so rows stay simple).
    series = np.concatenate([values[a:b] for a, b in series_parts])
    if not np.isfinite(series).all() or (series < 0).any():
        raise ValueError("Raw features must be finite and nonnegative.")
    series = np.log1p(series).astype(np.float32)
    order = np.flatnonzero(keep)
    order = order[np.argsort(window_part[order], kind="stable")]  # Pool order: train, val, test.
    index, end, start_row = index[order], end[order], start_row[order]
    X = np.log1p(values[index]).astype(np.float32)
    rebuilt = series[end[:, None] + np.arange(-WINDOW + 1, 1)[None, :]]
    if not np.array_equal(rebuilt, X):
        raise ValueError("Series store does not reproduce the windows.")
    class_to_id = {name: i for i, name in enumerate(kept)}
    y = np.array([class_to_id[a] for a in labels_app[order]], dtype=np.int64)
    metadata = pd.DataFrame({
        "recording_id": "all", "capture_id": labels_app[order], "dependency_id": pair[index[:, 0]],
        "label_id": y, "publisher_partition": np.array(T.SPLIT_NAMES, dtype=object)[window_part[order]],
        "window_start_ns": first[index[:, 0]], "window_end_ns": first[index[:, -1]],
        "window_last_flow_end_ns": last[index].max(axis=1)})
    directory = T.pool_dir(dataset, WINDOW)
    directory.mkdir(parents=True, exist_ok=True)
    counts.loc[kept].to_csv(directory / "class_counts.csv")
    T.write_pool(directory, X, y, metadata[T.POOL_META_COLUMNS], {
        "dataset": dataset, "source": T.PPI_DATASETS[source]["name"], "context": WINDOW, "class_names": kept, "benign_id": None,
        "feature_columns": T.CC25_FEATURES, "feature_transform": "log1p",
        "window_design": {"source": "address pair", "window_flows": WINDOW, "stride_flows": WINDOW,
                          "max_windows_per_source_and_partition": MAX_WINDOWS, "label": "application of the last flow",
                          "min_windows_per_class_and_partition": MIN_PER_PARTITION, **purity},
        "group_kind": "class (no capture structure)", "excluded_for_without_metrics": [],
        "split_designs": ["random_windows"], "partition_bounds_ns": bounds,
        "note": ("TLS start times are stored to the hour: time since the previous flow is hour-resolution and flows within an "
                 "hour are ordered by record number") if source == "tls_year22" else ""})
    store = directory / "anchors"
    store.mkdir(parents=True, exist_ok=True)
    T.save_npy(store / "series.npy", series)
    T.save_npy(store / "end_row.npy", end.astype(np.int64))
    T.save_npy(store / "start_row.npy", start_row.astype(np.int64))
    T.write_json(store / "info.json", {"rows": int(len(series)), "anchors": int(len(end)), "verified_against_pool": True,
                                       "history": "usable flows of the anchor's address pair within its temporal partition",
                                       "code_sha256": T.CODE_SHA256, "created_utc": T.utc_now()})
    pool = T.Pool(dataset, WINDOW)
    sizes_out = {}
    for split in range(len(T.RANDOM_SPLITS["split_seeds"])):
        path = T.build_split(pool, "random_windows", split, WINDOW)
        sizes_out[split] = T.read_json(path / "info.json")["sizes"]
        print(f"split {split}: {sizes_out[split]}", flush=True)
    summary = {"dataset": dataset, "windows": int(len(y)), "classes": len(kept), "features": T.CC25_FEATURES, **purity,
               "partition_windows": {name: int((window_part[order] == i).sum()) for i, name in enumerate(T.SPLIT_NAMES)},
               "series_rows": int(len(series)), "splits": sizes_out}
    (Path(__file__).resolve().parents[2] / "results" / f"flowseq_build_{dataset}.json").write_text(json.dumps(summary, indent=1))
    print("BUILD DONE", json.dumps(summary)[:600], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
