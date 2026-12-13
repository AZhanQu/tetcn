"""Why the time_blocks design drops windows, and how much other block settings would drop.
Run in a Slurm job: .venv/bin/python slurm/bench/time_block_drops.py cc25|tls_year22|quic22"""
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import tetcn as T

dataset = sys.argv[1]
pool, _ = T.resolve_pool(dataset, 30)
meta, y = pool.metadata, np.asarray(pool.y)
n, classes = len(meta), len(pool.class_names)
rec = meta["recording_id"].to_numpy()
starts = meta["window_start_ns"].to_numpy(np.int64)
ends = meta["window_last_flow_end_ns"].to_numpy(np.int64)
groups = T._recording_groups(rec, np.arange(n))
span_h = np.array([(ends[g].max() - starts[g].min()) / 3.6e12 for _, g in groups])
dur_s = (ends - starts) / 1e9
print(json.dumps({"dataset": dataset, "windows": n, "recordings": len(groups),
                  "recording_span_hours": {q: round(float(np.quantile(span_h, q)), 2) for q in (0, .25, .5, .75, 1)},
                  "windows_per_recording": {q: int(np.quantile([len(g) for _, g in groups], q)) for q in (0, .5, 1)},
                  "window_duration_s": {q: round(float(np.quantile(dur_s, q)), 2) for q in (.5, .9, .99, 1)}}), flush=True)
shares, seed = T.RANDOM_SPLITS["shares"], T.RANDOM_SPLITS["split_seeds"][0]
for hours, multiple, gap in [(1, 4, 600), (3, 4, 600), (6, 4, 600), (12, 4, 600), (24, 4, 600), (72, 4, 600), (168, 4, 600),
                             (1, 4, 0), (1, 4, 120), (6, 4, 120)]:
    t = time.time()
    blocks, lengths = T.recording_blocks(meta, hours, multiple)
    block_h = np.array([v["block_ns"] for v in lengths.values()]) / 3.6e12
    per_rec = np.array([len(np.unique(blocks[g])) for _, g in groups])
    codes = T.assign_time_blocks(meta, np.arange(n), blocks, lengths, shares, np.random.default_rng(seed), gap)
    kept = codes >= 0
    part = {name: int((codes == i).sum()) for i, name in enumerate(shares)}
    covered = {name: int(len(np.unique(y[codes == i]))) for i, name in enumerate(shares)}
    print(json.dumps({"min_block_hours": hours, "gap_s": gap, "block_hours_median": round(float(np.median(block_h)), 2),
                      "blocks_per_recording_median": int(np.median(per_rec)), "blocks_per_recording_min": int(per_rec.min()),
                      "dropped_share": round(float(1 - kept.mean()), 4), "partitions": part,
                      "shares": {k: round(v / max(1, kept.sum()), 3) for k, v in part.items()},
                      "classes_covered": covered, "of": classes, "seconds": round(time.time() - t, 1)}), flush=True)
