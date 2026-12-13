"""Flow-sequence versions of CESNET-TLS-Year22 and CESNET-QUIC22 (user, Nov 12): stage 1.
One pass over the same daily files as the packet datasets (same train/test periods), keeping the per-flow
summaries CC25 uses: packets, bytes, duration and start time, with the address-pair and client hashes that
define a source. Writes shards under <derived>/<dataset>_flows/shards and, at the end, statistics of how
many flows each source has (results/flowseq_stats_<dataset>.json), which decide the window design.
Run in a Slurm job: .venv/bin/python slurm/flowseq/extract.py tls_year22|quic22 [workers]"""
import json
import re
import subprocess
import sys
import zipfile
from multiprocessing import Pool as ProcessPool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import tetcn as T

COLUMNS = ["ID", "SRC_IP", "DST_IP", "TIME_FIRST", "TIME_LAST", "DURATION", "BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "APP"]


def day_worker(arguments):
    dataset, member, publisher_split, shard = arguments
    shard = Path(shard)
    done = shard.with_suffix(".done.json")
    if done.exists():
        return T.read_json(done)
    settings = T.PPI_DATASETS[dataset]
    unzip = subprocess.Popen(["unzip", "-p", str(T.DATA_ROOT / settings["archive"]), member], stdout=subprocess.PIPE)
    decompress = subprocess.Popen(settings["decompress"], stdin=unzip.stdout, stdout=subprocess.PIPE)
    unzip.stdout.close()
    parts = []
    for chunk in pd.read_csv(decompress.stdout, usecols=COLUMNS, chunksize=1_000_000,
                             dtype={"SRC_IP": str, "DST_IP": str, "APP": str, "TIME_FIRST": str, "TIME_LAST": str}):
        source = chunk["SRC_IP"].to_numpy(dtype=object)
        parts.append(pd.DataFrame({
            "flow_id": chunk["ID"].to_numpy(np.int64),
            "pair_id": T.pair_hash(source, chunk["DST_IP"].to_numpy(dtype=object), "tetcnppidepend01").view(np.int64),
            "client_id": pd.util.hash_array(source, hash_key="tetcnflowclient1").view(np.int64),
            "t_first_ns": T.iso_to_ns(chunk["TIME_FIRST"]), "t_last_ns": T.iso_to_ns(chunk["TIME_LAST"]),
            "duration_s": chunk["DURATION"].to_numpy(np.float32),
            "packets": (chunk["PACKETS"].to_numpy(np.int64) + chunk["PACKETS_REV"].to_numpy(np.int64)).astype(np.int32),
            "bytes": chunk["BYTES"].to_numpy(np.int64) + chunk["BYTES_REV"].to_numpy(np.int64),
            "app": chunk["APP"].to_numpy(dtype=object)}))
    if decompress.wait() != 0 or unzip.wait() not in (0, 1):
        raise RuntimeError(f"Decompression failed: {member}")
    table = pd.concat(parts, ignore_index=True)
    table["app"] = table["app"].astype("category")
    table["publisher_split"] = publisher_split
    shard.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(shard.with_suffix(".tmp.parquet"), index=False)
    shard.with_suffix(".tmp.parquet").replace(shard)
    summary = {"member": member, "publisher_split": publisher_split, "flows": int(len(table))}
    T.write_json(done, summary)
    return summary


def statistics(dataset, shards):
    counts = {"pair_id": {}, "client_id": {}}
    series = {key: [] for key in counts}
    total = 0
    for shard in shards:
        table = pd.read_parquet(shard, columns=["pair_id", "client_id"])
        total += len(table)
        for key in series:
            series[key].append(table[key].value_counts())
    out = {"dataset": dataset, "flows": int(total)}
    for key, parts in series.items():
        sizes = pd.concat(parts).groupby(level=0).sum().to_numpy()
        flows_in = lambda low: float(sizes[sizes >= low].sum() / sizes.sum())  # noqa: E731
        out[key] = {"sources": int(len(sizes)),
                    "flows_per_source_quantiles": {str(q): int(np.quantile(sizes, q)) for q in (0.5, 0.75, 0.9, 0.99, 0.999, 1.0)},
                    "share_of_flows_in_sources_with_at_least": {str(n): round(flows_in(n), 4) for n in (2, 5, 15, 30, 60, 120)},
                    "sources_with_at_least": {str(n): int((sizes >= n).sum()) for n in (15, 30, 60, 120)},
                    "non_overlapping_windows_of_30": int((sizes // 30).sum()), "non_overlapping_windows_of_15": int((sizes // 15).sum())}
    path = Path(__file__).resolve().parents[2] / "results" / f"flowseq_stats_{dataset}.json"
    path.write_text(json.dumps(out, indent=1))
    print("STATS", json.dumps(out), flush=True)


if __name__ == "__main__":
    dataset = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    settings = T.PPI_DATASETS[dataset]
    with zipfile.ZipFile(T.DATA_ROOT / settings["archive"]) as handle:
        names = sorted(handle.namelist())
    root = T.DERIVED_ROOT / f"{dataset}_flows" / "shards"
    jobs = [(dataset, name, split, str(root / (Path(name).name.split(".")[0] + ".parquet")))
            for name in names for split in ("train", "test") if re.search(settings[f"{split}_pattern"], name)]
    print(f"{dataset}: {len(jobs)} daily files -> {root}", flush=True)
    with ProcessPool(workers) as pool:
        for summary in pool.imap_unordered(day_worker, jobs):
            print("  shard", summary, flush=True)
    statistics(dataset, [Path(job[3]) for job in jobs])
    print("EXTRACT DONE", dataset, flush=True)
