#!/usr/bin/env python3
"""TETCN experiments on CESNET-CC25, CESNET-TLS-Year22, CESNET-QUIC22 and CESNET-TimeSeries24.

One file holds the whole pipeline that `main_full.ipynb` and `main_full_random.ipynb`
ran cell by cell, reorganised for large grid searches:

* `prepare`   builds a dataset's window pool and every split once, on disk.
* A *trial* is one fit (or one baseline/combiner) fully described by a JSON spec.
  Its id is the SHA-256 of the canonical spec, so identical work is never repeated
  and every result can be traced to the exact settings, code hash and machine.
* `worker`    processes pull trials from a shared queue on the cluster file system;
  any number of CPU and GPU Slurm jobs can serve the same queue.
* `study`     drivers (reproduction, learning-rate study, reversed model, grid
  search) write trials to the queue, wait for their results and decide what to
  run next. They are restartable: completed trials are read back, not re-run.
* `summarize` turns finished studies into the tables of the notebooks.

Paths: TETCN_DATA (archives and derived pools) and TETCN_RUNS (queue, trials,
studies). Selection always uses validation scores; test scores are recorded for
every fit but never consulted by a driver.
"""
import argparse
import gc
import hashlib
import io
import itertools
import statistics
import json
import math
import os
import platform
import random
import re
import socket
import sys
import tarfile
import threading
import time
import traceback
import uuid
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

DATA_ROOT = Path(os.environ.get("TETCN_DATA", "/scratch/users/azq/tetcn_data")).resolve()
RUNS_ROOT = Path(os.environ.get("TETCN_RUNS", "/scratch/users/azq/tetcn_runs")).resolve()
DERIVED_ROOT = DATA_ROOT / "derived"
CODE_PATH = Path(__file__).resolve()
CODE_SHA256 = hashlib.sha256(CODE_PATH.read_bytes()).hexdigest()
NS_PER_SECOND = 1_000_000_000
SPLIT_NAMES = ["train", "val", "test"]
INNER_NAMES = ["train", "val", "meta"]
BASE_SHAPE_CONTEXT = 30  # Steps of the base window (CC25 flows, PPI packets, TimeSeries24 hours).


# --------------------------------------------------------------------------- utilities

def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def json_plain(value):
    """JSON-compatible primitives only (paths, numpy scalars and arrays converted)."""
    def encode(item):
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Unsupported value in JSON: {type(item).__name__}")
    return json.loads(json.dumps(value, default=encode))


def canonical_json(value):
    return json.dumps(json_plain(value), sort_keys=True, separators=(",", ":"))


def spec_hash(value, length=24):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()[:length]


def write_json(path, value, indent=2):
    """Atomic JSON write (temporary file, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    pending.write_text(json.dumps(json_plain(value), indent=indent), encoding="utf-8")
    os.replace(pending, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path, value):
    """Append one record under a lock; used for registries and logs shared by many processes."""
    from filelock import FileLock
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=600):
        with path.open("a", encoding="utf-8") as stream:
            stream.write(canonical_json(value) + "\n")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_npy(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp.npy")
    np.save(pending, array)
    os.replace(pending, path)


def array_digest(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def file_md5(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "md5").hexdigest()


def verified_archive(path):
    """Return {'path','checksum'} for an archive listed in its folder's Zenodo manifest.

    The md5 is computed once; a marker next to the archive records size and mtime.
    """
    path = Path(path)
    manifest = {}
    for line in (path.parent / "manifest.txt").read_text().splitlines():
        key, size, checksum, _ = line.split(" ", 3)
        manifest[key] = (int(size), checksum)
    size, checksum = manifest[path.name]
    stat = path.stat()
    identity = {"checksum": checksum, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    marker = path.with_name(path.name + ".verified.json")
    if marker.exists() and read_json(marker) == identity:
        return {"path": path, "checksum": checksum}
    if stat.st_size != size or "md5:" + file_md5(path) != checksum:
        raise IOError(f"Archive does not match its Zenodo checksum: {path}")
    write_json(marker, identity)
    return {"path": path, "checksum": checksum}


def environment_record():
    import torch
    record = {
        "time_utc": utc_now(), "host": socket.gethostname(), "pid": os.getpid(),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "code_sha256": CODE_SHA256, "code_path": str(CODE_PATH),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    return record


def capture_balanced_weights(groups, labels):
    """Equal class mass, then equal group mass within each class, then equal window mass.

    A group is a botnet capture or a benign dependency (CC25), an IP address
    (TimeSeries24), or the class itself (TLS/QUIC, which have no capture structure).
    """
    labels = np.asarray(labels, dtype=np.int64)
    frame = pd.DataFrame({"label": labels, "group": pd.Categorical(np.asarray(groups)).codes})
    window_counts = frame.groupby(["label", "group"], sort=False)["label"].transform("size").to_numpy()
    groups_per_label = frame.drop_duplicates(["label", "group"]).groupby("label").size()
    weights = 1.0 / (window_counts * frame["label"].map(groups_per_label).to_numpy())
    return weights / weights.mean()


def evaluation_capture_balanced_weights(groups, labels):
    """The evaluation form of the same weights (sum to N, equal mass per class present)."""
    labels = np.asarray(labels, dtype=np.int64)
    frame = pd.DataFrame({"label": labels, "group": pd.Categorical(np.asarray(groups)).codes})
    sizes = frame.groupby("group", sort=False)["label"].transform("size").to_numpy(dtype=np.float64)
    class_groups = frame.drop_duplicates(["group", "label"]).groupby("label")["group"].nunique()
    per_class = frame["label"].map(class_groups).to_numpy(dtype=np.float64)
    return len(frame) / (len(class_groups) * per_class * sizes)


# --------------------------------------------------------------------------- window pools
#
# Every dataset is prepared into a *pool*: X[N, T, F] float32 model features before
# standardisation (log1p counts etc.), y[N], per-window metadata, and info.json.
# Splits are index arrays into the pool plus a scaler fitted on that split's training
# windows; see `build_split`.

POOL_META_COLUMNS = ["recording_id", "capture_id", "dependency_id", "label_id", "publisher_partition",
                     "window_start_ns", "window_end_ns", "window_last_flow_end_ns"]


def pool_dir(dataset, context):
    return DERIVED_ROOT / dataset / f"context{int(context)}"


def write_pool(directory, X, y, metadata, info):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(X).all():
        raise ValueError("Pool features must be finite.")
    save_npy(directory / "X.npy", np.ascontiguousarray(X, dtype=np.float32))
    save_npy(directory / "y.npy", np.asarray(y, dtype=np.int64))
    metadata = metadata.reset_index(drop=True)
    pending = directory / f"meta.{uuid.uuid4().hex}.tmp.parquet"
    metadata.to_parquet(pending, index=False)
    os.replace(pending, directory / "meta.parquet")
    info = {**info, "windows": int(len(y)), "shape": list(X.shape), "code_sha256": CODE_SHA256,
            "created_utc": utc_now()}
    write_json(directory / "info.json", info)


class Pool:
    """Read-only view of a prepared pool (arrays memory-mapped)."""

    def __init__(self, dataset, context):
        self.dataset, self.context = dataset, int(context)
        self.directory = pool_dir(dataset, context)
        if not (self.directory / "info.json").exists():
            raise FileNotFoundError(f"Pool not prepared: {self.directory} (run `tetcn.py prepare`).")
        self.info = read_json(self.directory / "info.json")
        self.X = np.load(self.directory / "X.npy", mmap_mode="r")
        self.y = np.load(self.directory / "y.npy", mmap_mode="r")
        self._metadata = None

    @property
    def metadata(self):
        if self._metadata is None:
            self._metadata = pd.read_parquet(self.directory / "meta.parquet")
        return self._metadata

    @property
    def class_names(self):
        return self.info["class_names"]

    def split_dir(self, design, index):
        return self.directory / "splits" / f"{design}_{int(index)}"


# --------------------------------------------------------------------------- CESNET-CC25

CC25_CONFIG = {
    "preprocessing_version": "cc25-full-flow-v1",
    "window_flows": 30, "stride_flows": 30,
    "validation_fraction": 0.20, "gap_seconds": 600, "biflow_tolerance_seconds": 1.0,
    # max_bytes_per_member is read nowhere; it stays because this dict is part of the flow cache identity.
    "benign": {"protocols": [6], "pair_sample_per_mille": 20, "hash_key": "cc25fullbenign01",
               "max_windows_per_dependency": 20, "read_chunk_bytes": 268435456, "max_bytes_per_member": None},
    "periodic": {"aggregation_seconds": 1800, "max_benign_rows_per_split": 100000, "sample_seed": 42},
}
CAPTURE_FAMILY = {
    "1-u4": "Gafgyt", "2-u5": "Mirai", "3-u6": "Mirai", "4-u7": "Mirai",
    "5-u8": "Mirai", "6-u8_2": "Kaiji", "7-u6_3": "Mirai", "8-u8_3": "Mirai",
    "9-u0_0": "Miori", "10-u5_4": "Hailbot", "11-u6_4": "Gafgyt", "12-u7_4": "Mirai",
    "13-u8_4": "Hailbot", "14-u9": "Hailbot", "15-u10": "Mirai", "16-u11": "Gafgyt",
    "17-u10_3": "Hailbot", "18-u11_2": "Mirai", "19-u11_3": "Mirai", "20-u9_4": "Gafgyt",
    "21-u10_4": "Mirai", "22-u11_5": "Gafgyt", "23-u12_5": "Gafgyt", "24-u12_6": "Mirai",
    "25-u9_7": "Xorbot", "26-u10_7": "Gafgyt", "27-u12_7": "Hailbot", "28-u9_8": "Gafgyt",
    "29-u10_8": "Mirai", "30-u11_8": "Gafgyt", "31-u9_9": "Gafgyt", "32-u12_9": "Mirai",
}
BENIGN_LABEL = "Benign"
BENIGN_RECORDING = "benign"
CC25_CLASSES = [BENIGN_LABEL] + sorted(set(CAPTURE_FAMILY.values()))
CC25_CLASS_TO_ID = {name: index for index, name in enumerate(CC25_CLASSES)}
FLOW_COLUMNS = ["SRC_IP", "SRC_PORT", "DST_IP", "DST_PORT", "PROTOCOL", "TIME_FIRST", "TIME_LAST",
                "PACKETS", "PACKETS_REV", "BYTES", "BYTES_REV"]
CC25_FEATURES = ["packets", "bytes", "bytes_per_packet", "duration_seconds", "interarrival_seconds"]


def _is_hidden(path):
    return any(part.startswith(".") or part == "__MACOSX" for part in path.parts)


def _clean_flow_columns(frame):
    frame.columns = [str(column).split(" ")[-1] for column in frame.columns]
    if list(frame.columns[:len(FLOW_COLUMNS)]) != FLOW_COLUMNS:
        raise ValueError(f"Unexpected flow columns: {list(frame.columns)}")
    return frame


def iso_to_ns(values):
    parsed = pd.to_datetime(pd.Series(values, copy=False), format="ISO8601")
    if parsed.isna().any():
        raise ValueError("Flow timestamps must be present and parseable.")
    return parsed.to_numpy(dtype="datetime64[ns]").view(np.int64)


def pair_hash(source_ips, destination_ips, hash_key):
    """Symmetric 64-bit hash of an unordered IP pair."""
    first = pd.util.hash_array(np.asarray(source_ips, dtype=object), hash_key=hash_key)
    second = pd.util.hash_array(np.asarray(destination_ips, dtype=object), hash_key=hash_key)
    return first ^ second


def derive_flow_columns(frame, hash_key, pair_keys=None):
    """Numeric flow records with dependency and connection keys; no addresses kept."""
    source_ip = frame["SRC_IP"].astype(str)
    destination_ip = frame["DST_IP"].astype(str)
    source_end = source_ip + ":" + frame["SRC_PORT"].astype(str)
    destination_end = destination_ip + ":" + frame["DST_PORT"].astype(str)
    forward = (source_end <= destination_end).to_numpy(dtype=bool)
    low = source_end.where(forward, destination_end)
    high = destination_end.where(forward, source_end)
    if pair_keys is None:
        pair_keys = pair_hash(source_ip.to_numpy(dtype=object), destination_ip.to_numpy(dtype=object), hash_key)
    output = pd.DataFrame({
        "pair_key": np.asarray(pair_keys, dtype=np.uint64),
        "connection_key": pd.util.hash_array((low + "|" + high).to_numpy(dtype=object), hash_key=hash_key),
        "forward": forward,
        "protocol": frame["PROTOCOL"].to_numpy(dtype=np.int16),
        "t_first_ns": iso_to_ns(frame["TIME_FIRST"]),
        "t_last_ns": iso_to_ns(frame["TIME_LAST"]),
        "packets": frame["PACKETS"].to_numpy(dtype=np.int64),
        "packets_rev": frame["PACKETS_REV"].to_numpy(dtype=np.int64),
        "bytes": frame["BYTES"].to_numpy(dtype=np.int64),
        "bytes_rev": frame["BYTES_REV"].to_numpy(dtype=np.int64),
    })
    if (output[["packets", "packets_rev", "bytes", "bytes_rev"]] < 0).any().any():
        raise ValueError("Flow counters must be nonnegative.")
    return output


def load_botnet_flows(archive_path, hash_key):
    tables, audit = [], []
    with tarfile.open(Path(archive_path), mode="r:gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or _is_hidden(path) or path.suffix.lower() != ".csv":
                continue
            if len(path.parts) != 3 or path.parts[0] != "botnet":
                raise ValueError(f"Unexpected botnet flow member: {member.name}")
            capture_id, split = path.parts[1], path.stem.lower()
            if capture_id not in CAPTURE_FAMILY or split not in {"train", "test"}:
                raise ValueError(f"Unknown botnet flow file: {member.name}")
            with archive.extractfile(member) as source:
                frame = _clean_flow_columns(pd.read_csv(source, usecols=range(len(FLOW_COLUMNS))))
            flows = derive_flow_columns(frame, hash_key)
            flows["recording_id"] = capture_id
            flows["publisher_split"] = split
            tables.append(flows)
            audit.append({
                "recording_id": capture_id, "family": CAPTURE_FAMILY[capture_id],
                "publisher_split": split, "member": member.name,
                "records": len(frame), "protocol_records": len(frame),
                "sampled_records": len(frame), "sampled_pairs": int(flows["pair_key"].nunique()),
                "protocols": json.dumps(sorted(int(p) for p in frame["PROTOCOL"].unique())),
                "first_ns": int(flows["t_first_ns"].min()), "last_ns": int(flows["t_first_ns"].max()),
            })
    pairs = pd.crosstab(pd.DataFrame(audit)["recording_id"], pd.DataFrame(audit)["publisher_split"])
    if len(pairs) != len(CAPTURE_FAMILY) or not pairs[["train", "test"]].eq(1).all().all():
        raise ValueError("Each of the 32 captures needs one publisher train and one test flow file.")
    return pd.concat(tables, ignore_index=True), pd.DataFrame(audit)


def sample_benign_flows(archive_path, benign_config):
    """Stream the benign archive once and keep every record of hash-sampled TCP pairs."""
    keep = int(benign_config["pair_sample_per_mille"])
    protocols = sorted(int(value) for value in benign_config["protocols"])
    hash_key = str(benign_config["hash_key"])
    chunk_bytes = int(benign_config["read_chunk_bytes"])
    if not 0 < keep <= 1000 or chunk_bytes < 1024 * 1024 or len(hash_key) != 16:
        raise ValueError("Invalid benign sampling configuration.")
    kept, audit = [], []
    with tarfile.open(Path(archive_path), mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or _is_hidden(path) or path.suffix.lower() != ".csv":
                continue
            split = path.stem.lower()
            if path.parts[0] != "benign" or split not in {"train", "test"}:
                raise ValueError(f"Unexpected benign flow member: {member.name}")
            source = archive.extractfile(member)
            header = source.readline().decode("utf-8").strip().split(",")
            names = [column.split(" ")[-1] for column in header]
            if names[:len(FLOW_COLUMNS)] != FLOW_COLUMNS:
                raise ValueError(f"Unexpected benign columns: {names}")
            stats = {
                "recording_id": BENIGN_RECORDING, "family": BENIGN_LABEL, "publisher_split": split,
                "member": member.name, "member_bytes": int(member.size), "records": 0,
                "protocol_records": 0, "sampled_records": 0,
            }
            first_text, last_text, remainder, consumed = None, None, b"", 0
            budget = member.size
            while True:
                block = source.read(chunk_bytes) if consumed < budget else b""
                consumed += len(block)
                data = remainder + block
                if block and consumed < budget:
                    cut = data.rfind(b"\n") + 1
                    data, remainder = data[:cut], data[cut:]
                else:
                    remainder = b""
                if data.strip():
                    frame = pd.read_csv(
                        io.BytesIO(data), header=None, names=names,
                        usecols=range(len(FLOW_COLUMNS)),
                        dtype={"SRC_IP": str, "DST_IP": str, "TIME_FIRST": str, "TIME_LAST": str},
                    )
                    lengths = frame["TIME_FIRST"].str.len()
                    if lengths.min() != lengths.max():
                        raise ValueError("Benign timestamps must share one fixed-width ISO format.")
                    low, high = frame["TIME_FIRST"].min(), frame["TIME_FIRST"].max()
                    first_text = low if first_text is None else min(first_text, low)
                    last_text = high if last_text is None else max(last_text, high)
                    stats["records"] += len(frame)
                    frame = frame.loc[frame["PROTOCOL"].isin(protocols)]
                    stats["protocol_records"] += len(frame)
                    keys = pair_hash(frame["SRC_IP"].to_numpy(dtype=object), frame["DST_IP"].to_numpy(dtype=object), hash_key)
                    selected = (keys % np.uint64(1000) < np.uint64(keep)) & (
                        frame["SRC_IP"].to_numpy(dtype=object) != frame["DST_IP"].to_numpy(dtype=object)
                    )
                    if selected.any():
                        flows = derive_flow_columns(frame.loc[selected], hash_key, pair_keys=keys[selected])
                        flows["publisher_split"] = split
                        kept.append(flows)
                        stats["sampled_records"] += int(selected.sum())
                    print(f"benign {split}: {consumed / 1e9:.1f} GB read, {stats['sampled_records']} kept", flush=True)
                if not block or consumed >= budget:
                    break
            stats["first_ns"] = int(iso_to_ns([first_text])[0])
            stats["last_ns"] = int(iso_to_ns([last_text])[0])
            stats["complete_member_read"] = True
            audit.append(stats)
    if sorted(row["publisher_split"] for row in audit) != ["test", "train"]:
        raise ValueError("The benign archive needs one train and one test flow file.")
    flows = pd.concat(kept, ignore_index=True)
    flows["recording_id"] = BENIGN_RECORDING
    audit = pd.DataFrame(audit)
    audit["sampled_pairs"] = audit["publisher_split"].map(flows.groupby("publisher_split")["pair_key"].nunique())
    audit["protocols"] = json.dumps(protocols)
    return flows, audit


def merge_unidirectional_flows(flows, tolerance_ns):
    """Merge overlapping opposite-direction one-way records of one connection."""
    segment = pd.factorize(flows["recording_id"] + "/" + flows["publisher_split"])[0]
    order = np.lexsort((flows["t_first_ns"].to_numpy(), flows["connection_key"].to_numpy(), segment))
    table = flows.iloc[order].reset_index(drop=True)
    segment = segment[order]
    key = table["connection_key"].to_numpy()
    forward = table["forward"].to_numpy()
    first = table["t_first_ns"].to_numpy()
    last = table["t_last_ns"].to_numpy()
    one_way = table["packets_rev"].to_numpy() == 0
    candidate = np.zeros(len(table), dtype=bool)
    candidate[:-1] = (
        (segment[:-1] == segment[1:]) & (key[:-1] == key[1:])
        & one_way[:-1] & one_way[1:] & (forward[:-1] != forward[1:])
        & (first[1:] <= last[:-1] + tolerance_ns)
    )
    merge_next = np.zeros(len(table), dtype=bool)
    for index in np.flatnonzero(candidate):
        if index == 0 or not merge_next[index - 1]:
            merge_next[index] = True
    absorbed = np.r_[False, merge_next[:-1]]
    packets = table["packets"].to_numpy() + table["packets_rev"].to_numpy()
    byte_counts = table["bytes"].to_numpy() + table["bytes_rev"].to_numpy()
    following = np.flatnonzero(merge_next) + 1
    packets[merge_next] += packets[following]
    byte_counts[merge_next] += byte_counts[following]
    last = last.copy()
    last[merge_next] = np.maximum(last[merge_next], last[following])
    merged = pd.DataFrame({
        "recording_id": table["recording_id"].to_numpy(),
        "publisher_split": table["publisher_split"].to_numpy(),
        "pair_key": table["pair_key"].to_numpy(),
        "t_first_ns": first, "t_last_ns": last,
        "packets_total": packets, "bytes_total": byte_counts,
        "merged_biflow": merge_next,
        "still_one_way": one_way & ~merge_next & ~absorbed,
    }).loc[~absorbed].reset_index(drop=True)
    audit = (
        pd.DataFrame({
            "recording_id": table["recording_id"], "publisher_split": table["publisher_split"],
            "input_records": 1, "one_way_records": one_way.astype(int),
            "merged_pairs": merge_next.astype(int),
        })
        .groupby(["recording_id", "publisher_split"], as_index=False).sum()
    )
    output_counts = merged.groupby(["recording_id", "publisher_split"]).agg(
        output_flows=("pair_key", "size"), still_one_way=("still_one_way", "sum"),
    ).reset_index()
    audit = audit.merge(output_counts, on=["recording_id", "publisher_split"], validate="one_to_one")
    return merged, audit


def build_recordings(botnet_audit, benign_audit, *, gap_seconds=600, max_overlap_seconds=3600):
    columns = ["recording_id", "family", "publisher_split", "first_ns", "last_ns"]
    recordings = pd.concat([botnet_audit[columns], benign_audit[columns]], ignore_index=True)
    recordings["label_id"] = recordings["family"].map(CC25_CLASS_TO_ID)
    recordings["usable_first_ns"] = recordings["first_ns"]
    recordings["publisher_overlap_seconds"] = 0.0
    for recording_id, group in recordings.groupby("recording_id"):
        spans = group.set_index("publisher_split")
        if set(spans.index) != {"train", "test"}:
            raise ValueError(f"{recording_id}: needs publisher train and test files.")
        train_last, test_first = int(spans.loc["train", "last_ns"]), int(spans.loc["test", "first_ns"])
        if train_last >= test_first:
            overlap = (train_last - test_first) / NS_PER_SECOND
            if overlap > max_overlap_seconds or train_last >= int(spans.loc["test", "last_ns"]):
                raise ValueError(f"Publisher train/test times overlap by {overlap:.0f} s or are reversed: {recording_id}")
            test_row = recordings["recording_id"].eq(recording_id) & recordings["publisher_split"].eq("test")
            recordings.loc[test_row, "usable_first_ns"] = train_last + gap_seconds * NS_PER_SECOND
            recordings.loc[test_row, "publisher_overlap_seconds"] = overlap
    return recordings


def build_partition_manifest(recordings, *, validation_fraction=0.20, gap_seconds=600):
    rows = []
    for record in recordings.itertuples(index=False):
        first_ns, stop_ns = int(record.usable_first_ns), int(record.last_ns) + 1
        if record.publisher_split == "train":
            validation_start = stop_ns - int(math.ceil((stop_ns - first_ns) * validation_fraction))
            train_stop = validation_start - gap_seconds * NS_PER_SECOND
            if train_stop <= first_ns:
                raise ValueError(f"{record.recording_id}: training span is shorter than the gap.")
            bounds = [("train", first_ns, train_stop), ("val", validation_start, stop_ns)]
        else:
            bounds = [("test", first_ns, stop_ns)]
        for partition, start_ns, end_ns in bounds:
            rows.append({
                "recording_id": record.recording_id, "family": record.family,
                "label_id": int(record.label_id), "publisher_split": record.publisher_split,
                "partition": partition, "start_ns": start_ns, "stop_ns": end_ns,
                "seconds": (end_ns - start_ns) / NS_PER_SECOND,
            })
    return pd.DataFrame(rows)


def _benign_window_choice(pair_key, partition, count, cap, hash_key):
    seed = int.from_bytes(hashlib.sha256(f"{hash_key}|{int(pair_key)}|{partition}".encode()).digest()[:8], "little")
    chosen = np.random.default_rng(seed).choice(count, size=cap, replace=False)
    return np.sort(chosen)


def build_flow_windows(flows, partition_manifest, *, window_flows=30, stride_flows=30,
                       benign_cap=20, hash_key="cc25fullbenign01", with_series=False):
    """Windows of consecutive flows of one dependency, per temporal partition (log1p features).

    With `with_series`, also returns the usable flows of every windowed dependency segment
    (concatenated, log1p) and, per window in pool order, the series rows of its last flow and of
    its segment's first usable flow (for fixed-anchor contexts).
    """
    parts = {name: {"chunks": [], "metadata": [], "end": [], "start": []} for name in SPLIT_NAMES}
    series, series_rows = [], 0
    audit = []
    for bound in partition_manifest.itertuples(index=False):
        selected = flows.loc[
            flows["recording_id"].eq(bound.recording_id)
            & flows["publisher_split"].eq(bound.publisher_split)
            & flows["t_first_ns"].ge(bound.start_ns) & flows["t_first_ns"].lt(bound.stop_ns)
        ].sort_values(["pair_key", "t_first_ns"], kind="stable")
        keys = selected["pair_key"].to_numpy()
        first = selected["t_first_ns"].to_numpy(dtype=np.int64)
        last = selected["t_last_ns"].to_numpy(dtype=np.int64)
        packets = selected["packets_total"].to_numpy(dtype=np.float64)
        byte_counts = selected["bytes_total"].to_numpy(dtype=np.float64)
        values = np.stack([
            packets, byte_counts, byte_counts / np.maximum(packets, 1.0),
            np.maximum(last - first, 0) / NS_PER_SECOND,
            np.r_[0.0, np.diff(first) / NS_PER_SECOND],
        ], axis=1).astype(np.float32)
        boundaries = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1], True]) if len(keys) else np.array([0])
        benign = bound.recording_id == BENIGN_RECORDING
        stats = {"recording_id": bound.recording_id, "family": bound.family, "partition": bound.partition,
                 "flows": len(selected), "dependencies": max(len(boundaries) - 1, 0),
                 "eligible_dependencies": 0, "candidate_windows": 0, "retained_windows": 0}
        chunks, rows = [], []
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            usable = stop - start - 1  # The first flow has no predecessor in this partition.
            if usable < window_flows:
                continue
            offsets = np.arange(0, usable - window_flows + 1, stride_flows, dtype=np.int64)
            stats["eligible_dependencies"] += 1
            stats["candidate_windows"] += len(offsets)
            if benign and len(offsets) > benign_cap:
                offsets = offsets[_benign_window_choice(keys[start], bound.partition, len(offsets), benign_cap, hash_key)]
            index = start + 1 + offsets[:, None] + np.arange(window_flows)
            chunks.append(values[index])
            if with_series:
                series.append(values[start + 1:stop])
                parts[bound.partition]["end"].append(series_rows + offsets + window_flows - 1)
                parts[bound.partition]["start"].append(np.full(len(offsets), series_rows, dtype=np.int64))
                series_rows += stop - start - 1
            group = f"benign:{int(keys[start]):016x}" if benign else bound.recording_id
            rows.append(pd.DataFrame({
                "recording_id": bound.recording_id, "capture_id": group,
                "dependency_id": f"{bound.recording_id}:{int(keys[start]):016x}",
                "label_id": bound.label_id, "publisher_partition": bound.partition,
                "window_start_ns": first[index[:, 0]], "window_end_ns": first[index[:, -1]],
                "window_last_flow_end_ns": last[index].max(axis=1),
            }))
        stats["retained_windows"] = int(sum(len(chunk) for chunk in chunks))
        audit.append(stats)
        if chunks:
            parts[bound.partition]["chunks"].append(np.concatenate(chunks))
            parts[bound.partition]["metadata"].append(pd.concat(rows, ignore_index=True))
    arrays, frames = [], []
    for name in SPLIT_NAMES:  # Pool order: train, val, test windows, as in main_full_random.ipynb.
        if parts[name]["chunks"]:
            arrays.append(np.concatenate(parts[name]["chunks"]))
            frames.append(pd.concat(parts[name]["metadata"], ignore_index=True))
    raw = np.concatenate(arrays)
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Raw features must be finite and nonnegative.")
    result = (np.log1p(raw).astype(np.float32), pd.concat(frames, ignore_index=True), pd.DataFrame(audit))
    if with_series:
        end = np.concatenate([np.concatenate(parts[n]["end"]) for n in SPLIT_NAMES if parts[n]["end"]])
        start = np.concatenate([np.concatenate(parts[n]["start"]) for n in SPLIT_NAMES if parts[n]["start"]])
        result += (np.log1p(np.concatenate(series)).astype(np.float32), end, start)
    return result


def cc25_flow_tables():
    """Merged biflows of all recordings (cached; independent of the window length)."""
    base = DATA_ROOT / "cc25"
    botnet = verified_archive(base / "ipflow" / "botnet.tar.gz")
    benign = verified_archive(base / "ipflow" / "benign.tar.gz")
    identity = {"botnet": botnet["checksum"], "benign": benign["checksum"],
                **{k: CC25_CONFIG[k] for k in ["preprocessing_version", "biflow_tolerance_seconds", "gap_seconds", "benign"]}}
    cache = DERIVED_ROOT / "cc25" / f"flows_{spec_hash(identity, 16)}"
    if (cache / "identity.json").exists() and read_json(cache / "identity.json") == json_plain(identity):
        flows = pd.read_parquet(cache / "flows.parquet")
        audits = {name: pd.read_parquet(cache / f"{name}.parquet") for name in ["flow_audit", "merge_audit", "recordings"]}
        return flows, audits, identity
    hash_key = CC25_CONFIG["benign"]["hash_key"]
    botnet_flows, botnet_audit = load_botnet_flows(botnet["path"], hash_key)
    benign_flows, benign_audit = sample_benign_flows(benign["path"], CC25_CONFIG["benign"])
    recordings = build_recordings(botnet_audit, benign_audit, gap_seconds=CC25_CONFIG["gap_seconds"])
    columns = ["recording_id", "publisher_split", "pair_key", "connection_key", "forward",
               "t_first_ns", "t_last_ns", "packets", "packets_rev", "bytes", "bytes_rev"]
    flows = pd.concat([botnet_flows[columns], benign_flows[columns]], ignore_index=True)
    del botnet_flows, benign_flows
    flows, merge_audit = merge_unidirectional_flows(flows, int(round(CC25_CONFIG["biflow_tolerance_seconds"] * NS_PER_SECOND)))
    audits = {"flow_audit": pd.concat([botnet_audit, benign_audit], ignore_index=True),
              "merge_audit": merge_audit, "recordings": recordings}
    cache.mkdir(parents=True, exist_ok=True)
    flows.to_parquet(cache / "flows.parquet", index=False)
    for name, table in audits.items():
        table.to_parquet(cache / f"{name}.parquet", index=False)
    write_json(cache / "identity.json", identity)
    return flows, audits, identity


def _cc25_windows(context, with_series=False):
    """Audits, cache identity, partition manifest and the windows of `context` flows (pool and anchor store alike)."""
    flows, audits, identity = cc25_flow_tables()
    manifest = build_partition_manifest(audits["recordings"], validation_fraction=CC25_CONFIG["validation_fraction"],
                                        gap_seconds=CC25_CONFIG["gap_seconds"])
    windows = build_flow_windows(
        flows, manifest, window_flows=int(context), stride_flows=int(context),
        benign_cap=CC25_CONFIG["benign"]["max_windows_per_dependency"], hash_key=CC25_CONFIG["benign"]["hash_key"],
        with_series=with_series)
    return audits, identity, manifest, windows


def prepare_cc25(context):
    audits, identity, manifest, (X, metadata, window_audit) = _cc25_windows(context)
    directory = pool_dir("cc25", context)
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in {**audits, "partition_manifest": manifest, "window_audit": window_audit}.items():
        table.to_csv(directory / f"{name}.csv", index=False)
    write_pool(directory, X, metadata["label_id"].to_numpy(), metadata[POOL_META_COLUMNS], {
        "dataset": "cc25", "context": int(context), "class_names": CC25_CLASSES, "benign_id": 0,
        "feature_columns": CC25_FEATURES, "feature_transform": "log1p", "source_identity": identity,
        "excluded_for_without_metrics": ["Kaiji"], "group_kind": "capture or benign dependency",
        "split_designs": ["temporal", "random_windows", "time_blocks"],
    })


def build_cc25_anchor_store():
    """Series store for fixed-anchor contexts on CC25; anchors = the context-30 pool's windows."""
    pool = Pool("cc25", BASE_SHAPE_CONTEXT)
    store = anchor_store_dir(pool)
    if (store / "info.json").exists():
        return store
    X, _, _, series, end, start = _cc25_windows(BASE_SHAPE_CONTEXT, with_series=True)[3]
    rebuilt = series[end[:, None] + np.arange(-BASE_SHAPE_CONTEXT + 1, 1)[None, :]]
    if X.shape != pool.X.shape or not np.array_equal(X, np.asarray(pool.X)) or not np.array_equal(rebuilt, X):
        raise ValueError("Anchor store does not reproduce the context-30 pool windows.")
    store.mkdir(parents=True, exist_ok=True)
    save_npy(store / "series.npy", series)
    save_npy(store / "end_row.npy", end.astype(np.int64))
    save_npy(store / "start_row.npy", start.astype(np.int64))
    write_json(store / "info.json", {"rows": int(len(series)), "anchors": int(len(end)), "verified_against_pool": True,
                                     "history": "usable flows of the anchor's dependency within its publisher partition",
                                     "code_sha256": CODE_SHA256, "created_utc": utc_now()})
    return store


# --------------------------------------------------------------------------- CESNET-TLS-Year22 and CESNET-QUIC22
#
# One sample is one flow: its first 30 packets as [log1p(inter-packet time in ms),
# direction (+1/-1), log1p(size in bytes)], zero-padded. The target is the application.
# Temporal split: the cesnet-datazoo default periods (TLS-Year22: train September 2022,
# test October 2022; QUIC22: train week 44, test week 45), all flows of those periods
# ("ORIG" size). Validation is the final 20% of the training period after a 10-minute gap.

PPI_DATASETS = {
    "tls_year22": {"archive": "tls_year22/CESNET-TLS-Year22.zip", "name": "CESNET-TLS-Year22",
                   "train_pattern": r"flows-202209\d\d\.csv\.xz$", "test_pattern": r"flows-202210\d\d\.csv\.xz$",
                   "decompress": ["xz", "-dc", "-T2"]},
    "quic22": {"archive": "quic22/cesnet-quic22.zip", "name": "CESNET-QUIC22",
               "train_pattern": r"W-2022-44/.*/flows-\d+\.csv\.gz$", "test_pattern": r"W-2022-45/.*/flows-\d+\.csv\.gz$",
               "decompress": ["pigz", "-dc"]},
}
PPI_LENGTH = 30
PPI_FEATURES = ["log1p_ipt_ms", "direction", "log1p_size"]
PPI_MIN_PER_PARTITION = 10  # An application is kept when every temporal partition has this many flows.


def _parse_ppi(texts):
    """'[[ipt...], [dir...], [size...](, [push...])]' strings -> float32 [N, 30, 3]."""
    output = np.zeros((len(texts), PPI_LENGTH, 3), dtype=np.float32)
    for row, text in enumerate(texts):
        parts = text[2:-2].split("], [")
        for channel in range(3):
            body = parts[channel]
            if body:
                values = np.array(body.split(", "), dtype=np.float64)[:PPI_LENGTH]
                output[row, :len(values), channel] = values
    output[:, :, 0] = np.log1p(np.maximum(output[:, :, 0], 0))
    output[:, :, 2] = np.log1p(np.maximum(output[:, :, 2], 0))
    return output


def _ppi_day_worker(arguments):
    """Convert one daily flow file into a shard (features, labels, times, dependency hashes)."""
    import subprocess
    dataset, member, publisher_split, shard_dir = arguments
    shard_dir = Path(shard_dir)
    done = shard_dir / "done.json"
    if done.exists():
        return read_json(done)
    settings = PPI_DATASETS[dataset]
    archive = DATA_ROOT / settings["archive"]
    unzip = subprocess.Popen(["unzip", "-p", str(archive), member], stdout=subprocess.PIPE)
    decompress = subprocess.Popen(settings["decompress"], stdin=unzip.stdout, stdout=subprocess.PIPE)
    unzip.stdout.close()
    columns = ["SRC_IP", "DST_IP", "TIME_FIRST", "TIME_LAST", "APP", "PPI"]
    features, apps, first, last, dependency = [], [], [], [], []
    for chunk in pd.read_csv(decompress.stdout, usecols=columns, chunksize=500_000,
                             dtype={"SRC_IP": str, "DST_IP": str, "APP": str, "PPI": str}):
        features.append(_parse_ppi(chunk["PPI"].to_numpy()).astype(np.float16))
        apps.append(chunk["APP"].to_numpy(dtype=object))
        first.append(iso_to_ns(chunk["TIME_FIRST"]))
        last.append(iso_to_ns(chunk["TIME_LAST"]))
        dependency.append(pair_hash(chunk["SRC_IP"].to_numpy(dtype=object), chunk["DST_IP"].to_numpy(dtype=object),
                                    "tetcnppidepend01").view(np.int64))
    if decompress.wait() != 0 or unzip.wait() not in (0, 1):
        raise RuntimeError(f"Decompression failed: {member}")
    shard_dir.mkdir(parents=True, exist_ok=True)
    save_npy(shard_dir / "X.npy", np.concatenate(features))
    pd.DataFrame({"app": np.concatenate(apps), "t_first_ns": np.concatenate(first),
                  "t_last_ns": np.concatenate(last), "dependency_id": np.concatenate(dependency),
                  "publisher_split": publisher_split}).to_parquet(shard_dir / "meta.parquet", index=False)
    summary = {"member": member, "publisher_split": publisher_split, "flows": int(sum(len(a) for a in apps))}
    write_json(done, summary)
    return summary


def prepare_ppi(dataset, workers=16):
    from multiprocessing import Pool as ProcessPool
    import zipfile
    settings = PPI_DATASETS[dataset]
    archive = verified_archive(DATA_ROOT / settings["archive"])
    with zipfile.ZipFile(archive["path"]) as handle:
        names = handle.namelist()
    jobs = []
    shard_root = DERIVED_ROOT / dataset / "shards"
    for name in sorted(names):
        for publisher_split in ["train", "test"]:
            if re.search(settings[f"{publisher_split}_pattern"], name):
                jobs.append((dataset, name, publisher_split, str(shard_root / Path(name).name.split(".")[0])))
    print(f"{dataset}: {len(jobs)} daily files", flush=True)
    with ProcessPool(workers) as pool:
        for summary in pool.imap_unordered(_ppi_day_worker, jobs):
            print("  shard", summary, flush=True)
    shards = [Path(job[3]) for job in jobs]
    metadata = pd.concat([pd.read_parquet(path / "meta.parquet") for path in shards], ignore_index=True)
    # Temporal partitions: validation = final 20% of the training period, 10-minute gap.
    gap = CC25_CONFIG["gap_seconds"] * NS_PER_SECOND
    train = metadata["publisher_split"].eq("train").to_numpy()
    start, stop = int(metadata.loc[train, "t_first_ns"].min()), int(metadata.loc[train, "t_first_ns"].max()) + 1
    validation_start = stop - int(math.ceil((stop - start) * CC25_CONFIG["validation_fraction"]))
    t_first = metadata["t_first_ns"].to_numpy()
    partition = np.full(len(metadata), "", dtype=object)
    partition[train & (t_first < validation_start - gap)] = "train"
    partition[train & (t_first >= validation_start)] = "val"
    partition[~train] = "test"
    counts = pd.crosstab(metadata["app"], partition)
    for name in SPLIT_NAMES:
        if name not in counts:
            counts[name] = 0
    kept_apps = sorted(counts.index[(counts[SPLIT_NAMES] >= PPI_MIN_PER_PARTITION).all(axis=1)])
    keep = (partition != "") & metadata["app"].isin(kept_apps).to_numpy()
    order = np.flatnonzero(keep)
    # Pool order: train, val, test, chronological within each.
    rank = pd.Series(partition[order]).map({"train": 0, "val": 1, "test": 2}).to_numpy()
    order = order[np.lexsort((t_first[order], rank))]
    directory = pool_dir(dataset, PPI_LENGTH)
    directory.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(directory / "X.tmp.npy", mode="w+", dtype=np.float16, shape=(len(order), PPI_LENGTH, 3))
    offsets = np.cumsum([0] + [len(pd.read_parquet(path / "meta.parquet", columns=["app"])) for path in shards])
    position = np.empty(len(metadata), dtype=np.int64)
    position[order] = np.arange(len(order))
    for shard_index, path in enumerate(shards):
        local = np.arange(offsets[shard_index], offsets[shard_index + 1])
        selected = keep[local]
        if selected.any():
            values = np.load(path / "X.npy")
            X[position[local[selected]]] = values[selected]
    X.flush()
    del X
    os.replace(directory / "X.tmp.npy", directory / "X.npy")
    class_to_id = {name: index for index, name in enumerate(kept_apps)}
    table = metadata.iloc[order].reset_index(drop=True)
    labels = table["app"].map(class_to_id).to_numpy(dtype=np.int64)
    pool_meta = pd.DataFrame({
        "recording_id": "all", "capture_id": table["app"].to_numpy(), "dependency_id": table["dependency_id"].to_numpy(),
        "label_id": labels, "publisher_partition": partition[order],
        "window_start_ns": table["t_first_ns"].to_numpy(), "window_end_ns": table["t_first_ns"].to_numpy(),
        "window_last_flow_end_ns": table["t_last_ns"].to_numpy(),
    })
    save_npy(directory / "y.npy", labels)
    pool_meta.to_parquet(directory / "meta.parquet", index=False)
    counts.loc[kept_apps].to_csv(directory / "class_counts.csv")
    pd.Series(sorted(set(counts.index) - set(kept_apps)), name="dropped_app").to_csv(directory / "dropped_apps.csv", index=False)
    write_json(directory / "info.json", {
        "dataset": dataset, "source": settings["name"], "context": PPI_LENGTH, "class_names": kept_apps, "benign_id": None,
        "feature_columns": PPI_FEATURES, "feature_transform": "log1p(ipt), direction, log1p(size); zero padding",
        "archive_checksum": archive["checksum"], "windows": int(len(order)), "shape": [int(len(order)), PPI_LENGTH, 3],
        "group_kind": "class (no capture structure)", "excluded_for_without_metrics": [],
        "dropped_flows": int((~keep).sum()), "split_designs": ["temporal", "random_windows", "time_blocks"],
        "code_sha256": CODE_SHA256, "created_utc": utc_now(),
        "partition_bounds_ns": {"train_start": start, "validation_start": validation_start, "train_stop": stop},
    })


# --------------------------------------------------------------------------- CESNET-TimeSeries24
#
# One sample is a window of `context` consecutive hours of one IP address's traffic
# statistics (1-hour aggregation, missing hours filled with the dataset's defaults,
# counts log1p-transformed). The class is the institution subnet the IP belongs to;
# subnets with fewer than 10 IP addresses are dropped. A group is an IP address.
# Temporal partitions over the 40 weeks: train / gap / validation (last 20% of the
# first 68%), then test (last 32%), mirroring CC25's shares. At most 20 windows per IP
# and partition are kept (seeded), like benign dependencies in CC25; only windows with at
# least one active hour are candidates.

TS24_ARCHIVE = "timeseries24/ip_addresses_full.tar.gz"
TS24_MIN_IPS = 10
TS24_HOURS = 6718
TS24_RATIO_DEFAULT = 0.5


def ts24_sparse_store():
    """One pass over the 40 GB archive: hourly rows of every IP, contiguous per IP, written in shards."""
    import subprocess
    store = DERIVED_ROOT / "timeseries24" / "hourly_store"
    if (store / "done.json").exists():
        return store
    archive = verified_archive(DATA_ROOT / TS24_ARCHIVE)
    shards = store / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    unpack = subprocess.Popen(["pigz", "-dc", str(archive["path"])], stdout=subprocess.PIPE)
    ids, times, values, columns, seen, shard_count = [], [], [], None, 0, 0

    def flush():
        nonlocal ids, times, values, shard_count
        if ids:
            target = shards / f"{shard_count:05d}"
            target.mkdir(exist_ok=True)
            save_npy(target / "ip.npy", np.concatenate(ids))
            save_npy(target / "time.npy", np.concatenate(times))
            save_npy(target / "values.npy", np.concatenate(values))
            shard_count += 1
            ids, times, values = [], [], []

    with tarfile.open(fileobj=unpack.stdout, mode="r|") as stream:
        for member in stream:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) < 3 or parts[1] != "agg_1_hour" or not parts[-1].endswith(".csv"):
                continue
            frame = pd.read_csv(stream.extractfile(member)).sort_values("id_time")
            if columns is None:
                columns = [c for c in frame.columns if c != "id_time"]
            ids.append(np.full(len(frame), int(Path(parts[-1]).stem), dtype=np.int32))
            times.append(frame["id_time"].to_numpy(dtype=np.int16))
            values.append(frame[columns].to_numpy(dtype=np.float32))
            seen += 1
            if seen % 5000 == 0:
                flush()
                print(f"TimeSeries24: {seen} IP series read", flush=True)
    flush()
    if unpack.wait() != 0:
        raise RuntimeError("Decompression of the TimeSeries24 archive failed.")
    paths = sorted(p for p in shards.iterdir() if p.is_dir())
    total = sum(np.load(p / "ip.npy", mmap_mode="r").shape[0] for p in paths)
    outputs = {"ip": np.lib.format.open_memmap(store / "ip.npy", mode="w+", dtype=np.int32, shape=(total,)),
               "time": np.lib.format.open_memmap(store / "time.npy", mode="w+", dtype=np.int16, shape=(total,)),
               "values": np.lib.format.open_memmap(store / "values.npy", mode="w+", dtype=np.float32, shape=(total, len(columns)))}
    offset = 0
    for path in paths:
        chunk = {name: np.load(path / f"{name}.npy") for name in outputs}
        for name, array in outputs.items():
            array[offset:offset + len(chunk["ip"])] = chunk[name]
        offset += len(chunk["ip"])
    for array in outputs.values():
        array.flush()
    write_json(store / "done.json", {"columns": columns, "series": seen, "rows": int(total), "archive_checksum": archive["checksum"],
                                     "layout": "rows contiguous per IP, sorted by hour within an IP"})
    return store


def _ts24_dense(hours, values, default, ratio):
    """One IP's 6718-hour series: defaults, then the recorded hours, then log1p on the count columns."""
    dense = np.tile(default, (TS24_HOURS, 1))
    dense[np.asarray(hours, dtype=np.int64)] = values
    dense[:, ~ratio] = np.log1p(np.maximum(dense[:, ~ratio], 0))
    return dense


def prepare_ts24(context):
    """Windows of `context` hours per IP (only windows with at least one active hour), streamed to disk."""
    store = ts24_sparse_store()
    done = read_json(store / "done.json")
    columns = done["columns"]
    ip_all, hour_all = np.load(store / "ip.npy", mmap_mode="r"), np.load(store / "time.npy", mmap_mode="r")
    values_all = np.load(store / "values.npy", mmap_mode="r")
    relation = pd.read_csv(DATA_ROOT / "timeseries24" / "ids_relationship.csv")
    sizes = relation["id_institution_subnet"].value_counts()
    eligible = set(int(s) for s in sizes.index[sizes >= TS24_MIN_IPS])
    subnet_of = dict(zip(relation["id_ip"].astype(int), relation["id_institution_subnet"].astype(int)))
    ratio = np.array(["ratio" in c for c in columns])
    default = np.where(ratio, TS24_RATIO_DEFAULT, 0.0).astype(np.float32)
    test_start = int(round(TS24_HOURS * 0.68))
    validation_start = int(round(test_start * 0.80))
    gap_hours = 24
    bounds = {"train": (0, validation_start - gap_hours), "val": (validation_start, test_start), "test": (test_start, TS24_HOURS)}
    L = int(context)
    ip_array = np.asarray(ip_all)
    boundaries = np.flatnonzero(np.r_[True, ip_array[1:] != ip_array[:-1], True])
    # Pass 1: which windows have activity (from hour indices only), then the seeded cap of 20.
    plan = []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        ip = int(ip_array[start])
        subnet = subnet_of.get(ip)
        if subnet not in eligible:
            continue
        hours = np.asarray(hour_all[start:stop], dtype=np.int64)
        for name, (low, high) in bounds.items():
            count = (high - low) // L
            if count < 1:
                continue
            inside = hours[(hours >= low) & (hours < low + count * L)]
            active = np.unique((inside - low) // L)
            if len(active) == 0:
                continue
            if len(active) > 20:
                seed = int.from_bytes(hashlib.sha256(f"ts24|{ip}|{name}|{L}".encode()).digest()[:8], "little")
                active = np.sort(np.random.default_rng(seed).choice(active, size=20, replace=False))
            plan.append((start, stop, ip, subnet, name, low + active * L))
    counts = pd.DataFrame([(p[3], p[4], len(p[5])) for p in plan], columns=["subnet", "partition", "windows"])
    present = counts.pivot_table(index="subnet", columns="partition", values="windows", aggfunc="sum").reindex(columns=SPLIT_NAMES)
    kept = sorted(int(s) for s in present.index[(present.fillna(0) > 0).all(axis=1)])
    kept_set = set(kept)
    plan = [p for p in plan if p[3] in kept_set]
    total = int(sum(len(p[5]) for p in plan))
    directory = pool_dir("timeseries24", L)
    directory.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(directory / "X.tmp.npy", mode="w+", dtype=np.float32, shape=(total, L, len(columns)))
    rows, offset = [], 0
    for start, stop, ip, subnet, name, offsets in plan:  # Pass 2: dense series, windows written in order.
        dense = _ts24_dense(hour_all[start:stop], values_all[start:stop], default, ratio)
        X[offset:offset + len(offsets)] = dense[offsets[:, None] + np.arange(L)]
        offset += len(offsets)
        rows.append((np.full(len(offsets), ip), np.full(len(offsets), subnet), [name] * len(offsets), offsets))
    X.flush()
    del X
    os.replace(directory / "X.tmp.npy", directory / "X.npy")
    ip_column = np.concatenate([r[0] for r in rows]).astype(np.int64)
    subnet_column = np.concatenate([r[1] for r in rows])
    partition_column = np.concatenate([np.asarray(r[2], dtype=object) for r in rows])
    start_hour = np.concatenate([r[3] for r in rows]).astype(np.int64)
    labels = pd.Series(subnet_column).map({s: i for i, s in enumerate(kept)}).to_numpy(dtype=np.int64)
    hour_ns = 3600 * NS_PER_SECOND
    pool_meta = pd.DataFrame({
        "recording_id": "all", "capture_id": pd.Series(ip_column).map(lambda v: f"ip:{v}").to_numpy(),
        "dependency_id": ip_column, "label_id": labels, "publisher_partition": partition_column,
        "window_start_ns": start_hour * hour_ns, "window_end_ns": (start_hour + L - 1) * hour_ns,
        "window_last_flow_end_ns": (start_hour + L) * hour_ns,
    })
    save_npy(directory / "y.npy", labels)
    pool_meta.to_parquet(directory / "meta.parquet", index=False)
    counts.to_csv(directory / "window_counts.csv", index=False)
    write_json(directory / "info.json", {
        "dataset": "timeseries24", "context": L, "class_names": [f"subnet_{s}" for s in kept], "benign_id": None,
        "feature_columns": columns, "feature_transform": "log1p counts, ratios unchanged; missing hours = defaults",
        "window_rule": "windows with at least one active hour; at most 20 per IP and partition (seeded)",
        "group_kind": "IP address", "excluded_for_without_metrics": [], "aggregation": "1_hour",
        "min_ips_per_subnet": TS24_MIN_IPS, "partition_hours": bounds, "windows": total, "shape": [total, L, len(columns)],
        "archive_checksum": done["archive_checksum"], "split_designs": ["temporal", "random_windows", "time_blocks"],
        "code_sha256": CODE_SHA256, "created_utc": utc_now(),
    })


def build_ts24_anchor_store():
    """Dense hourly series (float16) of every IP in the context-30 pool, for fixed-anchor contexts."""
    pool = Pool("timeseries24", BASE_SHAPE_CONTEXT)
    store = anchor_store_dir(pool)
    if (store / "info.json").exists():
        return store
    hourly = ts24_sparse_store()
    columns = read_json(hourly / "done.json")["columns"]
    ip_all, hour_all = np.load(hourly / "ip.npy", mmap_mode="r"), np.load(hourly / "time.npy", mmap_mode="r")
    values_all = np.load(hourly / "values.npy", mmap_mode="r")
    meta = pd.read_parquet(pool.directory / "meta.parquet", columns=["dependency_id", "publisher_partition", "window_start_ns"])
    ips = np.unique(meta["dependency_id"].to_numpy())
    slot = {int(ip): i for i, ip in enumerate(ips)}
    ratio = np.array(["ratio" in c for c in columns])
    default = np.where(ratio, TS24_RATIO_DEFAULT, 0.0).astype(np.float32)
    store.mkdir(parents=True, exist_ok=True)
    series = np.lib.format.open_memmap(store / "series.tmp.npy", mode="w+", dtype=np.float16, shape=(len(ips) * TS24_HOURS, len(columns)))
    ip_array = np.asarray(ip_all)
    boundaries = np.flatnonzero(np.r_[True, ip_array[1:] != ip_array[:-1], True])
    written = 0
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        position = slot.get(int(ip_array[a]))
        if position is None:
            continue
        dense = _ts24_dense(hour_all[a:b], values_all[a:b], default, ratio)
        series[position * TS24_HOURS:(position + 1) * TS24_HOURS] = dense.astype(np.float16)
        written += 1
    series.flush()
    del series
    os.replace(store / "series.tmp.npy", store / "series.npy")
    hour_ns = 3600 * NS_PER_SECOND
    start_hour = meta["window_start_ns"].to_numpy(np.int64) // hour_ns
    base_row = np.array([slot[int(ip)] for ip in meta["dependency_id"].to_numpy()], dtype=np.int64) * TS24_HOURS
    low = meta["publisher_partition"].map({k: v[0] for k, v in read_json(pool.directory / "info.json")["partition_hours"].items()})
    save_npy(store / "end_row.npy", base_row + start_hour + BASE_SHAPE_CONTEXT - 1)
    save_npy(store / "start_row.npy", base_row + low.to_numpy(np.int64))
    write_json(store / "info.json", {"rows": int(len(ips) * TS24_HOURS), "ips": int(len(ips)), "series_written": written,
                                     "dtype": "float16", "history": "the anchor IP's hours within its publisher partition",
                                     "code_sha256": CODE_SHA256, "created_utc": utc_now()})
    return store


def prepare_dataset(dataset, context):
    if dataset == "cc25":
        prepare_cc25(context)
    elif dataset in PPI_DATASETS:
        if int(context) != PPI_LENGTH:
            raise ValueError("PPI pools are built once at 30 packets; shorter contexts are prefixes of it.")
        prepare_ppi(dataset)
    elif dataset == "timeseries24":
        prepare_ts24(context)
    else:
        raise ValueError(f"Unknown dataset {dataset!r}.")


def resolve_pool(dataset, context):
    """Pool and the number of steps to read from it (PPI contexts below 30 are prefixes)."""
    if dataset in PPI_DATASETS:
        if int(context) > PPI_LENGTH:
            raise ValueError("TLS/QUIC flows record at most 30 packets.")
        return Pool(dataset, PPI_LENGTH), int(context)
    return Pool(dataset, context), int(context)


# --------------------------------------------------------------------------- splits
#
# A split is stored under <pool>/splits/<design>_<index>/:
#   outer_{train,val,test}.npy     pool indices (outer partitions)
#   stack_{train,val,meta}.npy     pool indices (XGBoost stacking inner split of outer train)
#   scaler_s<T>.json / stack_scaler_s<T>.json   StandardScaler over the first T steps, fitted
#                                  on outer train / stack train
#   seen_{val,test}.npy            dependency seen in training (val) or training+validation (test)
#   info.json                      signature, draw counts, dropped windows, audit
# Designs: temporal (publisher split; stacking = recording-relative chronological 70/15/15),
# random_windows and time_blocks (as in main_full_random.ipynb, 57/11/32 then 70/15/15).

RANDOM_SPLITS = {
    "split_seeds": [101, 102, 103, 104, 105],
    "shares": {"train": 0.57, "val": 0.11, "test": 0.32},
    "stack_shares": {"train": 0.70, "val": 0.15, "meta": 0.15},
    "block_min_hours": 1.0, "block_window_multiple": 4.0, "gap_seconds": 600, "max_attempts": 50,
}
STACKING = {"base_fraction": 0.70, "meta_start_fraction": 0.85, "gap_seconds": 600}


def scaler_state_from(X, indices, steps, fit_partition):
    """StandardScaler over every flow step of the given windows (chunks of 1024, as before)."""
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    indices = np.sort(np.asarray(indices))
    features = X.shape[-1]
    for offset in range(0, len(indices), 1024):
        chunk = np.asarray(X[indices[offset:offset + 1024]][:, :steps], dtype=np.float32)
        scaler.partial_fit(chunk.reshape(-1, features))
    scale = np.where(scaler.scale_ > 0, scaler.scale_, 1.0)
    return {"mean": scaler.mean_.tolist(), "scale": scale.tolist(), "variance": scaler.var_.tolist(),
            "n_training_steps": int(scaler.n_samples_seen_), "fit_partition": fit_partition}


def _window_counts(n, shares):
    names = list(shares)
    if n < len(names):
        return None
    counts = {name: max(1, int(round(n * shares[name]))) for name in names[1:]}
    counts[names[0]] = n - sum(counts.values())
    if counts[names[0]] < 1:
        raise ValueError("Shares leave no windows for the first partition.")
    return {name: counts[name] for name in names}


def _recording_groups(recordings, indices):
    """Pool indices of each recording among `indices`, recordings in sorted order (ascending indices)."""
    codes, uniques = pd.factorize(recordings[indices], sort=True)
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.r_[True, np.diff(codes[order]) != 0, True])
    return [(uniques[codes[order[a]]], indices[order[a:b]]) for a, b in zip(bounds[:-1], bounds[1:])]


def assign_random_windows(recordings, indices, shares, rng):
    names = list(shares)
    labels = np.full(len(recordings), -1, dtype=np.int8)
    for _, local in _recording_groups(recordings, indices):
        local = rng.permutation(local)
        counts = _window_counts(len(local), shares)
        if counts is None:
            labels[local] = rng.choice(len(names), size=len(local), p=list(shares.values()))
            continue
        offset = 0
        for code, name in enumerate(names):
            labels[local[offset:offset + counts[name]]] = code
            offset += counts[name]
    return labels


def recording_blocks(metadata, min_block_hours=1.0, window_multiple=4.0):
    block = np.full(len(metadata), -1, dtype=np.int64)
    lengths = {}
    recordings = metadata["recording_id"].to_numpy()
    starts = metadata["window_start_ns"].to_numpy(np.int64)
    ends = metadata["window_last_flow_end_ns"].to_numpy(np.int64)
    for recording, local in _recording_groups(recordings, np.arange(len(metadata))):
        length = int(max(min_block_hours * 3600 * NS_PER_SECOND, window_multiple * np.median(ends[local] - starts[local])))
        origin = int(starts[local].min())
        block[local] = (starts[local] - origin) // length
        lengths[recording] = {"origin_ns": origin, "block_ns": length}
    return block, lengths


def assign_time_blocks(metadata, indices, blocks, lengths, shares, rng, gap_seconds):
    """Assign whole blocks, then drop windows within half a gap of another partition."""
    names = list(shares)
    labels = np.full(len(metadata), -1, dtype=np.int8)
    half_gap = gap_seconds * NS_PER_SECOND // 2
    recordings = metadata["recording_id"].to_numpy()
    starts = metadata["window_start_ns"].to_numpy(np.int64)
    ends = metadata["window_last_flow_end_ns"].to_numpy(np.int64)
    for recording, local in _recording_groups(recordings, indices):
        local_blocks = blocks[local]
        unique_blocks, block_sizes = np.unique(local_blocks, return_counts=True)
        sizes = dict(zip(unique_blocks.tolist(), block_sizes.tolist()))
        order = rng.permutation(np.array(sorted(sizes)))
        totals, assignment = dict.fromkeys(names, 0), {}
        for position, block_id in enumerate(order):
            if position < len(names) and len(order) >= len(names):
                name = names[position]
            else:
                total = sum(totals.values()) + sizes[block_id]
                name = max(names, key=lambda n: shares[n] * total - totals[n])
            assignment[int(block_id)] = names.index(name)
            totals[name] += sizes[block_id]
        origin, length = lengths[recording]["origin_ns"], lengths[recording]["block_ns"]
        first = (starts[local] - half_gap - origin) // length
        last = (ends[local] + half_gap - origin) // length
        shift = 1 - min(int(first.min()), 0)  # Blocks before the origin hold no windows.
        top = int(max(last.max(), unique_blocks.max())) + shift + 1
        lookup = np.full(top + 1, -1, dtype=np.int16)  # -1: no windows in that block (never conflicts)
        for block_id, code in assignment.items():
            lookup[block_id + shift] = code
        own = lookup[local_blocks + shift]
        ok = np.ones(len(local), dtype=bool)
        first_s, last_s = first + shift, last + shift
        for offset in range(int((last_s - first_s).max()) + 1):
            probe = np.minimum(first_s + offset, last_s)
            other = lookup[probe]
            ok &= (other == -1) | (other == own)
        labels[local[ok]] = own[ok]
    return labels


def draw_assignment(mode, metadata, indices, shares, seed, labels_all, n_classes, blocks=None, lengths=None,
                    gap_seconds=600, max_attempts=50):
    """Redraw until every partition contains every class; returns per-pool codes (-1 = unassigned)."""
    rng = np.random.default_rng(seed)
    recordings = metadata["recording_id"].to_numpy()
    for attempt in range(1, max_attempts + 1):
        if mode == "random_windows":
            codes = assign_random_windows(recordings, indices, shares, rng)
        elif mode == "time_blocks":
            codes = assign_time_blocks(metadata, indices, blocks, lengths, shares, rng, gap_seconds)
        else:
            raise ValueError(f"Unknown split mode {mode!r}.")
        if all(len(np.unique(labels_all[indices][codes[indices] == code])) == n_classes for code in range(len(shares))):
            return codes, attempt
    raise ValueError(f"No {mode} assignment with every class in every partition after {max_attempts} draws.")


def temporal_stacking(metadata, train_index, labels_all, n_classes):
    """Recording-relative chronological 70/15/15 split of outer training, 600-second gaps."""
    starts = metadata["window_start_ns"].to_numpy(np.int64)
    ends = metadata["window_end_ns"].to_numpy(np.int64)
    gap_ns = STACKING["gap_seconds"] * NS_PER_SECOND
    codes = np.full(len(metadata), -1, dtype=np.int8)
    for _, indices in _recording_groups(metadata["recording_id"].to_numpy(), np.sort(train_index)):
        start, stop = int(starts[indices].min()), int(ends[indices].max())
        first_cut = start + int((stop - start) * STACKING["base_fraction"])
        second_cut = start + int((stop - start) * STACKING["meta_start_fraction"])
        codes[indices[ends[indices] < first_cut]] = 0
        codes[indices[(starts[indices] >= first_cut + gap_ns) & (ends[indices] < second_cut)]] = 1
        codes[indices[starts[indices] >= second_cut + gap_ns]] = 2
    for code in range(3):
        if len(np.unique(labels_all[codes == code])) != n_classes:
            raise ValueError(f"Temporal stacking subset {INNER_NAMES[code]} lacks a class.")
    return codes


def _seen_flags(dependency, outer):
    train, val, test = (dependency[outer[name]] for name in SPLIT_NAMES)
    return np.isin(val, np.unique(train)), np.isin(test, np.unique(np.concatenate([train, val])))


def _write_scalers(directory, X, outer_train, stack_train, steps, tag):
    scaler = scaler_state_from(X, outer_train, steps, f"{tag}_train")
    stack_scaler = (scaler_state_from(X, stack_train, steps, f"{tag}_stack_train")
                    if len(stack_train) else {**scaler, "fit_partition": "unavailable (outer train scaler copied)"})
    write_json(directory / f"stack_scaler_s{steps}.json", stack_scaler)
    write_json(directory / f"scaler_s{steps}.json", scaler)  # Written last: build_split and SplitData test this file.


def build_split(pool, design, index, steps):
    """Build (or verify) one split of a pool; returns its directory."""
    directory = pool.split_dir(design, index)
    if (directory / "info.json").exists():
        if not (directory / f"scaler_s{steps}.json").exists():
            _write_scalers(directory, pool.X, np.load(directory / "outer_train.npy"), np.load(directory / "stack_train.npy"),
                           steps, f"{design}_{index}")
        return directory
    metadata, y = pool.metadata, np.asarray(pool.y)
    n_classes = len(pool.class_names)
    stack_problem = None
    if design == "temporal":
        if index != 0:
            raise ValueError("The temporal design has one split.")
        partition = metadata["publisher_partition"].to_numpy()
        outer = {name: np.flatnonzero(partition == name) for name in SPLIT_NAMES}
        for name, values in outer.items():
            if len(np.unique(y[values])) != n_classes:
                raise ValueError(f"Temporal partition {name} lacks a class.")
        try:
            inner_codes = temporal_stacking(metadata, outer["train"], y, n_classes)
        except ValueError as error:
            if pool.dataset == "cc25":
                raise
            # The stacking inner split is used on CC25 only; elsewhere it may be unavailable.
            inner_codes, stack_problem = np.full(len(metadata), -1, dtype=np.int8), str(error)
        attempts, split_seed, dropped = {"outer": 0, "inner": 0}, None, 0
    else:
        split_seed = int(RANDOM_SPLITS["split_seeds"][index])
        blocks = lengths = None
        if design == "time_blocks":
            blocks, lengths = recording_blocks(metadata, RANDOM_SPLITS["block_min_hours"], RANDOM_SPLITS["block_window_multiple"])
        everything = np.arange(len(metadata))
        codes, outer_attempts = draw_assignment(design, metadata, everything, RANDOM_SPLITS["shares"], split_seed, y, n_classes,
                                                blocks, lengths, RANDOM_SPLITS["gap_seconds"], RANDOM_SPLITS["max_attempts"])
        outer = {name: np.flatnonzero(codes == code) for code, name in enumerate(SPLIT_NAMES)}
        inner_codes, inner_attempts = draw_assignment(design, metadata, outer["train"], RANDOM_SPLITS["stack_shares"],
                                                      split_seed + 1_000_003, y, n_classes, blocks, lengths,
                                                      RANDOM_SPLITS["gap_seconds"], RANDOM_SPLITS["max_attempts"])
        attempts, dropped = {"outer": outer_attempts, "inner": inner_attempts}, int((codes < 0).sum())
    inner = {name: np.flatnonzero(inner_codes == code) for code, name in enumerate(INNER_NAMES)}
    directory.mkdir(parents=True, exist_ok=True)
    for name, values in outer.items():
        save_npy(directory / f"outer_{name}.npy", values)
    for name, values in inner.items():
        save_npy(directory / f"stack_{name}.npy", values)
    dependency = metadata["dependency_id"].to_numpy()
    val_seen, test_seen = _seen_flags(dependency, outer)
    save_npy(directory / "seen_val.npy", val_seen)
    save_npy(directory / "seen_test.npy", test_seen)
    _write_scalers(directory, pool.X, outer["train"], inner["train"], steps, f"{design}_{index}")
    audit = []
    for scope, parts in [("outer", outer), ("stack", inner)]:
        for name, values in parts.items():
            counts = np.bincount(y[values], minlength=n_classes)
            audit.append({"scope": scope, "partition": name, "windows": int(len(values)),
                          **{pool.class_names[c]: int(counts[c]) for c in range(n_classes)}})
    pd.DataFrame(audit).to_csv(directory / "audit.csv", index=False)
    signature = array_digest(*[outer[n] for n in SPLIT_NAMES], *[inner[n] for n in INNER_NAMES])
    write_json(directory / "info.json", {
        "design": design, "index": int(index), "split_seed": split_seed,
        "settings": RANDOM_SPLITS if design != "temporal" else STACKING, "attempts": attempts,
        "dropped_windows": dropped, "stacking_unavailable": stack_problem,
        "sizes": {f"outer_{k}": int(len(v)) for k, v in outer.items()}
        | {f"stack_{k}": int(len(v)) for k, v in inner.items()},
        "signature": signature, "code_sha256": CODE_SHA256, "created_utc": utc_now(),
    })
    return directory


def pool_group_codes(pool):
    """Integer code of each window's group (capture, benign dependency, IP or class), cached per pool."""
    path = pool.directory / "group_codes.npy"
    if not path.exists():
        import pyarrow.parquet as pq
        column = pq.read_table(pool.directory / "meta.parquet", columns=["capture_id"],
                               read_dictionary=["capture_id"]).column(0).combine_chunks()
        save_npy(path, np.asarray(column.indices).astype(np.int32))
    return np.load(path)


class PlainSource:
    """The first `steps` steps of the pool's own windows."""

    def __init__(self, pool, steps, scaler):
        self.X, self.steps, self.features = pool.X, steps, pool.X.shape[-1]
        self.mean, self.scale = list(scaler["mean"]), list(scaler["scale"])

    def gather(self, rows):
        return np.asarray(self.X[rows][:, :self.steps], dtype=np.float32)


class AnchoredSource:
    """Windows of `steps` steps ending at each anchor's last step (fixed-anchor context).

    The anchors are the pool's base windows. Inputs come from the anchor's own dependency (or IP)
    series within its publisher partition; missing history is left-padded. Padded steps take the
    scaler mean (0 after standardisation) and a final 0/1 "padded" feature marks them.
    """

    def __init__(self, pool, steps, scaler, row_owner=None, strict=False):
        store = anchor_store_dir(pool)
        self.series = np.load(store / "series.npy", mmap_mode="r")
        self.end_row, self.start_row = np.load(store / "end_row.npy"), np.load(store / "start_row.npy")
        self.steps, self.features = int(steps), self.series.shape[-1] + 1
        self.base_mean = np.asarray(scaler["mean"], dtype=np.float32)
        self.mean, self.scale = list(scaler["mean"]) + [0.0], list(scaler["scale"]) + [1.0]
        self.row_owner = row_owner  # Series row -> outer partition of the base window holding it (-1: none).
        self.strict = bool(strict)  # Strict: flows of no base window are missing history too (Oct 30 audit).

    def gather(self, rows):
        offsets = np.arange(-self.steps + 1, 1)
        positions = self.end_row[rows][:, None] + offsets[None, :]
        padded = positions < self.start_row[rows][:, None]
        if self.row_owner is not None:
            # Isolated context: flows of base windows in another partition are treated as missing history.
            # (Without this, random-window and time-block contexts above 30 steps reach into flows of
            # training windows from validation/test anchors, and the reverse; temporal contexts never do.)
            own = self.row_owner[self.end_row[rows]][:, None]
            other = self.row_owner[np.maximum(positions, 0)]
            # Strict also drops flows of no base window: otherwise one such flow can sit in the context of a
            # training window and of a validation/test window alike (44-61% of series rows are in no window).
            padded |= (other != own) if self.strict else ((other >= 0) & (other != own))
        values = np.asarray(self.series[np.maximum(positions, 0).ravel()], dtype=np.float32)
        values = values.reshape(len(rows), self.steps, -1)
        values[padded] = self.base_mean
        return np.concatenate([values, padded[..., None].astype(np.float32)], axis=2)


def anchor_store_dir(pool):
    return pool.directory / "anchors"


class SplitData:
    """Arrays of one (dataset, context, design, split) for a fit: indices, scalers, groups.

    With `anchored`, the base (30-step) pool, its splits and scalers serve every context.
    """

    def __init__(self, dataset, context, design, index, anchored=False, isolated=False):
        self.anchored, self.isolated, self.strict = bool(anchored), bool(isolated), isolated == "strict"
        if self.anchored:
            self.pool, self.steps = Pool(dataset, BASE_SHAPE["context"]), int(context)
            if not (anchor_store_dir(self.pool) / "info.json").exists():
                raise FileNotFoundError(f"No anchor store for {dataset}; run prepare with anchors.")
        else:
            self.pool, self.steps = resolve_pool(dataset, context)
        self.directory = self.pool.split_dir(design, index)
        if not (self.directory / "info.json").exists():
            raise FileNotFoundError(f"Split not built: {self.directory}")
        self.info = read_json(self.directory / "info.json")
        self.scaler_steps = BASE_SHAPE["context"] if self.anchored else self.steps
        if not (self.directory / f"scaler_s{self.scaler_steps}.json").exists():
            raise FileNotFoundError(f"No scaler for {self.scaler_steps} steps in {self.directory}; run `prepare`.")
        self.class_names = self.pool.class_names
        self.groups = pool_group_codes(self.pool)
        self.dependency_seen = {"val": np.load(self.directory / "seen_val.npy"), "test": np.load(self.directory / "seen_test.npy")}

    def indices(self, name):
        return np.load(self.directory / f"{name}.npy")

    def scaler(self, stack=False):
        return read_json(self.directory / f"{'stack_scaler' if stack else 'scaler'}_s{self.scaler_steps}.json")

    def source(self, stack=False):
        scaler = self.scaler(stack)
        if not self.anchored:
            return PlainSource(self.pool, self.steps, scaler)
        return AnchoredSource(self.pool, self.steps, scaler, row_owner=self.row_owner() if self.isolated else None,
                              strict=self.strict)

    def row_owner(self):
        """Outer partition (0 train, 1 val, 2 test) of every anchor-store series row, cached per split."""
        path = self.directory / "row_owner.npy"
        if not path.exists():
            store = anchor_store_dir(self.pool)
            end, start = np.load(store / "end_row.npy"), np.load(store / "start_row.npy")
            owner = np.full(int(end.max()) + 1, -1, dtype=np.int8)
            for code, name in enumerate(["outer_train", "outer_val", "outer_test"]):
                anchors = self.indices(name)
                for back in range(BASE_SHAPE["context"]):
                    rows = end[anchors] - back
                    keep = rows >= start[anchors]
                    owner[rows[keep]] = code
            save_npy(path, owner)
        return np.load(path, mmap_mode="r")


# --------------------------------------------------------------------------- models
#
# Variants (inputs [batch, steps, features] -> class logits):
#   tcn              input projection -> causal TCN -> pool -> classifier
#   transformer      input projection -> positional encoding -> Transformer encoder -> pool -> classifier
#   tetcn            Transformer encoder then TCN (Wu et al. 2024)        ("TE then TCN")
#   tcnte            TCN then Transformer encoder (the reversed order)
#   tetcn_attention  tetcn with learned attention pooling instead of the mean
#   gdn              input projection -> Gated DeltaNet blocks (Yang et al. 2025) -> pool -> classifier
#   gdntetcn         GDN then Transformer encoder then TCN
#   gdntcnte         GDN then TCN then Transformer encoder
# Stage skips (ModelConfig.skips, user Nov 1): a listed later stage computes x + stage(x), x being the previous
# stage's output (on top of the residual connections inside each stage); needs equal widths across that seam.
# The parts of a hybrid may have different widths (GDN and TE share te_width); a linear bridge then joins
# them (no bridge when widths are equal, so the original models are unchanged).
# Learning-rate groups: "encoder" = Transformer part, "tcn" = TCN part. The input
# projection belongs to the first part, a bridge to the part it feeds, pooling and classifier to the last;
# "gdn" = Gated DeltaNet part (hybrids only; single models use one group, "all").

STAGES = {"tcn": ["tcn"], "transformer": ["te"], "tetcn": ["te", "tcn"], "tetcn_attention": ["te", "tcn"],
          "tcnte": ["tcn", "te"], "gdn": ["gdn"], "gdntetcn": ["gdn", "te", "tcn"], "gdntcnte": ["gdn", "tcn", "te"],
          "igdnte": ["gdn", "te"], "sigdnte": ["tcn", "gdn", "te"]}
MODEL_VARIANTS = tuple(STAGES)
# Interleaved GDN hybrids (user, Nov 25: "Let's add the iGDNTE architecture and its causal variant to the project").
# One repeat is te_layers groups of (gdn_layers / te_layers GDN layers -> 1 Transformer layer), then one attention
# residual: Kimi K3's layer order (3 recurrent layers, then 1 full-attention layer; arXiv 2607.24653, sections 2.1 and
# 2.2) with our layers. No TCN stage. Design notes: final_experiments.md, entries "Nov 25 1:20 AM" and "1:50 AM PST".
INTERLEAVED = ("igdnte", "sigdnte")
# User, Nov 27 (~2 PM PST): "Let's build out the code" for iGDNTE with a minimal TCN stem in front ("sigdnte"): after the input
# projection, one depthwise causal convolution (kernel tcn_kernel_size, one filter per channel) per dilation in
# tcn_dilations, each followed by a per-step LayerNorm, ReLU and dropout; a skip around the whole stem (x + stem(x)). The
# stem mixes no channels: the first GDN layer's projections do. Its output joins the closing attention residual's sources.
STEM_VARIANTS = ("sigdnte",)
GDN_EXPAND_V, GDN_CONV = 2, 4  # Value expansion and short-convolution length (flash-linear-attention defaults).


@dataclass(frozen=True)
class ModelConfig:
    variant: str = "tetcn"
    input_features: int = 5
    num_classes: int = 7
    te_width: int = 32
    te_layers: int = 2
    num_heads: int = 4
    feedforward_dim: int = 128
    tcn_width: int = 32
    tcn_blocks: int = 4
    tcn_kernel_size: int = 3
    tcn_dilations: tuple = ()  # Empty: 1, 2, 4, ... cycling once the receptive field covers the context.
    context: int = 30
    dropout: float = 0.10
    pool: str = "mean"  # "masked_mean": average only over real flows (the anchored inputs' last feature flags padding).
    skips: tuple = ()  # Later stages ("te", "tcn", "gdn") wrapped in a stage-level skip connection.
    # Final experiments (user, Nov 12). Any of these set -> the stacked classifier (StackedClassifier) is built;
    # all unset -> the original classifier, unchanged.
    repeats: int = 1            # The whole stage chain repeated this many times (own weights per repeat).
    gdn_layers: int = 0         # GDN layers per GDN stage; 0 = te_layers. Final hybrids: 3 per TE layer.
    attnres_every: int = 0      # An attention-residual layer after every this-many TE layers (counted over repeats).
    # User, Nov 25 (~6:15 PM PST), the interleaved models' second design: ONE attention residual after the whole stack, over
    # the projected input and every layer's output (each GDN layer and each Transformer layer, in every repeat).
    attnres_final: bool = False
    fourier_features: tuple = ()  # Input feature indices whose values also enter as sin/cos(2^k pi x) features.
    fourier_bands: int = 4
    # Causal variants (user, Nov 20): TE layers attend only to the current and earlier steps; positions=False drops
    # the TE's sinusoidal positions (NoPE: the mask, GDN and TCN supply order); per_step trains a prediction at
    # every step (each step carries its window's label) and answers for the window from the last step.
    causal: bool = False
    positions: bool = True
    per_step: bool = False

    def __post_init__(self):
        if self.pool not in ("mean", "masked_mean"):
            raise ValueError(f"Unknown pooling {self.pool!r}.")
        if self.variant not in MODEL_VARIANTS:
            raise ValueError(f"Unknown variant {self.variant!r}.")
        if self.uses_te and (self.te_width % self.num_heads or self.te_layers < 1 or self.te_width < self.num_heads):
            raise ValueError("Transformer width must be a positive multiple of the head count.")
        if self.uses_tcn and (self.tcn_width < 1 or self.tcn_blocks < 1):
            raise ValueError("TCN width and depth must be positive.")
        object.__setattr__(self, "tcn_dilations", tuple(int(d) for d in self.tcn_dilations))
        object.__setattr__(self, "skips", tuple(self.skips))
        object.__setattr__(self, "fourier_features", tuple(int(i) for i in self.fourier_features))
        if self.repeats < 1 or self.gdn_layers < 0 or self.attnres_every < 0 or self.fourier_bands < 1:
            raise ValueError("repeats, gdn_layers, attnres_every and fourier_bands must not be negative.")
        if any(not 0 <= i < self.input_features for i in self.fourier_features):
            raise ValueError("fourier_features must index input features.")
        if (self.causal or self.per_step or not self.positions) and self.pool != "mean":
            raise ValueError("Causal, per-step and no-position models are built for unpadded windows (pool='mean').")
        if self.variant in INTERLEAVED and (not self.gdn_layers or self.gdn_layers % self.te_layers
                                            or self.attnres_every not in (0, self.te_layers)):
            raise ValueError("An interleaved model needs gdn_layers as a multiple of te_layers and one attention residual per repeat.")
        if self.variant in STEM_VARIANTS and not self.attnres_final:
            raise ValueError("The stem model is built with the closing attention residual (attnres_final).")
        if self.attnres_final and (self.variant not in INTERLEAVED or self.attnres_every):
            raise ValueError("attnres_final is the interleaved models' single closing attention residual (attnres_every must be 0).")
        if self.stacked and self.variant == "tetcn_attention":
            raise ValueError("tetcn_attention has no stacked form.")
        if self.stacked and len({self.stage_width(stage) for stage in STAGES[self.variant]}) > 1:
            raise ValueError("Stacked models use one shared width.")
        stages = STAGES[self.variant]
        for stage in self.skips:
            if stage not in stages[1:]:
                raise ValueError(f"A skip needs a later stage of {self.variant}, not {stage!r}.")
            position = stages.index(stage)
            if self.stage_width(stages[position - 1]) != self.stage_width(stage):
                raise ValueError("A stage skip needs the same width on both sides.")

    def stage_width(self, stage):
        return self.tcn_width if stage == "tcn" else self.te_width

    @property
    def stacked(self):
        return bool(self.repeats > 1 or self.gdn_layers or self.attnres_every or self.fourier_features
                    or self.causal or self.per_step or not self.positions or self.variant in INTERLEAVED)

    @property
    def attnres_layers(self):
        """Attention-residual layers: one after every attnres_every-th TE layer over the whole stack."""
        if self.attnres_final:
            return 1
        if not self.attnres_every or "te" not in STAGES[self.variant]:
            return 0
        return self.repeats * self.te_layers // self.attnres_every

    @property
    def uses_te(self):
        return any(stage in ("te", "gdn") for stage in STAGES[self.variant])

    @property
    def uses_tcn(self):
        return "tcn" in STAGES[self.variant]

    def dilations(self):
        if self.tcn_dilations:
            return list(self.tcn_dilations)
        cycle, field = [], 1
        while True:  # Smallest doubling cycle whose receptive field covers the context.
            cycle.append(2 ** len(cycle))
            field += 2 * (self.tcn_kernel_size - 1) * cycle[-1]
            if field >= self.context:
                break
        return [cycle[i % len(cycle)] for i in range(self.tcn_blocks)]


def _torch():
    import torch
    from torch import nn
    from torch.nn import functional as F
    return torch, nn, F


# "" or "chunked" = chunked_gated_delta_rule; "fla" = flash-linear-attention's GPU kernel; anything else = the per-step loop.
GDN_IMPLEMENTATION = os.environ.get("TETCN_GDN", "")
GDN_CHUNK = 16  # Fastest overall on 2 CPU threads (Nov 1 benchmark: 3-5x the per-step loop at contexts 30-240).
_FLA = []


def _fla():
    """flash-linear-attention's chunk_gated_delta_rule (Triton, GPU only), or None if it is not installed."""
    if not _FLA:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
            _FLA.append(chunk_gated_delta_rule)
        except Exception:
            _FLA.append(None)
    return _FLA[0]


def chunked_gated_delta_rule(q, k, v, g, beta, chunk=GDN_CHUNK):
    """The gated delta rule in chunked (WY) form, as flash-linear-attention's naive_chunk_gated_delta_rule but
    with a triangular solve instead of its row loop: one recurrent step per chunk of `chunk` flows instead of
    one per flow. Inputs [B, T, H, K|V] and [B, T, H]; q already scaled. Zero-padded tail steps (g = beta = 0)
    leave the state unchanged and are dropped."""
    torch, _, F = _torch()
    B, T, H, K = q.shape
    V = v.shape[-1]
    pad = (-T) % chunk
    q, k, v = (F.pad(x, (0, 0, 0, 0, 0, pad)).transpose(1, 2) for x in (q, k, v))  # [B, H, T', K|V]
    g, beta = (F.pad(x, (0, 0, 0, pad)).transpose(1, 2) for x in (g, beta))      # [B, H, T']
    n = (T + pad) // chunk
    q, k, v = (x.reshape(B, H, n, chunk, x.shape[-1]) for x in (q, k, v))
    g, beta = (x.reshape(B, H, n, chunk) for x in (g, beta))
    cumulative = g.cumsum(-1)                                                   # Log decay from the chunk start.
    lower = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    decay = (cumulative[..., :, None] - cumulative[..., None, :]).masked_fill(~lower, float("-inf")).exp()
    k_beta = k * beta[..., None]
    strict = (k_beta @ k.transpose(-1, -2) * decay).masked_fill(lower.logical_not().logical_or(torch.eye(
        chunk, dtype=torch.bool, device=q.device)), 0)
    system = strict + torch.eye(chunk, dtype=q.dtype, device=q.device)
    values = torch.linalg.solve_triangular(system, v * beta[..., None], upper=False, unitriangular=True)
    # Nov 25 (user: "drop the calculation in the GDN layers whose result is not used"): `keys` only carries the state into
    # later chunks and the state after the last chunk is never read, so with one chunk (context <= GDN_CHUNK, i.e. context
    # 15) the second triangular solve and the state update are skipped. The state is zero before the first chunk, so
    # the first chunk's terms in it are left out as well. Same result as before up to rounding.
    keys = (torch.linalg.solve_triangular(system, k_beta * cumulative.exp()[..., None], upper=False, unitriangular=True)
            if n > 1 else None)
    scores = q @ k.transpose(-1, -2) * decay                                    # Causal, diagonal included.
    state, outputs = None, []
    for i in range(n):
        if state is None:
            new = values[:, :, i]
            outputs.append(scores[:, :, i] @ new)
        else:
            new = values[:, :, i] - keys[:, :, i] @ state
            outputs.append((q[:, :, i] * cumulative[:, :, i, :, None].exp()) @ state + scores[:, :, i] @ new)
        if i < n - 1:
            last = cumulative[:, :, i, -1]
            write = (k[:, :, i] * (last[..., None] - cumulative[:, :, i]).exp()[..., None]).transpose(-1, -2) @ new
            state = write if state is None else state * last.exp()[..., None, None] + write
    return torch.stack(outputs, dim=2).reshape(B, H, n * chunk, V)[:, :, :T].transpose(1, 2)


def build_model(config):
    torch, nn, F = _torch()

    def causal_mask(x):
        """Steps above the diagonal are masked (step t attends to steps <= t). Float32 path: the -inf float mask in the
        input's dtype, as before. Dec 18 (user, bf16 check): under autocast the attention runs in bfloat16 while the
        residual stream may be float32, so a float mask of either dtype can fail; a boolean mask (True = masked) is
        accepted at any dtype and gives the same attention."""
        if torch.is_autocast_enabled(x.device.type):
            return torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).triu(1)
        return nn.Transformer.generate_square_subsequent_mask(x.shape[1], device=x.device, dtype=x.dtype)

    class SinusoidalPositionalEncoding(nn.Module):
        def __init__(self, model_dim, max_sequence_length):
            super().__init__()
            positions = torch.arange(max_sequence_length, dtype=torch.float32)[:, None]
            frequencies = torch.exp(torch.arange(0, model_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / model_dim))
            angles = positions * frequencies[None, :]
            encoding = torch.zeros(max_sequence_length, model_dim)
            encoding[:, 0::2] = torch.sin(angles)
            encoding[:, 1::2] = torch.cos(angles[:, :encoding[:, 1::2].shape[1]])
            self.register_buffer("encoding", encoding[None, :, :], persistent=False)

        def forward(self, x):
            return x + self.encoding[:, :x.shape[1]].to(dtype=x.dtype)

    class CausalConv1d(nn.Conv1d):
        def __init__(self, channels, kernel_size, dilation):
            super().__init__(channels, channels, kernel_size, dilation=dilation, padding=0)
            self.left_padding = (kernel_size - 1) * dilation

        def forward(self, x):
            return super().forward(F.pad(x, (self.left_padding, 0)))

    class TimeStepLayerNorm(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.norm = nn.LayerNorm(channels)

        def forward(self, x):
            return self.norm(x.transpose(1, 2)).transpose(1, 2).contiguous()

    class CausalResidualTCNBlock(nn.Module):
        def __init__(self, channels, kernel_size, dilation, dropout):
            super().__init__()
            self.layers = nn.Sequential(
                CausalConv1d(channels, kernel_size, dilation), TimeStepLayerNorm(channels), nn.ReLU(), nn.Dropout(dropout),
                CausalConv1d(channels, kernel_size, dilation), TimeStepLayerNorm(channels), nn.ReLU(), nn.Dropout(dropout),
            )
            self.activation = nn.ReLU()

        def forward(self, x):
            return self.activation(x + self.layers(x))

    class TemporalConvNet(nn.Module):
        def __init__(self, channels, kernel_size, dilations, dropout):
            super().__init__()
            self.blocks = nn.Sequential(*[CausalResidualTCNBlock(channels, kernel_size, d, dropout) for d in dilations])
            self.receptive_field = 1 + 2 * (kernel_size - 1) * sum(dilations)

        def forward(self, x):  # [B, T, D] in and out
            return self.blocks(x.transpose(1, 2)).transpose(1, 2)

    class Encoder(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.position = SinusoidalPositionalEncoding(width, max(4096, config.context))
            layer = nn.TransformerEncoderLayer(d_model=width, nhead=config.num_heads, dim_feedforward=config.feedforward_dim,
                                               dropout=config.dropout, activation="gelu", batch_first=True, norm_first=False)
            self.encoder = nn.TransformerEncoder(layer, num_layers=config.te_layers, norm=nn.LayerNorm(width),
                                                 enable_nested_tensor=False)
            for encoder_layer in self.encoder.layers:  # Cloned layers get independent weights.
                for name, parameter in encoder_layer.named_parameters():
                    if parameter.ndim > 1:
                        nn.init.xavier_uniform_(parameter)
                    elif name.endswith("bias"):
                        nn.init.zeros_(parameter)

        def forward(self, x, padding=None):  # padding: [B, T] True where the step is padding (not attended to).
            return self.encoder(self.position(x), src_key_padding_mask=padding)

    class ShortConvolution(nn.Module):
        """Causal depthwise convolution followed by SiLU (as in flash-linear-attention)."""
        def __init__(self, channels, kernel_size):
            super().__init__()
            self.conv = nn.Conv1d(channels, channels, kernel_size, groups=channels, bias=False)
            self.left = kernel_size - 1

        def forward(self, x):  # [B, T, C]
            return F.silu(self.conv(F.pad(x.transpose(1, 2), (self.left, 0))).transpose(1, 2))

    class GatedDeltaNetLayer(nn.Module):
        """Gated DeltaNet token mixer (Yang, Kautz & Hatamizadeh, ICLR 2025), pure PyTorch recurrent form,
        following flash-linear-attention's GatedDeltaNet layer: q/k/v projections with short convolutions,
        L2-normalised q and k, beta = sigmoid(b), gate g = -exp(A_log) * softplus(a + dt_bias), state update
        S_t = exp(g_t) S_{t-1} + beta_t (v_t - exp(g_t) S_{t-1} k_t) k_t^T, output S_t q_t / sqrt(d_k), then a
        gated RMSNorm per head and an output projection. Padding steps (real = 0) neither write nor decay."""
        def __init__(self, width, heads):
            super().__init__()
            self.heads, self.k_dim = heads, width // heads
            self.v_dim = self.k_dim * GDN_EXPAND_V
            key, value = width, width * GDN_EXPAND_V
            self.q_proj, self.k_proj = nn.Linear(width, key, bias=False), nn.Linear(width, key, bias=False)
            self.v_proj, self.g_proj = nn.Linear(width, value, bias=False), nn.Linear(width, value, bias=False)
            self.a_proj, self.b_proj = nn.Linear(width, heads, bias=False), nn.Linear(width, heads, bias=False)
            self.q_conv, self.k_conv = ShortConvolution(key, GDN_CONV), ShortConvolution(key, GDN_CONV)
            self.v_conv = ShortConvolution(value, GDN_CONV)
            self.A_log = nn.Parameter(torch.log(torch.empty(heads).uniform_(0, 16)))
            dt = torch.exp(torch.rand(heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # Inverse softplus.
            self.o_norm_weight = nn.Parameter(torch.ones(self.v_dim))
            self.o_proj = nn.Linear(value, width, bias=False)

        def forward(self, x, real=None):  # x [B, T, D]; real [B, T, 1] (1 = real flow) or None
            if torch.is_autocast_enabled(x.device.type):  # Dec 18 (bf16 check): only under autocast; float32 otherwise.
                return self._forward_mixed(x, real)
            B, T, _ = x.shape
            H, K, V = self.heads, self.k_dim, self.v_dim
            q = F.normalize(self.q_conv(self.q_proj(x)).view(B, T, H, K), dim=-1) * K ** -0.5
            k = F.normalize(self.k_conv(self.k_proj(x)).view(B, T, H, K), dim=-1)
            v = self.v_conv(self.v_proj(x)).view(B, T, H, V)
            beta = torch.sigmoid(self.b_proj(x))                                         # [B, T, H]
            g = -self.A_log.exp() * F.softplus(self.a_proj(x) + self.dt_bias)            # [B, T, H], <= 0
            if real is not None:
                beta, g = beta * real, g * real
            o = gated_delta_rule(q, k, v, g, beta)                                       # [B, T, H, V]
            o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * self.o_norm_weight
            o = o * F.silu(self.g_proj(x).view(B, T, H, V))
            return self.o_proj(o.reshape(B, T, H * V))

        def _forward_mixed(self, x, real=None):
            """Dec 18 (user, bf16 check): the same layer under autocast. Projections and convolutions run in the
            autocast dtype; the delta-rule recurrence (decays, triangular solves, normalised keys, state) runs in
            float32 with autocast switched off, since bfloat16 has no triangular solve and its 8-bit mantissa is
            too coarse for the cumulative decays. Same arithmetic as the float32 path, up to the projections."""
            B, T, _ = x.shape
            H, K, V = self.heads, self.k_dim, self.v_dim
            q = self.q_conv(self.q_proj(x)).float()
            k = self.k_conv(self.k_proj(x)).float()
            v = self.v_conv(self.v_proj(x)).float()
            b, a = self.b_proj(x).float(), self.a_proj(x).float()
            with torch.autocast(device_type=x.device.type, enabled=False):
                q = F.normalize(q.view(B, T, H, K), dim=-1) * K ** -0.5
                k = F.normalize(k.view(B, T, H, K), dim=-1)
                beta = torch.sigmoid(b)                                                  # [B, T, H]
                g = -self.A_log.exp() * F.softplus(a + self.dt_bias)                     # [B, T, H], <= 0
                if real is not None:
                    beta, g = beta * real.float(), g * real.float()
                o = gated_delta_rule(q, k, v.view(B, T, H, V), g, beta)                  # [B, T, H, V], float32
                o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * self.o_norm_weight
            o = o * F.silu(self.g_proj(x).view(B, T, H, V))
            return self.o_proj(o.reshape(B, T, H * V))

    class GatedDeltaNetEncoder(nn.Module):
        """Pre-norm blocks: x + GDN(LN(x)), x + FFN(LN(x)) (FFN as in the Transformer encoder), final LN."""
        def __init__(self, width, layers=None):
            super().__init__()
            layers = config.te_layers if layers is None else layers
            self.mixers = nn.ModuleList(GatedDeltaNetLayer(width, config.num_heads) for _ in range(layers))
            self.mixer_norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
            self.ffns = nn.ModuleList(nn.Sequential(nn.Linear(width, config.feedforward_dim), nn.GELU(), nn.Dropout(config.dropout),
                                                    nn.Linear(config.feedforward_dim, width)) for _ in range(layers))
            self.ffn_norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
            self.dropout = nn.Dropout(config.dropout)
            self.norm = nn.LayerNorm(width)

        def forward(self, x, real=None):
            for mixer, mixer_norm, ffn, ffn_norm in zip(self.mixers, self.mixer_norms, self.ffns, self.ffn_norms):
                x = x + self.dropout(mixer(mixer_norm(x), real))
                x = x + self.dropout(ffn(ffn_norm(x)))
            return self.norm(x)

    def gated_delta_rule(q, k, v, g, beta):
        """o_t = S_t q_t with S_t = exp(g_t) S_{t-1} + beta_t (v_t - exp(g_t) S_{t-1} k_t) k_t^T (q already scaled).
        The chunked form (chunked_gated_delta_rule) unless GDN_IMPLEMENTATION says "fla" or "recurrent"."""
        implementation = GDN_IMPLEMENTATION or "chunked"
        if implementation == "fla":
            o, _ = _fla()(q, k, v, g, beta, scale=1.0)
            return o
        if implementation == "chunked":
            return chunked_gated_delta_rule(q, k, v, g, beta)
        state = q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3])
        decay, outputs = g.exp(), []
        for t in range(q.shape[1]):
            state = state * decay[:, t, :, None, None]
            update = (v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], state)) * beta[:, t, :, None]
            state = state + k[:, t, :, :, None] * update[:, :, None, :]
            outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], state))
        return torch.stack(outputs, dim=1)

    class AttentionTimePooling(nn.Module):
        def __init__(self, width):
            super().__init__()
            hidden = max(1, width // 2)
            self.score = nn.Sequential(nn.Linear(width, hidden), nn.Tanh(), nn.Linear(hidden, 1))

        def forward(self, x):
            weights = torch.softmax(self.score(x).squeeze(-1), dim=1)
            return (x * weights.unsqueeze(-1)).sum(dim=1)

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = config
            variant = config.variant
            order = STAGES[variant]
            widths = {"te": config.te_width, "tcn": config.tcn_width, "gdn": config.te_width}
            self.order = order
            self.input_projection = nn.Linear(config.input_features, widths[order[0]])
            self.transformer = Encoder(config.te_width) if "te" in order else None
            self.gdn = GatedDeltaNetEncoder(config.te_width) if "gdn" in order else None
            self.tcn = TemporalConvNet(config.tcn_width, config.tcn_kernel_size, config.dilations(), config.dropout) if "tcn" in order else None
            self.bridge = (nn.Linear(widths[order[0]], widths[order[1]])
                           if len(order) >= 2 and widths[order[0]] != widths[order[1]] else None)
            self.bridge2 = (nn.Linear(widths[order[1]], widths[order[2]])
                            if len(order) == 3 and widths[order[1]] != widths[order[2]] else None)
            out = widths[order[-1]]
            self.pool = AttentionTimePooling(out) if variant == "tetcn_attention" else None
            self.classifier = nn.Linear(out, config.num_classes)

        def pooled(self, x):
            """The pooled representation [B, width] that feeds the classifier."""
            real = 1.0 - x[..., -1:] if config.pool == "masked_mean" else None  # Padding flag of anchored inputs.
            for position, part in enumerate(self.order):
                if position == 0:
                    x = self.input_projection(x)
                elif position == 1 and self.bridge is not None:
                    x = self.bridge(x)
                elif position == 2 and self.bridge2 is not None:
                    x = self.bridge2(x)
                if part == "te":
                    y = self.transformer(x, padding=(real[..., 0] < 0.5) if real is not None else None)
                elif part == "gdn":
                    y = self.gdn(x, real)
                else:
                    y = self.tcn(x)
                x = x + y if part in config.skips else y
            if real is not None:
                pooled = (x * real).sum(dim=1) / real.sum(dim=1).clamp(min=1.0)
            else:
                pooled = x.mean(dim=1) if self.pool is None else self.pool(x)
            return pooled

        def forward(self, x):
            return self.classifier(self.pooled(x))

        def lr_group_of(self, name):
            first = self.order[0]
            second = self.order[-1]
            label = {"te": "encoder", "tcn": "tcn", "gdn": "gdn"}
            if name.startswith("input_projection."):
                return label[first]
            if name.startswith("transformer."):
                return "encoder"
            if name.startswith("tcn."):
                return "tcn"
            if name.startswith("gdn."):
                return "gdn"
            if name.startswith("bridge2."):
                return label[self.order[2]]
            if name.startswith("bridge."):
                return label[self.order[1]]
            if name.startswith(("pool.", "classifier.")):
                return label[second]
            raise ValueError(f"Parameter without a learning-rate group: {name}")

    class LayerwiseEncoder(nn.Module):
        """The Transformer stage of Encoder (same layers, initialisation and final norm) run layer by layer, so
        an attention-residual layer can follow any of its layers."""
        def __init__(self, width):
            super().__init__()
            self.position = SinusoidalPositionalEncoding(width, max(4096, config.context)) if config.positions else None
            self.layers = nn.ModuleList(
                nn.TransformerEncoderLayer(d_model=width, nhead=config.num_heads, dim_feedforward=config.feedforward_dim,
                                           dropout=config.dropout, activation="gelu", batch_first=True, norm_first=False)
                for _ in range(config.te_layers))
            self.norm = nn.LayerNorm(width)
            for name, parameter in self.layers.named_parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
                elif name.endswith("bias"):
                    nn.init.zeros_(parameter)

        def forward(self, x, padding=None, after_layer=None):
            if self.position is not None:
                x = self.position(x)
            mask = None
            if config.causal:  # -inf above the diagonal: step t attends to steps <= t only.
                mask = causal_mask(x)
            for layer in self.layers:
                x = layer(x, src_mask=mask, src_key_padding_mask=padding, is_causal=mask is not None)
                if after_layer is not None:
                    x = after_layer(x)
            return self.norm(x)

    class InterleavedAttention(LayerwiseEncoder):
        """The Transformer layers of one interleaved repeat, run one at a time between its GDN groups: the same layers
        and initialisation as LayerwiseEncoder; positions (when on) are added on entry to each layer; `norm` closes
        the repeat after the attention residual."""
        def layer(self, index, x, padding=None):
            if self.position is not None:
                x = self.position(x)
            mask = None
            if config.causal:
                mask = causal_mask(x)
            return self.layers[index](x, src_mask=mask, src_key_padding_mask=padding, is_causal=mask is not None)

    class AttentionResidual(nn.Module):
        """Block attention residual (Kimi Team, "Attention Residuals", arXiv 2603.15031, Fig. 2 block_attn_res):
        h = sum_n softmax_n(w . RMSNorm(b_n)) b_n over the sources b_0..b_N, per sample and step, with one
        learned pseudo-query w (zero at the start: uniform weights) and one RMSNorm on the keys.
        Adaptation (user, Nov 12: "after every 3 Transformer layers add an attention residual layer"): the
        sources are b_0 = the projected input and the hidden state after each completed group of
        attnres_every TE layers (the current one last); the paper's sources are sums of layer outputs in a
        pure pre-norm residual stream, which these post-norm TE / TCN / GDN chains do not have."""
        def __init__(self, width):
            super().__init__()
            self.query = nn.Parameter(torch.zeros(width))
            self.key_weight = nn.Parameter(torch.ones(width))

        def forward(self, sources):
            if torch.is_autocast_enabled(sources[0].device.type):  # Dec 18 (bf16 check): one dtype for the stack (float32).
                sources = [source.float() for source in sources]
            values = torch.stack(sources)                                                  # [N+1, B, T, D]
            keys = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + 1e-6) * self.key_weight
            weights = torch.einsum("d,nbtd->nbt", self.query, keys).softmax(0)
            return torch.einsum("nbt,nbtd->btd", weights, values)

    class StackedClassifier(nn.Module):
        """Final-experiment form: the stage chain repeated config.repeats times at one shared width (no
        bridges), gdn_layers GDN layers per GDN stage, attention residuals after every attnres_every-th TE
        layer, and optional Fourier features of chosen inputs. Stage skips apply inside every repeat."""
        def __init__(self):
            super().__init__()
            self.config = config
            self.order = STAGES[config.variant]
            width = config.stage_width(self.order[0])
            extra = 2 * config.fourier_bands * len(config.fourier_features)
            if extra:
                self.register_buffer("fourier_index", torch.tensor(config.fourier_features), persistent=False)
                self.register_buffer("fourier_scale", math.pi * 2.0 ** torch.arange(config.fourier_bands), persistent=False)
            self.input_projection = nn.Linear(config.input_features + extra, width)
            make = {"te": lambda: LayerwiseEncoder(width),
                    "gdn": lambda: GatedDeltaNetEncoder(width, config.gdn_layers or config.te_layers),
                    "tcn": lambda: TemporalConvNet(width, config.tcn_kernel_size, config.dilations(), config.dropout)}
            self.interleaved = config.variant in INTERLEAVED
            if self.interleaved:  # Per repeat: te_layers GDN groups (each closed by its LayerNorm) and as many Transformer layers.
                per_group = config.gdn_layers // config.te_layers
                self.units = nn.ModuleList(nn.ModuleDict({
                    "gdn": nn.ModuleList(GatedDeltaNetEncoder(width, per_group) for _ in range(config.te_layers)),
                    "te": InterleavedAttention(width)}) for _ in range(config.repeats))
            else:
                self.units = nn.ModuleList(nn.ModuleDict({stage: make[stage]() for stage in self.order})
                                           for _ in range(config.repeats))
            self.attnres = nn.ModuleList(AttentionResidual(width) for _ in range(config.attnres_layers))
            self.classifier = nn.Linear(width, config.num_classes)
            self.stem = None
            if config.variant in STEM_VARIANTS:
                self.stem = nn.ModuleList(nn.ModuleDict({
                    "conv": nn.Conv1d(width, width, config.tcn_kernel_size, dilation=r, groups=width),
                    "norm": TimeStepLayerNorm(width)}) for r in config.dilations())
                self.stem_dilations = list(config.dilations())
                self.stem_dropout = nn.Dropout(config.dropout)

        def pooled(self, x):
            """The pooled representation [B, width] that feeds the classifier (per-step models: the last step)."""
            hidden, real = self.hidden(x)
            if config.per_step:
                return hidden[:, -1]
            if real is not None:
                return (hidden * real).sum(dim=1) / real.sum(dim=1).clamp(min=1.0)
            return hidden.mean(dim=1)

        def step_logits(self, x):
            """Logits at every step [B, T, classes] (per-step training)."""
            return self.classifier(self.hidden(x)[0])

        def hidden(self, x):
            """Hidden states [B, T, width] after the last stage, and the real-step mask (None unless masked_mean)."""
            real = 1.0 - x[..., -1:] if config.pool == "masked_mean" else None
            padding = (real[..., 0] < 0.5) if real is not None else None
            if config.fourier_features:
                angles = x[..., self.fourier_index, None] * self.fourier_scale.to(x.dtype)  # [B, T, n, bands]
                x = torch.cat([x, angles.sin().flatten(-2), angles.cos().flatten(-2)], dim=-1)
            x = self.input_projection(x)
            projected, stem_out = x, None
            if self.stem is not None:  # Depthwise dilated causal stem with a skip around it (STEM_VARIANTS).
                y = x.transpose(1, 2)  # [B, D, T]
                for layer, r in zip(self.stem, self.stem_dilations):
                    y = F.pad(y, ((config.tcn_kernel_size - 1) * r, 0))
                    y = self.stem_dropout(torch.relu(layer["norm"](layer["conv"](y))))
                x = x + y.transpose(1, 2)
                stem_out = x
            if self.interleaved:
                # x = h + TE(h) after each GDN group (the skip of the GDN hybrids, here around each Transformer layer when
                # "te" is in skips); the attention residual mixes the projected input, the state after the last
                # Transformer layer of each earlier repeat and the states after this repeat's Transformer layers.
                embedding, ends = projected, []
                if config.attnres_final:
                    # Second design (user, Nov 25 ~6:15 PM PST): per repeat GDN group(s) -> Transformer layer (x = h + TE(h)
                    # with the skip), the repeat closed by its LayerNorm; after the last repeat ONE attention residual mixes
                    # the projected input and every layer's output: each GDN group's (h) and each repeat's closed state.
                    sources = [embedding] if stem_out is None else [embedding, stem_out]  # Stem model: + the stem's output.
                    for unit in self.units:
                        for group, mixers in enumerate(unit["gdn"]):
                            h = mixers(x, real)
                            y = unit["te"].layer(group, h, padding)
                            x = h + y if "te" in config.skips else y
                            sources.append(h)
                        x = unit["te"].norm(x)
                        sources.append(x)
                    return self.attnres[0](sources), real
                for index, unit in enumerate(self.units):
                    states = []
                    for group, mixers in enumerate(unit["gdn"]):
                        h = mixers(x, real)
                        y = unit["te"].layer(group, h, padding)
                        x = h + y if "te" in config.skips else y
                        states.append(x)
                    if config.attnres_every:
                        x = self.attnres[index]([embedding] + ends + states)
                    ends.append(states[-1])
                    x = unit["te"].norm(x)
                return x, real
            history, seen = [x], [0]

            def after_layer(h):
                seen[0] += 1
                if not config.attnres_every or seen[0] % config.attnres_every:
                    return h
                mixed = self.attnres[seen[0] // config.attnres_every - 1](history + [h])
                history.append(h)
                return mixed

            for unit in self.units:
                for position, stage in enumerate(self.order):
                    if stage == "te":
                        y = unit[stage](x, padding=padding, after_layer=after_layer)
                    elif stage == "gdn":
                        y = unit[stage](x, real)
                    else:
                        y = unit[stage](x)
                    x = x + y if position and stage in config.skips else y
            return x, real

        def forward(self, x):
            return self.classifier(self.pooled(x))

        def lr_group_of(self, name):
            label = {"te": "encoder", "tcn": "tcn", "gdn": "gdn"}
            if name.startswith("input_projection."):
                return label[self.order[0]]
            if name.startswith("units."):
                return label[name.split(".")[2]]
            if name.startswith(("stem.", "stem_dropout.")):
                return "tcn"
            if name.startswith("attnres."):
                return "encoder"
            if name.startswith("classifier."):
                return label[self.order[-1]]
            raise ValueError(f"Parameter without a learning-rate group: {name}")

    return StackedClassifier() if config.stacked else Classifier()


def count_parameters(config):
    return sum(p.numel() for p in build_model(config).parameters() if p.requires_grad)


def parameter_count_formula(config):
    """Closed-form parameter count (matches count_parameters; used to solve widths quickly)."""
    F_in, C, k = config.input_features, config.num_classes, config.tcn_kernel_size
    order = STAGES[config.variant]
    widths = {"te": config.te_width, "tcn": config.tcn_width, "gdn": config.te_width}
    first, out = widths[order[0]], widths[order[-1]]
    d, w, f, h, e = config.te_width, config.tcn_width, config.feedforward_dim, config.num_heads, GDN_EXPAND_V
    # One sum for both forms: an original model has 1 repeat, te_layers GDN layers and no Fourier inputs, attention
    # residuals or stem; a stacked model has one shared width, so no bridges, and no attention pooling.
    unit = stem = 0
    if "gdn" in order:
        mixer = 2 * d * d + 2 * e * d * d + 2 * d * h + 2 * h + (2 * d + e * d) * GDN_CONV + e * (d // h) + e * d * d
        # One closing LayerNorm per GDN stage; an interleaved repeat has te_layers GDN groups, each with its own.
        closing = config.te_layers if config.variant in INTERLEAVED else 1
        unit += (config.gdn_layers or config.te_layers) * (mixer + 4 * d + 2 * d * f + f + d) + closing * 2 * d
    if "te" in order:
        unit += config.te_layers * (4 * d * d + 4 * d + 2 * d * f + f + d + 4 * d) + 2 * d
    if config.variant in STEM_VARIANTS:  # Depthwise: k weights + 1 bias per channel and dilation, then a LayerNorm.
        stem = len(config.dilations()) * (k * first + first + 2 * first)
    elif "tcn" in order:
        unit += config.tcn_blocks * (2 * (w * w * k + w) + 4 * w)
    inputs = F_in + 2 * config.fourier_bands * len(config.fourier_features)
    total = inputs * first + first + stem + config.repeats * unit + 2 * first * config.attnres_layers
    for before, after in zip(order, order[1:]):  # Bridges.
        if widths[before] != widths[after]:
            total += widths[before] * widths[after] + widths[after]
    if config.variant == "tetcn_attention":
        h = max(1, out // 2)
        total += out * h + h + h + 1
    return total + out * C + C


def lr_parameter_groups(model, learning_rates):
    named = list(model.named_parameters())
    if set(learning_rates) == {"all"}:
        return [{"params": [p for _, p in named], "lr": float(learning_rates["all"]), "group": "all"}]
    groups = {}
    for name, parameter in named:
        groups.setdefault(model.lr_group_of(name), []).append(parameter)
    if set(groups) != set(learning_rates):
        raise ValueError(f"Learning rates {sorted(learning_rates)} do not match parameter groups {sorted(groups)}.")
    return [{"params": params, "lr": float(learning_rates[g]), "group": g} for g, params in groups.items()]


# --------------------------------------------------------------------------- training and evaluation

SUBSETS = {
    # subset: (train indices, early-stopping indices, scaler, evaluation partitions)
    "outer": ("outer_train", "outer_val", False, {"val": "outer_val", "test": "outer_test"}),
    "stack": ("stack_train", "stack_val", True, {"meta": "stack_meta", "val": "outer_val", "test": "outer_test"}),
}
EPOCH_VAL_MAX = 500_000      # Epoch selection on a fixed class-stratified subsample above this size.
GPU_RESIDENT_BYTES = 1024 ** 3  # Per feed; eight worker processes share each 46 GB GPU.
EVAL_MAX = 4_500_000         # First stage of the final-evaluation sample: class-stratified, fixed seed (TLS/QUIC).
# User, Nov 25 ("1M each"): final evaluations use at most 1M windows, to shorten TLS/QUIC fits (on 4.5M the final
# evaluation was 35-52% of a CPU fit and 13-22% of a GPU fit). The 1M are drawn class by class, with a fixed seed, from
# WITHIN the EVAL_MAX sample that fits used until then, so a fit evaluated on the 4.5M can be re-scored on exactly the
# same 1M windows from its saved predictions (slurm/rescore_eval.py). Partitions of at most 1M windows are unchanged.
EVAL_KEEP = 1_000_000
PROBABILITY_SAVE_LIMIT = 50_000_000  # Save per-window probabilities when windows x classes is below this.


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class Feeder:
    """Normalised batches of one partition, resident on the device when small enough.

    `source` is a WindowSource (plain pool windows, or anchored windows built from a series store).
    """

    def __init__(self, source, indices, device):
        import torch
        self.torch, self.device, self.source = torch, device, source
        self.indices = np.asarray(indices)
        self.mean = torch.tensor(source.mean, dtype=torch.float32, device=device)
        self.scale = torch.tensor(source.scale, dtype=torch.float32, device=device)
        self.resident = None
        if len(self.indices) * source.steps * source.features * 4 <= GPU_RESIDENT_BYTES:
            try:
                self.resident = self._normalise(self._gather(self.indices)).contiguous()
            except torch.cuda.OutOfMemoryError:  # A shared GPU: serve batches from host memory instead.
                torch.cuda.empty_cache()

    def _gather(self, rows):
        order = np.argsort(rows)
        block = np.empty((len(rows), self.source.steps, self.source.features), dtype=np.float32)
        block[order] = self.source.gather(rows[order])
        return block

    def _normalise(self, block):
        return (self.torch.from_numpy(block).to(self.device, non_blocking=True) - self.mean) / self.scale

    def __len__(self):
        return len(self.indices)

    def batch(self, positions):
        """Rows at local positions (into this partition)."""
        if self.resident is not None:
            return self.resident[self.torch.as_tensor(positions, device=self.device)]
        return self._normalise(self._gather(self.indices[np.asarray(positions)]))


class BalancedSampler:
    """Equal class mass, then equal group mass, then equal window mass, with replacement.

    Up to 2**24 windows this is exactly torch's WeightedRandomSampler (same generator
    stream, so CC25 fits sample the windows main_full.ipynb sampled); above that the
    same distribution is drawn hierarchically with NumPy.
    """

    def __init__(self, labels, groups, seed):
        import torch
        self.labels, self.groups = np.asarray(labels), np.asarray(groups)
        self.exact = len(self.labels) <= 2 ** 24
        if self.exact:
            self.weights = torch.as_tensor(capture_balanced_weights(self.groups, self.labels), dtype=torch.double)
            self.generator = torch.Generator().manual_seed(int(seed))
        else:
            self.rng = np.random.default_rng(int(seed))
            frame = pd.DataFrame({"label": self.labels, "group": pd.Categorical(self.groups).codes, "row": np.arange(len(self.labels))})
            frame = frame.sort_values(["label", "group"], kind="stable")
            self.rows = frame["row"].to_numpy()
            key = frame["label"].to_numpy().astype(np.int64) * (2 ** 32) + frame["group"].to_numpy()
            starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
            self.group_start = starts
            self.group_size = np.diff(np.r_[starts, len(key)])
            group_label = frame["label"].to_numpy()[starts]
            self.class_ids = np.unique(group_label)
            self.class_first = np.searchsorted(group_label, self.class_ids)
            self.class_groups = np.diff(np.r_[self.class_first, len(group_label)])

    def draw(self, count):
        import torch
        if self.exact:
            return torch.multinomial(self.weights, count, True, generator=self.generator).numpy()
        cls = self.rng.integers(0, len(self.class_ids), size=count)
        group = self.class_first[cls] + (self.rng.random(count) * self.class_groups[cls]).astype(np.int64)
        within = (self.rng.random(count) * self.group_size[group]).astype(np.int64)
        return self.rows[self.group_start[group] + within]


def stratified_subsample(labels, limit, seed=0):
    labels = np.asarray(labels)
    if len(labels) <= limit:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    chosen = []
    classes, counts = np.unique(labels, return_counts=True)
    quota = np.maximum(1, np.floor(counts / len(labels) * limit).astype(int))
    for label, take in zip(classes, quota):
        members = np.flatnonzero(labels == label)
        chosen.append(rng.choice(members, size=min(take, len(members)), replace=False))
    return np.sort(np.concatenate(chosen))


def final_evaluation_sample(labels):
    """The windows of a partition (given its labels) that the final evaluation uses: (their sorted positions in the
    partition, or None when the whole partition is used; their positions within the first-stage EVAL_MAX sample, or
    None when there is no second stage)."""
    labels = np.asarray(labels)
    first = stratified_subsample(labels, EVAL_MAX) if len(labels) > EVAL_MAX else None
    base = labels if first is None else labels[first]
    if len(base) <= EVAL_KEEP:
        return first, None
    inner = stratified_subsample(base, EVAL_KEEP, seed=1)
    return (inner if first is None else first[inner]), inner


def predict_probabilities(model, feeder):
    torch = feeder.torch
    windows = 2048 if feeder.device.type == "cuda" else 8192  # Small peaks on a shared GPU.
    if os.environ.get("TETCN_CPU_10M"):
        windows = 512  # Dec 20: a 16 GB CPU job; at context 30 a hybrid's validation peaked at 22 GB with 8192 and 11.8 GB with 512.
    batch_size = max(256, windows * 30 // max(feeder.source.steps, 1))
    positions = np.arange(len(feeder))
    model.eval()
    outputs = []
    with torch.inference_mode():
        start = 0
        while start < len(positions):
            try:
                logits = model(feeder.batch(positions[start:start + batch_size]))
            except torch.cuda.OutOfMemoryError:  # A shared GPU: halve the batch and retry.
                if batch_size <= 32:
                    raise
                torch.cuda.empty_cache()
                batch_size //= 2
                continue
            outputs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
            start += len(logits)
    return np.concatenate(outputs) if outputs else np.zeros((0, model.config.num_classes), dtype=np.float32)


STEP_WEIGHTS = ("uniform", "linear", "sigmoid", "mix", "softsign")
STEP_CURVE_MAX = 200_000  # Windows (class-stratified) on which per-step F1 curves are computed.


def step_weight_matrix(inputs, scheme, pad_value):
    """Per-step loss weights [B, T] of a per-step model, each row summing to 1 (user, Nov 20, step-weighting study).
    u = min(t, L) / L with L the real steps (a step equal to the scaler's image of raw zeros is padding; TLS/QUIC
    flows are zero-padded at the end, CC25 windows at contexts 15/30 hold none), so a ramp runs over the flow's own
    packets and holds at its end value on the padding after the flow ended. uniform: 1; linear: u;
    sigmoid: sigmoid(10 (u - 0.5)); mix: half the mean over steps plus half the last step. softsign (user, Nov 20: the
    causal models' weighting): softsign on [-1, 1] with its height normalised to [0, 1]: x = 2u - 1,
    w = x / (1 + |x|) + 1/2 (0 at u = 0, 1/2 at u = 1/2, 1 at u = 1)."""
    import torch
    B, T, _ = inputs.shape
    padded = (inputs - pad_value).abs().amax(-1) < 1e-4
    real = (~padded).sum(1).clamp(min=1).to(inputs.dtype)
    t = torch.arange(1, T + 1, device=inputs.device, dtype=inputs.dtype)
    u = torch.minimum(t[None, :], real[:, None]) / real[:, None]
    if scheme == "uniform":
        w = torch.ones_like(u)
    elif scheme == "linear":
        w = u
    elif scheme == "sigmoid":
        w = torch.sigmoid(10 * (u - 0.5))
    elif scheme == "softsign":
        x = 2 * u - 1
        w = x / (1 + x.abs()) + 0.5
    elif scheme == "mix":
        w = torch.full_like(u, 0.5 / T)
        w[:, -1] += 0.5
    else:
        raise ValueError(f"Unknown step weighting {scheme!r}.")
    return w / w.sum(1, keepdim=True)


def per_step_f1(model, feeder, labels, groups, n_classes, batch_size=4096):
    """Capture-balanced macro F1 of a per-step model's prediction at every step (the window prefix of t steps)."""
    import torch
    from sklearn.metrics import f1_score
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(feeder), batch_size):
            logits = model.step_logits(feeder.batch(np.arange(start, min(start + batch_size, len(feeder)))))
            predictions.append(logits.argmax(-1).to(torch.int32).cpu().numpy())
    predicted = np.concatenate(predictions)
    weights = evaluation_capture_balanced_weights(groups, labels)
    return [float(f1_score(labels, predicted[:, t], labels=np.arange(n_classes), average="macro", sample_weight=weights,
                           zero_division=0)) for t in range(predicted.shape[1])]


def selection_metrics(y_true, probabilities, groups, n_classes):
    from sklearn.metrics import accuracy_score, f1_score
    y_pred = probabilities.argmax(axis=1)
    weights = evaluation_capture_balanced_weights(groups, y_true)
    eps = 1e-12
    loss = float(-np.log(np.maximum(probabilities[np.arange(len(y_true)), y_true], eps)).mean())
    labels = np.arange(n_classes)
    return {
        "loss": loss, "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "capture_balanced_accuracy": float(accuracy_score(y_true, y_pred, sample_weight=weights)),
        "capture_balanced_macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                                    sample_weight=weights, zero_division=0)),
    }


def detection_balanced_weights(groups, labels, benign_id):
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups).astype(str)
    weights = np.zeros(len(labels), dtype=np.float64)
    benign = labels == benign_id
    if benign.any():
        sizes = pd.Series(groups[benign]).map(pd.Series(groups[benign]).value_counts()).to_numpy(dtype=np.float64)
        weights[benign] = 0.5 / (len(set(groups[benign])) * sizes)
    if (~benign).any():
        frame = pd.DataFrame({"label": labels[~benign], "group": groups[~benign]})
        window_counts = frame.groupby(["label", "group"])["label"].transform("size").to_numpy(dtype=np.float64)
        groups_per_label = frame.groupby("label")["group"].transform("nunique").to_numpy(dtype=np.float64)
        weights[~benign] = 0.5 / (frame["label"].nunique() * groups_per_label * window_counts)
    return weights * len(labels) / weights.sum()


def detection_metrics(y_true, probabilities, groups, benign_id, seen=None):
    from sklearn.metrics import average_precision_score, roc_auc_score
    truth = y_true != benign_id
    score = 1.0 - probabilities[:, benign_id]
    predicted_class = probabilities.argmax(axis=1)
    predicted = predicted_class != benign_id
    result = {}
    for prefix, weights in [("window", np.ones(len(truth))), ("balanced", detection_balanced_weights(groups, y_true, benign_id))]:
        tp, fn = weights[truth & predicted].sum(), weights[truth & ~predicted].sum()
        fp, tn = weights[~truth & predicted].sum(), weights[~truth & ~predicted].sum()
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        result.update({
            f"{prefix}_precision": float(precision), f"{prefix}_recall": float(recall),
            f"{prefix}_f1": float(2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0,
            f"{prefix}_false_positive_rate": float(fp / (fp + tn)) if fp + tn > 0 else None,
            f"{prefix}_accuracy": float((tp + tn) / weights.sum()),
        })
        if truth.any() and (~truth).any():
            result[f"{prefix}_roc_auc"] = float(roc_auc_score(truth, score, sample_weight=weights))
            result[f"{prefix}_average_precision"] = float(average_precision_score(truth, score, sample_weight=weights))
    detected = truth & predicted
    result["family_accuracy_among_detected_botnet"] = float((predicted_class[detected] == y_true[detected]).mean()) if detected.any() else None
    if seen is not None:
        for tag, mask in [("seen", seen), ("unseen", ~seen)]:
            benign_mask = ~truth & mask
            result[f"benign_{tag}_dependency_windows"] = int(benign_mask.sum())
            result[f"benign_{tag}_dependency_groups"] = int(len(set(np.asarray(groups)[benign_mask])))
            result[f"benign_{tag}_dependency_false_positive_rate"] = float(predicted[benign_mask].mean()) if benign_mask.any() else None
    return result


def full_report(y_true, probabilities, groups, class_names, info, seen=None):
    """Everything the notebooks reported for one model on one partition (no per-window files)."""
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    n = len(class_names)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = probabilities.argmax(axis=1)
    metrics = selection_metrics(y_true, probabilities, groups, n)
    metrics["weighted_f1"] = float(f1_score(y_true, y_pred, labels=np.arange(n), average="weighted", zero_division=0))
    excluded = info.get("excluded_for_without_metrics") or []
    if excluded:
        keep = ~np.isin(np.asarray(class_names)[y_true], excluded)
        kept_labels = sorted(set(y_true[keep].tolist()))
        weights = evaluation_capture_balanced_weights(np.asarray(groups)[keep], y_true[keep])
        tag = "_".join(name.lower() for name in excluded)
        metrics[f"capture_balanced_macro_f1_without_{tag}"] = float(f1_score(
            y_true[keep], y_pred[keep], labels=kept_labels, average="macro", sample_weight=weights, zero_division=0))
    per_class = classification_report(y_true, y_pred, labels=np.arange(n), target_names=class_names, output_dict=True, zero_division=0)
    report = {
        "windows": int(len(y_true)), "metrics": metrics,
        "per_class": {name: per_class[name] for name in class_names},
        "confusion_counts": confusion_matrix(y_true, y_pred, labels=np.arange(n)).tolist(),
    }
    if len(np.unique(groups)) < 100_000:
        frame = pd.DataFrame(probabilities, columns=range(n)).assign(group=np.asarray(groups), label=y_true)
        means = frame.groupby("group", sort=False)
        group_label = means["label"].first().to_numpy()
        group_pred = means[list(range(n))].mean().to_numpy().argmax(axis=1)
        report["capture_metrics"] = {
            "groups": int(len(group_label)),
            "macro_f1": float(f1_score(group_label, group_pred, labels=np.arange(n), average="macro", zero_division=0)),
            "accuracy": float((group_label == group_pred).mean()),
        }
    if info.get("benign_id") is not None:
        report["detection"] = detection_metrics(y_true, probabilities, groups, int(info["benign_id"]), seen)
    return report


XGB_FIT_MAX = 1_000_000   # XGBoost is fitted on at most this many held-out training windows (class-stratified).
XGB_STOP_MAX = 200_000    # ... and early-stopped on at most this many validation windows.


class XGBoostStage:
    """XGBoost on [pooled network representation, flattened normalised inputs] (final experiments, user Nov 12).
    Fitted on the held-out inner part of training ("stack_meta"; the network trained on "stack_train"), early
    stopping on validation. spec["xgboost"]["node_cap"] limits the model size: boosting rounds are kept while
    the total number of tree nodes (splits + leaves, one tree per class per round) stays within the cap."""

    def __init__(self, model, split, source, device, spec, y_all, n_classes, log):
        from xgboost import XGBClassifier
        self.model, self.torch = model, __import__("torch")
        settings = spec["xgboost"]
        cap, depth = int(settings["node_cap"]), int(settings.get("max_depth", 3))
        full_round = n_classes * (2 ** (depth + 1) - 1)
        rounds_at_cap = max(1, cap // full_round)
        # Trees are rarely full: train up to twice the full-tree round count, then cut at the node cap.
        rounds = int(min(2000, 2 * rounds_at_cap + 5))
        parts = {}
        for name, index_name, limit in (("meta", "stack_meta", XGB_FIT_MAX), ("val", "outer_val", XGB_STOP_MAX)):
            indices = split.indices(index_name)
            indices = indices[stratified_subsample(y_all[indices], limit)]
            feed = Feeder(source, indices, device)
            parts[name] = (self.features(feed), y_all[indices], capture_balanced_weights(split.groups[indices], y_all[indices]))
            del feed
        config = {"objective": "multi:softprob", "num_class": n_classes, "tree_method": "hist", "max_depth": depth,
                  "learning_rate": 0.3 if rounds_at_cap < 100 else 0.1, "subsample": 0.9, "colsample_bytree": 0.9,
                  "min_child_weight": 5, "reg_lambda": 5.0, "n_estimators": rounds, "early_stopping_rounds": 30,
                  "eval_metric": "mlogloss", "random_state": int(spec["seed"]), "n_jobs": self.torch.get_num_threads()}
        started = time.perf_counter()
        fitted = None
        for xgb_device in (["cuda"] if device.type == "cuda" else []) + ["cpu"]:
            try:
                fitted = XGBClassifier(**config, device=xgb_device)
                fitted.fit(parts["meta"][0], parts["meta"][1], sample_weight=parts["meta"][2],
                           eval_set=[(parts["val"][0], parts["val"][1])], sample_weight_eval_set=[parts["val"][2]], verbose=False)
                break
            except Exception as error:  # A GPU build or memory problem: fall back to CPU histograms.
                if xgb_device == "cpu":
                    raise
                log(f"XGBoost on {xgb_device} failed ({type(error).__name__}: {str(error)[:200]}); using CPU")
        self.classifier = fitted
        sizes = np.array([tree.count("\n") for tree in fitted.get_booster().get_dump()], dtype=np.int64)
        per_round = sizes[:len(sizes) // n_classes * n_classes].reshape(-1, n_classes).sum(axis=1).cumsum()
        best = int(fitted.best_iteration) + 1
        within = int(np.searchsorted(per_round, cap, side="right"))
        self.rounds = max(1, min(best, within))
        self.info = {"config": {**config, "device": xgb_device}, "fit_seconds": time.perf_counter() - started,
                     "fit_windows": int(len(parts["meta"][1])), "stop_windows": int(len(parts["val"][1])),
                     "features": int(parts["meta"][0].shape[1]), "node_cap": cap, "rounds_trained": int(len(per_round)),
                     "best_round": best, "rounds_within_cap": within, "rounds_used": self.rounds,
                     "nodes_used": int(per_round[self.rounds - 1]), "over_cap": bool(per_round[self.rounds - 1] > cap),
                     "stopped_by": "node cap" if within < best else "early stopping"}
        log(f"XGBoost: {self.rounds} rounds, {self.info['nodes_used']} nodes (cap {cap}), stopped by {self.info['stopped_by']}")

    def features(self, feeder, positions=None):
        torch = self.torch
        positions = np.arange(len(feeder)) if positions is None else np.asarray(positions)
        self.model.eval()
        blocks = []
        with torch.inference_mode():
            for start in range(0, len(positions), 4096):
                inputs = feeder.batch(positions[start:start + 4096])
                blocks.append(torch.cat([self.model.pooled(inputs).float(), inputs.flatten(1).float()], dim=1).cpu().numpy())
        return np.concatenate(blocks) if blocks else np.zeros((0, 0), dtype=np.float32)

    def predict(self, feeder, chunk=200_000):
        outputs = []
        for start in range(0, len(feeder), chunk):
            block = self.features(feeder, np.arange(start, min(start + chunk, len(feeder))))
            outputs.append(self.classifier.predict_proba(block, iteration_range=(0, self.rounds)).astype(np.float32))
        return np.concatenate(outputs)


def _load_finished_training(out_dir, spec):
    """(history, best_state, best_epoch, best_metrics) when out_dir holds this spec's finished training."""
    import torch
    checkpoint, history_path = out_dir / "checkpoint.pt", out_dir / "history.csv"
    if not (checkpoint.exists() and history_path.exists()):
        return None
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if any(saved.get("spec", {}).get(key) != spec.get(key) for key in ("data", "model", "train", "seed")):
        return None
    history = pd.read_csv(history_path).to_dict("records")
    row = next(r for r in history if int(r["epoch"]) == int(saved["best_epoch"]))
    metrics = {k[4:]: float(v) for k, v in row.items() if k.startswith("val_")}
    return history, saved["state_dict"], int(saved["best_epoch"]), metrics, saved


# Dec 20 (user): long fits can be split over several jobs. At the end of an epoch the whole training state goes to <trial>/resume.pt
# (at most every RESUME_MINUTES), and a fit whose job has no time for another epoch saves and stops (FitPaused; it stays queued).
# The next job continues at the following epoch with the same random streams, so the fit is the one an unbroken job would give
# (bit for bit on the same kind of machine with the same number of threads).
RESUME_MINUTES = float(os.environ.get("TETCN_RESUME_MINUTES", 20))
PAUSE_MARGIN_HOURS = 0.25


class FitPaused(Exception):
    """The job is about to end; the training state is saved and the fit continues in another job."""


def _rng_state(sampler, device):
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "sampler": sampler.generator.get_state() if sampler.exact else sampler.rng.bit_generator.state}


def _set_rng_state(state, sampler, device):
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:  # None: the state was saved by a CPU part.
        torch.cuda.set_rng_state(state["cuda"], device)
    if sampler.exact:
        sampler.generator.set_state(state["sampler"])
    else:
        sampler.rng.bit_generator.state = state["sampler"]


def _save_resume(out_dir, spec, device, model, optimizer, scheduler, sampler, progress):
    """Write resume.pt beside the old one, then move it over in one step: a job killed while saving leaves the old file."""
    import torch
    partial = out_dir / f"resume.{os.getpid()}.tmp"
    try:
        torch.save({"spec": spec, "device": device.type, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "rng": _rng_state(sampler, device), "progress": progress}, partial)
        os.replace(partial, out_dir / "resume.pt")
    finally:
        partial.unlink(missing_ok=True)


def _load_resume(out_dir, spec, device, log):
    """The saved state of this spec's unfinished training, or None (start from the beginning). A part saved on a CPU also
    continues on a GPU (Dec 20); the other way round it does not."""
    import torch
    for leftover in (*out_dir.glob("resume.*.tmp"), *out_dir.glob("checkpoint.*.tmp")):  # A job killed while saving skipped the clean-up.
        leftover.unlink(missing_ok=True)
    path = out_dir / "resume.pt"
    if not path.exists():
        return None
    try:
        saved = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:  # An unreadable file costs the saved epochs, never the fit.
        log(f"resume.pt not readable ({type(error).__name__}); starting from epoch 1")
        return None
    if saved["device"] not in (device.type, "cpu") or any(saved["spec"].get(key) != spec.get(key) for key in ("data", "model", "train", "seed")):
        log("resume.pt is of a GPU part (this is a CPU) or of another spec; starting from epoch 1")
        return None
    return saved


def precision_guard(precision, device_type):
    """Dec 18: validate train.precision (absent, "fp32" or "bf16"). bf16 needs CUDA: never a silent float32 fallback."""
    if precision not in (None, "fp32", "bf16"):
        raise ValueError(f"Unknown precision {precision!r}.")
    if precision == "bf16" and device_type != "cuda":
        raise ValueError("bf16 fits run on a GPU only.")
    return precision


def fit_and_evaluate(spec, out_dir, device, log):
    """Train one model as specified, keep the best validation epoch, then evaluate it."""
    import torch
    from torch import nn
    data, model_spec, train_spec = spec["data"], spec["model"], spec["train"]
    split = SplitData(data["dataset"], data["context"], data["design"], data["split_index"], anchored=data.get("anchored", False),
                      isolated=data.get("isolated_context", False))
    train_name, stop_name, stack_scaler, evaluations = SUBSETS[data.get("subset", "outer")]
    scaler = split.scaler(stack=stack_scaler)
    source = split.source(stack=stack_scaler)
    pool, steps = split.pool, split.steps
    y_all = np.asarray(pool.y)
    n_classes = len(split.class_names)
    config = ModelConfig(**{**_model_kwargs(model_spec), "input_features": source.features, "num_classes": n_classes,
                            "context": steps})
    seed = int(spec["seed"])
    seed_everything(seed)
    model = build_model(config).to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    train_index, stop_index = split.indices(train_name), split.indices(stop_name)
    train_feed = Feeder(source, train_index, device)
    stop_positions = stratified_subsample(y_all[stop_index], int(train_spec.get("epoch_val_max", EPOCH_VAL_MAX)))
    stop_feed = Feeder(source, stop_index[stop_positions], device)
    stop_labels, stop_groups = y_all[stop_feed.indices], split.groups[stop_feed.indices]
    sampler = BalancedSampler(y_all[train_index], split.groups[train_index], seed)
    batch_size = int(train_spec["batch_size"])
    epoch_samples = min(int(train_spec["epoch_samples"]), len(train_index))
    steps_per_epoch = math.ceil(epoch_samples / batch_size)
    schedule = train_spec["schedule"]
    epochs = int(train_spec["epochs"])
    optimizer = torch.optim.AdamW(lr_parameter_groups(model, train_spec["learning_rates"]),
                                  weight_decay=float(train_spec["weight_decay"]))
    scheduler = None
    if schedule == "warmup_linear":
        total, warmup = epochs * steps_per_epoch, int(train_spec["warmup_epochs"]) * steps_per_epoch
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (step + 1) / warmup if step < warmup
                                                      else max(0.0, (total - step) / max(1, total - warmup)))
    elif schedule != "early_stop":
        raise ValueError(f"Unknown schedule {schedule!r}.")
    criterion = nn.CrossEntropyLoss()
    step_scheme = train_spec.get("step_weights", "uniform")
    if step_scheme not in STEP_WEIGHTS or (step_scheme != "uniform" and not config.per_step):
        raise ValueError(f"Step weighting {step_scheme!r} needs a per-step model and one of {STEP_WEIGHTS}.")
    pad_value = (0.0 - train_feed.mean) / train_feed.scale  # Raw zeros after standardisation: TLS/QUIC padding.
    # Dec 18 (user, bf16 check): train.precision "bf16" runs the training forward pass under bf16 autocast; the loss,
    # clipping, the optimizer, validation and the final evaluation stay float32. Absent or "fp32" is the float32 path
    # every existing spec has always run (no autocast). The field is part of the trial id, so fp32 controls of a
    # bf16 fit carry their own ids. bf16 fits run on a GPU only: never a silent float32 fallback.
    precision = precision_guard(train_spec.get("precision"), device.type)
    if precision is not None and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def forward(inputs, per_step):
        """The model's output (per-step logits or the window logits), float32 whatever the precision."""
        if precision != "bf16":
            return model.step_logits(inputs) if per_step else model(inputs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.step_logits(inputs) if per_step else model(inputs)
        return output.float()

    def batch_loss(inputs, targets):
        """Window loss, or for per-step models (user, Nov 20) the mean loss over every step, each step carrying its
        window's label. CC25 windows at contexts 15/30 hold no padding; a TLS/QUIC flow shorter than the context is
        zero-padded at the end, and the steps after its last packet keep the flow's label (the answer after the
        flow ended). Validation and evaluation use the last step's prediction (model(x))."""
        if not config.per_step:
            return criterion(forward(inputs, False), targets)
        logits = forward(inputs, True)
        if step_scheme == "uniform":
            return criterion(logits.reshape(-1, logits.shape[-1]), targets.repeat_interleave(logits.shape[1]))
        losses = nn.functional.cross_entropy(logits.transpose(1, 2), targets[:, None].expand(-1, logits.shape[1]), reduction="none")
        return (losses * step_weight_matrix(inputs, step_scheme, pad_value)).sum(1).mean()

    grad_clip, min_delta = float(train_spec["gradient_clip"]), float(train_spec["min_delta"])
    patience = int(train_spec.get("patience", 5))
    # User, Nov 25, ~4 AM PST: CC25 fits at 1M and up stop once the monitored validation score has not improved for a
    # third of the planned epochs (160 of 480 at 1M). On CC25's 18K training windows the best epoch of a 1M fit came at
    # a median of 1/3 of training (58% of fits in the first half). Replayed on the 120 CC25 1M fits at tuned rates: the
    # kept epoch changes in 14 (mean selection-F1 cost 0.0020), training saved ~34% (1/4 would change 28, 1/2 only 5).
    # The learning-rate schedule is unchanged. Applies to fits run by code built after this change.
    tags = spec.get("tags") or {}
    stop_after = (max(1, int(train_spec["epochs"]) // 3)
                  if data["dataset"] == "cc25" and int(tags.get("budget", 0)) >= 1_000_000 and tags.get("stage") == "final"
                  else None)
    micro_batch = int(train_spec.get("micro_batch", batch_size))
    monitor_loss = train_spec.get("monitor") == "loss"  # Early stopping on validation loss instead of macro F1.
    best_score, best_epoch, best_state, best_metrics, wait, diverged = -float("inf"), None, None, None, 0, False
    history = []
    started = time.perf_counter()
    # A trial whose training finished but whose evaluation was interrupted resumes from its checkpoint.
    resumed = _load_finished_training(out_dir, spec)
    if resumed is not None:
        history, best_state, best_epoch, best_metrics, trained = resumed
        diverged = trained.get("diverged", False)
        best_score = -best_metrics["loss"] if monitor_loss else best_metrics["capture_balanced_macro_f1"]
        log(f"training already complete (best epoch {best_epoch}); evaluating the saved checkpoint")
    first_epoch, earlier_seconds, segments, devices = 1, 0.0, 1, [device.type]
    if resumed is not None and "devices" in trained:  # Dec 20: earlier parts did the training; this one evaluates it.
        segments, devices = trained["segments"] + 1, trained["devices"] + [device.type]
    saved = _load_resume(out_dir, spec, device, log) if resumed is None else None
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(saved["scheduler"])
        _set_rng_state(saved["rng"], sampler, device)
        if saved["device"] == "cpu" and device.type == "cuda":  # No CUDA stream was saved: a new one, fixed by seed and epoch.
            torch.cuda.manual_seed(int(spec["seed"]) * 1009 + saved["progress"]["epoch"] + 1)
        progress = saved["progress"]
        history, best_score, best_epoch, best_state, best_metrics, wait = (
            progress[k] for k in ("history", "best_score", "best_epoch", "best_state", "best_metrics", "wait"))
        first_epoch, earlier_seconds, segments = progress["epoch"] + 1, progress["seconds"], progress["segments"] + 1
        devices = progress["devices"] + [device.type]
        log(f"resuming at epoch {first_epoch} (part {segments}; best epoch so far {best_epoch})")
        del saved
    job_hours, job_clock = _slurm_hours_left(), time.perf_counter()
    last_save, longest_epoch = time.perf_counter(), 0.0
    for epoch in range(first_epoch, (0 if resumed is not None else epochs) + 1):
        epoch_started = time.perf_counter()
        model.train()
        drawn = sampler.draw(epoch_samples)
        loss_sum, seen = 0.0, 0
        for start in range(0, epoch_samples, batch_size):
            positions = drawn[start:start + batch_size]
            inputs = train_feed.batch(positions)
            targets = torch.as_tensor(y_all[train_index[positions]], device=device)
            optimizer.zero_grad(set_to_none=True)
            if micro_batch >= len(targets):
                loss = batch_loss(inputs, targets)
                if not torch.isfinite(loss):
                    diverged = True
                    break
                loss.backward()
            else:  # Gradient accumulation over micro-batches: the same update as the whole batch (memory only).
                loss = 0.0
                for part in range(0, len(targets), micro_batch):
                    piece = batch_loss(inputs[part:part + micro_batch], targets[part:part + micro_batch])
                    piece = piece * (len(targets[part:part + micro_batch]) / len(targets))
                    piece.backward()
                    loss = loss + piece.detach()
                if not torch.isfinite(loss):
                    diverged = True
                    break
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            loss_sum += loss.item() * len(targets)
            seen += len(targets)
        if diverged:
            log(f"epoch {epoch}: non-finite training loss; stopping")
            break
        probabilities = predict_probabilities(model, stop_feed)
        validation = selection_metrics(stop_labels, probabilities, stop_groups, n_classes)
        score = -validation["loss"] if monitor_loss else validation["capture_balanced_macro_f1"]
        if not np.isfinite(score) or not np.isfinite(validation["loss"]):
            diverged = True
            log(f"epoch {epoch}: non-finite validation; stopping")
            break
        history.append({"epoch": epoch, "train_loss": loss_sum / max(seen, 1),
                        **{f"val_{k}": v for k, v in validation.items()},
                        **{f"lr_{g['group']}": g["lr"] for g in optimizer.param_groups},
                        "epoch_seconds": time.perf_counter() - epoch_started, "sampled_train_windows": seen})
        log(f"epoch {epoch:02d} train_loss={loss_sum / max(seen, 1):.4f} val_loss={validation['loss']:.4f} "
            f"val_capture_macro_f1={validation['capture_balanced_macro_f1']:.4f}")
        if score > best_score + min_delta:
            best_score, best_epoch, wait = score, epoch, 0
            best_metrics = validation
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            wait += 1
            if schedule == "early_stop" and wait >= patience:
                break
            if stop_after is not None and wait >= stop_after:
                log(f"epoch {epoch}: no improvement for {wait} epochs (stop after {stop_after}, CC25 1M rule); stopping")
                break
        if epoch < epochs:  # Dec 20: keep the state for another job.
            now = time.perf_counter()
            longest_epoch = max(longest_epoch, now - epoch_started)
            pausing = job_hours - (now - job_clock) / 3600 < PAUSE_MARGIN_HOURS + 1.3 * longest_epoch / 3600
            # A GPU worker with nothing else to run writes "yield" into the claim of a CPU-held fit (worker_loop).
            pausing = pausing or (device.type == "cpu" and _peek(RUNS_ROOT / "claims" / out_dir.name) == "yield")
            kept = True
            if pausing or now - last_save >= RESUME_MINUTES * 60:
                try:
                    _save_resume(out_dir, spec, device, model, optimizer, scheduler, sampler,
                                 {"epoch": epoch, "history": history, "best_score": best_score, "best_epoch": best_epoch, "best_state": best_state,
                                  "best_metrics": best_metrics, "wait": wait, "segments": segments, "devices": devices,
                                  "seconds": earlier_seconds + now - started})
                    last_save = time.perf_counter()
                except (OSError, RuntimeError) as error:  # A full disk or a failed write costs this save, not the fit: the older file stands.
                    kept = (out_dir / "resume.pt").exists()
                    log(f"resume.pt not saved after epoch {epoch} ({type(error).__name__}: {error}); " + ("the older one stands" if kept else "none exists, training on"))
            if pausing and kept:
                raise FitPaused(f"saved after epoch {epoch} of {epochs}")
    fit_seconds = earlier_seconds + time.perf_counter() - started
    if resumed is not None:
        fit_seconds = float(sum(row["epoch_seconds"] for row in history))
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    result = {
        "parameter_count": int(parameters), "model_config": asdict(config), "best_epoch": best_epoch,
        "epochs_run": len(history), "diverged": diverged, "fit_seconds": fit_seconds, "stop_after": stop_after,
        "best_validation_epoch_metrics": best_metrics, "epoch_selection_windows": int(len(stop_feed)),
        "train_windows": int(len(train_index)), "steps_per_epoch": steps_per_epoch,
        "receptive_field": (model.tcn.receptive_field if getattr(model, "tcn", None) is not None else None),
        "dilations": config.dilations() if config.uses_tcn else None, "input_features": source.features,
        "anchored": bool(data.get("anchored", False)),
        "evaluations": {},
    }
    if segments > 1:  # Dec 20: the fit ran in several jobs.
        result["segments"], result["devices"] = segments, devices
    if precision is not None:  # Dec 18: recorded only for specs that name a precision (the bf16 check and its controls).
        result["precision"] = precision
        result["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else None
    if best_state is None:
        result["status_detail"] = "no valid epoch"
        return result
    partial = out_dir / f"checkpoint.{os.getpid()}.tmp"  # Dec 20: moved over in one step, so a job killed while saving leaves no half file for a GPU to read.
    torch.save({"state_dict": best_state, "model_config": asdict(config), "scaler": scaler, "spec": spec,
                "class_names": split.class_names, "best_epoch": best_epoch, "segments": segments, "devices": devices, "diverged": diverged}, partial)
    os.replace(partial, out_dir / "checkpoint.pt")
    if device.type == "cpu" and os.environ.get("TETCN_CPU_10M"):
        # Dec 20: a 10M fit's evaluation (up to 1M windows per split) would take hours and over 16 GB on a CPU job; a GPU worker
        # takes the fit (class gpuv16, checkpoint.pt) first and evaluates it from this checkpoint in minutes.
        raise FitPaused("training complete; evaluation left to a GPU worker")
    model.load_state_dict(best_state)
    del train_feed, stop_feed
    probabilities_out = {}
    stage = None
    if spec.get("xgboost"):
        stage = XGBoostStage(model, split, source, device, spec, y_all, n_classes, log)
        stage.classifier.save_model(out_dir / "xgboost.ubj")
        result["xgboost"] = stage.info
        result["network_parameter_count"] = int(parameters)
        result["parameter_count"] = int(parameters) + stage.info["nodes_used"]  # Network parameters + tree nodes.
        result["network_evaluations"] = {}
    for name, index_name in evaluations.items():
        indices = split.indices(index_name)
        full_size = len(indices)
        kept, _ = final_evaluation_sample(y_all[indices])
        if kept is not None:
            indices = indices[kept]
        feed = Feeder(source, indices, device)
        eval_started = time.perf_counter()
        probabilities = predict_probabilities(model, feed)
        seconds = time.perf_counter() - eval_started
        seen_flags = split.dependency_seen.get(name) if data.get("subset", "outer") == "outer" or name in ("val", "test") else None
        if seen_flags is not None and kept is not None:
            seen_flags = np.asarray(seen_flags)[kept]
        report = full_report(y_all[indices], probabilities, split.groups[indices], split.class_names, pool.info, seen_flags)
        report["inference_ms_per_window"] = 1000 * seconds / max(len(indices), 1)
        if kept is not None:
            report["subsample_of"] = int(full_size)
        if stage is not None:  # The reported model is the XGBoost stage; the network's own scores are kept beside it.
            result["network_evaluations"][name] = report
            eval_started = time.perf_counter()
            probabilities = stage.predict(feed)
            seconds = time.perf_counter() - eval_started
            report = full_report(y_all[indices], probabilities, split.groups[indices], split.class_names, pool.info, seen_flags)
            report["inference_ms_per_window"] = 1000 * seconds / max(len(indices), 1)
            if kept is not None:
                report["subsample_of"] = int(full_size)
        result["evaluations"][name] = report
        if probabilities.size <= PROBABILITY_SAVE_LIMIT:
            probabilities_out[name] = probabilities.astype(np.float32)
        else:
            probabilities_out[f"{name}_predicted"] = probabilities.argmax(axis=1).astype(np.int32)
        del feed
    if config.per_step and stage is None:  # F1 at every step, for streaming comparisons (user, Nov 20).
        result["per_step_f1"] = {}
        for name in ("val", "test"):
            if name not in evaluations:
                continue
            indices = split.indices(evaluations[name])
            indices = indices[stratified_subsample(y_all[indices], STEP_CURVE_MAX)]
            feed = Feeder(source, indices, device)
            result["per_step_f1"][name] = per_step_f1(model, feed, y_all[indices], split.groups[indices], n_classes)
            del feed
        result["per_step_f1"]["windows"] = int(min(STEP_CURVE_MAX, len(split.indices(evaluations.get("test", "outer_test")))))
    np.savez_compressed(out_dir / "predictions.npz", **probabilities_out)
    return result


# --------------------------------------------------------------------------- baselines and stacking

LOGISTIC_MAX_TRAIN = 2_000_000  # Class-stratified subsample of training windows above this size.
XGB_STACK = {"objective": "multi:softprob", "tree_method": "hist", "max_depth": 3, "learning_rate": 0.05,
             "subsample": 0.9, "colsample_bytree": 0.9, "min_child_weight": 5, "reg_lambda": 5.0,
             "n_estimators": 500, "early_stopping_rounds": 30, "eval_metric": "mlogloss"}


def window_statistics(X, indices, steps, scaler, chunk=200_000):
    """Mean, population std, min and max of each standardised feature over the window."""
    mean, scale = np.asarray(scaler["mean"], np.float32), np.asarray(scaler["scale"], np.float32)
    parts = []
    indices = np.asarray(indices)
    for start in range(0, len(indices), chunk):
        rows = indices[start:start + chunk]
        order = np.argsort(rows)
        block = np.empty((len(rows), steps, X.shape[-1]), dtype=np.float32)
        block[order] = np.asarray(X[rows[order]][:, :steps], dtype=np.float32)
        block = (block - mean) / scale
        parts.append(np.concatenate([block.mean(1), block.std(1), block.min(1), block.max(1)], axis=1))
    return np.concatenate(parts).astype(np.float64)


def run_logistic(spec, out_dir, threads, log):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    data = spec["data"]
    split = SplitData(data["dataset"], data["context"], data["design"], data["split_index"])
    pool, steps, scaler = split.pool, split.steps, split.scaler()
    y_all = np.asarray(pool.y)
    train = split.indices("outer_train")
    train = train[stratified_subsample(y_all[train], LOGISTIC_MAX_TRAIN, seed=int(spec["seed"]))]
    weights = evaluation_capture_balanced_weights(split.groups[train], y_all[train])
    pipeline = Pipeline([("scaler", StandardScaler()),
                         ("classifier", LogisticRegression(C=1.0, max_iter=2000, random_state=int(spec["seed"])))])
    started = time.perf_counter()
    with threadpool_limits(limits=threads), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(window_statistics(pool.X, train, steps, scaler), y_all[train],
                     scaler__sample_weight=weights, classifier__sample_weight=weights)
    result = {"fit_seconds": time.perf_counter() - started, "train_windows": int(len(train)),
              "convergence_messages": [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)],
              "parameter_count": int(pipeline.named_steps["classifier"].coef_.size + pipeline.named_steps["classifier"].intercept_.size),
              "evaluations": {}}
    classes = pipeline.named_steps["classifier"].classes_
    saved = {}
    for name in ["val", "test"]:
        indices = split.indices(f"outer_{name}")
        raw = pipeline.predict_proba(window_statistics(pool.X, indices, steps, scaler))
        probabilities = np.zeros((len(indices), len(split.class_names)))
        probabilities[:, classes] = raw
        result["evaluations"][name] = full_report(y_all[indices], probabilities, split.groups[indices], split.class_names,
                                                  pool.info, split.dependency_seen[name])
        if probabilities.size <= PROBABILITY_SAVE_LIMIT:
            saved[name] = probabilities.astype(np.float32)
    np.savez_compressed(out_dir / "predictions.npz", **saved)
    import joblib
    joblib.dump(pipeline, out_dir / "logistic.joblib")
    return result


def run_stack(spec, out_dir, threads, log):
    """XGBoost on the 3 members' held-out probabilities (meta fit, outer-val early stopping)."""
    from xgboost import XGBClassifier
    data = spec["data"]
    split = SplitData(data["dataset"], data["context"], data["design"], data["split_index"])
    y_all = np.asarray(split.pool.y)
    members = [trial_dir(member_id) for member_id in spec["member_trials"]]
    probabilities = {}
    for name in ["meta", "val", "test"]:
        stacked = []
        for member in members:
            with np.load(member / "predictions.npz") as saved:
                stacked.append(saved[name])
        probabilities[name] = np.stack(stacked, axis=1)
    index = {"meta": split.indices("stack_meta"), "val": split.indices("outer_val"), "test": split.indices("outer_test")}
    n = len(split.class_names)
    config = {**XGB_STACK, "num_class": n, "random_state": int(spec["seed"]), "n_jobs": threads}
    combiner = XGBClassifier(**config)
    weights = {k: capture_balanced_weights(split.groups[index[k]], y_all[index[k]]) for k in ("meta", "val")}
    started = time.perf_counter()
    combiner.fit(probabilities["meta"].reshape(len(index["meta"]), -1), y_all[index["meta"]], sample_weight=weights["meta"],
                 eval_set=[(probabilities["val"].reshape(len(index["val"]), -1), y_all[index["val"]])],
                 sample_weight_eval_set=[weights["val"]], verbose=False)
    combiner.save_model(out_dir / "xgboost_combiner.ubj")
    result = {"combiner_fit_seconds": time.perf_counter() - started, "best_iteration": int(combiner.best_iteration),
              "saved_tree_count": len(combiner.get_booster().get_dump()), "xgboost_config": config,
              "evaluations": {}}
    saved = {}
    for name in ["val", "test"]:
        stack = combiner.predict_proba(probabilities[name].reshape(len(index[name]), -1)).astype(np.float32)
        vote = probabilities[name].mean(axis=1)
        for tag, values in [("stack", stack), ("softvote", vote)]:
            result["evaluations"][f"{tag}_{name}"] = full_report(y_all[index[name]], values, split.groups[index[name]],
                                                                 split.class_names, split.pool.info, split.dependency_seen[name])
            saved[f"{tag}_{name}"] = values
    np.savez_compressed(out_dir / "predictions.npz", **saved)
    return result


PERIODIC_META_COLUMNS = ["dataset", "label", "botnet"]


def load_periodic_rows():
    """Published 1,800-second periodic multiflow rows: all botnet rows, 100,000 benign rows per file."""
    cache = DERIVED_ROOT / "cc25" / "periodic_rows.parquet"
    if cache.exists():
        rows = pd.read_parquet(cache)
        return rows, [c for c in rows.columns if c not in PERIODIC_META_COLUMNS + ["capture_id", "family", "publisher_split", "label_id"]]
    settings = CC25_CONFIG["periodic"]
    interval = str(int(settings["aggregation_seconds"]))
    botnet_archive = verified_archive(DATA_ROOT / "cc25" / "periodic" / "botnet.tar.gz")["path"]
    benign_archive = verified_archive(DATA_ROOT / "cc25" / "periodic" / "benign.tar.gz")["path"]
    frames = []
    with tarfile.open(botnet_archive, mode="r:gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or _is_hidden(path) or path.suffix.lower() != ".csv":
                continue
            parts = path.parts
            if len(parts) != 4 or parts[0] != "botnet" or parts[1] == "combined" or parts[2] != interval:
                continue
            capture_id = parts[1]
            stem = path.stem.lower()
            split = "train" if stem.endswith("-train") else "test" if stem.endswith("-test") else None
            with archive.extractfile(member) as source:
                frames.append(pd.read_csv(source).assign(capture_id=capture_id, family=CAPTURE_FAMILY[capture_id], publisher_split=split))
    with tarfile.open(benign_archive, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or _is_hidden(path) or path.suffix.lower() != ".csv":
                continue
            parts = path.parts
            if len(parts) != 3 or parts[0] != "benign" or parts[1] != interval:
                continue
            stem = path.stem.lower()
            split = "train" if stem.startswith("train") else "test" if stem.startswith("test") else None
            frame = pd.read_csv(io.BytesIO(archive.extractfile(member).read()))
            cap = int(settings["max_benign_rows_per_split"])
            if len(frame) > cap:
                rng = np.random.default_rng([int(settings["sample_seed"]), 0 if split == "train" else 1])
                frame = frame.iloc[np.sort(rng.choice(len(frame), size=cap, replace=False))]
            frames.append(frame.assign(capture_id="benign", family=BENIGN_LABEL, publisher_split=split))
    rows = pd.concat(frames, ignore_index=True)
    features = [c for c in rows.columns if c not in PERIODIC_META_COLUMNS + ["capture_id", "family", "publisher_split"]]
    rows[features] = rows[features].apply(pd.to_numeric, errors="raise").astype(np.float64)
    rows["label_id"] = rows["family"].map(CC25_CLASS_TO_ID).astype(np.int64)
    rows[PERIODIC_META_COLUMNS] = rows[PERIODIC_META_COLUMNS].astype(str)
    rows.to_parquet(cache, index=False)
    return rows, features


def run_periodic(spec, out_dir, threads, log):
    """Logistic and XGBoost on the published periodic features (publisher split or random rows)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from threadpoolctl import threadpool_limits
    from xgboost import XGBClassifier
    rows, features = load_periodic_rows()
    if spec["data"]["design"] == "temporal":
        is_test = rows["publisher_split"].eq("test").to_numpy()
    else:
        split_seed = RANDOM_SPLITS["split_seeds"][spec["data"]["split_index"]]
        rng = np.random.default_rng(split_seed)
        is_test = np.zeros(len(rows), dtype=bool)
        for _, local in rows.groupby("capture_id").indices.items():
            local = rng.permutation(local)
            count = max(1, int(round(len(local) * RANDOM_SPLITS["shares"]["test"]))) if len(local) > 1 else 0
            is_test[local[:count]] = True
    train, test = rows.loc[~is_test].reset_index(drop=True), rows.loc[is_test].reset_index(drop=True)
    weights = evaluation_capture_balanced_weights(train["capture_id"].to_numpy(), train["label_id"].to_numpy())
    models = {
        "periodic_logistic": Pipeline([("impute", SimpleImputer(strategy="median")), ("arcsinh", FunctionTransformer(np.arcsinh)),
                                       ("scale", StandardScaler()), ("classifier", LogisticRegression(C=1.0, max_iter=3000, random_state=42))]),
        "periodic_xgboost": XGBClassifier(objective="multi:softprob", num_class=len(CC25_CLASSES), tree_method="hist",
                                          n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                                          min_child_weight=5, reg_lambda=5.0, random_state=42, n_jobs=threads),
    }
    info = {"benign_id": 0, "excluded_for_without_metrics": ["Kaiji"]}
    result = {"evaluations": {}, "rows": {"train": int(len(train)), "test": int(len(test))}}
    for name, model in models.items():
        with threadpool_limits(limits=threads), warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            key = "classifier__sample_weight" if name == "periodic_logistic" else "sample_weight"
            model.fit(train[features].to_numpy(), train["label_id"].to_numpy(), **{key: weights})
        probabilities = model.predict_proba(test[features].to_numpy())
        result["evaluations"][f"{name}_test"] = full_report(test["label_id"].to_numpy(), probabilities,
                                                            test["capture_id"].to_numpy(), CC25_CLASSES, info)
    return result


# --------------------------------------------------------------------------- trials, queue and workers
#
# RUNS_ROOT/
#   trials/<id[:2]>/<id>/   spec.json, result.json, log.txt, history.csv, checkpoint.pt, predictions.npz;
#                           queued (marker: has a queue entry), result.oom.<n>.json / result.gpulost.<n>.json (kept retries)
#   queue/<priority>_<device class>_<id>.json   pending trials (priority: lower runs first)
#   claims/<id>                     held by the worker running it (heartbeat = mtime)
#   registry.jsonl                  one line per finished trial (all studies)
#   studies/<study>/trials.jsonl    which trials a study asked for, with its tags
#   workers/<host>_<pid>.json       worker status
#   drain                           code hashes (or "all") whose workers finish and exit
#   gpu_roles/next_small*           hands the 10K/100K role to the next GPU worker
#   gpu_reservations/               memory reserved by starting 10M fits
# A trial's id is the SHA-256 of its spec (without tags), so a fit requested by two
# studies runs once and both read the same record.

PIPELINE_VERSION = "tetcn-py-1"
STALE_CLAIM_SECONDS = 1200
OOM_RETRIES = 8            # GPU out-of-memory results kept as result.oom.<n>.json before one counts.
OOM_BACKOFF_SECONDS = 120  # A worker whose trial ran out of GPU memory waits this long before the next.
GPU_LOST_RETRIES = 2       # Failures with the GPU itself unusable, kept as result.gpulost.<n>.json before one counts.
# GPU sharing (user, Nov 25: "let the 6 fits on GPU run simultaneously"): a GPU job starts NVIDIA's MPS service for its
# GPU, so its worker processes run on the GPU at the same time instead of taking turns. On while this file holds "1";
# read when a job starts, so it applies to jobs that start later. If the service cannot be started or a test client
# cannot use it, the job runs exactly as before.
GPU_SHARING_SWITCH = CODE_PATH.parent / "logs" / "drivers" / "gpu_mps"


def _gpu_alive():
    try:
        import torch
        torch.zeros(8, device="cuda").sum().item()
        return True
    except Exception:
        return False


def _mps_control(command, environment, timeout=30):
    import subprocess
    return subprocess.run(["nvidia-cuda-mps-control"], input=command + "\n", env=environment, capture_output=True, text=True,
                          timeout=timeout)


def stop_gpu_sharing(sharing, log=print):
    try:
        _mps_control("quit", {**os.environ, **sharing}, timeout=60)
        log("GPU sharing (MPS) stopped")
    except Exception as error:
        log(f"GPU sharing (MPS) did not stop cleanly: {type(error).__name__}: {error}")


def start_gpu_sharing(log=print):
    """Start MPS for this job's GPU. Returns the environment variables its clients need, or {} when sharing is switched
    off or does not work here (the workers then run as before)."""
    import shutil
    import subprocess
    sharing = {}
    try:
        if not GPU_SHARING_SWITCH.exists() or GPU_SHARING_SWITCH.read_text().strip()[:1] != "1":
            return {}
        if shutil.which("nvidia-cuda-mps-control") is None:
            log("GPU sharing (MPS): nvidia-cuda-mps-control not found; running without it")
            return {}
        base = Path(f"/tmp/tetcn_mps_{os.environ.get('SLURM_JOB_ID', os.getpid())}")  # One per job: two jobs may share a node.
        sharing = {"CUDA_MPS_PIPE_DIRECTORY": str(base / "pipe"), "CUDA_MPS_LOG_DIRECTORY": str(base / "log")}
        for folder in sharing.values():
            os.makedirs(folder, exist_ok=True)
        environment = {**os.environ, **sharing}
        started = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=environment, capture_output=True, text=True, timeout=60)
        if started.returncode != 0:
            log(f"GPU sharing (MPS): the service did not start (exit {started.returncode}: {started.stderr.strip()[-200:]}); running without it")
            return {}
        check = subprocess.run([sys.executable, "-c", "import torch; print(float((torch.ones(8, device='cuda') * 2).sum()))"],
                               env=environment, capture_output=True, text=True, timeout=300)
        servers = _mps_control("get_server_list", environment).stdout.split()
        server_log = base / "log" / "server.log"
        served = bool(servers) or (server_log.exists() and "NEW CLIENT" in server_log.read_text(errors="replace"))
        if check.returncode != 0 or "16.0" not in check.stdout or not served:
            log(f"GPU sharing (MPS): the test client failed (exit {check.returncode}, served {served}: {check.stderr.strip()[-200:]}); running without it")
            stop_gpu_sharing(sharing, log)
            return {}
        log(f"GPU sharing (MPS) on for this job: {base}")
        return sharing
    except Exception as error:
        log(f"GPU sharing (MPS) not started ({type(error).__name__}: {error}); running without it")
        if sharing:
            stop_gpu_sharing(sharing, log)
        return {}


def wait_for_workers(children, sharing, log=print):
    """Wait for a GPU job's worker processes while watching the sharing service: if it stops answering for five minutes
    the workers are stopped (their fits stay queued), because they could otherwise hang until the job's time limit."""
    environment, misses = {**os.environ, **sharing}, 0
    try:
        while any(child.poll() is None for child in children):
            time.sleep(60)
            try:
                alive = _mps_control("get_server_list", environment).returncode == 0
            except Exception:
                alive = False
            misses = 0 if alive else misses + 1
            if misses >= 5:
                log("GPU sharing (MPS) stopped answering; stopping the workers (their fits stay queued)")
                for child in children:
                    if child.poll() is None:
                        child.terminate()
                break
        return max(child.wait() for child in children)
    finally:
        stop_gpu_sharing(sharing, log)


def trial_id(spec):
    return spec_hash({k: v for k, v in spec.items() if k not in ("tags", "resources", "priority")})


def trial_dir(identifier):
    return RUNS_ROOT / "trials" / identifier[:2] / identifier


def trial_result(identifier):
    path = trial_dir(identifier) / "result.json"
    return read_json(path) if path.exists() else None


def default_resources(spec):
    kind = spec["kind"]
    if kind in ("logistic", "stack", "periodic", "prepare"):
        return {"device": "cpu"}
    data, model = spec["data"], spec["model"]
    cost = model.get("_parameters", 0) * data["context"]
    small = data["dataset"] == "cc25" and cost <= 200_000 * 30
    device = "any" if small else "gpu"
    # Anchored inputs need pipeline v2; non-CC25 fits need v3 (subsampled final evaluation, resume from a
    # finished training). Workers older than that do not accept those classes.
    if data["dataset"] != "cc25":
        return {"device": device + "v3"}
    if data["context"] >= 810:  # ~30x faster on a GPU, and at context 2430 too big for a CPU job's memory.
        return {"device": "gpuonly"}
    return {"device": device + "v2" if data.get("anchored") else device}


def enqueue(spec, priority=50):
    spec = {**spec, "pipeline_version": PIPELINE_VERSION}
    identifier = trial_id(spec)
    directory = trial_dir(identifier)
    if (directory / "result.json").exists():
        return identifier
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / "spec.json").exists():
        write_json(directory / "spec.json", {**spec, "id": identifier, "queued_utc": utc_now()})
    resources = spec.get("resources") or default_resources(spec)
    queue = RUNS_ROOT / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    marker = directory / "queued"
    if not marker.exists():  # One queue entry per trial; the marker avoids scanning the queue.
        entry = queue / f"{int(priority):03d}_{resources['device']}_{identifier}.json"
        write_json(entry, {"id": identifier, "device": resources["device"], "priority": int(priority)})
        marker.write_text(entry.name, encoding="utf-8")
    return identifier


def _peek(path):
    try:
        return path.read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return ""


def _claim(identifier):
    claims = RUNS_ROOT / "claims"
    claims.mkdir(parents=True, exist_ok=True)
    path = claims / identifier
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return path
    except FileExistsError:
        try:
            with open(path, "rb") as opened:  # Dec 20: the age from the open file, so a network file system revalidates it.
                stale = time.time() - os.fstat(opened.fileno()).st_mtime > STALE_CLAIM_SECONDS
            if stale:
                os.rename(path, path.with_name(f"{identifier}.stale.{uuid.uuid4().hex}"))  # Only one renamer wins.
                os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return path
        except (FileNotFoundError, FileExistsError):
            pass
        return None


def run_trial(identifier, device_name, threads):
    """Execute one claimed trial and write its result record (never raises for trial errors)."""
    import torch
    directory = trial_dir(identifier)
    spec = read_json(directory / "spec.json")
    log_path = directory / "log.txt"

    def log(message):
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(f"{utc_now()} {message}\n")

    environment = environment_record()
    log(f"start on {environment['host']} device={device_name} threads={threads} code={CODE_SHA256[:12]}")
    torch.set_num_threads(threads)
    device = torch.device(device_name)
    record = {"id": identifier, "spec": spec, "environment": environment, "device": device_name, "started_utc": utc_now()}
    started = time.perf_counter()
    try:
        kind = spec["kind"]
        if kind == "fit":
            outcome = fit_and_evaluate(spec, directory, device, log)
        elif kind == "logistic":
            outcome = run_logistic(spec, directory, threads, log)
        elif kind == "stack":
            outcome = run_stack(spec, directory, threads, log)
        elif kind == "periodic":
            outcome = run_periodic(spec, directory, threads, log)
        elif kind == "prepare":
            outcome = run_prepare(spec, directory, threads, log)
        else:
            raise ValueError(f"Unknown trial kind {kind!r}.")
        record.update(status="ok" if outcome.get("evaluations") else "no_valid_epoch", result=outcome)
    except FitPaused as pause:  # Dec 20: not a result; the trial stays queued and another job continues it.
        log(f"paused: {pause}; left in the queue")
        gc.collect()
        record["status"] = "paused"
        return record
    except torch.cuda.OutOfMemoryError as error:
        record.update(status="oom", error=str(error)[:2000])
    except Exception as error:  # Recorded, not retried: a failed configuration is a result.
        record.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        if any(text in record["error"] for text in ("out of memory", "ALLOC_FAILED")):
            record["status"] = "oom"
    record["wall_seconds"] = time.perf_counter() - started
    record["finished_utc"] = utc_now()
    earlier = len(list(directory.glob("result.oom.*.json")))
    if record["status"] == "oom" and device.type == "cuda" and earlier < OOM_RETRIES:
        # Mostly an artifact of a shared GPU: keep the record and leave the trial queued for another try.
        write_json(directory / f"result.oom.{earlier}.json", record)
        log(f"ran out of GPU memory in {record['wall_seconds']:.1f} s (try {earlier + 1}); left in the queue")
        torch.cuda.empty_cache()
        gc.collect()
        record["status"] = "oom_retry"
        return record
    lost = len(list(directory.glob("result.gpulost.*.json")))
    if record["status"] == "failed" and device.type == "cuda" and lost < GPU_LOST_RETRIES and not _gpu_alive():
        # The GPU, or the sharing service this job reaches it through, stopped working: that is not a result of this
        # configuration. Keep the record, leave the trial queued, and let this worker stop (Nov 25).
        write_json(directory / f"result.gpulost.{lost}.json", record)
        log(f"GPU unusable after {record['wall_seconds']:.1f} s (try {lost + 1}): {record['error'][:200]}; left in the queue")
        record["status"] = "gpu_lost"
        return record
    write_json(directory / "result.json", record)
    if record["status"] in ("ok", "no_valid_epoch"):  # Dec 20: the saved training state is no longer needed (a failure keeps it).
        (directory / "resume.pt").unlink(missing_ok=True)
    log(f"finished status={record['status']} in {record['wall_seconds']:.1f} s")
    summary = {"id": identifier, "kind": spec["kind"], "status": record["status"], "dataset": spec.get("data", {}).get("dataset"),
               "seconds": round(record["wall_seconds"], 2), "host": environment["host"], "device": device_name,
               "finished_utc": record["finished_utc"]}
    if record["status"] == "ok" and "val" in record["result"]["evaluations"]:
        summary["val_capture_balanced_macro_f1"] = record["result"]["evaluations"]["val"]["metrics"]["capture_balanced_macro_f1"]
    append_jsonl(RUNS_ROOT / "registry.jsonl", summary)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return record


def _slurm_hours_left():
    """Hours until this Slurm job's time limit (inf outside Slurm or when unknown)."""
    import subprocess
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return math.inf
    try:
        left = subprocess.run(["squeue", "-h", "-j", job, "-o", "%L"], capture_output=True, text=True, timeout=60).stdout.strip()
        days, _, clock = left.rpartition("-")
        parts = [int(p) for p in clock.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        return (int(days or 0) * 24) + parts[0] + parts[1] / 60 + parts[2] / 3600
    except (OSError, ValueError, subprocess.SubprocessError):
        return math.inf


# Dec 20 2026: GPU memory (GB) of one 10M network fit by (hybrid, context), as nvidia-smi shows it in mid-training (GDN 3.2 and 5.4,
# hybrids 8.4 and 10.6 GiB at contexts 15 and 30), rounded up. The formula below gave 8.9, 17.8, 6.9 and 13.9, which left
# GPU workers idle until they exited.
TENM_MEASURED_GB = {(False, 15): 3.5, (False, 30): 5.7, (True, 15): 8.9, (True, 30): 11.1}


def _fit_need_gb(spec):
    """Rough training memory of a fit in GB (the estimate _fits_this_gpu checks). Dec 3: moved out of _fits_this_gpu unchanged."""
    model, context = spec.get("model") or {}, (spec.get("data") or {}).get("context") or 0
    tags = spec.get("tags") or {}
    if tags.get("budget") == 10_000_000 and tags.get("arm") == "network":
        measured = TENM_MEASURED_GB.get(({"gdn": False, "igdnte+te": True, "causal_igdnte+te": True}.get(tags.get("variant")), context))
        if measured is not None:
            return measured
    attention = 128 * (model.get("num_heads") or 0) * context ** 2 * 4 / 2 ** 30
    repeats = model.get("repeats") or 1  # Final-experiment models repeat the whole stage chain.
    need = 2.5 * (model.get("te_layers") or 0) * repeats * attention
    batch = int((spec.get("train") or {}).get("micro_batch", 128))  # Micro-batched fits hold one micro-batch at a time.
    need = need * batch / 128
    need += 10 * batch * context * (model.get("tcn_width") or 0) * (model.get("tcn_blocks") or 0) * repeats * 4 / 2 ** 30  # TCN activations.
    if "gdn" in (model.get("variant") or ""):  # Recurrent states kept for backward (H x K x V = width^2 / 2).
        need += 4 * batch * context * (model.get("te_width") or 0) ** 2 / 2 * (model.get("gdn_layers") or model.get("te_layers") or 0) * repeats * 4 / 2 ** 30
    return need


def _fits_this_gpu(identifier):
    """Rough training memory of a fit (about 2.5 float32 attention matrices per Transformer layer, plus ~4 GB;
    CC25 TCNTE at context 810 measured 7-24 GB) against this GPU's free memory, shared by several workers."""
    import torch
    try:
        spec = read_json(trial_dir(identifier) / "spec.json")
    except (OSError, ValueError):
        return True
    need = _fit_need_gb(spec)
    if need < 3:
        return True
    free, _ = torch.cuda.mem_get_info()
    return need + 4 <= free / 2 ** 30


# Dec 3 (user, Dec 3 2026): guards for the 10M fits, which the GPU worker claim loop checks in addition to the memory check above.
# Every guard falls back to today's behaviour (no guard) on any error, and logs that once per process.
TENM_BUDGET = 10_000_000
TENM_HOURS_FILE = Path(__file__).resolve().parent / "logs" / "drivers" / "gpu_10m_hours"  # Two numbers: hours for context 15, then 30.
TENM_DEFAULT_HOURS = {15: 30.0, 30: 36.0}  # Used when the file is missing or unreadable.
TENM_MIN_HOURS = 1.0  # Dec 20: a 10M fit saves its state when its job ends and a later job continues it, so no 6.5/12.5 h wait (the hours file is still read by old jobs).
TENM_MIN_GB = 3.0                # A fit estimated at least this much is reserved on its GPU (F2).
RESERVATION_SECONDS = 900        # A reservation older than this is ignored (its process is gone, or the fit is long over).
RESERVATION_FOLDER = "gpu_reservations"  # Next to the claims folder, in the runs root.
_GUARD_WARNED = set()


def _guard_warn(label, error):
    if label not in _GUARD_WARNED:
        _GUARD_WARNED.add(label)
        print(utc_now(), f"10M guard '{label}' fell back to today's behaviour: {type(error).__name__}: {error}", flush=True)


def _spec_budget_context(identifier):
    """(budget or None, context) of a queued fit, from its spec's tags (None for fits without a budget tag)."""
    spec = read_json(trial_dir(identifier) / "spec.json")
    return (spec.get("tags") or {}).get("budget"), (spec.get("data") or {}).get("context") or 0


def _tenm_hours_pair():
    """(hours for context 15, hours for context 30) of a 10M fit: logs/drivers/gpu_10m_hours, else TENM_DEFAULT_HOURS."""
    try:
        first, second = (float(value) for value in TENM_HOURS_FILE.read_text().split()[:2])
        return first, second
    except (OSError, ValueError):
        return TENM_DEFAULT_HOURS[15], TENM_DEFAULT_HOURS[30]


def tenm_waits(budget, context, hours_left, hours_pair):
    """F1 decision (pure): True when a fit of this budget and context must wait for a job with more hours left."""
    if budget is None or budget < TENM_BUDGET:
        return False
    return hours_left < (hours_pair[0] if context == 15 else hours_pair[1])


def _tenm_time_short(identifier, hours_left):
    """F1: True when this 10M fit should wait for a job with more hours left (hours_left as the CPU check computes it)."""
    try:
        budget, context = _spec_budget_context(identifier)
        return tenm_waits(budget, context, hours_left, (TENM_MIN_HOURS, TENM_MIN_HOURS))
    except Exception as error:
        _guard_warn("time", error)
        return False


_PROBES = {}  # id -> seed-42 fit? (a fit's seed never changes)


def _is_probe(name):
    identifier = Path(name).stem.split("_")[2]
    if identifier not in _PROBES:
        try:
            _PROBES[identifier] = (read_json(trial_dir(identifier) / "spec.json").get("tags") or {}).get("seed") == 42
        except (OSError, ValueError):
            return False
    return _PROBES[identifier]


def _is_tenm(identifier):
    """True for a queued fit whose spec says budget 10M. Any error: False (today's behaviour)."""
    try:
        budget, _ = _spec_budget_context(identifier)
        return budget is not None and budget >= TENM_BUDGET
    except Exception as error:
        _guard_warn("is_tenm", error)
        return False


def _fits_with_reservations(need_gb, free_gb, reserved_gb):
    """F2 arithmetic: the same margin as _fits_this_gpu, with the other live reservations on this GPU taken out of the free memory."""
    return need_gb + 4 <= free_gb - reserved_gb


def _reserved_gb(folder, gpu, own_pid, now):
    """GB reserved on this GPU by other processes: records younger than RESERVATION_SECONDS whose pid is not own_pid."""
    total = 0.0
    if not folder.exists():
        return total
    for path in folder.glob("*.json"):
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if record.get("gpu") != gpu or record.get("pid") == own_pid:
            continue
        if now - float(record.get("time", 0)) > RESERVATION_SECONDS:
            continue
        total += float(record.get("gb", 0))
    return total


def _reserve_gpu(identifier):
    """F2: for a 10M fit, reserve its estimated GB on this GPU, then recheck free memory with the other reservations counted.
    Returns None (no reservation: not a 10M fit, or any error), the reservation's path (the fit runs; release it when it
    ends), or False (it does not fit now: release nothing, skip the fit)."""
    import torch
    own = None
    try:
        budget, _ = _spec_budget_context(identifier)
        if budget is None or budget < TENM_BUDGET:
            return None
        need = _fit_need_gb(read_json(trial_dir(identifier) / "spec.json"))
        if need < TENM_MIN_GB:
            return None
        folder = RUNS_ROOT / RESERVATION_FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        # Dec 3 (item 3a): keyed on the Slurm job (or the host) and the device: processes of one job sharing a GPU share the key.
        gpu = f"{os.environ.get('SLURM_JOB_ID') or socket.gethostname()}:{torch.cuda.current_device()}"
        now = time.time()
        own = folder / f"{gpu.replace(':', '_')}_{os.getpid()}_{identifier}.json"
        write_json(own, {"gpu": gpu, "gb": round(need, 3), "time": now, "pid": os.getpid(), "id": identifier}, indent=None)
        free = torch.cuda.mem_get_info()[0] / 2 ** 30
        if _fits_with_reservations(need, free, _reserved_gb(folder, gpu, os.getpid(), now)):
            return own
        own.unlink(missing_ok=True)
        return False
    except Exception as error:
        if own is not None:
            own.unlink(missing_ok=True)
        _guard_warn("memory", error)
        return None


def _release_gpu(reservation):
    try:
        reservation.unlink(missing_ok=True)
    except OSError as error:
        _guard_warn("release", error)


def _cpu_hours(identifier):
    """Estimated CPU hours of a trial (resources.cpu_hours, set by the hybrid sweep); 0 if unknown."""
    try:
        return float((read_json(trial_dir(identifier) / "spec.json").get("resources") or {}).get("cpu_hours") or 0)
    except (OSError, ValueError):
        return 0.0


def _gpu_workers_waiting():
    """True when some GPU worker reported itself idle in the last couple of minutes."""
    now = time.time()
    for entry in os.scandir(RUNS_ROOT / "workers"):
        try:
            if now - entry.stat().st_mtime > 120:
                continue
            status = read_json(Path(entry.path))
        except (OSError, ValueError):
            continue
        if status.get("kind") == "gpu" and status.get("state") == "idle":
            return True
    return False


def _cpu_trained(name):
    """Dec 20: True for the queue entry (file name) of a CPU-begun 10M fit (class gpuv16) whose training is complete: a GPU only evaluates it."""
    _, cls, rest = name.split("_", 2)
    return cls == "gpuv16" and (trial_dir(rest[:-5]) / "checkpoint.pt").exists()


def _reclass(identifier, cls):
    """Dec 20: renames the fit's queue entry to class `cls` and returns its path, or None (no entry, a remote one, or it kept moving).
    finish_first renames entries too (new priorities), so a rename that finds its entry gone lists again, up to 5 times. The fit
    keeps exactly one entry (others are removed), and its `queued` marker follows the name."""
    for _ in range(5):
        found = sorted((RUNS_ROOT / "queue").glob(f"*_{identifier}.json"))
        if not found or any(p.name.split("_")[1] == "remote" for p in found):
            return None
        target = found[0].with_name(f"{found[0].name.split('_')[0]}_{cls}_{identifier}.json")
        try:
            os.replace(found[0], target)
        except FileNotFoundError:
            continue
        for extra in found[1:]:
            extra.unlink(missing_ok=True)
        (trial_dir(identifier) / "queued").write_text(target.name, encoding="utf-8")
        return target
    return None


def worker_loop(kind, threads, idle_exit_minutes=30, deadline_hours=46.0):
    """Claim and run queued trials until the queue stays empty or the job deadline nears."""
    import torch
    device_name = "cuda" if kind == "gpu" else "cpu"
    if kind == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU worker without a visible GPU.")
    # CPU workers also take GPU-designated trials, but only after all CPU-suited work (GPU jobs may wait
    # for days on a shared cluster); the device used is recorded in every result.
    # "gpuonly" trials were moved off CPU workers to run on a GPU; no CPU worker takes them.
    # v4 classes (Oct 30): fits needing ModelConfig.pool / micro-batching / strict context; older workers ignore them.
    # v8 (Nov 20): causal final-experiment fits (ModelConfig causal / positions / per_step); older workers ignore them.
    # v9 (Nov 20): fits with a step-weighting scheme (train.step_weights) and per-step F1 curves.
    # v10 (Nov 20): the softsign step weighting (the causal models' scheme).
    # v11 (Nov 25): the interleaved GDN hybrids (variant "igdnte"); workers started before that code ignore them.
    # v12 (Nov 25, ~6:30 PM PST): the interleaved models' second design (ModelConfig.attnres_final); older workers ignore them.
    # v14 (Dec 18, user: bf16 check): fits whose train spec names a precision ("bf16" or explicit "fp32"). A worker started
    # before this code ignores the field and would store a float32 result under a bf16 id, so only GPU workers built
    # from this code take the class; CPU workers never do.
    # v15/v16 (Dec 20): 10M fits that have begun. v15: begun on a GPU, only GPU workers continue it. v16: begun on a CPU job
    # (TETCN_CPU_10M), a CPU or a GPU continues it (a GPU makes it v15). Workers started before this code do not list them.
    accepted = {"gpu": ("gpuv16", "gpuv15", "gpuv14", "gpuv13", "gpuv12", "gpuv11", "gpuv10", "gpuv9", "gpuv8", "gpuv7", "gpuv6", "gpuv5", "gpuv4", "gpu", "any", "gpuv2", "anyv2", "gpuv3", "anyv3", "gpuonly"),
                "cpu": ("cpuv13", "cpuv12", "cpuv11", "cpuv10", "cpuv9", "cpuv8", "cpuv7", "cpuv6", "cpuv5", "cpuv4", "cpu", "cpuv2", "any", "anyv2", "anyv3", "gpu", "gpuv2", "gpuv3")}[kind]
    preferred = {"gpu": ("gpuv16", "gpuv15", "gpuv14", "gpuv13", "gpuv12", "gpuv11", "gpuv10", "gpuv9", "gpuv8", "gpuv7", "gpuv6", "gpuv5", "gpuv4", "gpuonly", "gpu", "gpuv2", "gpuv3"), "cpu": ("cpuv13", "cpuv12", "cpuv11", "cpuv10", "cpuv9", "cpuv8", "cpuv7", "cpuv6", "cpuv5", "cpuv4", "cpu", "cpuv2", "any", "anyv2", "anyv3")}[kind]
    if kind == "gpu" and os.environ.get("TETCN_GPU_SOLO"):
        # A GPU job reserved for fits that need most of a GPU (class "gpuhuge"); no other worker takes them.
        accepted = preferred = ("gpuhuge",)
    status_kind = "gpusolo" if kind == "gpu" and os.environ.get("TETCN_GPU_SOLO") else kind  # Not counted as an idle GPU worker.
    cpu_tenm = kind == "cpu" and bool(os.environ.get("TETCN_CPU_10M"))
    if cpu_tenm:  # Dec 20 (user: CPU jobs for the 10M fits too): only 10M fits, from the back of the GPU order (see below).
        accepted = preferred = ("gpuv16", "gpuv12", "gpuv7")
        status_kind = "cpu10m"  # Not "cpu": no other code treats it as an ordinary CPU worker.
    if kind == "gpu" and os.environ.get("TETCN_GPU_DEDICATED"):
        # User, Nov 19: one GPU worker kept for the 10K and 100K fits on TLS and QUIC (queue class "gpusec").
        # Workers started before this class existed do not know it, so only a dedicated worker takes these entries.
        accepted = preferred = (os.environ["TETCN_GPU_DEDICATED"],)
        status_kind = "gpudedicated"
    queue = RUNS_ROOT / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    (RUNS_ROOT / "workers").mkdir(parents=True, exist_ok=True)  # A CPU worker scans it before any status file is written.
    # User, Nov 20: the next GPU worker to start runs the 10K/100K fits (queue class "gpusmall", in the order of work,
    # cheapest first) for as long as any are queued, then ordinary GPU work. One worker takes the role by renaming
    # a marker <runs>/gpu_roles/next_small* (create one per worker process to hand the role on again).
    small_role = False
    if kind == "gpu" and not os.environ.get("TETCN_GPU_SOLO") and not os.environ.get("TETCN_GPU_DEDICATED"):
        # One marker per worker process (a GPU job runs two): next_small, next_small_2, ...
        for marker in sorted((RUNS_ROOT / "gpu_roles").glob("next_small*")) if (RUNS_ROOT / "gpu_roles").exists() else []:
            try:
                marker.rename(marker.with_name(f"small_taken_{socket.gethostname()}_{os.getpid()}"))
            except FileNotFoundError:
                continue  # Another worker took this one.
            small_role, status_kind = True, "gpusmall"
            print(f"{utc_now()} GPU worker {os.getpid()} dedicated to the 10K/100K queue (gpusmall)", flush=True)
            break
    status_path = RUNS_ROOT / "workers" / f"{socket.gethostname()}_{os.getpid()}.json"
    began, idle_since, done = time.time(), None, 0
    deadline_hours = min(deadline_hours, _slurm_hours_left() - 1.5)  # Stop taking trials well before the job ends.
    current = {"claim": None}

    def heartbeat():
        while True:
            claim = current["claim"]
            if claim is not None:
                try:
                    os.utime(claim)
                except FileNotFoundError:
                    pass
            time.sleep(60)

    threading.Thread(target=heartbeat, daemon=True).start()
    gpu_lost, paused_ids = False, set()
    while time.time() - began < deadline_hours * 3600:
        drain = RUNS_ROOT / "drain"  # Lines of code hashes (or "all"): workers running that code finish and exit.
        if drain.exists() and ({"all", CODE_SHA256} & set(drain.read_text().split())):
            break
        # Names are <priority>_<device>_<id>.json; preferred device classes first, then priority.
        allowed = accepted
        if kind == "cpu" and not cpu_tenm and _gpu_workers_waiting():  # Leave GPU-class trials to idle GPU workers (a CPU 10M job takes none of them).
            allowed = preferred
        small_waiting = False
        if small_role:
            small = [p for p in os.scandir(queue) if p.name.endswith(".json") and p.name.split("_")[1] == "gpusmall"]
            small_waiting = bool(small)
            if small_waiting:
                allowed = ("gpusmall",)
        entries = [p for p in os.scandir(queue) if p.name.endswith(".json") and p.name.split("_")[1] in allowed]
        entries.sort(key=lambda p: (0 if p.name.split("_")[1] in preferred else 1, p.name.split("_")[0], p.name))
        if kind == "gpu":  # Dec 20: a CPU-trained fit that only needs its evaluation goes first (its rank is at the back); stable.
            entries.sort(key=lambda p: not _cpu_trained(p.name))
        if cpu_tenm:  # Fits begun on a CPU first, then the lowest rank (highest number): what the GPUs reach last. 960-981 holds the 10M ranks.
            entries = [p for p in entries if "960" <= p.name[:3] <= "981"]
            entries.sort(key=lambda p: p.name, reverse=True)
            # Then seed 42: the stop rule decides on a rate's five seed-42 fits, so the other fits of a stopped rate are never started.
            entries.sort(key=lambda p: (p.name.split("_")[1] != "gpuv16", not _is_probe(p.name), -int(p.name[:3])))
        claimed = False
        tenm_refused = False  # Dec 3 (item 3b): set by the first refusal of a 10M fit in this pass.
        cpu_held, asked = None, 0  # Dec 20: the claim of a CPU-held fit this GPU worker could take over; CPU-held fits already asked.
        for entry in entries:
            entry = Path(entry.path)
            item = {"id": entry.stem.split("_")[2]}
            if item["id"] in paused_ids:
                continue
            if tenm_refused and device_name == "cuda" and _is_tenm(item["id"]):  # Dec 3 (item 3b): skip the rest of this pass.
                continue
            try:
                held = RUNS_ROOT / "claims" / item["id"]
                if time.time() - held.stat().st_mtime < STALE_CLAIM_SECONDS:
                    if device_name == "cuda" and entry.name.split("_")[1] == "gpuv16":
                        text = _peek(held)
                        asked += text == "yield"  # Fits already asked, over all GPU workers: those CPU jobs are saving already.
                        if cpu_held is None and text == "cpu" and _fits_this_gpu(item["id"]):
                            cpu_held = held
                    continue  # Running elsewhere (a stale claim is taken over by _claim).
            except FileNotFoundError:
                pass
            if (trial_dir(item["id"]) / "result.json").exists():
                entry.unlink(missing_ok=True)
                continue
            hours_left = deadline_hours + 1.5 - (time.time() - began) / 3600
            if cpu_tenm:  # Dec 20: 10M fits only, not trained yet; a packed context-30 epoch can take 2.5 h, so 5 h left is the least.
                if hours_left < 5 or not _is_tenm(item["id"]) or (trial_dir(item["id"]) / "checkpoint.pt").exists():
                    continue
            elif device_name == "cpu" and _cpu_hours(item["id"]) * 1.3 > hours_left:
                continue  # Would not finish before this job's time limit; a younger job takes it.
            # Dec 20: time before memory, so a fit too long for this job never ends the pass for shorter fits (item 3b below).
            if device_name == "cuda" and _tenm_time_short(item["id"], hours_left):  # Dec 3 (F1): 10M fits need hours left.
                continue
            if device_name == "cuda" and not os.environ.get("TETCN_GPU_SOLO") and not _fits_this_gpu(item["id"]):
                tenm_refused = tenm_refused or (_is_tenm(item["id"]) and not _cpu_trained(entry.name))  # Dec 3 (item 3b): a 10M refusal ends 10M attempts in this pass (not a CPU-trained fit's: it needs little).
                continue  # Another worker, on a GPU with room, will take it.
            claim = _claim(item["id"])
            if claim is None:
                continue
            reservation = _reserve_gpu(item["id"]) if device_name == "cuda" else None  # Dec 3 (F2): 10M fits only.
            if reservation is False:
                tenm_refused = tenm_refused or not _cpu_trained(entry.name)  # Dec 3 (item 3b): no more 10M attempts in this pass.
                claim.unlink(missing_ok=True)
                continue
            if (device_name == "cuda" and not os.environ.get("TETCN_GPU_SOLO") or cpu_tenm) and _is_tenm(item["id"]):
                # Dec 20: the class says where the fit has begun (see v15/v16 above); the claim says who holds it.
                entry = _reclass(item["id"], "gpuv16" if cpu_tenm else "gpuv15")
                if entry is None:
                    claim.unlink(missing_ok=True)
                    if reservation:
                        _release_gpu(reservation)
                    continue
                if cpu_tenm:
                    claim.write_text("cpu")  # A GPU worker with nothing to run writes "yield" over it (below).
            current["claim"] = claim
            write_json(status_path, {"state": "running", "trial": item["id"], "since": utc_now(), "done": done, "kind": status_kind})
            try:
                retry, outcome = False, None
                if not (trial_dir(item["id"]) / "result.json").exists():
                    outcome = run_trial(item["id"], device_name, threads)["status"]
                    retry = outcome in ("oom_retry", "gpu_lost", "paused")
                    if outcome == "paused" and cpu_tenm and _peek(claim) == "yield" and not (trial_dir(item["id"]) / "checkpoint.pt").exists():
                        _reclass(item["id"], "gpuv15")  # Dec 20: a GPU asked for it: from now on only GPU workers list it.
                    done += 1
                if not retry:
                    entry.unlink(missing_ok=True)
            finally:
                current["claim"] = None
                claim.unlink(missing_ok=True)
                if reservation:  # Dec 3 (F2): a 10M fit's reservation ends with the fit.
                    _release_gpu(reservation)
            claimed = True
            if outcome == "gpu_lost":
                gpu_lost = True  # This process can no longer use the GPU: stop serving (the trial stays queued).
            elif outcome == "paused":  # Dec 20: saved and released (entry kept); this job takes another fit, not this one again.
                paused_ids.add(item["id"])
            elif retry:
                time.sleep(OOM_BACKOFF_SECONDS)  # Let the GPU's other processes finish or shrink first.
            break
        if not claimed and cpu_held is not None and asked < 4 and not tenm_refused:  # Dec 20: up to 4 asks (one per GPU job); this GPU has nothing to run: the CPU job saves at its next epoch end, then a GPU takes over.
            try:
                with open(cpu_held, "r+", encoding="utf-8") as stream:
                    if stream.read() == "cpu":
                        stream.seek(0)
                        stream.write("yield")
            except OSError:
                pass  # The claim is gone (no file is made): the CPU job has ended.
        if gpu_lost:
            break
        if claimed:
            idle_since = None
            continue
        idle_since = idle_since or time.time()
        if small_waiting:  # 10K/100K fits are queued but running elsewhere: keep the slot for them.
            idle_since = time.time()
        write_json(status_path, {"state": "idle", "since": utc_now(), "done": done, "kind": status_kind})
        if time.time() - idle_since > idle_exit_minutes * 60:
            break
        time.sleep(20)
    write_json(status_path, {"state": "exited", "at": utc_now(), "done": done, "kind": status_kind})


_KNOWN = {}  # study -> (trials.jsonl size, its (id, tags) pairs), see ensure.


def ensure(specs, study, priority=50, wait=True, poll_seconds=30):
    """Queue the specs that have no result yet and (optionally) wait for all of them.

    `specs` are dicts with an optional "tags" entry (recorded in the study's trial list).
    Returns the result records in input order.
    """
    identifiers = []
    study_list = RUNS_ROOT / "studies" / study / "trials.jsonl"
    size = study_list.stat().st_size if study_list.exists() else 0
    cached = _KNOWN.get(study)
    if cached and cached[0] == size:
        known = cached[1]
    else:  # Re-read only when another process appended: a driver calls this once per fit (27k times for lr_wide).
        known = {(r["id"], canonical_json(r.get("tags", {}))) for r in read_jsonl(study_list)}
    for spec in specs:
        identifier = enqueue(spec, priority=priority)
        identifiers.append(identifier)
        key = (identifier, canonical_json(spec.get("tags", {})))
        if key not in known:
            append_jsonl(study_list, {"id": identifier, "tags": spec.get("tags", {}), "added_utc": utc_now()})
            known.add(key)
    _KNOWN[study] = (study_list.stat().st_size if study_list.exists() else 0, known)
    if not wait:
        return identifiers
    pending = set(identifiers)
    last_report = 0
    while True:
        pending = {i for i in pending if not (trial_dir(i) / "result.json").exists()}
        if not pending:
            break
        if time.time() - last_report > 600:
            print(f"[{study}] waiting for {len(pending)} of {len(identifiers)} trials", flush=True)
            last_report = time.time()
        time.sleep(poll_seconds)
    return [trial_result(i) for i in identifiers]


# --------------------------------------------------------------------------- model sizes and trial specs

BASE_PARAMETERS = 25_767           # TCN of main_full.ipynb: the common base of the grid's parameter axis.
BASE_SHAPE = {"te_width": 32, "te_layers": 2, "tcn_width": 32, "tcn_blocks": 4, "context": BASE_SHAPE_CONTEXT}
FEEDFORWARD_RATIO = 4
NUM_HEADS = 4
CC25_TEMPORAL_TRAIN = 17_994       # Training windows of the CC25 temporal split (context 30).

# The models of main_full.ipynb; "_x3" replaces the notebooks' x4 models (about 3x the parameters).
COMPACT_MODELS = {
    "tcn": {"variant": "tcn", "tcn_width": 32, "tcn_blocks": 4},
    "transformer": {"variant": "transformer", "te_width": 32, "te_layers": 2, "feedforward_dim": 128},
    "tetcn": {"variant": "tetcn", "te_width": 24, "te_layers": 2, "feedforward_dim": 96, "tcn_width": 24, "tcn_blocks": 4},
    "tetcn_attention": {"variant": "tetcn_attention", "te_width": 24, "te_layers": 2, "feedforward_dim": 96,
                        "tcn_width": 24, "tcn_blocks": 4},
    "tcnte": {"variant": "tcnte", "te_width": 24, "te_layers": 2, "feedforward_dim": 96, "tcn_width": 24, "tcn_blocks": 4},
}


def full_model_dict(partial, input_features=5, num_classes=7, context=30):
    base = {"variant": partial["variant"], "te_width": 32, "te_layers": 2, "num_heads": NUM_HEADS, "feedforward_dim": 128,
            "tcn_width": 32, "tcn_blocks": 4, "tcn_kernel_size": 3, "tcn_dilations": [], "dropout": 0.10}
    model = {**base, **partial}
    if model["variant"] == "tcn":  # Unused parts are fixed so equal models hash equally.
        model.update(te_width=0, te_layers=0, feedforward_dim=0, num_heads=0)
    if model["variant"] in ("transformer", "gdn", "igdnte"):
        model.update(tcn_width=0, tcn_blocks=0)
    config = ModelConfig(**{**_model_kwargs(model), "input_features": input_features, "num_classes": num_classes,
                            "context": context})
    model["_parameters"] = parameter_count_formula(config)
    return model


def _model_kwargs(model):
    kwargs = {k: v for k, v in model.items() if not k.startswith("_")}
    if kwargs["variant"] == "tcn":
        kwargs.update(te_width=NUM_HEADS, te_layers=1, num_heads=NUM_HEADS, feedforward_dim=1)
    if kwargs["variant"] in ("transformer", "gdn", "igdnte"):
        kwargs.update(tcn_width=1, tcn_blocks=1)
    return kwargs


def x3_model(name):
    """Widen a compact model until it has the multiple of the compact count closest to 3.0.

    All widths grow together as in the notebooks' x4 models. The Transformer width stays a
    multiple of the head count; the feed-forward width starts at 4x the encoder width and,
    for the hybrids (where the head constraint makes width steps coarse), may move by up to
    a quarter of that, in steps of 4, to bring the count closest to 3x.
    """
    compact = full_model_dict(COMPACT_MODELS[name])
    target = 3.0 * compact["_parameters"]
    best = None
    for width in range(8, 200):
        partial = dict(COMPACT_MODELS[name])
        feedforwards = [None]
        if partial["variant"] != "tcn":
            if width % NUM_HEADS:
                continue
            base_ff = FEEDFORWARD_RATIO * width
            hybrid = partial["variant"] != "transformer"
            feedforwards = range(base_ff - base_ff // 4, base_ff + base_ff // 4 + 1, 4) if hybrid else [base_ff]
        for feedforward in feedforwards:
            if feedforward is not None:
                partial.update(te_width=width, feedforward_dim=int(feedforward))
            if partial["variant"] != "transformer":
                partial["tcn_width"] = width
            model = full_model_dict(partial)
            error = abs(math.log(model["_parameters"] / target))
            if best is None or error < best[0]:
                best = (error, model)
    return best[1]


def solve_grid_model(variant, multipliers, target, input_features, num_classes, tolerance=0.10, width_scale=1.0):
    """Model for a grid point: shape from the multipliers, widths nudged (at most x/÷ sqrt 3, jointly)
    so the parameter count lands within ±tolerance of the target. None when impossible.

    `width_scale` (sqrt of the dataset scale) widens the base shape so that, like the parameter
    base, it grows with the dataset; the multipliers and the nudge then apply on top of it.
    """
    context = max(1, int(round(BASE_SHAPE["context"] * multipliers["context"])))
    te_layers = max(1, int(round(BASE_SHAPE["te_layers"] * multipliers.get("te_depth", 1))))
    tcn_blocks = max(1, int(round(BASE_SHAPE["tcn_blocks"] * multipliers.get("tcn_depth", 1))))
    te_width0 = BASE_SHAPE["te_width"] * width_scale * multipliers.get("te_width", 1)
    tcn_width0 = BASE_SHAPE["tcn_width"] * width_scale * multipliers.get("tcn_width", 1)

    def build(factor):
        partial = {"variant": variant}
        if variant != "tcn":
            width = max(NUM_HEADS, int(round(te_width0 * factor / NUM_HEADS)) * NUM_HEADS)
            partial.update(te_width=width, te_layers=te_layers, feedforward_dim=FEEDFORWARD_RATIO * width)
        if variant != "transformer":
            partial.update(tcn_width=max(1, int(round(tcn_width0 * factor))), tcn_blocks=tcn_blocks)
        return full_model_dict(partial, input_features, num_classes, context)

    low, high = 3 ** -0.5, 3 ** 0.5
    candidates = [build(f) for f in np.exp(np.linspace(np.log(low), np.log(high), 241))]
    feasible = [m for m in candidates if abs(m["_parameters"] / target - 1) <= tolerance]
    if not feasible:
        return None, context
    best = min(feasible, key=lambda m: abs(math.log(m["_parameters"] / target)))
    return best, context


def train_settings(schedule, learning_rates, dataset_scale=1.0):
    settings = {"schedule": schedule, "epochs": 25, "batch_size": 128,
                "epoch_samples": int(round(8192 * dataset_scale)), "learning_rates": learning_rates,
                "weight_decay": 1e-4, "gradient_clip": 1.0, "min_delta": 1e-4, "epoch_val_max": EPOCH_VAL_MAX}
    if schedule == "early_stop":
        settings["patience"] = 5
    else:
        settings["warmup_epochs"] = 1
    return settings


def fit_spec(dataset, context, design, split_index, model, train, seed, subset="outer", tags=None):
    spec = {"kind": "fit", "data": {"dataset": dataset, "context": int(context), "design": design,
                                    "split_index": int(split_index), "subset": subset},
            "model": model, "train": train, "seed": int(seed)}
    if tags:
        spec["tags"] = tags
    return spec


def prepare_spec(dataset, context, anchors=False):
    data = {"dataset": dataset, "context": int(context)}
    if anchors:
        data["anchors"] = True
    return {"kind": "prepare", "data": data, "model": {}, "seed": 0, "resources": {"device": "cpuv2" if anchors else "cpu"}}


def design_splits(design):
    return [0] if design == "temporal" else list(range(len(RANDOM_SPLITS["split_seeds"])))


def run_prepare(spec, out_dir, threads, log):
    from filelock import FileLock
    data = spec["data"]
    (DERIVED_ROOT / data["dataset"]).mkdir(parents=True, exist_ok=True)
    with FileLock(str(DERIVED_ROOT / data["dataset"] / "prepare.lock"), timeout=-1):  # One builder per dataset.
        return _run_prepare_locked(data)


def _run_prepare_locked(data):
    dataset, context = data["dataset"], int(data["context"])
    if data.get("anchors"):
        if not (pool_dir(dataset, BASE_SHAPE_CONTEXT) / "splits" / "time_blocks_4" / "info.json").exists():
            _run_prepare_locked({"dataset": dataset, "context": BASE_SHAPE_CONTEXT})
        store = {"cc25": build_cc25_anchor_store, "timeseries24": build_ts24_anchor_store}[dataset]()
        return {"feasible": True, "anchor_store": str(store), "store_info": read_json(store / "info.json"),
                "evaluations": {"prepared": True}}
    if dataset in PPI_DATASETS and context > PPI_LENGTH:
        return {"status_detail": "infeasible: TLS/QUIC flows record at most 30 packets", "feasible": False, "evaluations": {}}
    if dataset in PPI_DATASETS:
        if not (pool_dir(dataset, PPI_LENGTH) / "info.json").exists():
            prepare_dataset(dataset, PPI_LENGTH)
    elif not (pool_dir(dataset, context) / "info.json").exists():
        prepare_dataset(dataset, context)
    pool, steps = resolve_pool(dataset, context)
    built, problems = [], {}
    for design in pool.info["split_designs"]:
        for index in design_splits(design):
            try:
                built.append(str(build_split(pool, design, index, steps)))
            except ValueError as error:
                problems[f"{design}_{index}"] = str(error)
    sizes = {}
    for path in built:
        sizes[Path(path).name] = read_json(Path(path) / "info.json")["sizes"]
    return {"feasible": not problems, "splits": built, "problems": problems, "sizes": sizes, "pool_info": pool.info,
            "evaluations": {"prepared": True}}


def dataset_scale(dataset):
    """sqrt(training windows of the dataset's temporal split / CC25's), for budget and parameter base."""
    if dataset == "cc25":
        return 1.0
    pool, _ = resolve_pool(dataset, 30)
    train = read_json(pool.split_dir("temporal", 0) / "info.json")["sizes"]["outer_train"]
    return math.sqrt(train / CC25_TEMPORAL_TRAIN)


# --------------------------------------------------------------------------- searches
#
# One search routine serves the learning-rate studies and the architecture grid. Cells
# are integer tuples (log3 steps). After the initial cells are scored, the best cell
# must have `steps_beyond` tested cells beyond it in every axis direction; where it
# does not, the next cell straight out (the "frontier") is added, and with `diagonals`
# also the frontier shifted one step along each other axis. This repeats from the new
# best until nothing is added (the rule of main_full_random.ipynb, generalised to k axes).

def score_records(records, metric="capture_balanced_macro_f1", partition="val"):
    """Mean validation score; a failed or diverged fit counts as 0, as in the notebooks."""
    values = []
    for record in records:
        if record and record["status"] == "ok" and partition in record["result"]["evaluations"]:
            values.append(record["result"]["evaluations"][partition]["metrics"][metric])
        else:
            values.append(0.0)
    return float(np.mean(values)) if values else float("nan")


def extend_search(evaluate, initial, bounds, steps_beyond=2, diagonals=True, max_rounds=40, label="", log=print):
    """`evaluate(list of (cell, parent))` -> {cell: score}. Returns (scores, best, additions log)."""
    scores, journal = {}, []
    scores.update(evaluate([(tuple(c), None) for c in initial]))
    dims = len(next(iter(scores)))

    def inside(cell):
        return all(b is None or b[0] <= v <= b[1] for v, b in zip(cell, bounds))

    def best_cell():
        return sorted(scores, key=lambda c: (-scores[c] if np.isfinite(scores[c]) else float("inf"), c))[0]

    for round_index in range(1, max_rounds + 1):
        best = best_cell()
        additions = {}
        for axis in range(dims):
            for direction in (1, -1):
                beyond = 0
                while beyond < steps_beyond:
                    probe = list(best)
                    probe[axis] += direction * (beyond + 1)
                    if tuple(probe) not in scores:
                        break
                    beyond += 1
                if beyond >= steps_beyond:
                    continue
                frontier = list(best)
                frontier[axis] += direction * (beyond + 1)
                if not inside(frontier):
                    continue  # The edge of the grid closes this direction.
                cells = [tuple(frontier)]
                if diagonals:
                    for other in range(dims):
                        if other != axis:
                            for side in (1, -1):
                                shifted = list(frontier)
                                shifted[other] += side
                                cells.append(tuple(shifted))
                for cell in cells:
                    if inside(cell) and cell not in scores and cell not in additions:
                        additions[cell] = best
        if not additions:
            break
        journal.append({"round": round_index, "best_so_far": list(best), "best_score": scores[best],
                        "added": [list(c) for c in additions]})
        log(f"{label} round {round_index}: best {best} ({scores[best]:.4f}); adding {len(additions)}")
        scores.update(evaluate(list(additions.items())))
    return scores, best_cell(), journal


def step_value(step):
    return float(3.0 ** step)


def step_label(step):
    return "x1" if step == 0 else (f"x{3 ** step}" if step > 0 else f"/{3 ** -step}")


class Study:
    """Common bookkeeping: trial list, milestone log and decision files under studies/<name>/."""

    def __init__(self, name, priority):
        self.name, self.priority = name, priority
        self.directory = RUNS_ROOT / "studies" / name
        self.directory.mkdir(parents=True, exist_ok=True)

    def log(self, message):
        line = f"{utc_now()} [{self.name}] {message}"
        print(line, flush=True)
        with (self.directory / "driver.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def milestone(self, title, payload):
        append_jsonl(self.directory / "milestones.jsonl", {"time_utc": utc_now(), "title": title, **json_plain(payload)})
        append_jsonl(RUNS_ROOT / "milestones.jsonl", {"time_utc": utc_now(), "study": self.name, "title": title})
        self.log(f"MILESTONE {title}")

    def run(self, specs, priority=None):
        return ensure(specs, self.name, priority=self.priority if priority is None else priority)


def parallel(function, items, workers=32):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(items)))) as executor:
        return list(executor.map(function, items))


def ensure_prepared(study, dataset, context):
    record = study.run([prepare_spec(dataset, context)], priority=0)[0]
    return record["status"] == "ok" and record["result"].get("feasible", False), record


# ----- learning-rate ladders (1 axis: one shared rate; 2 axes: encoder and TCN rates)

class TooLargeForGPU(Exception):
    pass


def lr_search(study, label, groups, centre, make_specs, initial_steps, diagonals=True):
    """Ladder over log3 steps around `centre` ({group: rate}); `make_specs(rates)` -> specs.

    Returns {"scores", "best_steps", "best_rates", "journal", "records"} with every cell's records.
    """
    records = {}

    def rates_for(cell):
        return {g: centre[g] * step_value(s) for g, s in zip(groups, cell)}

    def evaluate(cells):
        cells = [cell for cell, _ in cells]
        specs = {cell: make_specs(rates_for(cell)) for cell in cells}
        flat = [spec for cell in cells for spec in specs[cell]]
        results = study.run(flat)
        position, scores = 0, {}
        for cell in cells:
            chunk = results[position:position + len(specs[cell])]
            position += len(specs[cell])
            records[cell] = chunk
            scores[cell] = score_records(chunk)
        tried = [r for chunk in records.values() for r in chunk]
        if tried and all(r and r["status"] == "oom" and r.get("too_large") for r in tried):
            raise TooLargeForGPU  # Every learning rate fails the same way: extending the ladder cannot help.
        return scores

    bounds = [(-8, 8)] * len(groups)
    try:
        scores, best, journal = extend_search(evaluate, initial_steps, bounds, steps_beyond=2, diagonals=diagonals,
                                              label=label, log=study.log)
    except TooLargeForGPU:
        scores = {cell: 0.0 for cell in records}
        best, journal = next(iter(records)), [{"stopped": "every fit ran out of memory on its own GPU"}]
    return {"scores": {",".join(map(str, c)): s for c, s in scores.items()}, "best_steps": list(best),
            "best_rates": rates_for(best), "best_score": scores[best], "journal": journal, "records": records,
            "groups": groups, "centre": centre}


def test_summary(records, partition="test", extra_metrics=("capture_balanced_macro_f1_without_kaiji",)):
    rows = []
    for record in records:
        if record and record["status"] == "ok" and partition in record["result"]["evaluations"]:
            m = record["result"]["evaluations"][partition]["metrics"]
            rows.append({"capture_balanced_macro_f1": m["capture_balanced_macro_f1"], "macro_f1": m["macro_f1"],
                         "accuracy": m["accuracy"], **{k: m.get(k) for k in extra_metrics}})
    frame = pd.DataFrame(rows)
    return {f"{k}_mean": float(frame[k].astype(float).mean()) for k in frame.columns} | {"fits": len(rows)} if len(frame) else {"fits": 0}


# ----- stage 1: reproduction of the notebooks on CC25 (x3 instead of x4)

REPRO_SEEDS = [42, 43, 44, 45, 46]
LR_STUDY_SEEDS = [42, 43, 44]
CC25_DESIGNS = ["temporal", "random_windows", "time_blocks"]


def cc25_models():
    models = {name: full_model_dict(COMPACT_MODELS[name]) for name in ["tcn", "transformer", "tetcn", "tetcn_attention"]}
    models.update({"tcn_x3": x3_model("tcn"), "tetcn_x3": x3_model("tetcn"), "transformer_x3": x3_model("transformer")})
    return models


def reproduction_study():
    study = Study("repro_cc25", priority=10)
    ok, record = ensure_prepared(study, "cc25", 30)
    if not ok:
        raise RuntimeError(f"CC25 preparation failed: {record.get('error') or record['result']}")
    models = cc25_models()
    write_json(study.directory / "models.json", models)
    constant = train_settings("early_stop", {"all": 1e-3})
    splits = [(d, i) for d in CC25_DESIGNS for i in design_splits(d)]

    def singles(_):
        specs = [fit_spec("cc25", 30, d, i, models[name], constant, seed,
                          tags={"stage": "singles", "variant": name, "design": d, "split": i})
                 for d, i in splits for name in ["tcn", "transformer", "tetcn", "tetcn_attention", "tcn_x3", "tetcn_x3"]
                 for seed in REPRO_SEEDS]
        study.run(specs)
        study.milestone("single models done", {"fits": len(specs)})

    def stacks(_):
        members = {}
        for d, i in splits:
            for ensemble_seed in REPRO_SEEDS:
                members[(d, i, ensemble_seed)] = [fit_spec("cc25", 30, d, i, models["tetcn"], constant, ensemble_seed * 1000 + m,
                                                           subset="stack", tags={"stage": "stack_member", "design": d, "split": i,
                                                                                 "ensemble_seed": ensemble_seed})
                                                  for m in range(3)]
        study.run([s for group in members.values() for s in group])
        combiners = []
        for (d, i, ensemble_seed), group in members.items():
            combiners.append({"kind": "stack", "data": {"dataset": "cc25", "context": 30, "design": d, "split_index": i},
                              "model": {}, "seed": ensemble_seed, "member_trials": [trial_id({**s, "pipeline_version": PIPELINE_VERSION}) for s in group],
                              "tags": {"stage": "stack", "design": d, "split": i, "ensemble_seed": ensemble_seed}})
        study.run(combiners)
        study.milestone("stacks done", {"stacks": len(combiners)})

    def baselines(_):
        specs = [{"kind": "logistic", "data": {"dataset": "cc25", "context": 30, "design": d, "split_index": i}, "model": {},
                  "seed": 42, "tags": {"stage": "logistic", "design": d, "split": i}} for d, i in splits]
        specs += [{"kind": "periodic", "data": {"dataset": "cc25", "design": "temporal" if i is None else "random_rows",
                                                "split_index": 0 if i is None else i}, "model": {}, "seed": 42,
                   "tags": {"stage": "periodic", "split": i}} for i in [None, 0, 1, 2, 3, 4]]
        study.run(specs)
        study.milestone("baselines done", {"trials": len(specs)})

    def lr_study(_):
        scheduled = lambda rates: train_settings("warmup_linear", rates)
        optimum = {}

        def phase1(job):
            design, name = job
            initial = [[s] for s in range(-3, 3)] + ([[3], [4]] if name == "tcn_x3" else [])
            make = lambda rates: [fit_spec("cc25", 30, design, i, models[name], scheduled(rates), seed,
                                           tags={"stage": "lr_phase1", "variant": name, "design": design, "split": i})
                                  for i in design_splits(design) for seed in LR_STUDY_SEEDS]
            return job, lr_search(study, f"phase1 {design} {name}", ["all"], {"all": 1e-3}, make, initial, diagonals=False)

        for (design, name), outcome in parallel(phase1, [(d, n) for d in CC25_DESIGNS for n in ["tcn_x3", "transformer_x3"]]):
            optimum.setdefault(design, {})[name] = outcome
        write_json(study.directory / "lr_phase1.json", {d: {n: {k: v for k, v in o.items() if k != "records"} for n, o in m.items()}
                                                        for d, m in optimum.items()})
        study.milestone("lr phase 1 done", {d: {n: o["best_rates"] for n, o in m.items()} for d, m in optimum.items()})

        def phase2(design):
            centre = {"encoder": optimum[design]["transformer_x3"]["best_rates"]["all"],
                      "tcn": optimum[design]["tcn_x3"]["best_rates"]["all"]}
            make = lambda rates: [fit_spec("cc25", 30, design, i, models["tetcn_x3"], scheduled(rates), seed,
                                           tags={"stage": "lr_phase2", "variant": "tetcn_x3", "design": design, "split": i})
                                  for i in design_splits(design) for seed in LR_STUDY_SEEDS]
            initial = [[e, t] for e in range(-2, 3) for t in range(-2, 3)]
            return design, lr_search(study, f"phase2 {design} tetcn_x3", ["encoder", "tcn"], centre, make, initial)

        phase2_results = dict(parallel(phase2, CC25_DESIGNS))
        write_json(study.directory / "lr_phase2.json", {d: {k: v for k, v in o.items() if k != "records"} for d, o in phase2_results.items()})
        study.milestone("lr phase 2 done", {d: o["best_rates"] for d, o in phase2_results.items()})

    parallel(lambda f: f(None), [singles, stacks, baselines, lr_study], workers=4)
    study.milestone("reproduction complete", {})


# ----- stage 2: the reversed model (TCN then TE)

GRID_SEEDS = [42, 43, 44, 45, 46]
ALL_DATASETS = [d for d in os.environ.get("TETCN_DATASETS", "cc25,timeseries24,quic22,tls_year22").split(",") if d]
DATASET_PRIORITY = {"cc25": 0, "timeseries24": 1, "quic22": 2, "tls_year22": 3}
FOUR_MODELS = ["tcn", "transformer", "tetcn", "tcnte"]


ANCHORED_DATASETS = ("cc25", "timeseries24", "tls_year22_flows", "quic22_flows")  # Context varies the history before fixed target windows.
# "<dataset>_flows" (user, Nov 12): TLS-Year22 and QUIC22 in CC25's flow-sequence format, built by slurm/flowseq.


def dataset_info(dataset, anchored=False):
    pool, _ = resolve_pool(dataset, 30)
    return pool.X.shape[-1] + (1 if anchored else 0), len(pool.class_names)


def scaled_base_models(dataset):
    """The grid's start point (x1 on every axis): base shape and parameter base, both scaled."""
    features, classes = dataset_info(dataset)
    scale = dataset_scale(dataset)
    target = BASE_PARAMETERS * scale
    models = {}
    for name in FOUR_MODELS:
        model, _ = solve_grid_model(name, {"context": 1}, target, features, classes, width_scale=math.sqrt(scale))
        if model is None:
            raise RuntimeError(f"No base-shape {name} within 10% of {target:.0f} parameters for {dataset}.")
        models[name] = model
    return models


def reverse_study():
    if "cc25" not in ALL_DATASETS:  # Other datasets only (their drivers start when their pools exist).
        parallel(reverse_other_dataset, ALL_DATASETS, workers=3)
        return
    study = Study("reverse", priority=20)
    reproduction = Study("repro_cc25", priority=10)
    # CC25: compact and x3 TCN->TE next to the reproduced models, then its two-rate study.
    models = cc25_models()
    models["tcnte"] = full_model_dict(COMPACT_MODELS["tcnte"])
    models["tcnte_x3"] = x3_model("tcnte")
    constant = train_settings("early_stop", {"all": 1e-3})
    cc25_splits = [(d, i) for d in CC25_DESIGNS for i in design_splits(d)]
    study.run([fit_spec("cc25", 30, d, i, models[name], constant, seed, tags={"stage": "singles", "variant": name, "design": d, "split": i})
               for d, i in cc25_splits for name in ["tcnte", "tcnte_x3"] for seed in REPRO_SEEDS])
    while not (reproduction.directory / "lr_phase1.json").exists():
        time.sleep(120)
    phase1 = read_json(reproduction.directory / "lr_phase1.json")
    scheduled = lambda rates: train_settings("warmup_linear", rates)

    def cc25_phase2(design):
        centre = {"encoder": phase1[design]["transformer_x3"]["best_rates"]["all"], "tcn": phase1[design]["tcn_x3"]["best_rates"]["all"]}
        make = lambda rates: [fit_spec("cc25", 30, design, i, models["tcnte_x3"], scheduled(rates), seed,
                                       tags={"stage": "lr_phase2", "variant": "tcnte_x3", "design": design, "split": i})
                              for i in design_splits(design) for seed in GRID_SEEDS]
        return design, lr_search(study, f"cc25 {design} tcnte_x3", ["encoder", "tcn"], centre, make,
                                 [[e, t] for e in range(-2, 3) for t in range(-2, 3)])

    cc25 = dict(parallel(cc25_phase2, CC25_DESIGNS))
    write_json(study.directory / "cc25_tcnte_phase2.json", {d: {k: v for k, v in o.items() if k != "records"} for d, o in cc25.items()})
    study.milestone("cc25 reversed model done", {d: {"rates": o["best_rates"], "val": o["best_score"]} for d, o in cc25.items()})
    # Other datasets: LR studies of all four models at the grid start point (x1 on every axis; temporal
    # first, then split 0 of the random designs).
    parallel(reverse_other_dataset, [d for d in ALL_DATASETS if d != "cc25"], workers=3)
    study.milestone("reverse stage complete", {})


def reverse_other_dataset(dataset):
    study = Study(f"reverse_{dataset}", priority=20 + DATASET_PRIORITY[dataset])
    ok, record = ensure_prepared(study, dataset, 30)
    if not ok:
        study.milestone("preparation failed", {"error": record.get("error"), "result": record.get("result")})
        return
    scale = dataset_scale(dataset)
    models = scaled_base_models(dataset)
    write_json(study.directory / "models.json", {"scale": scale, "models": models})
    for design in CC25_DESIGNS:
        def single(name):
            make = lambda rates: [fit_spec(dataset, 30, design, 0, models[name], train_settings("warmup_linear", rates, scale), seed,
                                           tags={"stage": "lr", "variant": name, "design": design, "split": 0})
                                  for seed in GRID_SEARCH_SEEDS]
            return name, lr_search(study, f"{dataset} {design} {name}", ["all"], {"all": 1e-3}, make,
                                   [[s] for s in range(-2, 3)], diagonals=False)
        outcomes = dict(parallel(single, ["tcn", "transformer"]))

        def hybrid(name):
            centre = {"encoder": outcomes["transformer"]["best_rates"]["all"], "tcn": outcomes["tcn"]["best_rates"]["all"]}
            make = lambda rates: [fit_spec(dataset, 30, design, 0, models[name], train_settings("warmup_linear", rates, scale), seed,
                                           tags={"stage": "lr", "variant": name, "design": design, "split": 0})
                                  for seed in GRID_SEARCH_SEEDS]
            return name, lr_search(study, f"{dataset} {design} {name}", ["encoder", "tcn"], centre, make,
                                   [[e, t] for e in range(-2, 3) for t in range(-2, 3)])
        outcomes.update(dict(parallel(hybrid, ["tetcn", "tcnte"])))
        write_json(study.directory / f"lr_{design}.json", {n: {k: v for k, v in o.items() if k != "records"} for n, o in outcomes.items()})
        study.milestone(f"{design} done", {n: {"rates": o["best_rates"], "val": o["best_score"]} for n, o in outcomes.items()})


# ----- stage 3: architecture grid by coordinate descent

GRID_AXES = {
    "tcn": ["context", "tcn_depth", "tcn_width", "params"],
    "transformer": ["context", "te_depth", "te_width", "params"],
    "tetcn": ["context", "te_depth", "te_width", "tcn_depth", "tcn_width", "params"],
    "tcnte": ["context", "te_depth", "te_width", "tcn_depth", "tcn_width", "params"],
}
SHAPE_BOUNDS = (-1, 4)   # x1/3, x1, x3, x9, x27, x81
PARAM_BOUNDS = (0, 6)    # x1, x3, x9, x27, x81, x243, x729 of the (scaled) 25,767 base
GRID_SEARCH_SEEDS = [42]  # One seed while searching; the optimum is re-fitted with GRID_SEEDS.


def lr_centre_for(dataset, design, variant):
    """Learning rates of the stage-2 (or reproduction) optimum, the start of every local ladder."""
    if dataset == "cc25":
        repro = RUNS_ROOT / "studies" / "repro_cc25"
        phase1 = read_json(repro / "lr_phase1.json")[design]
        if variant == "tcn":
            return {"all": phase1["tcn_x3"]["best_rates"]["all"]}
        if variant == "transformer":
            return {"all": phase1["transformer_x3"]["best_rates"]["all"]}
        if variant == "tetcn":
            return read_json(repro / "lr_phase2.json")[design]["best_rates"]
        return read_json(RUNS_ROOT / "studies" / "reverse" / "cc25_tcnte_phase2.json")[design]["best_rates"]
    return read_json(RUNS_ROOT / "studies" / f"reverse_{dataset}" / f"lr_{design}.json")[variant]["best_rates"]


def finished(specs):
    """Every spec already has a result (run earlier; asks nothing new of the queue)."""
    return all((trial_dir(trial_id({**spec, "pipeline_version": PIPELINE_VERSION})) / "result.json").exists() for spec in specs)


def grid_fit_spec(dataset, context, design, split_index, model, rates, scale, seed, anchored, tags):
    spec = fit_spec(dataset, context, design, split_index, model, train_settings("warmup_linear", rates, scale), seed, tags=tags)
    if anchored:
        spec["data"]["anchored"] = True
        if design != "temporal" and int(context) > BASE_SHAPE["context"]:
            # User, Oct 29: random-design contexts longer than the base windows overlapped other partitions'
            # flows; these fits use partition-isolated context (and so get new trial ids).
            spec["data"]["isolated_context"] = "strict"
    return spec


def grid_search(dataset, design, variant):
    study = Study(f"grid_{dataset}_{design}_{variant}", priority=30 + DATASET_PRIORITY[dataset])
    axes = GRID_AXES[variant]
    groups = ["all"] if variant in ("tcn", "transformer") else ["encoder", "tcn"]
    anchored = dataset in ANCHORED_DATASETS
    features, classes = dataset_info(dataset, anchored)
    scale = dataset_scale(dataset)
    centre0 = lr_centre_for(dataset, design, variant)
    points, lr_of = {}, {}

    def describe(cell):
        multipliers = {axis: step_value(step) for axis, step in zip(axes, cell)}
        target = BASE_PARAMETERS * multipliers.pop("params") * scale
        model, context = solve_grid_model(variant, multipliers, target, features, classes, width_scale=math.sqrt(scale))
        return multipliers, target, model, context

    def evaluate_point(item):
        cell, parent = item
        multipliers, target, model, context = describe(cell)
        entry = {"cell": list(cell), "labels": {a: step_label(s) for a, s in zip(axes, cell)}, "target_parameters": target,
                 "context": context, "parent": list(parent) if parent else None}
        if model is None:
            entry.update(status="infeasible", reason="no width within x/÷sqrt(3) gives ±10% of the parameter target")
            return cell, float("-inf"), entry
        entry["model"] = model
        entry["anchored"] = anchored
        if anchored:
            ok, record = study.run([prepare_spec(dataset, BASE_SHAPE_CONTEXT, anchors=True)], priority=0)[0]["status"] == "ok", None
        else:
            ok, record = ensure_prepared(study, dataset, context)
        if not ok:
            entry.update(status="infeasible", reason=json.dumps(json_plain((record or {}).get("result") or (record or {}).get("error")))[:500])
            return cell, float("-inf"), entry
        centre = lr_of.get(parent, centre0) if parent else centre0
        make = lambda rates: [grid_fit_spec(dataset, context, design, 0, model, rates, scale, seed, anchored,
                                            {"stage": "grid", "variant": variant, "cell": list(cell)}) for seed in GRID_SEARCH_SEEDS]
        if len(groups) == 1:
            initial = [[s] for s in range(-2, 3)]
        else:  # Two steps out along each axis and one along each diagonal (|e| + |t| <= 2); corners of the
            # 5x5 ladder that earlier code already ran are kept, so finished searches replay unchanged.
            initial = [[e, t] for e in range(-2, 3) for t in range(-2, 3)
                       if abs(e) + abs(t) <= 2 or finished(make({g: centre[g] * step_value(s) for g, s in zip(groups, (e, t))}))]
        outcome = lr_search(study, f"{variant} {cell}", groups, centre, make, initial, diagonals=len(groups) == 2)
        tried = [r for records in outcome["records"].values() for r in records]
        if tried and all(r and r["status"] == "oom" and r.get("too_large") for r in tried):
            # User (Oct 27): a model that does not fit an (otherwise empty) 44 GiB GPU makes the point infeasible.
            entry.update(model=model, status="infeasible", reason="out of memory: the fit alone needs more than a 44 GiB GPU")
            return cell, float("-inf"), entry
        best_records = outcome["records"][tuple(outcome["best_steps"])]
        lr_of[cell] = outcome["best_rates"]
        oom = sum(1 for r in best_records if r["status"] == "oom")
        entry.update(status="ok", val=outcome["best_score"], learning_rates=outcome["best_rates"],
                     lr_cells_tested=len(outcome["scores"]), parameters=model["_parameters"], oom_fits=oom,
                     test=test_summary(best_records), best_trials=[r["id"] for r in best_records])
        append_jsonl(study.directory / "points.jsonl", entry)
        return cell, outcome["best_score"], entry

    def evaluate(items):
        results = parallel(evaluate_point, items, workers=48)
        for cell, score, entry in results:
            points[cell] = entry
            if entry["status"] != "ok":
                append_jsonl(study.directory / "points.jsonl", entry)
        return {cell: score for cell, score, _ in results}

    start = tuple(0 for _ in axes)  # x1 on every axis.
    bounds = [PARAM_BOUNDS if axis == "params" else SHAPE_BOUNDS for axis in axes]
    scores, best, journal = extend_search(evaluate, [start], bounds, steps_beyond=2, diagonals=True,
                                          label=f"grid {dataset} {design} {variant}", log=study.log)
    optimum = points[best]
    summary = {"dataset": dataset, "design": design, "variant": variant, "axes": axes, "optimum": optimum,
               "points_evaluated": len(points), "feasible_points": sum(1 for p in points.values() if p["status"] == "ok"),
               "journal": journal, "dataset_scale": scale}
    # Re-fit the optimum with all five seeds (on all five splits for the random designs); for the random
    # designs also its feasible axis neighbours, with the search seed, on all five splits.
    neighbours = [] if design == "temporal" else [
        c for c in points if points[c]["status"] == "ok" and sum(abs(a - b) for a, b in zip(c, best)) == 1]
    rescored = {}
    for cell, seeds in [(best, GRID_SEEDS)] + [(c, GRID_SEARCH_SEEDS) for c in neighbours]:
        entry = points[cell]
        specs = [grid_fit_spec(dataset, entry["context"], design, i, entry["model"], entry["learning_rates"], scale, seed,
                               anchored, {"stage": "grid_rescore", "variant": variant, "cell": list(cell), "split": i})
                 for i in design_splits(design) for seed in seeds]
        records = study.run(specs)
        rescored[",".join(map(str, cell))] = {"seeds": seeds, "splits": design_splits(design),
                                              "val": score_records(records), "test": test_summary(records)}
    summary["rescored"] = rescored
    write_json(study.directory / "optimum.json", summary)
    study.milestone("optimum found", {"cell": optimum["labels"], "val": optimum.get("val"), "learning_rates": optimum.get("learning_rates"),
                                      "parameters": optimum.get("parameters")})
    return summary


def grid_study():
    def per_variant(dataset, variant):
        # Temporal first, then the random designs; each model moves on to the next design as soon as its
        # own search is done (user, Oct 27: focus on CC25), not when all four models are.
        def run(design):
            studies = RUNS_ROOT / "studies"
            needed = ([studies / "reverse" / "cc25_tcnte_phase2.json", studies / "repro_cc25" / "lr_phase2.json"]
                      if dataset == "cc25" else [studies / f"reverse_{dataset}" / f"lr_{design}.json"])
            while not all(path.exists() for path in needed):
                time.sleep(300)
            grid_search(dataset, design, variant)
        if dataset == "cc25":
            # User, Oct 28 (focus compute on CC25): the two random designs run side by side. Neither search
            # depends on the other (each starts from the reproduction study's learning rates).
            run("temporal")
            parallel(run, CC25_DESIGNS[1:], workers=2)
        else:
            for design in CC25_DESIGNS:
                run(design)
    parallel(lambda job: per_variant(*job), [(d, v) for d in ALL_DATASETS for v in FOUR_MODELS], workers=16)


def all_stages():
    """Everything, in priority order; stages wait on the decisions they depend on."""
    parallel(lambda f: f(), [reproduction_study, reverse_study, grid_study], workers=3)


# --------------------------------------------------------------------------- TCN context x size sweep (Oct 30)
# User request: TCN only, CC25, time blocks and random windows; contexts 15 x 2^k (k = 0..9); five parameter
# counts per context, 4096 x (context / 15) x 2^j (j = 0..4); three runs per point; AdamW at a constant 0.03
# until validation loss stops decreasing; test evaluated with the best-validation-loss checkpoint. Runs start
# from both ends: smallest first on CPU workers, largest first on GPU workers (each fit is queued twice, and
# whichever worker claims it first runs it), until the two meet.

SWEEP_CONTEXTS = [15 * 2 ** k for k in range(10)]
SWEEP_DESIGNS = ["time_blocks", "random_windows", "temporal"]
# User, Oct 31: stop where the input is mostly padding (validation/test inputs under half real flows), and add
# the temporal split (contexts are real contiguous history there, so no isolation is needed or used).
SWEEP_MAX_CONTEXT = {"time_blocks": 120, "random_windows": 60, "temporal": 240}
SWEEP_SEEDS = [42, 43, 44]
SWEEP_BLOCKS = 4
SWEEP_GPU_GB = 12.0   # Micro-batch so one fit's TCN activations stay under this (two workers per GPU).
SWEEP_CPU_GB = 6.0    # Fits estimated above this run on GPU workers only (four workers per 36 GB CPU job).


def sweep_targets(context):
    return [4096 * (context // 15) * 2 ** j for j in range(5)]


def sweep_blocks(context, kernel=3):
    """Blocks whose doubling dilations (1, 2, 4, ...) give a receptive field covering the context; at least
    SWEEP_BLOCKS (user, Oct 30: depth instead of width, so long contexts are reachable)."""
    blocks, field = 0, 1
    while field < context:
        field += 2 * (kernel - 1) * 2 ** blocks
        blocks += 1
    return max(SWEEP_BLOCKS, blocks)


def sweep_model(target, context, features, classes):
    """TCN with full receptive field and the integer width whose parameter count is closest to the target.
    Contexts above 30 pool over real flows only (strict isolation pads them); 15 and 30 never hold padding."""
    best = None
    blocks = sweep_blocks(context)
    extra = {"pool": "masked_mean"} if context > BASE_SHAPE["context"] else {}
    width = max(1, int(math.sqrt(target / (6 * blocks))))  # ~6 x blocks x width^2 parameters.
    for w in range(max(1, int(width * 0.5)), int(width * 2) + 3):
        model = full_model_dict({"variant": "tcn", "tcn_width": w, "tcn_blocks": blocks, **extra}, features, classes, context)
        if best is None or abs(math.log(model["_parameters"] / target)) < abs(math.log(best["_parameters"] / target)):
            best = model
    return best


def sweep_memory_gb(model, context, batch):
    return 10 * batch * context * model["tcn_width"] * model["tcn_blocks"] * 4 / 2 ** 30


def sweep_specs():
    features, classes = dataset_info("cc25", True)
    specs = []
    for design in SWEEP_DESIGNS:
        for context in [c for c in SWEEP_CONTEXTS if c <= SWEEP_MAX_CONTEXT[design]]:
            for target in sweep_targets(context):
                model = sweep_model(target, context, features, classes)
                micro = 128
                while micro > 1 and sweep_memory_gb(model, context, micro) > SWEEP_GPU_GB:
                    micro //= 2
                train = {**train_settings("early_stop", {"all": 0.03}), "epochs": 300, "patience": 5, "monitor": "loss",
                         "micro_batch": micro}
                for seed in SWEEP_SEEDS:
                    spec = fit_spec("cc25", context, design, 0, model, train, seed,
                                    tags={"stage": "tcn_sweep", "design": design, "context": context, "target_parameters": target,
                                          "seed": seed})
                    spec["data"]["anchored"] = True
                    if context > BASE_SHAPE["context"] and design != "temporal":
                        spec["data"]["isolated_context"] = "strict"
                    spec["_cost"] = model["_parameters"] * context
                    spec["_cpu_ok"] = sweep_memory_gb(model, context, micro) <= SWEEP_CPU_GB
                    specs.append(spec)
    return specs


def _queue_ends(study, spec, cpu_ok, cpu_priority, gpu_priority, version, **resources):
    """Queue a fit of queue class `version`: for CPU workers plus one more entry for GPU workers when cpu_ok, else for
    GPU workers only."""
    spec["resources"] = {"device": ("cpu" if cpu_ok else "gpu") + version, **resources}
    identifier = ensure([spec], study.name, priority=cpu_priority if cpu_ok else gpu_priority, wait=False)[0]
    queue = RUNS_ROOT / "queue"
    if cpu_ok and not (trial_dir(identifier) / "result.json").exists() and not list(queue.glob(f"*_gpu{version}_{identifier}.json")):
        write_json(queue / f"{gpu_priority:03d}_gpu{version}_{identifier}.json",
                   {"id": identifier, "device": "gpu" + version, "priority": gpu_priority})
    return identifier


def _wait_for(study, identifiers):
    last = 0
    while True:
        done = sum(1 for i in identifiers if (trial_dir(i) / "result.json").exists())
        if done == len(identifiers):
            break
        if time.time() - last > 1800:
            study.log(f"{done} of {len(identifiers)} fits done")
            last = time.time()
        time.sleep(60)
    study.milestone("sweep complete", {"fits": len(identifiers)})  # The name slurm/final_keeper.sh waits for.


def tcn_sweep():
    study = Study("tcn_sweep_cc25", priority=100)
    specs = sorted(sweep_specs(), key=lambda s: (s["_cost"], s["data"]["design"], s["seed"]))
    identifiers = []
    for rank, spec in enumerate(specs):
        cpu_ok = spec.pop("_cpu_ok")
        spec.pop("_cost")
        gpu_priority = 100 + len(specs) - 1 - rank  # Largest first on GPU workers...
        cpu_priority = 100 + rank                    # ...smallest first on CPU workers.
        identifiers.append(_queue_ends(study, spec, cpu_ok, cpu_priority, gpu_priority, "v4"))  # v4: only workers with this code take them.
    study.log(f"{len(identifiers)} fits queued from both ends ({sum(1 for s in specs if s['resources']['device'] == 'cpuv4')} also on CPU)")
    _wait_for(study, identifiers)


# --------------------------------------------------------------------------- context sweep: TCN, TE, GDN
# User, Oct 31: the TCN context x size grid again, now with AdamW and a linear-decay schedule trained to
# convergence, plus a Transformer encoder (LR 0.01) and a Gated DeltaNet (LR 0.01) on the same grid. One warmup
# epoch, then linear decay to zero over CONTEXT_SWEEP_EPOCHS; the checkpoint is the lowest-validation-loss
# epoch (no early stop). TE/GDN: 2 layers, 4 heads, feed-forward 4 x width, width (a multiple of 4) solved to
# the parameter target.

CONTEXT_SWEEP_VARIANTS = ["tcn", "transformer", "gdn"]
CONTEXT_SWEEP_LR = {"tcn": 0.03, "transformer": 0.01, "gdn": 0.01}
# Horizon check (Oct 31, context_horizon_cc25, 15 points at context 30): 60 -> 120 epochs lowered validation loss
# by a median 14%, 120 -> 240 by 1%; 120 is the converged horizon. The 60-epoch sweep (context_sweep_cc25) stays
# as a reference.
CONTEXT_SWEEP_EPOCHS = 120


def sequence_model(variant, target, context, features, classes):
    """TE or GDN (2 layers, 4 heads, feed-forward 4 x width) with the width closest to the target."""
    extra = {"pool": "masked_mean"} if context > BASE_SHAPE["context"] else {}
    best = None
    for width in range(4, 1025, 4):
        model = full_model_dict({"variant": variant, "te_width": width, "te_layers": 2, "num_heads": 4,
                                 "feedforward_dim": 4 * width, **extra}, features, classes, context)
        if best is None or abs(math.log(model["_parameters"] / target)) < abs(math.log(best["_parameters"] / target)):
            best = model
        if model["_parameters"] > 2 * target:
            break
    return best


def context_sweep_memory_gb(model, context, batch):
    """Rough training memory of one micro-batch: TCN activations, attention maps, or the GDN's per-step states."""
    if model["variant"] == "tcn":
        return sweep_memory_gb(model, context, batch)
    width, layers = model["te_width"], model["te_layers"]
    activations = 12 * batch * context * width * layers * 4 / 2 ** 30  # Projections and the 4 x width feed-forward.
    if model["variant"] == "transformer":
        return activations + 2.5 * layers * batch * model["num_heads"] * context ** 2 * 4 / 2 ** 30
    return activations + 4 * batch * context * (width ** 2 / 2) * layers * 4 / 2 ** 30  # H x K x V = width^2 / 2.


def context_sweep_specs():
    features, classes = dataset_info("cc25", True)
    specs = []
    for variant in CONTEXT_SWEEP_VARIANTS:
        for design in SWEEP_DESIGNS:
            for context in [c for c in SWEEP_CONTEXTS if c <= SWEEP_MAX_CONTEXT[design]]:
                for target in sweep_targets(context):
                    if variant == "tcn":
                        model = sweep_model(target, context, features, classes)
                    else:
                        model = sequence_model(variant, target, context, features, classes)
                    micro = 128
                    while micro > 1 and context_sweep_memory_gb(model, context, micro) > SWEEP_GPU_GB:
                        micro //= 2
                    train = {**train_settings("warmup_linear", {"all": CONTEXT_SWEEP_LR[variant]}),
                             "epochs": CONTEXT_SWEEP_EPOCHS, "monitor": "loss", "micro_batch": micro}
                    for seed in SWEEP_SEEDS:
                        spec = fit_spec("cc25", context, design, 0, model, train, seed,
                                        tags={"stage": "context_sweep", "variant": variant, "design": design, "context": context,
                                              "target_parameters": target, "seed": seed})
                        spec["data"]["anchored"] = True
                        if context > BASE_SHAPE["context"] and design != "temporal":
                            spec["data"]["isolated_context"] = "strict"
                        # The GDN's step-by-step recurrence is slow on CPU: its cost counts four times there.
                        spec["_cost"] = model["_parameters"] * context * (4 if variant == "gdn" else 1)
                        # GDN on CPU: about context x (0.12 + 5.4e-6 x parameters) minutes for 60 epochs (2 threads,
                        # measured Oct 31); GPUs are scarce, so it runs there unless that exceeds 12 hours.
                        cpu_minutes = context * (0.12 + 5.4e-6 * model["_parameters"]) * CONTEXT_SWEEP_EPOCHS / 60
                        spec["_cpu_ok"] = (context_sweep_memory_gb(model, context, micro) <= SWEEP_CPU_GB
                                           and (variant != "gdn" or cpu_minutes <= 720))
                        specs.append(spec)
    return specs


def context_sweep():
    study = Study("context_sweep_cc25" if CONTEXT_SWEEP_EPOCHS == 60 else f"context_sweep_{CONTEXT_SWEEP_EPOCHS}ep_cc25", priority=100)
    specs = sorted(context_sweep_specs(), key=lambda s: (s["_cost"], s["data"]["design"], s["seed"]))
    identifiers = []
    for rank, spec in enumerate(specs):
        cpu_ok = spec.pop("_cpu_ok")
        spec.pop("_cost")
        gpu_priority = 100 + len(specs) - 1 - rank  # Largest first on GPU workers, smallest first on CPU workers.
        cpu_priority = 100 + rank
        identifiers.append(_queue_ends(study, spec, cpu_ok, cpu_priority, gpu_priority, "v5"))  # v5: only workers with the TE/GDN code take them.
    study.log(f"{len(identifiers)} fits queued from both ends ({sum(1 for s in specs if s['resources']['device'] == 'cpuv5')} also on CPU)")
    _wait_for(study, identifiers)


def context_horizon():
    """Convergence check of the context sweep's 60-epoch horizon: seed 42, context 30, the smallest and largest
    size of each model and split, with the decay stretched over 120 and 240 epochs (queued ahead of the sweep)."""
    study = Study("context_horizon_cc25", priority=50)
    specs = []
    for spec in context_sweep_specs():
        steps = sweep_targets(30)
        if spec["seed"] != 42 or spec["data"]["context"] != 30 or spec["tags"]["target_parameters"] not in (steps[0], steps[-1]):
            continue
        for epochs in (120, 240):
            specs.append({**spec, "train": {**spec["train"], "epochs": epochs},
                          "tags": {**spec["tags"], "stage": "context_horizon", "epochs": epochs}})
    identifiers = []
    for spec in specs:
        spec.pop("_cost")
        identifiers.append(_queue_ends(study, spec, spec.pop("_cpu_ok"), 50, 50, "v5"))
    study.log(f"{len(identifiers)} horizon fits queued")
    while not all((trial_dir(i) / "result.json").exists() for i in identifiers):
        time.sleep(60)
    study.milestone("horizon check complete", {"fits": len(identifiers)})


# --------------------------------------------------------------------------- hybrid sweep
# User, Nov 1: the context sweep grid (3 splits, the same contexts, 5 sizes, 3 seeds, 120 epochs, AdamW with one
# warmup epoch then linear decay, lowest-validation-loss checkpoint) for the hybrids TETCN, TCNTE, GDN->TE->TCN
# and GDN->TCN->TE, each with every combination of stage-level skips around its later stages (x + stage(x)):
# 2 + 2 + 4 + 4 = 12 models. One shared width (a multiple of 4) for every stage, solved to the parameter target;
# TE and GDN parts 2 layers, 4 heads, feed-forward 4 x width; TCN depth covers the context as in the TCN sweep.
# Per-part peak learning rates: TCN 0.03, TE and GDN 0.01. GDN runs in chunked form.

HYBRID_VARIANTS = ["tetcn", "tcnte", "gdntetcn", "gdntcnte"]
HYBRID_LR = {"tcn": 0.03, "encoder": 0.01, "gdn": 0.01}
HYBRID_LR_GROUP = {"tcn": "tcn", "te": "encoder", "gdn": "gdn"}


def hybrid_models():
    """(variant, skips) for every hybrid and every subset of its later stages."""
    for variant in HYBRID_VARIANTS:
        later = STAGES[variant][1:]
        for mask in range(2 ** len(later)):
            yield variant, tuple(stage for i, stage in enumerate(later) if mask >> i & 1)


def hybrid_name(variant, skips):
    return variant + "".join(f"+{stage}" for stage in skips)


def hybrid_model(variant, skips, target, context, features, classes):
    extra = {"pool": "masked_mean"} if context > BASE_SHAPE["context"] else {}
    if skips:
        extra["skips"] = list(skips)
    best = None
    for width in range(4, 1025, 4):
        model = full_model_dict({"variant": variant, "te_width": width, "tcn_width": width, "te_layers": 2, "num_heads": 4,
                                 "feedforward_dim": 4 * width, "tcn_blocks": sweep_blocks(context), **extra},
                                features, classes, context)
        if best is None or abs(math.log(model["_parameters"] / target)) < abs(math.log(best["_parameters"] / target)):
            best = model
        if model["_parameters"] > 2 * target:
            break
    return best


def hybrid_memory_gb(model, context, batch):
    """Rough training memory of one micro-batch: TCN activations, attention maps and, for the chunked GDN,
    one state per chunk plus the chunk matrices."""
    width, layers, heads = model["te_width"], model["te_layers"], model["num_heads"]
    stages = STAGES[model["variant"]]
    total = sweep_memory_gb(model, context, batch)
    total += 12 * batch * context * width * layers * 4 / 2 ** 30 * (len(stages) - 1)
    if "te" in stages:
        total += 2.5 * layers * batch * heads * context ** 2 * 4 / 2 ** 30
    if "gdn" in stages:
        chunks = -(-context // GDN_CHUNK)
        total += (4 * batch * chunks * width ** 2 / 2 + 8 * batch * heads * chunks * GDN_CHUNK ** 2) * layers * 4 / 2 ** 30
    return total


def hybrid_cpu_minutes(model, context):
    """CPU minutes of one fit: training-step seconds fitted to the Nov 1 benchmark (slurm/bench/bench_hybrid.py,
    2 threads, batch 128; median error 6%, max 20%), x 64 steps x epochs, x 2.4 for evaluation and four fits
    sharing a node (actual / benchmark ratio of the context sweep's CPU fits)."""
    gdn = "gdn" in STAGES[model["variant"]]
    flows = model["_parameters"] * context
    step = (0.0295 + 1.9e-4 * context + 4.404e-5 * context ** 2 + 2.249e-8 * flows
            + gdn * (3.77e-3 * context + 7.19e-9 * flows))
    return 2.4 * step * 64 * CONTEXT_SWEEP_EPOCHS / 60


def hybrid_sweep_specs():
    features, classes = dataset_info("cc25", True)
    specs = []
    for variant, skips in hybrid_models():
        name = hybrid_name(variant, skips)
        rates = {HYBRID_LR_GROUP[stage]: HYBRID_LR[HYBRID_LR_GROUP[stage]] for stage in STAGES[variant]}
        for design in SWEEP_DESIGNS:
            for context in [c for c in SWEEP_CONTEXTS if c <= SWEEP_MAX_CONTEXT[design]]:
                for target in sweep_targets(context):
                    model = hybrid_model(variant, skips, target, context, features, classes)
                    micro = 128
                    while micro > 1 and hybrid_memory_gb(model, context, micro) > SWEEP_GPU_GB:
                        micro //= 2
                    train = {**train_settings("warmup_linear", rates), "epochs": CONTEXT_SWEEP_EPOCHS, "monitor": "loss",
                             "micro_batch": micro}
                    cpu_minutes = hybrid_cpu_minutes(model, context)
                    for seed in SWEEP_SEEDS:
                        spec = fit_spec("cc25", context, design, 0, model, train, seed,
                                        tags={"stage": "hybrid_sweep", "variant": name, "design": design, "context": context,
                                              "target_parameters": target, "seed": seed})
                        spec["data"]["anchored"] = True
                        if context > BASE_SHAPE["context"] and design != "temporal":
                            spec["data"]["isolated_context"] = "strict"
                        spec["_cost"] = cpu_minutes
                        spec["_cpu_ok"] = hybrid_memory_gb(model, context, micro) <= SWEEP_CPU_GB and cpu_minutes <= HYBRID_CPU_LIMIT
                        specs.append(spec)
    return specs


HYBRID_CPU_LIMIT = 1800  # Fits estimated longer than 30 hours on CPU (jobs last 48) run on GPU workers only.


def hybrid_sweep():
    study = Study("hybrid_sweep_cc25", priority=100)
    specs = sorted(hybrid_sweep_specs(), key=lambda s: (s["_cost"], s["data"]["design"], s["seed"]))
    identifiers = []
    for rank, spec in enumerate(specs):
        cpu_ok = spec.pop("_cpu_ok")
        cpu_hours = round(spec.pop("_cost") / 60, 2)
        # Largest first on GPU workers, smallest first on CPU workers; ranks squeezed into 100-999 because
        # workers sort queue file names as strings (3-digit priorities).
        cpu_priority = 100 + rank * 899 // max(1, len(specs) - 1)
        gpu_priority = 999 - (cpu_priority - 100)
        # v6: only workers with the hybrid/skip code take them; cpu_hours lets CPU workers skip fits that would
        # outlast their job.
        identifiers.append(_queue_ends(study, spec, cpu_ok, cpu_priority, gpu_priority, "v6", cpu_hours=cpu_hours))
    study.log(f"{len(identifiers)} fits queued from both ends ({sum(1 for s in specs if s['resources']['device'] == 'cpuv6')} also on CPU)")
    _wait_for(study, identifiers)


# --------------------------------------------------------------------------- confirmation
# User, Nov 3: confirm the context and hybrid sweep winners on more splits and seeds. Plain TCN, TE and GDN plus
# the two hybrids that beat them (TCNTE with the TE skip; GDN->TCN->TE without skips), each at its best size per
# split design and context, chosen by mean validation F1 of the split-0 sweep fits (seeds 42-44), so the test
# scores stay unselected. Random designs add splits 1-4 (seeds 42-44); temporal has a single split, so it adds
# seeds 45-51. Every fit records training time (total and per epoch) and test inference time per window;
# slurm/bench/bench_confirm.py times the same shapes on fixed hardware.
CONFIRM_MODELS = ["tcn", "transformer", "gdn", "tcnte+te", "gdntcnte"]
CONFIRM_TEMPORAL_SEEDS = list(range(45, 52))


# Dec 3 (user, Dec 3 2026): result statuses that mean the worker could not run the fit, so its point is not scored. Checked
# against the final-stage results on disk (read-only scan, Dec 3): only "ok" occurs. "no_valid_epoch" and "failed" keep
# their scores (-1), and a diverged fit (status ok, flagged in its result) keeps its score.
NOT_RUN_STATUSES = ("oom",)


def _trial_status(identifier):
    record = trial_result(identifier)
    return record.get("status") if record else None


def point_outcome(identifiers, budget):
    """Dec 3: what the finished fits of a learning-rate point say: (fits that did not run, score, spread). Only a 10M fit whose
    status is oom did not run, and its point is not scored. Every other point is scored as before: a failed fit counts -1."""
    unrun = [i for i in identifiers if budget == 10_000_000 and _trial_status(i) in NOT_RUN_STATUSES]
    if unrun:
        return unrun, None, None
    values = [_val_f1(i) for i in identifiers]
    return [], (-1.0 if None in values else sum(values) / len(values)), (0.0 if None in values else statistics.pstdev(values))


def report_unrun(logged, log, key, exponents, rates, unrun):
    """Dec 3: one log line per (setting, point) and driver start, naming the fits and the script that requeues them."""
    if (key, exponents) in logged:
        return
    logged.add((key, exponents))
    log(f"{key} point {rates} NOT SCORED: fits {unrun} did not run (status oom); list them with slurm/requeue_oom.py and requeue with --apply")


def _val_f1(identifier):
    record = trial_result(identifier)
    if not record or record.get("status") != "ok":
        return None
    metrics = (((record.get("result") or {}).get("evaluations") or {}).get("val") or {}).get("metrics") or {}
    return metrics.get("capture_balanced_macro_f1")


def confirm_selection(models=CONFIRM_MODELS):
    """The split-0 sweep specs (seed 42) of each model's best size per design and context, with the val F1."""
    candidates = {}
    for spec in context_sweep_specs() + hybrid_sweep_specs():
        tags = spec["tags"]
        if tags["variant"] in models:
            candidates.setdefault((tags["variant"], tags["design"], tags["context"], tags["target_parameters"]), []).append(spec)
    best = {}
    for (name, design, context, target), specs in candidates.items():
        scores = [_val_f1(trial_id({**{k: v for k, v in s.items() if not k.startswith("_")}, "pipeline_version": PIPELINE_VERSION}))
                  for s in specs]
        if None in scores:
            continue
        score = sum(scores) / len(scores)
        if score > best.get((name, design, context), (-1.0, None))[0]:
            best[(name, design, context)] = (score, next(s for s in specs if s["seed"] == 42))
    return best


def confirm_specs():
    specs = []
    for (name, design, context), (score, base) in sorted(confirm_selection().items()):
        runs = ([(i, seed) for i in design_splits(design)[1:] for seed in SWEEP_SEEDS] if design != "temporal"
                else [(0, seed) for seed in CONFIRM_TEMPORAL_SEEDS])
        model, micro = base["model"], base["train"]["micro_batch"]
        cpu_minutes = hybrid_cpu_minutes(model, context)
        for split, seed in runs:
            spec = {k: v for k, v in base.items() if not k.startswith("_")}
            spec = {**spec, "data": {**spec["data"], "split_index": split}, "seed": seed,
                    "tags": {**spec["tags"], "stage": "confirm", "split": split, "seed": seed, "selection_val_f1": round(score, 4)}}
            spec["_cost"] = cpu_minutes
            spec["_cpu_ok"] = hybrid_memory_gb(model, context, micro) <= SWEEP_CPU_GB and cpu_minutes <= HYBRID_CPU_LIMIT
            specs.append(spec)
    return specs


def confirm():
    study = Study("confirm_cc25", priority=100)
    specs = sorted(confirm_specs(), key=lambda s: (s["_cost"], s["data"]["design"], s["seed"]))
    identifiers = []
    for rank, spec in enumerate(specs):
        cpu_ok = spec.pop("_cpu_ok")
        cpu_hours = round(spec.pop("_cost") / 60, 2)
        cpu_priority = 100 + rank * 899 // max(1, len(specs) - 1)  # As in hybrid_sweep: smallest first on CPU,
        gpu_priority = 999 - (cpu_priority - 100)                   # largest first on GPU.
        identifiers.append(_queue_ends(study, spec, cpu_ok, cpu_priority, gpu_priority, "v6", cpu_hours=cpu_hours))
    study.log(f"{len(identifiers)} fits queued from both ends ({sum(1 for s in specs if s['resources']['device'] == 'cpuv6')} also on CPU)")
    _wait_for(study, identifiers)


# --------------------------------------------------------------------------- learning-rate tuning
# User, Nov 5: re-tune the learning rates of the confirmation models from where they are, in factors of 2 with
# 3 runs per point, extending until the best point has a worse neighbour in every direction. Per model, design
# and context (at the confirmation size, split 0, seeds 42-44), each LR group (one for a single model; tcn,
# encoder and gdn for the hybrids) is an axis on a log2 grid starting at the sweep LRs. A greedy pattern search:
# the best point by mean validation F1 has its x2 and /2 neighbours along every axis run; when one beats it, the
# search moves there. A cell ends when every axis neighbour of its best point is done and none is better. Cells
# advance independently. A fit without a validation F1 (diverged or failed) counts as worse.
LR_TUNE_SEEDS = SWEEP_SEEDS
LR_TUNE_CONTEXTS = (15, 30, 60)  # User, Nov 5: tune at the short contexts only.


def _lr_point_spec(base, exponents, seed, stage="lr_tune"):
    rates = base["train"]["learning_rates"]
    scaled = {group: rate if exponents[i] == 0 else rate * 2.0 ** exponents[i] for i, (group, rate) in enumerate(sorted(rates.items()))}
    spec = {k: v for k, v in base.items() if not k.startswith("_")}
    tags = {**spec["tags"], "stage": stage, "seed": seed, "lr_exponents": list(exponents)}
    return {**spec, "train": {**spec["train"], "learning_rates": scaled}, "seed": seed, "tags": tags}


def _band_share(cpu_minutes):
    """A fit's place inside a priority band, 0 to 1: cheapest first."""
    return min(1.0, math.log1p(cpu_minutes) / math.log1p(HYBRID_CPU_LIMIT))


def _queue_both(study, spec, cpu_minutes, cpu_ok, band=(100, 999), version="v6", gpu_band=None):
    """Queue for CPU (cheapest first) and GPU (dearest first) workers, as the context and hybrid sweeps do, with
    priorities inside band (lower runs first); gpu_band, when given, places the GPU entry in another band."""
    low, high = band
    share = _band_share(cpu_minutes)
    cpu_priority = low + int((high - low) * share)
    gpu_low, gpu_high = gpu_band or band
    gpu_priority = gpu_high - int((gpu_high - gpu_low) * share)
    spec["resources"] = {"device": ("cpu" if cpu_ok else "gpu") + version, "cpu_hours": round(cpu_minutes / 60, 2)}
    identifier = ensure([spec], study.name, priority=cpu_priority if cpu_ok else gpu_priority, wait=False)[0]
    queue = RUNS_ROOT / "queue"
    entry = queue / f"{gpu_priority:03d}_gpu{version}_{identifier}.json"  # Exact name: a glob over a 47k-entry queue per fit stalled lr_wide.
    if cpu_ok and not (trial_dir(identifier) / "result.json").exists() and not entry.exists():
        write_json(entry, {"id": identifier, "device": "gpu" + version, "priority": gpu_priority})
    return identifier


def _axis_neighbours(best):
    return [best[:i] + (best[i] + step,) + best[i + 1:] for i in range(len(best)) for step in (-1, 1)]


def _grid_neighbours(best):
    return [tuple(b + d for b, d in zip(best, delta)) for delta in itertools.product((-1, 0, 1), repeat=len(best)) if any(delta)]


def _lr_search(study, cells, starts, neighbours, stage, seeds=LR_TUNE_SEEDS, initial=None, unit=1, band=None):
    """Runs the start point and its neighbours (or initial(cell)), then the neighbours of each new best point, until
    every neighbour of a cell's best point is done and worse. Exponents count steps of unit log2 from the sweep LRs;
    band(cell) sets a cell's queue priority band."""
    log2 = (lambda exponents: exponents) if unit == 1 else (lambda exponents: tuple(e * unit for e in exponents))
    points = {key: {} for key in cells}   # cell -> exponents -> trial ids
    finished = {}
    last = 0
    while len(finished) < len(cells):
        for key, base in cells.items():
            if key in finished:
                continue
            scores = {}
            for exponents, identifiers in points[key].items():
                if all((trial_dir(i) / "result.json").exists() for i in identifiers):
                    values = [_val_f1(i) for i in identifiers]
                    scores[exponents] = -1.0 if None in values else sum(values) / len(values)
            if not points[key]:
                wanted = initial(key) if initial else [starts[key]] + neighbours(starts[key])
            elif len(scores) < len(points[key]):
                continue  # Expand only from complete rounds, so a late better point never leaves wasted neighbours.
            else:
                best = max(scores, key=scores.get)
                wanted = neighbours(best)
                if all(w in scores for w in wanted):
                    finished[key] = {"best": log2(best), "val_f1": scores[best], "points": len(scores), "start": log2(starts[key]),
                                     "rates": _lr_point_spec(base, log2(best), 42)["train"]["learning_rates"]}
                    study.log(f"{key} done after {len(scores)} points: best exponents {log2(best)} val F1 {scores[best]:.4f}")
                    append_jsonl(study.directory / "decisions.jsonl", {"cell": list(key), **json_plain(finished[key])})
                    continue
            model, context = base["model"], key[2]
            cpu_minutes = hybrid_cpu_minutes(model, context)
            cpu_ok = hybrid_memory_gb(model, context, base["train"]["micro_batch"]) <= SWEEP_CPU_GB and cpu_minutes <= HYBRID_CPU_LIMIT
            for exponents in wanted:
                if exponents not in points[key]:
                    points[key][exponents] = [_queue_both(study, _lr_point_spec(base, log2(exponents), seed, stage), cpu_minutes, cpu_ok,
                                                          band(key) if band else (100, 999))
                                              for seed in seeds]
        if time.time() - last > 1800:
            study.log(f"{len(finished)} of {len(cells)} cells done; {sum(len(p) for p in points.values())} points queued or run")
            last = time.time()
        time.sleep(60)
    study.milestone("sweep complete", {"cells": len(cells)})  # The name slurm/final_keeper.sh waits for.


def lr_tune():
    study = Study("lr_tune_cc25", priority=100)
    cells = {key: base for key, (score, base) in confirm_selection().items() if key[2] in LR_TUNE_CONTEXTS}
    _lr_search(study, cells, {key: (0,) * len(base["train"]["learning_rates"]) for key, base in cells.items()},
               _axis_neighbours, "lr_tune")


# User, Nov 5: tune every hybrid (all 4 stage orders with every skip set, 12 models) the same way, at its best
# hybrid-sweep size per design and context 15/30/60, but over the whole grid: each step runs every point within one
# factor of 2 on all axes at once (3**k - 1 neighbours). Each LR group starts at the rate lr_tune chose for its
# single model at the same design and context (tcn <- TCN, encoder <- TE, gdn <- GDN).
LR_GRID_MODELS = [hybrid_name(variant, skips) for variant, skips in hybrid_models()]
LR_GRID_SINGLE = {"tcn": "tcn", "encoder": "transformer", "gdn": "gdn"}


def lr_grid_cells():
    cells = {key: base for key, (score, base) in confirm_selection(LR_GRID_MODELS).items() if key[2] in LR_TUNE_CONTEXTS}
    tuned = {tuple(d["cell"]): d["best"][0] for d in map(json.loads, open(RUNS_ROOT / "studies" / "lr_tune_cc25" / "decisions.jsonl"))}
    starts = {key: tuple(tuned[(LR_GRID_SINGLE[group], key[1], key[2])] for group in sorted(base["train"]["learning_rates"]))
              for key, base in cells.items()}
    return cells, starts


def lr_grid():
    cells, starts = lr_grid_cells()
    _lr_search(Study("lr_grid_cc25", priority=100), cells, starts, _grid_neighbours, "lr_grid")


# User, Nov 7: confirm the tuned GDN hybrids on the temporal split, where the LR grid's val picks led the tuned TCN by
# +0.013 to +0.016 test F1 (without Kaiji) at contexts 15/30/60, all with 3-seed CIs including 0. At every context:
# the three per-context val picks (gdntetcn+te+tcn at 15, gdntcnte+tcn+te at 30, gdntetcn at 60), the two most
# consistent variants (gdntetcn+te, gdntcnte+te) and the confirmed TCNTE+TE, each at its lr_grid best LRs, against
# the TCN at its lr_tune best LR. Ten fresh seeds (45-54); seeds 42-44 chose every LR, so they are left out.
CONFIRM_T_HYBRIDS = ["gdntetcn+te+tcn", "gdntcnte+tcn+te", "gdntetcn", "gdntetcn+te", "gdntcnte+te", "tcnte+te"]
CONFIRM_T_SEEDS = list(range(45, 55))


def tuned_cells(models=["tcn"] + CONFIRM_T_HYBRIDS, designs=("temporal",)):
    """(model, design, context) -> (base spec, tuned log2 exponents): TCN from lr_tune_cc25, hybrids from lr_grid_cc25."""
    cells = {}
    for study, names in (("lr_tune_cc25", ["tcn"]), ("lr_grid_cc25", CONFIRM_T_HYBRIDS)):
        names = [n for n in names if n in models]
        selection = confirm_selection(names)
        for decision in map(json.loads, open(RUNS_ROOT / "studies" / study / "decisions.jsonl")):
            name, design, context = decision["cell"]
            if name in names and design in designs:
                cells[(name, design, context)] = (selection[(name, design, context)][1], tuple(decision["best"]))
    return cells


def confirm_temporal_cells():
    """(model, context) -> (base spec, tuned exponents) for each temporal confirmation model."""
    return {(name, context): cell for (name, design, context), cell in tuned_cells().items()}


def confirm_temporal():
    study = Study("confirm_temporal_cc25", priority=100)
    identifiers = []
    for (name, context), (base, exponents) in sorted(confirm_temporal_cells().items()):
        model = base["model"]
        cpu_minutes = hybrid_cpu_minutes(model, context)
        cpu_ok = hybrid_memory_gb(model, context, base["train"]["micro_batch"]) <= SWEEP_CPU_GB and cpu_minutes <= HYBRID_CPU_LIMIT
        identifiers += [_queue_both(study, _lr_point_spec(base, exponents, seed, "confirm_temporal"), cpu_minutes, cpu_ok)
                        for seed in CONFIRM_T_SEEDS]
    study.log(f"{len(identifiers)} fits queued ({sum(1 for i in identifiers if (trial_dir(i) / 'result.json').exists())} already done)")
    _wait_for(study, identifiers)


# User, Nov 7: finer and wider learning-rate tuning of the six confirmation hybrids (TCNTE+TE and the five GDN hybrids;
# not the single models) on all three designs at contexts 15/30/60: 54 settings, split 0, five seeds (42-46). First a
# wide scan, a x4 grid from /16 to x16 of the sweep rates on every part (5 points per rate, 125 for 3-part hybrids),
# plus the lr_grid best. Then the lr_grid search with sqrt(2) steps (3**k - 1 neighbours) from the best point so far
# by mean val F1; a setting ends when every sqrt(2) neighbour of its best point is done and worse. Exponents count
# half log2 steps. Temporal fits take the better half of the queue priorities, so temporal settings finish first.
LR_WIDE_SEEDS = list(range(42, 47))
LR_WIDE_SCAN = (-8, -4, 0, 4, 8)  # Half log2 steps: /16, /4, x1, x4, x16.


def lr_wide_cells():
    tuned = tuned_cells(CONFIRM_T_HYBRIDS, ("time_blocks", "random_windows", "temporal"))
    cells = {key: base for key, (base, _) in tuned.items()}
    starts = {key: tuple(2 * e for e in exponents) for key, (_, exponents) in tuned.items()}
    return cells, starts


def lr_wide():
    cells, starts = lr_wide_cells()
    scan = lambda key: [starts[key]] + [p for p in itertools.product(LR_WIDE_SCAN, repeat=len(starts[key])) if p != starts[key]]  # noqa: E731
    band = lambda key: (100, 549) if key[1] == "temporal" else (550, 999)  # noqa: E731
    _lr_search(Study("lr_wide_cc25", priority=100), cells, starts, _grid_neighbours, "lr_wide",
               seeds=LR_WIDE_SEEDS, initial=scan, unit=0.5, band=band)


# User, Nov 8: add seeds 45-46 to every point the single-model tuning (lr_tune_cc25) tried for TE and GDN, so each has
# five seeds like lr_wide, for a better estimate of the seed SD. Expand only where the five-seed means move the best
# point (user): lr_tune's axis search then continues from there with five seeds; where the best stays, its x2 and /2
# neighbours are already done and the setting ends at once. Queued ahead of lr_wide.
LR_TUNE_EXTRA_SEEDS = [45, 46]


def lr_tune_seeds():
    models = ["transformer", "gdn"]
    cells = {key: base for key, (score, base) in confirm_selection(models).items() if key[2] in LR_TUNE_CONTEXTS}
    tried = {key: set() for key in cells}
    for line in open(RUNS_ROOT / "studies" / "lr_tune_cc25" / "trials.jsonl"):
        tags = json.loads(line)["tags"]
        if tags["variant"] in models:
            tried[(tags["variant"], tags["design"], tags["context"])].add(tuple(tags["lr_exponents"]))
    starts = {tuple(d["cell"]): tuple(d["best"]) for d in map(json.loads, open(RUNS_ROOT / "studies" / "lr_tune_cc25" / "decisions.jsonl"))
              if d["cell"][0] in models}
    _lr_search(Study("lr_tune_seeds_cc25", priority=100), cells, starts, _axis_neighbours, "lr_tune",
               seeds=LR_TUNE_SEEDS + LR_TUNE_EXTRA_SEEDS, initial=lambda key: sorted(tried[key]), band=lambda key: (100, 150))


# --------------------------------------------------------------------------- final experiments (Pareto frontiers)
# User, Nov 12 (notes: final_experiments.md): test F1 against parameter count, 10K to 10M parameters by powers
# of 10, contexts 15 and 30, CC25 + TLS-Year22 + QUIC22, for the models in FINAL_MODELS. Split design: random
# windows only, all 5 splits x seeds 42-44 at every learning-rate point (user, Nov 12; first plan was temporal).
# Depth and width grow together: parameters ~ depth x width^2, so each 10x multiplies both by ~2.15; depth
# grows by repeating the whole stage chain (1, 2, 5, 10 repeats), one shared width solved to the budget.
# TE stages: 3 TE layers then an attention-residual layer. GDN hybrid: 3 GDN layers per TE layer (9 per stage). Size inputs
# (packet size; CC25: bytes and bytes per packet) also enter as Fourier features of their value (not base TCN).
# Every model is also run with XGBoost on its pooled features + raw inputs; network + tree nodes then share
# the budget (FINAL_XGB_SHARE of it for the trees).
FINAL_BUDGETS = [10_000, 100_000, 1_000_000, 10_000_000]
FINAL_REPEATS = {10_000: 1, 100_000: 2, 1_000_000: 5, 10_000_000: 10}
FINAL_CONTEXTS = (15, 30)
FINAL_DATASETS = ["cc25", "tls_year22", "quic22"]
FINAL_FOURIER = {"cc25": [1, 2], "tls_year22": [2], "quic22": [2]}  # bytes, bytes/packet; packet size.
# User, Nov 12 (later): only the base models and two hybrids, TETCN and GDN->TE->TCN with skips. "With skip" =
# skips around both later stages (TE and TCN) of GDNTETCN and none for TETCN (confirmed by the user).
FINAL_MODELS = ["tcn", "transformer", "gdn", "tetcn", "gdntetcn+te+tcn"]
# User, Nov 20: causal versions of the three Transformer models, run interleaved with the others on every dataset.
# Their TE layers attend only to earlier steps, have no sinusoidal positions (NoPE) and are trained with a loss at
# every step (the window's label); the window's answer is the last step's. Same sizes as the non-causal models
# (the mask has no parameters). "causal_" + the non-causal name; usual learning-rate rules with the causal TE as
# the encoder's base model; the base causal TE runs at the front of its queue band so its hybrids can start.
FINAL_CAUSAL = "causal_"
FINAL_MODELS += [FINAL_CAUSAL + name for name in ("transformer", "tetcn", "gdntetcn+te+tcn")]
# User, Nov 25 (4:10 AM PST): "Let's add the iGDNTE architecture and its causal variant to the project." The interleaved
# GDN hybrid without TCN (variant "igdnte", parts/p5_models.py) with the skip around each Transformer layer, and its
# causal twin with the causal models' usual settings. Treated like the other GDN hybrids: two learning-rate parts (gdn;
# encoder) that start at the same-size GDN and TE (causal: cTE) rates, the hybrids' queue bands and stop rules, GPU-only
# at 1M. Current sizes and queue class: see the second design below.
FINAL_INTERLEAVED = "igdnte+te"
# User, Nov 25 (~6:15 PM PST): "Lets switch all of them over to ((GDN x1) -> TE) x1 with an Attention Residual at the end. Try
# to keep FF at around 2x and the width similar to TE or GDN alone. If the parameters are too high or too low, please use
# your judgement on how to allocate them to fit the budget. Let's archive current results and set this as our model for
# training." SECOND DESIGN, replacing the first (3 GDN layers -> 1 Transformer layer, three times per repeat, one attention
# residual per repeat), whose results were archived (slurm/final_igdnte_archive.py): per repeat 1 GDN layer -> 1 Transformer
# layer (skip around it); ONE attention residual after the last repeat over the projected input and every layer's output
# (ModelConfig.attnres_final). Size rule (my judgement for "FF around 2x, width similar to TE or GDN"): the feed-forward
# stays between 1.5x and 2.5x the width, the width is solved to the budget (nearest 2x among candidates within 1%), and the
# parameters left over at TE's width go into more (GDN -> TE) pairs: FINAL_INTERLEAVED_REPEATS instead of FINAL_REPEATS.
# With the usual 1 / 2 / 5 repeats the width would land 25-40% above TE's (100 against 72 at 1M); 2 / 3 / 9 pairs keep it
# within about 15% of TE's and GDN's on every dataset. Its single-fit probe (TLS 10K: (GDN x1 -> TE) x1 at width 14, val F1
# 0.785 against 0.529 for the first design) is in final_experiments.md, "Nov 25 ~5:45 PM PST". Queue class v12 (new code).
FINAL_INTERLEAVED_PAIRS = 1           # GDN layer -> Transformer layer pairs per repeat (each repeat is one pair).
FINAL_INTERLEAVED_FF = (1.5, 2.5, 2.0)  # Feed-forward range and preferred multiple of the width.
FINAL_INTERLEAVED_REPEATS = {10_000: 2, 100_000: 3, 1_000_000: 9, 10_000_000: 18}  # 10M: paused unless in FINAL_10M_SETTINGS (Dec 3).
FINAL_MODELS += [FINAL_INTERLEAVED, FINAL_CAUSAL + FINAL_INTERLEAVED]
# User, Nov 25 (~1:15 PM PST): "Please earmark that we may add in TCNTE with a skip. Please build out the diagram and code
# but do not queue any experiments." TCN then Transformer with the skip around the Transformer stage (x + TE(x)), the
# order that beat TE alone in the Nov 1-4 CC25 sweeps (results/hybrid_sweep_table_tcnte.md, results/confirm_table.md).
# Same stage sizes as TETCN (3 Transformer layers + 1 attention residual and 4 TCN blocks per repeat, one shared width;
# the skip has no weights, so its parameter counts equal TETCN's), two learning-rate parts (tcn <- TCN; encoder <- TE,
# causal: cTE). NOT in FINAL_MODELS, so no driver starts or queues it. To activate: add the names below to FINAL_MODELS
# (and FINAL_EARMARKED -> remove), add display names/colours in slurm/final_lr_live.py, results/final_overview.template.html
# and slurm/bench/page_audit.py, rebuild (build.sh) and restart the drivers. Diagram: results/tcnte_earmark.html.
FINAL_EARMARKED = ["tcnte+te", FINAL_CAUSAL + "tcnte+te"]
# User, Nov 27 (~2 PM PST): "Let's build out the code, redraw this, and then run experiments on 100k TLS/QUIC only on CPU."
# iGDNTE with a minimal TCN stem in front (variant "sigdnte", STEM_VARIANTS): after the input projection one depthwise causal
# convolution (kernel 3, one filter per channel) per dilation, each followed by a per-step LayerNorm, ReLU and dropout, with a
# skip around the whole stem; dilations 1, 2 at context 15 (receptive field 7) and 1, 2, 4 at context 30 (15), as the user
# chose. Size rule (user, Nov 27: keep the width, "make the TCN even more minimalist in order to keep FF high"): iGDNTE's
# width, heads and pairs at the same budget; the feed-forward re-solved to the budget within iGDNTE's 1.5-2.5x range.
# Three learning-rate parts (tcn: input projection + stem, start TCN's; gdn; encoder), searched like every hybrid on
# 0.01 x 3^n. Not in FINAL_MODELS: the drivers add only FINAL_STEM_SETTINGS (TLS-Year22 and QUIC22, 100K, context 15),
# CPU only (queue class cpuv13, no GPU entry), and tag the fits stage "final_stem" so the pages and finish_first leave them out.
FINAL_STEM = "sigdnte+te"
FINAL_STEM_STAGE = "final_stem"
FINAL_STEM_DILATIONS = {15: (1, 2), 30: (1, 2, 4)}
FINAL_STEM_SETTINGS = {("tls_year22", 100_000, 15), ("quic22", 100_000, 15)}
FINAL_STEM_CPU_BAND = (300, 320)  # Context-15 100K network fits' CPU tier in finish_first (BUDGET_TIER): ahead of XGBoost and context 30.
# User, Nov 20: the causal models' loss scheme comes from the step-weighting study (slurm/step_weights_study.py); None
# while it runs (their tuning is paused, FINAL_PAUSED_MODELS). Once set, every causal fit trains with it, the 10K causal
# TE search starts at the study's best rate for it on each dataset and context (the study's cTE fits use the same 15
# runs, so its points are reused as search points), and causal CPU entries run right after the study (band 70-99)
# while their GPU entries keep the order of work.
# User, Nov 20 (2:05 AM PST): "use the normalized softsign as the loss weighting for causal models" (see
# step_weight_matrix). Not one of the study's schemes: the 10K causal TE then starts at the TE's tuned rate (in the
# study cTE's best equalled TE's for every scheme on TLS/QUIC). Causal fits queue as class v10 (softsign code).
FINAL_CAUSAL_SCHEME = "softsign"
# User, Nov 20 (2:30 AM PST): on CPU, CC25's remaining work (60-69), then causal tuning ahead of TLS/QUIC tuning:
# QUIC22 then TLS-Year22 at context 15, then the same at context 30.
FINAL_CAUSAL_CPU_BAND = {("quic22", 15): (70, 77), ("tls_year22", 15): (78, 85), ("quic22", 30): (86, 92),
                         ("tls_year22", 30): (93, 99), ("cc25", 15): (93, 99), ("cc25", 30): (93, 99)}
FINAL_CC25_CPU_BAND = (60, 69)
STEPWEIGHTS_STUDY = "stepweights_causal10k"


def final_causal_study_best(dataset, context, scheme):
    """The causal TE's best 10K rates in the step-weighting study for a scheme (validation F1 over complete points)."""
    path = RUNS_ROOT / "studies" / STEPWEIGHTS_STUDY / "trials.jsonl"
    points, seen = {}, set()
    for row in read_jsonl(path):
        tags = row["tags"]
        if row["id"] in seen or tags["variant"] != FINAL_CAUSAL + "transformer" or tags["step_weights"] != scheme \
                or tags["context"] != context:
            continue
        seen.add(row["id"])
        spec = read_json(trial_dir(row["id"]) / "spec.json")
        if spec["data"]["dataset"] != dataset:
            continue
        point = points.setdefault(tuple(tags["lr_exponents"]), {"rates": spec["train"]["learning_rates"], "ids": []})
        point["ids"].append(row["id"])
    scores = {}
    for key, point in points.items():
        values = [_val_f1(i) if (trial_dir(i) / "result.json").exists() else None for i in point["ids"]]
        if values and None not in values:
            scores[key] = sum(values) / len(values)
    return points[max(scores, key=scores.get)]["rates"] if scores else None
FINAL_NO_FOURIER = ("tcn",)  # User: the size encoding for every model except the base TCN.
FINAL_TE_LAYERS = 3      # User, Nov 12: each TE stage = 3 attention (TE) layers then 1 attention residual.
FINAL_GDN_PER_TE = 3     # GDN hybrid: 3 GDN layers per TE layer = 9 per stage.
FINAL_ATTNRES_EVERY = 3
FINAL_XGB_SHARE = 0.25  # Tree nodes' share of the budget in the with-XGBoost arm (user agreed, Nov 12).
# User, Nov 12: no with-XGBoost arm at 10K on TLS and QUIC. One boosting round is one tree per class (depth 3:
# 15 nodes x 180 classes = 2,700 on TLS, 1,575 on QUIC), more than or most of the 2,500-node share.
FINAL_XGB_SKIP = {("tls_year22", 10_000), ("quic22", 10_000)}


def final_arms(dataset, budget):
    """(arm name, network share of the budget) for this dataset and budget."""
    arms = [("network", 1.0)]
    if (dataset, budget) not in FINAL_XGB_SKIP:
        arms.append(("with_xgboost", 1 - FINAL_XGB_SHARE))
    return arms


def final_parts(name):
    """(variant, skips, causal) of a final-experiment model name such as "causal_gdntetcn+te+tcn"."""
    causal = name.startswith(FINAL_CAUSAL)
    variant, *skips = name.removeprefix(FINAL_CAUSAL).split("+")
    return variant, skips, causal


def final_model(name, budget, dataset, context, network_share=1.0):
    """The final-experiment model `name` ("tcn", "gdntetcn+te", ...) whose parameter count is closest to
    network_share x budget on this dataset."""
    variant, skips, causal = final_parts(name)
    if variant in STEM_VARIANTS:
        return final_stem_model(name, budget, dataset, context, network_share)
    stages = STAGES[variant]
    features, classes = dataset_info(dataset, dataset in ANCHORED_DATASETS)
    extra = {} if name in FINAL_NO_FOURIER else {"fourier_features": FINAL_FOURIER[dataset]}
    if causal:
        extra.update(causal=True, positions=False, per_step=True)
    repeats = (FINAL_INTERLEAVED_REPEATS if variant in INTERLEAVED else FINAL_REPEATS)[budget]
    if repeats > 1:
        extra["repeats"] = repeats
    if skips:
        extra["skips"] = skips
    interleaved = variant in INTERLEAVED
    if interleaved:  # Second design (Nov 25 ~6:15 PM PST): 1 GDN -> 1 TE per repeat, one attention residual at the end.
        extra.update(gdn_layers=FINAL_INTERLEAVED_PAIRS, attnres_final=True)
    elif "gdn" in stages and len(stages) > 1:
        extra["gdn_layers"] = FINAL_GDN_PER_TE * FINAL_TE_LAYERS
    if "te" in stages and not interleaved:
        extra["attnres_every"] = FINAL_ATTNRES_EVERY
    # Widths are multiples of the head count, which is coarse at 10K parameters (one width step of a GDN
    # hybrid is +-40%). So the solver may also use 2 heads at widths 6, 10, 14 and move the feed-forward
    # width between 3x and 5x the model width; among candidates within 1% of each other it keeps the
    # feed-forward width nearest 4x.
    target, best, best_key = network_share * budget, None, None
    width = 0
    while width < 4096:
        width += 1 if variant == "tcn" else (2 if width < 16 else 4)
        if variant == "tcn":
            options = [{}]
        else:
            heads = 4 if width % 4 == 0 else 2
            layers = FINAL_INTERLEAVED_PAIRS if interleaved else FINAL_TE_LAYERS if "te" in stages else 2  # Base GDN: 2 per repeat.
            low, high, _ = FINAL_INTERLEAVED_FF if interleaved else (3, 5, 4)
            options = [{"te_width": width, "te_layers": layers, "num_heads": heads, "feedforward_dim": f}
                       for f in range(math.ceil(low * width), int(high * width) + 1, 2 if not interleaved else 1)]
        smallest = None
        for option in options:
            partial = {"variant": variant, "tcn_width": width, "tcn_blocks": sweep_blocks(context), **extra, **option}
            model = full_model_dict(partial, features, classes, context)
            prefer = FINAL_INTERLEAVED_FF[2] if interleaved else 4
            key = (round(abs(math.log(model["_parameters"] / target)), 2), abs(option.get("feedforward_dim", 0) - prefer * width))
            if best is None or key < best_key:
                best, best_key = model, key
            smallest = model["_parameters"] if smallest is None else min(smallest, model["_parameters"])
        if smallest > 2 * target:
            break
    return best


def final_stem_model(name, budget, dataset, context, network_share=1.0):
    """The stem model (FINAL_STEM): iGDNTE's width, heads and pairs at this budget with the depthwise stem added; the
    feed-forward re-solved within FINAL_INTERLEAVED_FF to the budget (among candidates within 1%, nearest 2x)."""
    variant = final_parts(name)[0]
    twin = final_model(name.replace(variant, "igdnte", 1), budget, dataset, context, network_share)
    keep = {k: v for k, v in twin.items() if not k.startswith("_")}
    features, classes = dataset_info(dataset, dataset in ANCHORED_DATASETS)
    width, dilations = keep["te_width"], list(FINAL_STEM_DILATIONS[context])
    low, high, prefer = FINAL_INTERLEAVED_FF
    target, best, best_key = network_share * budget, None, None
    for f in range(math.ceil(low * width), int(high * width) + 1):
        model = full_model_dict({**keep, "variant": variant, "tcn_width": width, "tcn_blocks": len(dilations), "tcn_dilations": dilations,
                                 "feedforward_dim": f}, features, classes, context)
        key = (round(abs(math.log(model["_parameters"] / target)), 2), abs(f - prefer * width))
        if best is None or key < best_key:
            best, best_key = model, key
    return best


# Run order and learning-rate tuning (user, Nov 12). Per dataset, CC25 first, then TLS-Year22, then QUIC22:
#   1. Base models (TCN, TE, GDN) at every budget and context: one learning rate, searched in factors of 3
#      from a start rate until the points one step below and above the best are both done and worse.
#      Start: CC25 10K = the earlier tuned rate (lr_tune_cc25, random windows); a larger budget = the best rate of the
#      next smaller budget (my choice: fewer search steps where fits are dearest); TLS/QUIC = the CC25 final best
#      of the same model, budget and context.
#   2. Hybrids, once the base models of the same budget and context are done: one rate per part, each starting at
#      its base model's best (tcn <- TCN, encoder <- TE, gdn <- GDN); axis search in factors of 3 (one part
#      at a time) until every single-step neighbour of the best point is done and worse.
#   3. With XGBoost: when a setting's search ends, the smaller network (75% of the budget) is fitted at the best
#      rates on the inner training part and XGBoost on the held-out inner part.
# Every point: 5 random-window splits x seeds 42-44 = 15 fits, score = mean validation macro F1. Fits may also run on CPU
# workers where final_cpu_plan allows: CC25 up to 1M and TLS/QUIC up to 100K, except GDN-family models at 1M; 10M runs on
# GPU workers only.
FINAL_SEEDS = [42, 43, 44]
FINAL_DESIGN = "random_windows"
FINAL_SPLITS = [0, 1, 2, 3, 4]
FINAL_RUNS = [(split, seed) for split in FINAL_SPLITS for seed in FINAL_SEEDS]
# Dec 13 (user, Dec 13 2026): "Double it for 10M now": 10M training length 8 -> 16. The length-8 10M fits were archived
# (slurm/final_10m_length_archive.py); stage 1 restarts on the new length with new trial ids (epoch_samples changes, so the
# trial id changes). 10K, 100K and 1M are unchanged. Users: final_spec only. The 10M CPU estimate has its own literal
# (FINAL_10M_CPU_FACTOR), changed by hand to match.
FINAL_LENGTH = {10_000: 1, 100_000: 2, 1_000_000: 4, 10_000_000: 16}  # x 7,680 steps of batch 128.
FINAL_BASE = ["tcn", "transformer", "gdn", FINAL_CAUSAL + "transformer"]
FINAL_BASE_OF_GROUP = {"tcn": "tcn", "encoder": "transformer", "gdn": "gdn"}


def final_base_of(name, group):
    """Base model whose rates a hybrid part starts from (a causal hybrid's encoder: the causal TE)."""
    base = FINAL_BASE_OF_GROUP[group]
    return FINAL_CAUSAL + base if final_parts(name)[2] and base == "transformer" else base


# Dec 3 (user, Dec 3 2026): "I want to start 10M after context 30 finishes enough to allow GPU spots." 10M fits are GPU-only and
# were never measured on CPU. Their CPU-minute estimate only ranks the queue (slurm/finish_first.py): 10x the 1M estimate
# (about 10x the parameters) times 2 (training length 8 against 4). Unmeasured.
# Dec 13 (user, Dec 13 2026: "Double it for 10M now", FINAL_LENGTH 8 -> 16): the factor doubles with it, 20 -> 40 (about 10x
# the parameters times 4, training length 16 against 4). Still unmeasured; the 10M ranks in finish_first keep the 960-968 band.
FINAL_10M_CPU_FACTOR = 40


def final_cpu_minutes(name, budget):
    """Estimated CC25 CPU minutes per fit; a causal model as its non-causal twin. 10M (Dec 3): FINAL_10M_CPU_FACTOR x the 1M estimate."""
    if budget == 10_000_000:
        return FINAL_CPU_MINUTES[name.removeprefix(FINAL_CAUSAL)][1_000_000] * FINAL_10M_CPU_FACTOR
    return FINAL_CPU_MINUTES[name.removeprefix(FINAL_CAUSAL)].get(budget, 10 ** 6)
# User, Nov 13: when CPUs are free, larger fits may run there too (CC25 first: its queue bands come before the
# other datasets'). CC25 up to 1M; TLS/QUIC base models up to 100K (their hybrids stay GPU-only).
FINAL_CPU_BUDGET = {"cc25": 1_000_000, "tls_year22": 100_000, "quic22": 100_000}
# CPU minutes per fit on CC25 at the base training length (2 threads, 4 fits per 10-core job): measured Nov 12-13
# for 10K and 100K; 1M is taken as 10x the 100K time (unmeasured). TLS/QUIC fits measured about 8x CC25's.
FINAL_CPU_MINUTES = {"tcn": {10_000: 4, 100_000: 21, 1_000_000: 210}, "transformer": {10_000: 7, 100_000: 46, 1_000_000: 460},
                     "gdn": {10_000: 11, 100_000: 63, 1_000_000: 630}, "tetcn": {10_000: 9, 100_000: 46, 1_000_000: 460},
                     "gdntetcn+te+tcn": {10_000: 31, 100_000: 131, 1_000_000: 1310},
                     # Second design (Nov 25 ~6:15 PM PST), 1 GDN + 1 Transformer layer per repeat: taken as base GDN's (2 GDN
                     # layers per repeat). Its TLS 10K probe took 11 CPU minutes against 50 for the first design.
                     "igdnte+te": {10_000: 11, 100_000: 63, 1_000_000: 630},
                     # Earmarked (not run): same layers as TETCN in the other order, so taken as TETCN's.
                     "tcnte+te": {10_000: 9, 100_000: 46, 1_000_000: 460},
                     # Stem model (Nov 27): iGDNTE's estimate (the stem adds 0.1-2.5% of the parameters).
                     "sigdnte+te": {10_000: 11, 100_000: 63, 1_000_000: 630}}
FINAL_CPU_HYBRID_BUDGET = 100_000  # Largest hybrid allowed on CPU on TLS/QUIC (user, Nov 19: 10K, then 100K too).
FINAL_LR_STEP = 3.0
# User, Nov 22 (7:50 PM PST): "I want you to rerun the affected settings on 0.01x3^n. However, please use the data from
# these runs to inform the best point to start from. Use your judgement but do not deviate from 0.01x3^n. Additionally,
# align what hasn't started." Until then a search stepped in factors of 3 from its start, and three groups of starts
# (the earlier CC25 tuning's 0.02, 0.08 and 0.005: TE at context 30, GDN at contexts 15 and 30, and everything that
# inherits from them) were not 0.01 x 3^n. From now on every rate of the final experiments is 0.01 x 3^n:
# - slurm/final_regrid.py archived the settings with an off-grid rate (trial rows, decisions) and wrote each one's new
#   start, chosen from its own off-grid results, to <study>/grid_starts.jsonl as whole steps n per part;
# - a setting that starts later gets its start from the usual rules (final_start), snapped to the grid, and is added
#   to the same file, so a restart reproduces the same rates exactly;
# - final_queue refuses any fit whose rates are not on the grid.
FINAL_GRID_BASE = 0.01


def final_grid_steps(rate):
    """n with rate = 0.01 x 3^n (a float; whole when the rate is on the grid)."""
    return math.log(rate / FINAL_GRID_BASE) / math.log(FINAL_LR_STEP)


def final_on_grid(rate):
    """True for a rate on the 0.01 x 3^n grid (to the 4 significant digits rates are stored with)."""
    steps = final_grid_steps(rate)
    return abs(steps - round(steps)) < 0.01


def final_grid_rates(steps):
    """{part: whole steps n} -> {part: 0.01 x 3^n}, unrounded, so final_rates gives the same digits on every restart."""
    return {group: FINAL_GRID_BASE * FINAL_LR_STEP ** int(n) for group, n in steps.items()}


def _final_grid_starts(study):
    """Starts recorded since the re-grid: setting -> {part: whole steps n of 0.01 x 3^n} (the last line per setting)."""
    starts = {}
    path = study.directory / "grid_starts.jsonl"
    for line in read_jsonl(path):
        starts[tuple(line["cell"])] = {group: int(n) for group, n in line["steps"].items()}
    return starts
# User, Nov 13: "focus on 1M and below for now". Settings at these budgets are not started or continued, their
# queued fits were moved to <runs>/queue_paused_10m, and the study does not report complete while any is paused.
# To resume: empty this set, move the entries back into queue/, restart the drivers.
FINAL_PAUSED_BUDGETS = {10_000_000}
# Dec 3 (user, Dec 3 2026): "I want to start 10M after context 30 finishes enough to allow GPU spots." Scope chosen by the user:
# "Context 15/30, best performing models on TLS and QUIC". The 10M budget is resumed ONLY for these settings: the three models
# that were best on both TLS-Year22 and QUIC22 at 1M (GDN, iGDNTE, iGDNcTE), at both contexts. Every other 10M setting, and all
# of CC25 at 10M, stays paused (final_paused). 10M fits run on GPU workers only (final_queue gives them no CPU entry).
FINAL_10M_MODELS = ("gdn", FINAL_INTERLEAVED, FINAL_CAUSAL + FINAL_INTERLEAVED)
FINAL_10M_DATASETS = ("tls_year22", "quic22")
FINAL_10M_CONTEXTS = (15, 30)
FINAL_10M_PLANNED = {(dataset, name, 10_000_000, context)
                     for dataset in FINAL_10M_DATASETS for name in FINAL_10M_MODELS for context in FINAL_10M_CONTEXTS}
# Dec 3 (user, Dec 3 2026): staged. Stage 1 = the two GDN settings on TLS-Year22 (context 15 and 30), to measure the time and
# memory of real 10M fits; stage 2 = stage 1 plus the context-15 settings (7 settings); stage 3 = all twelve planned settings. Only the settings of
# FINAL_10M_STAGE are active (final_paused). slurm/finish_first.py and slurm/bench/page_audit.py keep their own copies of this
# list; slurm/bench/test_finish_first_10m.py fails if they differ.
FINAL_10M_STAGES = {
    1: {("tls_year22", "gdn", 10_000_000, 15), ("tls_year22", "gdn", 10_000_000, 30)},
    3: set(FINAL_10M_PLANNED),
}
# Stage 2 = stage 1 plus the six context-15 settings (stages are cumulative: a stage never drops a setting an earlier stage started).
FINAL_10M_STAGES[2] = FINAL_10M_STAGES[1] | {key for key in FINAL_10M_PLANNED if key[3] == 15}
assert FINAL_10M_STAGES[1] <= FINAL_10M_STAGES[2] <= FINAL_10M_STAGES[3] and FINAL_10M_STAGES[3] == set(FINAL_10M_PLANNED)
# PROCEDURE to raise the stage (Dec 3): 1) change FINAL_10M_STAGE below; 2) make the same change in the literal ACTIVE sets of
# slurm/finish_first.py (FINAL_10M_ACTIVE) and slurm/bench/page_audit.py (RESUMED_10M_SETTINGS); 3) run slurm/bench/test_finish_first_10m.py
# (it fails while the three lists differ); 4) rebuild tetcn.py with ./build.sh; 5) restart slurm/finish_first.py; 6) restart the drivers.
# Dec 13 (user, "Start all 12 now"): stage 3, the procedure above followed (FINAL_10M_ACTIVE and RESUMED_10M_SETTINGS hold the same
# twelve settings; test_finish_first_10m.py checks them).
FINAL_10M_STAGE = 3
FINAL_10M_SETTINGS = FINAL_10M_STAGES[FINAL_10M_STAGE]  # Only these 10M settings run (final_paused).
# User, Nov 20: "nail down a loss scheme before tuning": the causal models' tuning waits for the step-weighting study
# (slurm/step_weights_study.py); their settings are not started or continued and their queued fits sit in
# <runs>/queue_paused_causal. To resume (with the chosen scheme): empty this set, move the entries back, restart drivers.
# User, Nov 20 (2:30 AM PST): causal tuning resumes with softsign weighting, contexts 15 and 30.
FINAL_PAUSED_MODELS = set()


# User, Nov 20: "start with context 15, see how well F1 holds up (we may not even need context 30)": causal models at
# context 30 stay paused (study fits too: held in <runs>/queue_paused_ctx30_study).
FINAL_PAUSED_CAUSAL_CONTEXTS = set()
# User, Nov 24 (5:10 PM PST): "I think we're going to run out of time. Let's focus on context 15 only for the remainder."
# Every context-30 setting (all models, budgets and datasets) is not started or continued; its waiting fits are kept in
# <runs>/queue_paused_ctx30_20261124 (moved there by slurm/finish_first.py on every sweep) and every finished fit and
# tuned result stays. Fits that were running were left to finish. To resume: empty this set, move the entries back into
# queue/, take 30 out of PAUSED_CONTEXTS in slurm/finish_first.py, restart the drivers and finish_first.
FINAL_PAUSED_CONTEXTS = set()
# User, Nov 26 (~9:10 PM PST): "Let's start CPUs on the XGBoost arms and then the context 30 fits." Context 30 runs on CPU only:
# a context-30 setting whose fits may run on CPU (final_cpu_plan) is started or continued again; one that needs a GPU (1M on
# TLS/QUIC, the GDN family at 1M) stays paused. slurm/finish_first.py keeps every context-30 GPU-class entry in
# <runs>/queue_paused_ctx30_20261124 and ranks context-30 CPU entries after the with-XGBoost arms (CPU 900; context 30 950-998).
FINAL_CPU_ONLY_CONTEXTS = {30}
# User, Nov 28 (~12:05 PM PST): "Let's unpause 1M on GPUs but keep it behind context 15 in priority." Context-30 settings at
# these budgets run again (on GPU workers; CC25's CPU-capable ones on both devices); slurm/finish_first.py ranks their GPU
# entries after every context-15 GPU fit, the context-15 with-XGBoost arms included. 10K and 100K stay CPU-only.
FINAL_GPU_RESUMED = {30: {1_000_000}}
# Dec 3: 10M is not listed here. This table is per budget, and the 10M settings resumed on Dec 3 are chosen one by one
# (FINAL_10M_SETTINGS, checked per setting by final_10m_resumed in final_paused).
# User, Nov 20 (11:55 PM PST): "do most of the tuning on Year22 and QUIC": the causal models are tuned on TLS-Year22 and
# QUIC22 only; CC25 keeps the step-weighting study's results.
# User, Nov 20 (5:10 AM PST): "Train the causal models on CC25 as well, use TE rates for cTE and the component rates for
# hybrids" (the start rules of final_start; CC25's 1 SD plateau and 2 SD component rules apply as for its other models).
FINAL_CAUSAL_DATASETS = {"tls_year22", "quic22", "cc25"}
# User, Nov 20 (8:10 AM PST), policy (b): CC25's causal settings follow CC25's 1 SD plateau rule like its other models
# (a round's best with a tried neighbour more than 1 SD below it keeps searching); and the plateau stop also applies to
# these four non-causal TLS/QUIC searches, whatever rule their earlier decisions were made under.
FINAL_PLATEAU_CELLS = {"tls_year22": {("gdntetcn+te+tcn", 10_000, 15), ("gdntetcn+te+tcn", 10_000, 30)},
                       "quic22": {("gdntetcn+te+tcn", 10_000, 15), ("gdntetcn+te+tcn", 10_000, 30)}}
# User, Nov 20 (1:30 AM PST): "For CC25 experiments, we can stop if the best is within a SD of its neighbors." On CC25
# a search also ends after a complete round in which every tried neighbour of the best point (one factor of 3 away in
# one or more parts) is within one SD (of the best point's fits) of it: a flat plateau is not worth extending. Points
# left unfinished by such a stop (no fit queued or running) are set aside. Settings tuned under the earlier rules
# keep their decisions.
FINAL_PLATEAU_DATASETS = {"cc25"}
FINAL_PLATEAU_RULE = "plateau_1sd"
# User, Nov 23 (1:45 AM PST), after seeing that CC25 base models had stopped on the plateau with no rate tried on one
# side of the best (cTE 10K context 15, and the re-run of GDN 100K context 15): "Let's add this only for the base models
# for now", i.e. a worse point in each direction. A base model (TCN, TE, GDN, cTE) no longer stops on the 1 SD plateau:
# on CC25 too its search ends only when the best rate has a worse rate one factor of 3 away on each side. Hybrids keep
# the plateau rule. The driver re-derives every setting on restart, so the base models that had stopped at an edge
# get the missing rate as well.
FINAL_PLATEAU_BASE = False
# User, Nov 20 (1:40 AM PST): "For CC25, if the validation scores of the hybrids with the same LRs as its tuned,
# same-size components is within 2 SD of the best, please mark that as the best rates." Before a CC25 hybrid's search
# ends, its component point (every part at its base model's tuned rate, same budget and context) is run too; when
# its validation F1 is within 2 SD (of the search's best point's fits) of the search's best, it is the setting's best
# (the rates reported, used by the with-XGBoost arm and by the next budget's start).
FINAL_COMPONENT_DATASETS = {"cc25"}
FINAL_COMPONENT_SDS = 2


def final_plateau(scores, spreads):
    """The best point if every tried neighbour of it is within one SD (of the best point's fits) of it, else None."""
    best = max(scores, key=scores.get)
    tried = [n for n in _grid_neighbours(best) if n in scores]
    if tried and all(scores[best] - scores[n] <= spreads[best] for n in tried):
        return best
    return None


def final_component_point(dataset, key, start, finished):
    """Steps (from the start rates) of a CC25 hybrid's component point; "wait" while a component is untuned; else None."""
    name, budget, context = key
    if dataset not in FINAL_COMPONENT_DATASETS or name in FINAL_BASE:
        return None
    steps = []
    for group in sorted(start):
        decision = finished.get((final_base_of(name, group), budget, context))
        if decision is None:
            return "wait"
        steps.append(round(math.log(decision["rates"]["all"] / start[group]) / math.log(FINAL_LR_STEP)))
    return tuple(steps)


def _final_active_ids():
    """Trial ids with a queue entry or a live claim (heartbeat in the last 20 minutes)."""
    active = {entry.name.rsplit(".", 1)[0].split("_")[-1] for entry in (RUNS_ROOT / "queue").iterdir()}
    now = time.time()
    for claim in (RUNS_ROOT / "claims").iterdir():
        try:
            if "." not in claim.name and now - claim.stat().st_mtime < STALE_CLAIM_SECONDS:
                active.add(claim.name)
        except FileNotFoundError:
            pass
    return active


def final_10m_resumed(key, dataset=None):
    """Dec 3: True for a 10M setting the user resumed (FINAL_10M_SETTINGS). Needs the dataset; without it, False."""
    return dataset is not None and (dataset, *key) in FINAL_10M_SETTINGS


def final_paused(key, dataset=None):
    """dataset: needed for the CPU-only contexts and for the resumed 10M settings (without it such a setting counts as paused)."""
    if final_parts(key[0])[0] in STEM_VARIANTS:  # Only the settings the user asked for (FINAL_STEM_SETTINGS).
        return (dataset, *key[1:]) not in FINAL_STEM_SETTINGS
    # Dec 3: the 10M settings in FINAL_10M_SETTINGS are not paused by the budget rule or the CPU-only rule below; every other
    # 10M setting is paused by the budget rule as before.
    resumed = final_10m_resumed(key, dataset)
    if key[2] in FINAL_CPU_ONLY_CONTEXTS and key[1] not in FINAL_GPU_RESUMED.get(key[2], ()) and not resumed \
            and not (dataset and final_cpu_plan(dataset, {"budget": key[1], "variant": key[0]})[1]):
        return True
    return ((key[1] in FINAL_PAUSED_BUDGETS and not resumed) or key[0] in FINAL_PAUSED_MODELS or key[2] in FINAL_PAUSED_CONTEXTS
            or (final_parts(key[0])[2] and key[2] in FINAL_PAUSED_CAUSAL_CONTEXTS))


def final_groups(name):
    stages = STAGES[final_parts(name)[0]]
    return ["all"] if len(stages) == 1 else sorted(HYBRID_LR_GROUP[stage] for stage in stages)


def final_rates(start, exponents):
    """Start rates moved by whole factors of 3, rounded to 4 significant digits (stable trial ids)."""
    return {group: float(f"{start[group] * FINAL_LR_STEP ** e:.4g}") for group, e in zip(sorted(start), exponents)}


def final_spec(dataset, name, budget, context, rates, run, arm="network", exponents=None, length=1, stage="final",
               step_weights=None):
    """step_weights: the per-step loss scheme of a causal model (default FINAL_CAUSAL_SCHEME; "uniform" = the plain
    per-step loss, which adds nothing to the spec)."""
    split, seed = run
    if stage == "final" and final_parts(name)[0] in STEM_VARIANTS:
        stage = FINAL_STEM_STAGE  # Kept out of the pages and finish_first (FINAL_STEM).
    share = dict(final_arms(dataset, budget))[arm]
    model = final_model(name, budget, dataset, context, share)
    scale = FINAL_LENGTH[budget] * length
    train = {**train_settings("warmup_linear", rates), "epochs": CONTEXT_SWEEP_EPOCHS, "monitor": "loss", "micro_batch": 128}
    scheme = step_weights if step_weights is not None else (FINAL_CAUSAL_SCHEME if final_parts(name)[2] else None)
    if scheme not in (None, "uniform"):
        train["step_weights"] = scheme
    if dataset == "cc25":  # 18K training windows: an epoch cannot grow, so the number of epochs does.
        train.update(epochs=CONTEXT_SWEEP_EPOCHS * scale, warmup_epochs=scale)
    else:                  # Millions of windows: longer epochs, so validation still runs 120 times.
        train["epoch_samples"] = 8192 * scale
        # User, Nov 13: per-epoch checkpoint selection on 50,000 validation flows instead of 500,000 (F1 on the
        # 50K sample tracked the 4.5M sample to 0.0016 on 79 TLS fits; the reported scores still use 4.5M).
        train["epoch_val_max"] = 50_000
    tags = {"stage": stage, "arm": arm, "variant": name, "budget": budget, "context": context, "seed": seed,
            "design": FINAL_DESIGN, "split": split}
    if exponents is not None:
        tags["lr_exponents"] = list(exponents)
    if length != 1:
        tags["length"] = length
    spec = fit_spec(dataset, context, FINAL_DESIGN, split, model, train, seed, subset="stack" if arm == "with_xgboost" else "outer", tags=tags)
    if dataset in ANCHORED_DATASETS:
        spec["data"]["anchored"] = True
    if arm == "with_xgboost":
        spec["xgboost"] = {"node_cap": int(round(FINAL_XGB_SHARE * budget)), "max_depth": 3}
    return spec


def final_band(dataset, tags, band):
    """Queue band of a fit (lower runs first). User, Nov 19, the order of work: all of CC25; then on the other
    datasets 10K, 100K individual models, 100K hybrids, 1M individual models, 1M hybrids. TLS and QUIC share
    each band. `band` is the CC25 band the caller asks for; CC25 stays below 900 so it is always ahead."""
    budget, hybrid = tags["budget"], tags["variant"] not in FINAL_BASE
    if tags["variant"] == FINAL_CAUSAL + "transformer":  # User, Nov 20: the base causal TE first, within the rules.
        low = min(band[0], 850) if dataset == "cc25" else (900 if budget <= 10_000 else 920 if budget <= 100_000 else 960)
        return (low, low)
    if dataset == "cc25":
        return (min(band[0], 850), min(band[1], 899))
    if budget <= 10_000:
        return (900, 919)
    if budget <= 100_000:
        return (940, 959) if hybrid else (920, 939)
    return (980, 999) if hybrid else (960, 979)


def final_cpu_plan(dataset, tags):
    """(estimated CPU minutes, may run on CPU) of a fit."""
    budget, name = tags["budget"], tags["variant"]
    cpu_minutes = final_cpu_minutes(name, budget) * (1 if dataset == "cc25" else 8) * tags.get("length", 1)
    cpu_ok = budget <= FINAL_CPU_BUDGET[dataset] and cpu_minutes <= HYBRID_CPU_LIMIT
    if dataset != "cc25" and name not in FINAL_BASE and budget > FINAL_CPU_HYBRID_BUDGET:
        # Nov 12 smoke test: a 100K GDN hybrid needs over 2 h on CPU to score 9M TLS flows.
        # User, Nov 19: the 10K hybrids on TLS and QUIC may run on CPU (the CPUs were idle, the GPUs the bottleneck).
        cpu_ok = False
    if budget >= 1_000_000 and "gdn" in name:
        # Nov 15: a 1M GDN fit takes 11 h on CPU against 30 min on a GPU, and a round waits for its slowest fit;
        # CPU workers had claimed whole rounds before GPU workers could. GDN models at 1M are GPU-only again.
        cpu_ok = False
    if budget >= 10_000_000:
        # Dec 3 (user, Dec 3 2026): "I want to start 10M after context 30 finishes enough to allow GPU spots." A 10M fit would take
        # longer on CPU than a 48-hour job and cannot resume, so it gets GPU entries only: no CPU entry, and no extra classes
        # (gpusec, gpusmall: final_secondary_entry and final_small_entry already return for budgets above 100K).
        cpu_ok = False
    return cpu_minutes, cpu_ok


def final_queue(study, dataset, spec, band):
    budget, name = spec["tags"]["budget"], spec["tags"]["variant"]
    off = {group: rate for group, rate in spec["train"]["learning_rates"].items() if not final_on_grid(rate)}
    if off:  # User, Nov 22: "do not deviate from 0.01x3^n". Nothing off the grid is ever queued.
        raise RuntimeError(f"final_queue refused {dataset} {name} {budget} context {spec['tags']['context']}: rates {off} are off the 0.01 x 3^n grid")
    cpu_minutes, cpu_ok = final_cpu_plan(dataset, spec["tags"])
    if final_parts(name)[0] in STEM_VARIANTS:
        # Nov 27 (user): "run experiments on 100k TLS/QUIC only on CPU". Class cpuv13 (the code that knows the stem), no
        # GPU entry, no extra classes; the with-XGBoost arm after the network fits.
        low, high = FINAL_STEM_CPU_BAND if spec["tags"]["arm"] == "network" else (900, 900)
        priority = low + int((high - low) * _band_share(cpu_minutes))
        spec["resources"] = {"device": "cpuv13", "cpu_hours": round(cpu_minutes / 60, 2)}
        return ensure([spec], study.name, priority=priority, wait=False)[0]
    band = final_context_band(final_band(dataset, spec["tags"], band), spec["tags"]["context"])
    if budget >= 10_000_000:
        # Dec 3: the initial queue prefix of a 10M fit is fixed inside 990-998 (both arms), so it never sits ahead of the
        # context-30 1M fits (950-989) before finish_first's next sweep. The sweep sets the final priority.
        band = (990, 990) if spec["tags"]["context"] == 15 else (991, 991)
    causal = final_parts(name)[2]  # Causal fits need the Nov 20 code: queue class v10 (softsign), which older workers ignore.
    if final_parts(name)[0] in INTERLEAVED:
        # Nov 25: the interleaved models need the code that knows their variant: class v11, and none of the extra
        # entries (gpusec, gpusmall) that carry no code version. The hybrids' bands on both devices.
        # Nov 25 ~6:15 PM PST: the second design (attnres_final) needs class v12.
        return _queue_both(study, spec, cpu_minutes, cpu_ok, band, version="v12")
    if causal:  # User, Nov 20: causal work first on CPU (after the step-weighting study); GPU keeps the order of work.
        cpu_band = FINAL_CAUSAL_CPU_BAND[(dataset, spec["tags"]["context"])]
        if dataset == "cc25" and cpu_minutes <= 60:
            # User, Nov 20 (5:55 AM PST): "prioritize completed searches by 9 AM": CC25's quick one-round causal settings
            # (10K, and 100K except GDNcTETCN) go first on CPU.
            cpu_band = (40, 49)
        identifier = _queue_both(study, spec, cpu_minutes, cpu_ok, final_context_band(cpu_band, spec["tags"]["context"]), version="v10", gpu_band=band)
    elif dataset == "cc25":  # CC25's last settings (component points, with-XGBoost fits) first on CPU; GPU keeps its order.
        identifier = _queue_both(study, spec, cpu_minutes, cpu_ok, final_context_band(FINAL_CC25_CPU_BAND, spec["tags"]["context"]), version="v7", gpu_band=band)
    else:
        identifier = _queue_both(study, spec, cpu_minutes, cpu_ok, band, version="v7")
    final_secondary_entry(dataset, identifier, spec["tags"])  # Causal ones too (Nov 20): the gpusec worker runs the softsign code.
    if not causal:  # The gpusmall class has no code version: a GPU worker started before the softsign code would fail.
        final_small_entry(identifier, spec["tags"], cpu_minutes, band)
    return identifier


FINAL_SMALL_CLASS = "gpusmall"


def final_small_entry(identifier, tags, cpu_minutes, band):
    """User, Nov 20: one GPU worker runs through the 10K and 100K fits of every dataset, causal ones included, in the
    order of work (the fit's queue band: CC25, then TLS/QUIC 10K, 100K single models, 100K hybrids; the base causal TE
    at the front of its band), cheapest first within a band. Its queue class is taken only by the worker holding the
    gpusmall role (see worker_loop); the fit keeps its ordinary CPU and GPU entries too."""
    if tags["budget"] > 100_000 or (trial_dir(identifier) / "result.json").exists():
        return False
    low, high = band
    priority = low + int((high - low) * _band_share(cpu_minutes))
    entry = RUNS_ROOT / "queue" / f"{priority:03d}_{FINAL_SMALL_CLASS}_{identifier}.json"
    if not entry.exists():
        write_json(entry, {"id": identifier, "device": FINAL_SMALL_CLASS, "priority": priority})
    return True


FINAL_SECONDARY_CLASS = "gpusec"


def final_context_priority(priority, context):
    """User, Nov 20 (10:10 AM PST): "focus future runs on context 15": every queue keeps its order within a context, but
    all context-15 work (priorities 0-499) comes before all context-30 work (500-999)."""
    return int(priority) // 2 + (500 if int(context) == 30 else 0)


def final_context_band(band, context):
    return tuple(final_context_priority(b, context) for b in band)


def final_secondary_entry(dataset, identifier, tags):
    """User, Nov 19: one GPU worker is dedicated to the 10K and 100K fits on TLS and QUIC. Those fits get one more
    queue entry, of a class only that worker takes (10K before 100K, with-XGBoost fits after the searches)."""
    if dataset == "cc25" or tags["budget"] > 100_000 or (trial_dir(identifier) / "result.json").exists():
        return False
    if final_parts(tags["variant"])[2]:
        # User, Nov 20 (2:55 AM PST): this worker (it runs the softsign code) takes the causal models next, ahead of its
        # other entries: cTE first, then the causal hybrids; 10K before 100K, context 15 before 30, QUIC before TLS.
        priority = ((40 if tags["variant"] == FINAL_CAUSAL + "transformer" else 60) + (10 if tags["budget"] > 10_000 else 0)
                    + (4 if int(tags["context"]) == 30 else 0) + (2 if dataset == "tls_year22" else 0)
                    + (1 if "gdn" in tags["variant"] else 0) + (100 if tags.get("arm") == "with_xgboost" else 0))
    else:
        priority = ((100 if tags["budget"] <= 10_000 else 300 if tags["variant"] in FINAL_BASE else 500)
                    + (100 if tags.get("arm") == "with_xgboost" else 0) + int(tags["context"]))
    priority = final_context_priority(priority, tags["context"])
    entry = RUNS_ROOT / "queue" / f"{priority:03d}_{FINAL_SECONDARY_CLASS}_{identifier}.json"
    for old in (100, 500, 700):  # Entries written under the first numbering (Nov 19).
        (RUNS_ROOT / "queue" / f"{old + int(tags['context']):03d}_{FINAL_SECONDARY_CLASS}_{identifier}.json").unlink(missing_ok=True)
    if not entry.exists():
        write_json(entry, {"id": identifier, "device": FINAL_SECONDARY_CLASS, "priority": priority})
    return True


# User, Nov 22: "predict the optimal starting points for larger architectures and start the searches from there.
# It's ok to have a few start points if well justified." A setting no longer waits for the settings its start comes
# from: an untuned base model's rate is predicted from the trend in the tuned ones, so hybrids and causal models
# start at once, side by side with their components (their search still runs as usual around the start).
# Evidence (Nov 22, every tuned TLS/QUIC setting; steps are factors of 3):
# - Base models: the best rate fell by one step per 10x parameters in 12 of 13 size steps (TCN 0.03 -> 0.01 -> 0.0033,
#   TE 0.01 -> 0.0033 -> 0.0011, GDN 0.027 -> 0.0089), and the three 1M searches started that way ended at their start.
# - Causal TE: the TE's best in 4 of 4 settings at context 15, the same or one step higher at context 30.
# - TETCN: exactly its components' same-size bests in 6 of 6; causal TETCN in 3 of 6 and within one step otherwise.
# - GDN hybrids (causal or not): the TCN part one or two steps above the TCN's own best in 7 of 7 searches, the TE
#   part at the components' rate, the GDN part one step lower at 10K (4 of 4) and level at 100K (3 of 3).
FINAL_PREDICTED_STEPS_PER_BUDGET = -1  # Steps of the best rate per 10x parameters (base models).
FINAL_OFFSET_DATASETS = {"tls_year22", "quic22"}


def final_start_offsets(dataset, name, budget):
    """Steps (factors of 3) from the same-size components' rates to a hybrid's start, by learning-rate group."""
    # User, Nov 30: "use the pattern to inform starting points in the future." Pattern in the 51 tuned TLS/QUIC hybrid
    # settings (tuned rate of a part against its component model's own tuned rate, in steps of 3; final_experiments.md,
    # "Nov 30 ~5:30 PM PST"): the Transformer part never moved (51 of 51); the GDN part ended one step lower in 16 of 29
    # (GDNTETCN family: 10K 4 of 5, 100K 1 of 4, 1M 0 of 4; iGDNTE family: 10K 6 of 8, 100K 4 of 4, 1M 1 of 4); the TCN part
    # of the GDNTETCN family ended higher (10K +1 or +2 in 4 of 5, 100K +2 in 4 of 4, 1M +1 or +2 in 2 of 4) and TETCN's
    # stayed (19 of 22). CC25 hybrids kept their components' rates (28 of 30). Applies to settings that have not started:
    # a started setting keeps the start recorded in grid_starts.jsonl.
    if dataset in FINAL_OFFSET_DATASETS:
        variant = final_parts(name)[0]
        if variant == "gdntetcn":
            return {"gdn": -1, "tcn": 1} if budget <= 10_000 else {"tcn": 2} if budget <= 100_000 else {"tcn": 1}
        if variant == "igdnte":
            return {"gdn": -1} if budget <= 100_000 else {}
    return {}


_FINAL_DISK_RATES = {}


def _final_disk_rates(dataset):
    """Rates of the latest decision on disk for every setting of a dataset (re-read when the file grows)."""
    path = RUNS_ROOT / "studies" / f"final_{dataset}" / "decisions.jsonl"
    size = path.stat().st_size if path.exists() else 0
    cached = _FINAL_DISK_RATES.get(dataset)
    if cached is None or cached[0] != size:
        rates = {tuple(d["cell"]): d["rates"] for d in map(json.loads, open(path))} if size else {}
        _FINAL_DISK_RATES[dataset] = cached = (size, rates)
    return cached[1]


_FINAL_GRID_RECORD = {}


def _final_grid_record(dataset):
    """grid_starts.jsonl of a dataset: setting -> {part: whole steps n} (re-read when the file grows)."""
    path = RUNS_ROOT / "studies" / f"final_{dataset}" / "grid_starts.jsonl"
    size = path.stat().st_size if path.exists() else 0
    cached = _FINAL_GRID_RECORD.get(dataset)
    if cached is None or cached[0] != size:
        record = {tuple(line["cell"]): line["steps"] for line in map(json.loads, open(path))} if size else {}
        _FINAL_GRID_RECORD[dataset] = cached = (size, record)
    return cached[1]


def final_predicted_rate(dataset, base, budget, context, finished):
    """Best rate of a base model at a budget: its tuned rate when the search is finished, otherwise predicted
    (a causal TE as the TE; the others one step below the next-smaller budget's tuned or predicted rate). None when
    nothing smaller is tuned either."""
    decision = finished.get((base, budget, context))
    if decision is not None:
        return decision["rates"]["all"]
    # A driver that has just restarted rebuilds `finished` over several passes; the latest decision on disk stands in
    # until then (and for a search that was reopened), so a start never depends on how far the reload has got.
    saved = _final_disk_rates(dataset).get((base, budget, context))
    if saved is not None:
        return saved["all"]
    # Nov 22 re-grid: a part being re-tuned on the grid has a start on record, chosen from its own off-grid results
    # (slurm/final_regrid.py); that stands in for its tuned rate until the re-run is done.
    recorded = _final_grid_record(dataset).get((base, budget, context))
    if recorded is not None and "all" in recorded:
        return float(f"{FINAL_GRID_BASE * FINAL_LR_STEP ** recorded['all']:.4g}")
    if base == FINAL_CAUSAL + "transformer":
        return final_predicted_rate(dataset, "transformer", budget, context, finished)
    position = FINAL_BUDGETS.index(budget)
    if position == 0:
        return None
    before = final_predicted_rate(dataset, base, FINAL_BUDGETS[position - 1], context, finished)
    return None if before is None else float(f"{before * FINAL_LR_STEP ** FINAL_PREDICTED_STEPS_PER_BUDGET:.4g}")


def final_hybrid_start(dataset, name, budget, context, finished):
    """Start rates of a hybrid: its components' same-size rates (tuned or predicted) moved by final_start_offsets."""
    groups = final_groups(name)
    rates = [final_predicted_rate(dataset, final_base_of(name, group), budget, context, finished) for group in groups]
    if None in rates:
        return None
    offsets = final_start_offsets(dataset, name, budget)
    return {group: float(f"{rate * FINAL_LR_STEP ** offsets.get(group, 0):.4g}") for group, rate in zip(groups, rates)}


def _final_decisions(dataset):
    path = RUNS_ROOT / "studies" / f"final_{dataset}" / "decisions.jsonl"
    return {tuple(d["cell"]): d for d in map(json.loads, open(path))} if path.exists() else {}


# Dec 13 (user, Dec 13 2026: "Own 1M rate, one step down"): True makes each part of a 10M hybrid start one grid step (a third) below
# the same hybrid's tuned 1M rate for that part (final_10m_hybrid_start). False restores the Nov 20 rule for every hybrid
# (its same-size components' rates, final_hybrid_start).
FINAL_10M_HYBRID_OWN_START = True


def final_10m_hybrid_start(dataset, name, context, finished):
    """Dec 13 decision (FINAL_10M_HYBRID_OWN_START is True): each part starts one grid step (a third) below the same hybrid's
    tuned 1M rate for that part, the base models' rule ("a third of their own best rate one size down"). It replaces the Nov 20
    rule (the components' rates, final_hybrid_start) for 10M only, and only when the same hybrid, dataset and context has a 1M
    decision; None otherwise (final_start then falls back to final_hybrid_start). Every rate is 0.01 x 3^n."""
    decision = finished.get((name, 1_000_000, context)) or _final_decisions(dataset).get((name, 1_000_000, context))
    if decision is None or set(decision["rates"]) != set(final_groups(name)):
        return None
    steps = {group: round(final_grid_steps(rate)) - 1 for group, rate in decision["rates"].items()}
    return final_grid_rates(steps)


def final_start(dataset, key, finished):
    """Start rates of a cell (name, budget, context), or None while the cells it starts from are not done.
    Base models at the smallest budget: on CC25 the earlier tuned rate (lr_tune_cc25, random windows); on TLS/QUIC the
    CC25 best of the same setting (waits for it).
    User, Nov 20 (2:30 AM PST), for settings not yet started: "Base models: Start with 1/3 of the best learning rate
    of the same model 1 size smaller. cTE: Start with the best TE LR of the same size model. Hybrid models: Start
    with the learning rates of the same-size components" (a causal hybrid's Transformer part: the cTE's best).
    User, Nov 22: predicted starts. Where a rate above comes from a setting that is not tuned yet, its predicted rate
    is used (final_predicted_rate) so nothing waits, and TLS/QUIC GDN hybrids start at their components' rates moved
    by final_start_offsets. Only the smallest budget still waits (for CC25's setting).
    A setting that has already started keeps its recorded start (grid_starts.jsonl, _final_started_starts)."""
    name, budget, context = key
    position = FINAL_BUDGETS.index(budget)
    if name == FINAL_CAUSAL + "transformer" and position > 0:
        rate = final_predicted_rate(dataset, "transformer", budget, context, finished)
        return None if rate is None else {"all": rate}
    if name == FINAL_CAUSAL + "transformer":
        twin = finished.get(("transformer", budget, context))
        return twin["rates"] if twin else None
    if name not in FINAL_BASE and budget == 10_000_000 and FINAL_10M_HYBRID_OWN_START:  # Dec 13: on (see there).
        own = final_10m_hybrid_start(dataset, name, context, finished)
        if own is not None:
            return own
    if name not in FINAL_BASE:
        return final_hybrid_start(dataset, name, budget, context, finished)
    if position > 0:
        before = final_predicted_rate(dataset, name, FINAL_BUDGETS[position - 1], context, finished)
        return None if before is None else {"all": float(f"{before / FINAL_LR_STEP:.4g}")}
    if dataset != "cc25":  # Waits for the CC25 setting (the three drivers may run side by side).
        decision = _final_decisions("cc25").get(key)
        return decision["rates"] if decision else None
    tuned = {tuple(d["cell"]): d["rates"] for d in map(json.loads, open(RUNS_ROOT / "studies" / "lr_tune_cc25" / "decisions.jsonl"))}
    return tuned[(name, FINAL_DESIGN, context)]


def _final_started_starts(study):
    """Start rates of the settings already in the study's trial list: the rates of their zero-step point."""
    starts = {}
    path = study.directory / "trials.jsonl"
    for row in read_jsonl(path):
        tags = row["tags"]
        key = (tags["variant"], tags["budget"], tags["context"])
        if key in starts or tags.get("stage") not in ("final", FINAL_STEM_STAGE) or tags.get("arm") != "network" or any(tags.get("lr_exponents") or [1]):
            continue
        starts[key] = read_json(trial_dir(row["id"]) / "spec.json")["train"]["learning_rates"]
    return starts


def _final_existing_points(study):
    """Learning-rate points already in the study's trial list: setting -> {steps: [trial ids]} (network arm only)."""
    found, seen = {}, set()
    path = study.directory / "trials.jsonl"
    for row in read_jsonl(path):
        tags = row["tags"]
        if row["id"] in seen or tags.get("stage") not in ("final", FINAL_STEM_STAGE) or tags.get("arm") != "network":
            continue
        seen.add(row["id"])
        found.setdefault((tags["variant"], tags["budget"], tags["context"]), {}).setdefault(tuple(tags["lr_exponents"]), []).append(row["id"])
    return found


# Nov 22, 6 PM PST (user: "As we move into larger fits ... use your judgement ... finish all fits as soon as possible;
# factor in how many rounds are expected"). GDN hybrids (three parts) at 100K and up search one part at a time: the
# centre's six one-part neighbours, moving the centre as before, and done once all six around the centre are run and
# none beats it by more than 1 SD. The 20 diagonal neighbours (2-3 parts changed together) are not run. Evidence, the 12
# GDN hybrid searches tuned so far (10K/100K): the best of the first round was within 0.4 SD (median; at most 1.1 SD)
# of the full search's best, a validation gap of 0.0004-0.0113, while the diagonal rounds cost 20 points x 15 fits each.
FINAL_AXIS_ONLY_MIN_BUDGET = 100_000


def final_axis_only(name, budget):
    """GDN hybrids at 100K and up skip the diagonal neighbours (see FINAL_AXIS_ONLY_MIN_BUDGET)."""
    return ("gdntetcn" in name or "igdnte" in name) and budget >= FINAL_AXIS_ONLY_MIN_BUDGET


def final_hybrid_step(scores, spreads, axis_only=False):
    """Next move of a hybrid's search (user, Nov 18: if a point is within 1 SD, leave the tuning for later).
    With axis_only (GDN hybrids at 100K and up, Nov 22), done once the centre's one-part neighbours are all run.
    scores and spreads are the mean and the standard deviation of validation F1 over a point's 15 fits.
    Returns ("done", best, centre) or ("want", points to run).
    - Done when some point has all its neighbours run (3^k - 1, the diagonal ones included) and the best point
      found anywhere is not more than 1 SD (of the best point's fits) above it. The best point is still what is
      reported and used; the finer search around it is what is left for later.
    - Otherwise the search centre is found from the start point by moving, while it can, to the best point that
      beats the centre by more than that point's own SD; the centre's one-part neighbours are run first, then
      its diagonal ones."""
    best = max(scores, key=scores.get)
    explored = [c for c in scores if all(n in scores for n in _grid_neighbours(c)) and scores[best] - scores[c] <= spreads[best]]
    if explored:
        return "done", best, max(explored, key=scores.get)
    centre = (0,) * len(best)
    while True:
        better = [p for p in scores if scores[p] - scores[centre] > spreads[p]]
        if not better:
            break
        centre = max(better, key=scores.get)
    wanted = _axis_neighbours(centre)
    if all(w in scores for w in wanted):
        if axis_only:
            return "done", best, centre
        wanted = _grid_neighbours(centre)
    return "want", [w for w in wanted if w not in scores]


FINAL_CYCLE_ORDER = ("gdn", "tcn", "encoder")  # The parts that moved most often first (see final_start_offsets).


def final_cycle_order(name):
    """Positions of a hybrid's parts in its exponent tuples (sorted group names), in the order the search takes them."""
    groups = sorted(final_groups(name))
    return [groups.index(g) for g in FINAL_CYCLE_ORDER if g in groups] + [i for i, g in enumerate(groups) if g not in FINAL_CYCLE_ORDER]


def final_cycle_step(scores, order):
    """Next move of a hybrid's search, one part at a time (user, Nov 30: "Rather than looking for diagonal points for
    hybrids, lets vary LR component by component. Keep cycling through the components until we have one point on each side.")
    scores: mean validation F1 of every finished point; order: the parts' positions in the order they are taken.
    From the start point the search takes one part: it runs the points one step below and above the current point on that
    part's axis and moves to the better of them while one is better, so it ends with a worse point on each side. Then the
    next part, and so on round the parts, until a whole round moves nothing. If some point tried earlier (an old diagonal
    point, say) scores higher than where the search stands then, the search goes on from that point.
    Returns ("done", best) or ("want", [points to run])."""
    zero = (0,) * len(order)
    centre = zero if zero in scores else max(scores, key=scores.get)
    quiet, turn = 0, 0
    while True:
        axis = order[turn % len(order)]
        sides = [centre[:axis] + (centre[axis] + step,) + centre[axis + 1:] for step in (-1, 1)]
        missing = [point for point in sides if point not in scores]
        if missing:
            return "want", missing
        better = max(sides, key=scores.get)
        if scores[better] > scores[centre]:
            centre, quiet = better, 0  # Same part again, from the better point.
            continue
        quiet, turn = quiet + 1, turn + 1
        if quiet >= len(order):
            top = max(scores, key=scores.get)
            if scores[top] > scores[centre]:
                centre, quiet = top, 0
                continue
            return "done", centre


def final_cycle_need(scores, order):
    """The points a one-part-at-a-time search is waiting for or about to run, given its finished points."""
    zero = (0,) * len(order)
    if zero not in scores:
        return {zero, *(zero[:i] + (step,) + zero[i + 1:] for i in order[:1] for step in (-1, 1))}
    move = final_cycle_step(scores, order)
    return set(move[1]) if move[0] == "want" else set()


# Dec 18 (user, Dec 18 2026): at 10M a learning-rate point is stopped after 5 fits when those fits are clearly worse. The probe
# is the seed-42 fit of each split (FINAL_SPLITS), whatever order they finish in. A point is stopped when its probe mean is
# below the lowest "limit" of the complete points of its setting, the limit being a complete point's mean less 5 SD of its 15
# fits (the SD point_outcome returns). A stopped point scores its probe mean from then on, is never the best, and its queued
# fits are moved to FINAL_STOP_FOLDER (never deleted). Budgets other than those in FINAL_STOP_BUDGETS are unchanged.
FINAL_STOP_BUDGETS = {10_000_000}
FINAL_STOP_SEED = 42
FINAL_STOP_FITS = 5
FINAL_STOP_SDS = 5
FINAL_STOP_RULE = "stop_5sd_seed42"
FINAL_STOP_FOLDER = "queue_stopped_5sd_20261218"
_FINAL_FIT_CACHE = {}  # identifier -> (result.json st_mtime_ns, (status, val F1)) of a finished, readable fit. Never cached without a result.
_FINAL_RUN_CACHE = {}  # identifier -> (split, seed) from the spec's tags. A spec is written once, so it is cached once read.


def _final_fit_run(identifier):
    """(split, seed) of a fit from its spec's tags; None while its spec cannot be read."""
    if identifier not in _FINAL_RUN_CACHE:
        try:
            tags = read_json(trial_dir(identifier) / "spec.json")["tags"]
            _FINAL_RUN_CACHE[identifier] = (tags["split"], tags["seed"])
        except (OSError, ValueError, KeyError):
            return None
    return _FINAL_RUN_CACHE[identifier]


def _fit_brief(identifier):
    """(status, val F1) of a fit whose result.json is finished and readable; None otherwise. The F1 is the one _val_f1 gives:
    None unless the status is ok. Cached on the result file's st_mtime_ns, so a rewritten result (a rescore, or an oom fit
    requeued) is read again."""
    try:
        mtime = (trial_dir(identifier) / "result.json").stat().st_mtime_ns
    except OSError:
        return None
    cached = _FINAL_FIT_CACHE.get(identifier)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        record = trial_result(identifier)
    except (OSError, ValueError):
        return None
    if record is None:
        return None
    metrics = (((record.get("result") or {}).get("evaluations") or {}).get("val") or {}).get("metrics") or {}
    status = record.get("status")
    brief = (status, metrics.get("capture_balanced_macro_f1") if status == "ok" else None)
    _FINAL_FIT_CACHE[identifier] = (mtime, brief)
    return brief


def _fresh_claim(identifier):
    try:
        return time.time() - (RUNS_ROOT / "claims" / identifier).stat().st_mtime < STALE_CLAIM_SECONDS
    except FileNotFoundError:
        return False


def _final_fit_open(identifier):
    """A fit neither finished nor freshly claimed (a fit that nothing is doing and that would have to be run)."""
    return not (trial_dir(identifier) / "result.json").exists() and not _fresh_claim(identifier)


def _final_fit_claimed(identifier):
    """A fit not finished but freshly claimed by a worker: its queue entry stays until the worker finishes it."""
    return not (trial_dir(identifier) / "result.json").exists() and _fresh_claim(identifier)


def _final_spec_id(spec):
    """The trial id enqueue gives a spec (computed, nothing is written): how a fit is named without being queued."""
    return trial_id({**spec, "pipeline_version": PIPELINE_VERSION})


def _final_listed_rates(ids):
    """train.learning_rates of the first listed fit whose spec can be read (the rates the point was queued with); None if none."""
    for identifier in ids:
        try:
            return read_json(trial_dir(identifier) / "spec.json")["train"]["learning_rates"]
        except (OSError, ValueError, KeyError):
            continue
    return None


def final_stop_probe(fits):
    """The probe of a learning-rate point. fits: (split, seed, identifier) for each of the point's fits. Returns
    [(identifier, value)] for the seed-42 fit of each split in FINAL_SPLITS, in split order, where a failed fit's value is -1 (as
    point_outcome counts it). Returns None while one of those five is missing, unfinished, or did not run (status oom). The
    choice does not depend on finish order, so the same point gives the same probe at every restart."""
    by_split = {}
    for split, seed, identifier in fits:
        if seed == FINAL_STOP_SEED:
            by_split.setdefault(split, []).append(identifier)
    probe = []
    for split in FINAL_SPLITS:
        candidates = sorted(by_split.get(split, []))
        brief = _fit_brief(candidates[0]) if candidates else None
        if brief is None or brief[0] in NOT_RUN_STATUSES:
            return None
        probe.append((candidates[0], -1.0 if brief[1] is None else brief[1]))
    return probe


def final_stop_threshold(scores, spreads, stopped):
    """The limit a probe must fall below: the lowest of score - 5 x SD over the complete points that are not stopped (scores
    holds only complete points and stopped ones). Returns (limit, that point's exponents), or (None, None) if there is none."""
    bounds = [(scores[e] - FINAL_STOP_SDS * spreads[e], e) for e in scores if e not in stopped]
    if not bounds:
        return None, None
    limit, reference = min(bounds)
    return limit, reference


def final_stop_verdict(values, threshold):
    """(stop, probe mean, probe SD). Stops only when the mean is strictly below the limit; no limit (no complete point), no stop."""
    mean = sum(values) / len(values)
    return threshold is not None and mean < threshold, mean, statistics.pstdev(values)


def _final_stopped_points(study):
    """Points stopped after their probe, from studies/<study>/stopped_points.jsonl: {(cell, exponents): record}. Read at every
    start, so a driver restart scores each stopped point as it did when it was stopped. study: anything with a .directory."""
    return {(tuple(r["cell"]), tuple(r["exponents"])): r for r in read_jsonl(study.directory / "stopped_points.jsonl")}


def _final_move_aside(identifiers):
    """The move of final_stop_set_aside. Raises filelock.Timeout when the queue lock is busy for 5 minutes."""
    from filelock import FileLock
    (RUNS_ROOT / "coord").mkdir(parents=True, exist_ok=True)
    moved = []
    with FileLock(str(RUNS_ROOT / "coord" / "queue.lock"), timeout=300):
        queue = RUNS_ROOT / "queue"
        if not queue.exists():
            return moved
        # Dec 13 (coord): a fit that runs on another cluster (class remote, or a coord journal of its own) is never moved here.
        # A journal of any state keeps the fit where it is, which is the safe side: the fit then runs as it did before.
        journaled = {p.stem for p in (RUNS_ROOT / "coord" / "journal").glob("*.json")} if (RUNS_ROOT / "coord" / "journal").exists() else set()
        wanted = {i for i in identifiers if _final_fit_open(i) and i not in journaled}
        for entry in sorted(queue.iterdir()):
            if entry.name.rsplit(".", 1)[0].split("_")[-1] not in wanted or entry.name.split("_", 2)[1:2] == ["remote"]:
                continue
            (RUNS_ROOT / FINAL_STOP_FOLDER).mkdir(parents=True, exist_ok=True)
            try:
                os.rename(entry, RUNS_ROOT / FINAL_STOP_FOLDER / entry.name)
            except FileNotFoundError:
                continue  # A worker took the entry a moment ago.
            moved.append(entry.name)
    return moved


def final_stop_set_aside(identifiers, log=print):
    """Moves the queue entries of these fits to FINAL_STOP_FOLDER (never deleted) when a fit has no result and no fresh claim.
    Runs under the queue lock that slurm/finish_first.py and the coord broker share. Idempotent. Returns the names moved; a busy
    queue lock (5 minutes) is logged and returns [] (the caller then does not treat the point as settled, see _final_settle)."""
    from filelock import Timeout
    try:
        return _final_move_aside(identifiers)
    except Timeout:
        log(f"queue lock busy for 5 minutes: {len(identifiers)} fits of a stopped point not moved aside; the next pass tries again")
        return []


def _final_settle(log, identifiers):
    """(moved, settled) for a stopped point's fits. Settled (done for this driver process) only when the queue lock was free and
    no fit of the point is still claimed by a worker: a claimed fit keeps its entry until its worker finishes it, so a later pass
    moves it if the claim goes stale (a dead job)."""
    from filelock import Timeout
    try:
        moved = _final_move_aside(identifiers)
    except Timeout:
        log("queue lock busy for 5 minutes: fits of a stopped point not moved aside; the next pass tries again")
        return [], False
    return moved, not any(_final_fit_claimed(i) for i in identifiers)


def final_stop_pass(study, key, start, points, scores, spreads, stopped, set_aside_done):
    """Dec 18 (user): stops the 10M points of one setting that the probe rule names (see the block comment above
    FINAL_STOP_BUDGETS). Judged after the pruning in final_study, so only points the search still holds are looked at. Each stop
    is written to stopped_points.jsonl before anything is moved aside. Updates scores, spreads, stopped and set_aside_done in
    place. points: exponents -> trial ids of the setting; start: the setting's start rates."""
    limit, reference = final_stop_threshold(scores, spreads, {e for e in points if (key, e) in stopped})
    if limit is None:
        return  # No complete point yet: nothing to compare with.
    for exponents, identifiers in list(points.items()):
        if exponents in scores or (key, exponents) in stopped or not any(_final_fit_open(i) for i in identifiers):
            continue  # Complete, already stopped, or every fit is finished or running (then let it complete).
        probe = final_stop_probe([(*(_final_fit_run(i) or (None, None)), i) for i in identifiers])
        if probe is None:
            continue  # The probe is not complete yet (or a probe fit did not run): no decision.
        stop, mean, sd = final_stop_verdict([value for _, value in probe], limit)
        if not stop:
            continue
        rates = final_rates(start, exponents)
        record = {"cell": list(key), "exponents": list(exponents), "rates": rates, "rule": FINAL_STOP_RULE,
                  "probe_ids": [i for i, _ in probe], "probe_mean": mean, "probe_sd": sd, "limit": limit,
                  "reference": list(reference), "reference_mean": scores[reference], "reference_sd": spreads[reference],
                  "finished_at_stop": sum(1 for i in identifiers if (trial_dir(i) / "result.json").exists()),
                  "time_utc": utc_now()}
        append_jsonl(study.directory / "stopped_points.jsonl", record)  # The record first: replays read it.
        stopped[(key, exponents)] = record
        moved, settled = _final_settle(study.log, identifiers)
        if settled:
            set_aside_done.add((key, exponents))  # Else the next pass in final_study moves the entries left (a claim).
        study.log(f"{key} point {rates} STOPPED after {FINAL_STOP_FITS} fits: probe mean {mean:.4f} (SD {sd:.4f}) is below "
                  f"the limit {limit:.4f} (reference {list(reference)}: {scores[reference]:.4f} +- {spreads[reference]:.4f}, "
                  f"limit = mean - {FINAL_STOP_SDS} SD); {len(moved)} queued fits set aside in {FINAL_STOP_FOLDER}")
        scores[exponents], spreads[exponents] = mean, sd


def final_study(dataset):
    study = Study(f"final_{dataset}", priority=100)
    for context in FINAL_CONTEXTS:  # Fails here, before anything is queued, if a split or scaler is missing.
        for split in FINAL_SPLITS:
            SplitData(dataset, context, FINAL_DESIGN, split, anchored=dataset in ANCHORED_DATASETS)
    cells = [(name, budget, context) for name in FINAL_MODELS for budget in FINAL_BUDGETS for context in FINAL_CONTEXTS]
    cells += [(FINAL_STEM, budget, context) for d, budget, context in sorted(FINAL_STEM_SETTINGS) if d == dataset]
    started = _final_started_starts(study)
    existing = _final_existing_points(study)
    stopped = _final_stopped_points(study)  # Dec 18: points stopped after their probe (see final_stop_probe).
    set_aside_done = set()  # Stopped points whose queue entries this driver has already moved aside (idempotent).
    grid, off_grid = _final_grid_starts(study), set()
    extra_points = {}
    if (study.directory / "extra_points.jsonl").exists():
        for line in map(json.loads, open(study.directory / "extra_points.jsonl")):
            extra_points.setdefault(tuple(line["cell"]), []).append(tuple(line["exponents"]))
    starts, points, finished, extras = {}, {key: {} for key in cells}, {}, {}
    unrun_logged = set()  # Dec 3: (setting, point) already named in this driver's log.
    legacy = set()  # Settings whose latest decision came before the 1 SD plateau rule: they keep their rules.
    # Nov 30: hybrids decided before the one-part-at-a-time rule keep the rule that decided them (the search is replayed
    # from the fits on disk at every start, so a new rule would reopen them: 36 of 83 were, for ~25 minutes on Nov 30).
    before_cycle = set()
    decided = set()  # Every setting with a decision on file (the short-point requeue below leaves them alone).
    if (study.directory / "decisions.jsonl").exists():
        for line in map(json.loads, open(study.directory / "decisions.jsonl")):
            decided.add(tuple(line["cell"]))
            if line.get("rule") == "one_part_cycle":
                continue  # Says nothing about the older rules (and ~40 such lines were written for older decisions on Nov 30).
            # "limited_grid": a one-round rule for CC25's causal settings (Nov 20, replaced the same morning); two old decisions carry it.
            (legacy.discard if line.get("rule") in (FINAL_PLATEAU_RULE, "limited_grid") else legacy.add)(tuple(line["cell"]))
            before_cycle.add(tuple(line["cell"]))
    last = 0
    while True:
        active = None
        for key in cells:
            name, budget, context = key
            base = name in FINAL_BASE
            if key in finished or final_paused(key, dataset) or (final_parts(name)[2] and dataset not in FINAL_CAUSAL_DATASETS):
                continue
            if key not in starts:
                if key in grid:       # Given a start by the re-grid, or started since: whole steps of 0.01 x 3^n.
                    start = final_grid_rates(grid[key])
                elif key in started:  # Begun before the re-grid and on the grid already: keeps the start it had.
                    start = started[key]
                else:
                    start = final_start(dataset, key, finished)
                    if start is None:
                        continue
                    grid[key] = {group: round(final_grid_steps(rate)) for group, rate in start.items()}  # Snapped to the grid.
                    append_jsonl(study.directory / "grid_starts.jsonl", {"cell": list(key), "steps": grid[key], "source": "rule", "rule_rates": start})
                    start = final_grid_rates(grid[key])
                if not all(final_on_grid(rate) for rate in start.values()):
                    if key not in off_grid:
                        study.log(f"{key} NOT STARTED: its start {start} is off the 0.01 x 3^n grid (see slurm/final_regrid.py)")
                        off_grid.add(key)
                    continue
                starts[key] = start
                study.log(f"{key} starts at {final_rates(start, (0,) * len(start))}")
                if not base and key in started:
                    # Hybrids pick up every point they already have, not only those on the new rule's path.
                    points[key] = {exponents: list(ids) for exponents, ids in existing.get(key, {}).items()}
                    for exponents, ids in list(points[key].items()):
                        if len(ids) < len(FINAL_RUNS) and key not in decided and key not in before_cycle and (key, exponents) not in stopped:
                            # Dec 18: a driver killed while queueing a point leaves fewer than its 15 fits listed, and the point
                            # would be scored on that short list. Its missing fits are queued again as final_queue queues them
                            # (the same ids), and the point is listed in FINAL_RUNS order. Only for a setting with no decision on
                            # file: a decided setting keeps the list it has.
                            study.log(f"{key} point {final_rates(starts[key], exponents)} HAS {len(ids)} OF {len(FINAL_RUNS)} FITS LISTED: queueing the missing fits again")
                            have = {_final_fit_run(i): i for i in ids}
                            rates = _final_listed_rates(ids)  # The rates the listed fits were queued with (their spec.json).
                            expected = final_rates(starts[key], exponents)
                            assert rates is None or rates == expected, (key, exponents, rates, expected)
                            rates = rates or expected
                            points[key][exponents] = [have.get(run) or final_queue(study, dataset, final_spec(
                                dataset, name, budget, context, rates, run, "network", exponents), (500, 899))
                                                      for run in FINAL_RUNS]
            scores, spreads = {}, {}
            for exponents, identifiers in points[key].items():
                record = stopped.get((key, exponents))
                if record is not None:
                    # Dec 18: a stopped point scores its probe mean and SD, even if its other fits finish later. Its queued fits
                    # are moved aside once per driver run (idempotent).
                    scores[exponents], spreads[exponents] = record["probe_mean"], record["probe_sd"]
                    if (key, exponents) not in set_aside_done:
                        moved, settled = _final_settle(study.log, identifiers)
                        if settled:
                            set_aside_done.add((key, exponents))
                        if moved:
                            study.log(f"{key} stopped point {record['rates']}: {len(moved)} queued fits moved to {FINAL_STOP_FOLDER}")
                    continue
                if all((trial_dir(i) / "result.json").exists() for i in identifiers):
                    # Dec 3: a 10M fit with status oom did not run: its point is not scored (see point_outcome).
                    unrun, score, spread = point_outcome(identifiers, budget)
                    if unrun:
                        report_unrun(unrun_logged, study.log, key, exponents, final_rates(starts[key], exponents), unrun)
                        continue
                    scores[exponents] = score
                    spreads[exponents] = spread
            zero = (0,) * len(starts[key])
            top = None
            if key in before_cycle and not base:
                # Decided already, so every point its rule needed is finished. Unfinished points are leftovers (352 fits were
                # queued for 24 such settings under the new rule on Nov 30 and taken out again: queue_reopened_20261130).
                for exponents in [e for e in points[key] if e not in scores]:
                    del points[key][exponents]
            if not base and key not in before_cycle and points[key]:
                # User, Nov 30 ("rather than looking for diagonal points"): unfinished points the one-part rule does not need
                # (diagonal points queued under the older rule) do not hold the search up; slurm/drop_diagonal_points.py takes
                # their queued fits out. A point that finishes anyway counts like any other.
                need = final_cycle_need(scores, final_cycle_order(name))
                for exponents in [e for e in points[key] if e not in scores and e not in need]:
                    del points[key][exponents]
            if points[key] and (FINAL_PLATEAU_BASE or not base) and ((dataset in FINAL_PLATEAU_DATASETS and key not in legacy)
                                                                     or key in FINAL_PLATEAU_CELLS.get(dataset, ())):
                if active is None:
                    active = _final_active_ids()
                for exponents in [e for e, ids in points[key].items() if e not in scores and not any(i in active for i in ids)]:
                    del points[key][exponents]  # Left unfinished by a plateau stop; queued again if wanted.
                if scores and len(scores) == len(points[key]):
                    top = final_plateau(scores, spreads)
            if budget in FINAL_STOP_BUDGETS:
                final_stop_pass(study, key, starts[key], points[key], scores, spreads, stopped, set_aside_done)
            if top is None and not points[key]:
                # extra_points.jsonl (user, Nov 16): points added by slurm/final_review_stops.py to searches whose
                # stop may have been noise; they join the search like any other point.
                # Nov 30: a hybrid's first round is the start and its two neighbours on the first part's axis (before: on every axis).
                first = _axis_neighbours(zero) if base or key in before_cycle else [zero[:i] + (step,) + zero[i + 1:] for i in final_cycle_order(name)[:1] for step in (-1, 1)]
                wanted = [zero] + first + [e for e in extra_points.get(key, []) if len(e) == len(zero)]
            elif top is None and len(scores) < len(points[key]):
                continue  # Expand only from complete rounds.
            else:
                best = max(scores, key=scores.get)
                wanted = [] if top is not None else _axis_neighbours(best)
                centre, cycled = None, False
                if top is None and not base and key in before_cycle:
                    move = final_hybrid_step(scores, spreads, axis_only=final_axis_only(name, budget))
                    if move[0] == "done":
                        best, centre, wanted = move[1], move[2], []
                    else:
                        wanted = move[1]
                elif top is None and not base:
                    # User, Nov 30: one part at a time, round the parts, until every part has a worse point on each side
                    # (final_cycle_step). Replaces final_hybrid_step (1 SD rule, diagonal neighbours, axis-only from 100K).
                    move, cycled = final_cycle_step(scores, final_cycle_order(name)), True
                    if move[0] == "done":
                        best, wanted = move[1], []
                    else:
                        wanted = move[1]
                component = final_component_point(dataset, key, starts[key], finished) if all(w in scores for w in wanted) else None
                if component == "wait":
                    continue  # A base model of the same size is not tuned yet.
                if component is not None and component not in scores:
                    if component in points[key]:
                        continue  # The component point is still running.
                    wanted = [component]
                elif all(w in scores for w in wanted):
                    search_best = best
                    if component is not None and scores[best] - scores[component] <= FINAL_COMPONENT_SDS * spreads[best]:
                        best = component
                    rates = final_rates(starts[key], best)
                    finished[key] = {"best": list(best), "rates": rates, "start": starts[key], "val_f1": scores[best], "points": len(scores)}
                    note = ""
                    if top is not None:
                        finished[key].update(rule=FINAL_PLATEAU_RULE)
                        note += f" (1 SD plateau: every tried neighbour within {spreads[search_best]:.4f})"
                    if component is not None:
                        finished[key].update(component=list(component), search_best=list(search_best), search_val_f1=scores[search_best],
                                             component_gap_sd=(scores[search_best] - scores[component]) / spreads[search_best] if spreads[search_best] else 0.0)
                        note += (f" (component point {component}: {finished[key]['component_gap_sd']:.2f} SD below the search's best "
                                 f"{search_best}; " + ("chosen" if best == component else "not chosen") + ")")
                    if cycled and top is None:
                        finished[key].update(rule="one_part_cycle")
                        note += " (one part at a time: a worse point one step either side of the best on every part's axis)"
                    if centre is not None:
                        deferred = not all(n in scores for n in _grid_neighbours(search_best))
                        # Searches that also finished under the full rule keep its label.
                        axis = final_axis_only(name, budget) and not all(n in scores for n in _grid_neighbours(centre))
                        finished[key].update(centre=list(centre), rule="axis_1sd" if axis else "within_1sd", deferred=deferred)
                        if axis:
                            note += f" (one part at a time: no one-part neighbour of centre {centre} beats it by more than 1 SD)"
                        else:
                            note += f" (explored centre {centre}; finer search around the best left for later)" if deferred else ""
                    stopped_used = sorted(list(e) for e in scores if (key, e) in stopped)
                    if stopped_used:
                        # Dec 18: a decision that scored a stopped point says so (its 5-fit probe mean stands for the point).
                        finished[key].update(stopped_points=stopped_used)
                        note += f" (stopped after {FINAL_STOP_FITS} fits: {stopped_used})"
                    study.log(f"{key} done after {len(scores)} points: rates {rates} val F1 {scores[best]:.4f}{note}")
                    append_jsonl(study.directory / "decisions.jsonl", {"cell": list(key), **json_plain(finished[key])})
                    followups = []
                    if "with_xgboost" in dict(final_arms(dataset, budget)):
                        followups += [final_queue(study, dataset, final_spec(dataset, name, budget, context, rates, run, "with_xgboost", best),
                                                  (400, 499) if base else (900, 999)) for run in FINAL_RUNS]
                    if dataset == "cc25" and base and budget >= 1_000_000 and context == 30:
                        # Horizon check: the best point once more at twice the training length (reported, not acted on).
                        followups.append(final_queue(study, dataset, final_spec(dataset, name, budget, context, rates, (0, 42), "network", best,
                                                                                length=2, stage="final_horizon"), (400, 499)))
                    extras[key] = followups
                    continue
            for exponents in wanted:
                if exponents not in points[key] and (key, exponents) in stopped:
                    # Dec 18: a recorded stop is never queued again (its score is the record's). Its fits are named, not queued,
                    # so that the entries they have left are set aside (the enqueue id is the trial id of the spec).
                    points[key][exponents] = [_final_spec_id(final_spec(dataset, name, budget, context, final_rates(starts[key], exponents),
                                                                        run, "network", exponents)) for run in FINAL_RUNS]
                elif exponents not in points[key]:
                    points[key][exponents] = [final_queue(study, dataset, final_spec(dataset, name, budget, context,
                                                                                    final_rates(starts[key], exponents), run, "network", exponents),
                                                          (100, 399) if base else (500, 899)) for run in FINAL_RUNS]
        pending = sum(1 for ids in extras.values() for i in ids if not (trial_dir(i) / "result.json").exists())
        if len(finished) == len(cells) and not pending:
            break
        if time.time() - last > 1800:
            paused = sum(1 for key in cells if final_paused(key, dataset) or (final_parts(key[0])[2] and dataset not in FINAL_CAUSAL_DATASETS))
            study.log(f"{len(finished)} of {len(cells) - paused} active settings tuned ({paused} paused); {sum(len(p) for p in points.values())} learning-rate points "
                      f"queued or run; {pending} with-XGBoost / horizon fits pending")
            last = time.time()
        time.sleep(60)
    study.milestone("sweep complete", {"cells": len(cells)})  # The name slurm/final_keeper.sh waits for.


# --------------------------------------------------------------------------- summaries

def fits_table(study_name):
    """One row per (trial, tags) of a study: settings, validation and test metrics."""
    rows = []
    for item in read_jsonl(RUNS_ROOT / "studies" / study_name / "trials.jsonl"):
        record = trial_result(item["id"])
        row = {"trial": item["id"], **{f"tag_{k}": (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in item["tags"].items()}}
        if record is None:
            rows.append({**row, "status": "pending"})
            continue
        spec = record["spec"]
        row.update(status=record["status"], kind=spec["kind"], seed=spec.get("seed"), wall_seconds=record.get("wall_seconds"),
                   host=record["environment"]["host"], device=record.get("device"))
        if spec["kind"] == "fit":
            row.update({f"data_{k}": v for k, v in spec["data"].items()})
            row.update({f"model_{k}": v for k, v in spec["model"].items() if k != "tcn_dilations"})
            row.update({f"lr_{k}": v for k, v in spec["train"]["learning_rates"].items()}, schedule=spec["train"]["schedule"])
        result = record.get("result") or {}
        row.update(best_epoch=result.get("best_epoch"), epochs_run=result.get("epochs_run"), fit_seconds=result.get("fit_seconds"),
                   parameters=result.get("parameter_count"))
        for name, evaluation in (result.get("evaluations") or {}).items():
            if not isinstance(evaluation, dict) or "metrics" not in evaluation:
                continue
            for key, value in evaluation["metrics"].items():
                row[f"{name}_{key}"] = value
            for key in ["balanced_recall", "balanced_false_positive_rate", "balanced_roc_auc",
                        "benign_unseen_dependency_false_positive_rate"]:
                if "detection" in evaluation:
                    row[f"{name}_detection_{key}"] = evaluation["detection"].get(key)
            if "Kaiji" in evaluation.get("per_class", {}):
                row[f"{name}_kaiji_recall"] = evaluation["per_class"]["Kaiji"]["recall"]
        rows.append(row)
    return pd.DataFrame(rows)


def mean_sd(values):
    values = pd.Series(values).dropna().astype(float)
    return f"{values.mean():.3f} ± {values.std():.3f}" if len(values) > 1 else (f"{values.mean():.3f}" if len(values) else "")


def summarize_reproduction(out):
    frame = fits_table("repro_cc25")
    frame.to_csv(out / "repro_cc25_fits.csv", index=False)
    rows = []
    singles = frame[frame.get("tag_stage").eq("singles")] if "tag_stage" in frame else frame.iloc[0:0]
    for (design, variant), group in singles.groupby(["tag_design", "tag_variant"]):
        per_split = group.groupby("tag_split")[["test_capture_balanced_macro_f1", "test_capture_balanced_macro_f1_without_kaiji"]].mean()
        spread = per_split if len(per_split) > 1 else group[per_split.columns]
        rows.append({"design": design, "model": variant, "parameters": group["parameters"].iloc[0], "fits": len(group),
                     "val": round(group["val_capture_balanced_macro_f1"].mean(), 4),
                     "test": mean_sd(spread["test_capture_balanced_macro_f1"]),
                     "test without Kaiji": mean_sd(spread["test_capture_balanced_macro_f1_without_kaiji"]),
                     "Kaiji recall": round(group["test_kaiji_recall"].mean(), 2),
                     "benign FPR": round(group["test_detection_balanced_false_positive_rate"].mean(), 4)})
    for stage, prefix in [("stack", "stack_"), ("stack", "softvote_"), ("logistic", "")]:
        group = frame[frame.get("tag_stage").eq(stage)] if "tag_stage" in frame else frame.iloc[0:0]
        for design, sub in group.groupby("tag_design"):
            rows.append({"design": design, "model": f"tetcn_{prefix.rstrip('_') or 'logistic'}" if prefix else "logistic_baseline",
                         "fits": len(sub), "val": round(sub[f"{prefix}val_capture_balanced_macro_f1"].mean(), 4),
                         "test": mean_sd(sub[f"{prefix}test_capture_balanced_macro_f1"]),
                         "test without Kaiji": mean_sd(sub[f"{prefix}test_capture_balanced_macro_f1_without_kaiji"]),
                         "Kaiji recall": round(sub[f"{prefix}test_kaiji_recall"].mean(), 2)})
    pd.DataFrame(rows).to_csv(out / "repro_cc25_summary.csv", index=False)
    for name in ["lr_phase1", "lr_phase2"]:
        path = RUNS_ROOT / "studies" / "repro_cc25" / f"{name}.json"
        if path.exists():
            write_json(out / f"repro_cc25_{name}.json", read_json(path))


def summarize_all(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    studies = sorted(p.name for p in (RUNS_ROOT / "studies").iterdir() if p.is_dir()) if (RUNS_ROOT / "studies").exists() else []
    if "repro_cc25" in studies:
        summarize_reproduction(out)
    for name in studies:
        if name == "repro_cc25":
            continue
        fits_table(name).to_csv(out / f"{name}_fits.csv", index=False)
        directory = RUNS_ROOT / "studies" / name
        for path in directory.glob("*.json"):
            write_json(out / f"{name}_{path.name}", read_json(path))
        if (directory / "points.jsonl").exists():
            # A restarted driver replays its search and records each point again: keep the latest row per cell.
            rows = {tuple(row["cell"]): row for row in read_jsonl(directory / "points.jsonl")}
            points = pd.json_normalize(list(rows.values()))
            points.to_csv(out / f"{name}_points.csv", index=False)
    if (RUNS_ROOT / "milestones.jsonl").exists():
        pd.DataFrame(read_jsonl(RUNS_ROOT / "milestones.jsonl")).to_csv(out / "milestones.csv", index=False)
    print("Summaries written to", out)


def queue_status():
    queue = RUNS_ROOT / "queue"
    entries = [p.name for p in os.scandir(queue)] if queue.exists() else []
    counts = pd.Series([name.split("_")[0] + "_" + name.split("_")[1] for name in entries]).value_counts().sort_index()
    claims = list((RUNS_ROOT / "claims").glob("*")) if (RUNS_ROOT / "claims").exists() else []
    # Dec 18 (review item): a claim counts as running only if it is fresh, as the pages count them. Claims renamed
    # to <id>.stale.<hex> are dead and were counted before, so the status showed 298 running when 5 were.
    now, fresh = time.time(), 0
    for claim in claims:
        try:
            fresh += "." not in claim.name and now - claim.stat().st_mtime < STALE_CLAIM_SECONDS
        except FileNotFoundError:  # Taken over or renamed while listing.
            pass
    print(f"queued: {len(entries)}  running (fresh claims): {fresh}  old claim files: {len(claims) - fresh}")
    print(counts.to_string() if len(counts) else "(queue empty)")
    registry = read_jsonl(RUNS_ROOT / "registry.jsonl")
    if registry:
        frame = pd.DataFrame(registry)
        print(f"finished trials: {len(frame)}; by status:", frame["status"].value_counts().to_dict())
        print("median seconds by device:", frame.groupby("device")["seconds"].median().round(1).to_dict())


# --------------------------------------------------------------------------- command line

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Build a dataset pool and all its splits.")
    prepare.add_argument("--dataset", required=True, choices=["cc25", "tls_year22", "quic22", "timeseries24"])
    prepare.add_argument("--context", type=int, default=30)
    prepare.add_argument("--anchors", action="store_true", help="Build the fixed-anchor series store (CC25, TimeSeries24).")
    worker = commands.add_parser("worker", help="Serve the trial queue.")
    worker.add_argument("--kind", choices=["cpu", "gpu"], required=True)
    worker.add_argument("--processes", type=int, default=1)
    worker.add_argument("--threads", type=int, default=2)
    worker.add_argument("--idle-exit-minutes", type=float, default=30)
    worker.add_argument("--deadline-hours", type=float, default=46)
    studies = {"repro": reproduction_study, "reverse": reverse_study, "grid": grid_study, "all": all_stages,
               "tcn_sweep": tcn_sweep, "context_sweep": context_sweep, "context_horizon": context_horizon, "hybrid_sweep": hybrid_sweep, "confirm": confirm, "lr_tune": lr_tune, "lr_grid": lr_grid, "confirm_temporal": confirm_temporal, "lr_wide": lr_wide, "lr_tune_seeds": lr_tune_seeds,
               "final_cc25": lambda: final_study("cc25"), "final_tls_year22": lambda: final_study("tls_year22"),
               "final_quic22": lambda: final_study("quic22")}
    study = commands.add_parser("study", help="Run a study driver (restartable).")
    study.add_argument("name", choices=list(studies))
    commands.add_parser("status", help="Queue and registry summary.")
    summarize = commands.add_parser("summarize", help="Write CSV/JSON tables of every study.")
    summarize.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    run_one = commands.add_parser("run-trial", help="Run one queued trial in this process (debugging).")
    run_one.add_argument("trial")
    run_one.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        record = run_prepare(prepare_spec(args.dataset, args.context, anchors=args.anchors), None, 1, print)
        print(json.dumps(json_plain({k: v for k, v in record.items() if k != "pool_info"}), indent=1))
    elif args.command == "worker":
        if args.processes == 1:
            worker_loop(args.kind, args.threads, args.idle_exit_minutes, args.deadline_hours)
        else:
            import subprocess
            sharing = start_gpu_sharing() if args.kind == "gpu" else {}
            environment = {**os.environ, **sharing, **{v: str(args.threads) for v in
                                                       ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]}}
            children = [subprocess.Popen([sys.executable, str(CODE_PATH), "worker", "--kind", args.kind, "--processes", "1",
                                          "--threads", str(args.threads), "--idle-exit-minutes", str(args.idle_exit_minutes),
                                          "--deadline-hours", str(args.deadline_hours)], env=environment)
                        for _ in range(args.processes)]
            sys.exit(wait_for_workers(children, sharing) if sharing else max(child.wait() for child in children))
    elif args.command == "study":
        studies[args.name]()
    elif args.command == "status":
        queue_status()
    elif args.command == "summarize":
        summarize_all(args.out)
    elif args.command == "run-trial":
        print(json.dumps(json_plain(run_trial(args.trial, args.device, 2)), indent=1)[:5000])


if __name__ == "__main__":
    main()
