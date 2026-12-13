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
    digest = hashlib.md5()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        return {"path": path, "checksum": checksum, "verified": True}
    if stat.st_size != size or "md5:" + file_md5(path) != checksum:
        raise IOError(f"Archive does not match its Zenodo checksum: {path}")
    write_json(marker, identity)
    return {"path": path, "checksum": checksum, "verified": True}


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
