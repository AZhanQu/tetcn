

# --------------------------------------------------------------------------- window pools
#
# Every dataset is prepared into a *pool*: X[N, T, F] float32 model features before
# standardisation (log1p counts etc.), y[N], per-window metadata, and info.json.
# Splits are index arrays into the pool plus a scaler fitted on that split's training
# windows; see `build_splits`.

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
    limit = benign_config.get("max_bytes_per_member")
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
            budget = member.size if limit is None else min(member.size, int(limit))
            while True:
                block = source.read(chunk_bytes) if consumed < budget else b""
                consumed += len(block)
                data = remainder + block
                if block and consumed < budget:
                    cut = data.rfind(b"\n") + 1
                    data, remainder = data[:cut], data[cut:]
                else:
                    if limit is not None and consumed >= budget and block:
                        data = data[:data.rfind(b"\n") + 1]  # Development limit: drop the partial line.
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
            stats["complete_member_read"] = limit is None or member.size <= int(limit)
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


def prepare_cc25(context):
    flows, audits, identity = cc25_flow_tables()
    manifest = build_partition_manifest(audits["recordings"], validation_fraction=CC25_CONFIG["validation_fraction"],
                                        gap_seconds=CC25_CONFIG["gap_seconds"])
    X, metadata, window_audit = build_flow_windows(
        flows, manifest, window_flows=int(context), stride_flows=int(context),
        benign_cap=CC25_CONFIG["benign"]["max_windows_per_dependency"], hash_key=CC25_CONFIG["benign"]["hash_key"],
    )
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
    flows, audits, identity = cc25_flow_tables()
    manifest = build_partition_manifest(audits["recordings"], validation_fraction=CC25_CONFIG["validation_fraction"],
                                        gap_seconds=CC25_CONFIG["gap_seconds"])
    X, _, _, series, end, start = build_flow_windows(
        flows, manifest, window_flows=BASE_SHAPE_CONTEXT, stride_flows=BASE_SHAPE_CONTEXT,
        benign_cap=CC25_CONFIG["benign"]["max_windows_per_dependency"], hash_key=CC25_CONFIG["benign"]["hash_key"],
        with_series=True)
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
