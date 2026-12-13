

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
