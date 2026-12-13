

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
CODE = {"train": 0, "val": 1, "test": 2, "meta": 2}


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
    seen = set(dependency[outer["train"]].tolist())
    val_seen = np.isin(dependency[outer["val"]], list(seen))
    seen |= set(dependency[outer["val"]].tolist())
    return val_seen, np.isin(dependency[outer["test"]], list(seen))


def build_split(pool, design, index, steps):
    """Build (or verify) one split of a pool; returns its directory."""
    directory = pool.split_dir(design, index)
    if (directory / "info.json").exists():
        if not (directory / f"scaler_s{steps}.json").exists():
            outer_train, stack_train = np.load(directory / "outer_train.npy"), np.load(directory / "stack_train.npy")
            write_json(directory / f"scaler_s{steps}.json", scaler_state_from(pool.X, outer_train, steps, f"{design}_{index}_train"))
            write_json(directory / f"stack_scaler_s{steps}.json",
                       scaler_state_from(pool.X, stack_train, steps, f"{design}_{index}_stack_train"))
        return directory
    metadata, y = pool.metadata, np.asarray(pool.y)
    n_classes = len(pool.class_names)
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
        outer = {name: np.flatnonzero(codes == CODE[name]) for name in SPLIT_NAMES}
        inner_codes, inner_attempts = draw_assignment(design, metadata, outer["train"], RANDOM_SPLITS["stack_shares"],
                                                      split_seed + 1_000_003, y, n_classes, blocks, lengths,
                                                      RANDOM_SPLITS["gap_seconds"], RANDOM_SPLITS["max_attempts"])
        attempts, dropped = {"outer": outer_attempts, "inner": inner_attempts}, int((codes < 0).sum())
    stack_problem = locals().get("stack_problem")
    inner = {name: np.flatnonzero(inner_codes == code) for code, name in enumerate(INNER_NAMES)}
    inner = {name: values[np.isin(values, outer["train"])] for name, values in inner.items()}
    directory.mkdir(parents=True, exist_ok=True)
    for name, values in outer.items():
        save_npy(directory / f"outer_{name}.npy", values)
    for name, values in inner.items():
        save_npy(directory / f"stack_{name}.npy", values)
    dependency = metadata["dependency_id"].to_numpy()
    val_seen, test_seen = _seen_flags(dependency, outer)
    save_npy(directory / "seen_val.npy", val_seen)
    save_npy(directory / "seen_test.npy", test_seen)
    scaler = scaler_state_from(pool.X, outer["train"], steps, f"{design}_{index}_train")
    stack_scaler = (scaler_state_from(pool.X, inner["train"], steps, f"{design}_{index}_stack_train")
                    if len(inner["train"]) else {**scaler, "fit_partition": "unavailable (outer train scaler copied)"})
    write_json(directory / f"scaler_s{steps}.json", scaler)
    write_json(directory / f"stack_scaler_s{steps}.json", stack_scaler)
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
            temporary = path.with_name(f"row_owner.{os.getpid()}.npy")
            np.save(temporary, owner)
            os.replace(temporary, path)
        return np.load(path, mmap_mode="r")
