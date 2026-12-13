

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
