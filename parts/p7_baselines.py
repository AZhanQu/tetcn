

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
    weights = {k: evaluation_capture_balanced_weights(split.groups[v], y_all[v]) for k, v in index.items()}
    weights["meta"] = capture_balanced_weights(split.groups[index["meta"]], y_all[index["meta"]])
    weights["val"] = capture_balanced_weights(split.groups[index["val"]], y_all[index["val"]])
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
