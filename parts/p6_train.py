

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
