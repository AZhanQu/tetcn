"""Re-score finished fits on the 1M final-evaluation sample (user, Nov 25: final evaluations on TLS/QUIC use "1M each"
instead of 4.5M). Fits that finished before the change were evaluated on the 4.5M sample; the 1M are drawn from within
it (final_evaluation_sample in parts/p6_train.py), and every fit saved its predicted class for each of the 4.5M windows
(predictions.npz), so its scores on the 1M can be computed exactly. No model is run and nothing is retrained.

For every evaluation of more than 1M windows in a finished final-experiment fit:
  1. check that the saved predictions line up with the labels: the confusion table recomputed on the 4.5M must equal
     the stored one exactly, and the capture-balanced macro F1 the stored value; a fit that fails is left untouched;
  2. compute the report on the 1M windows with the same scikit-learn calls as full_report;
  3. keep the original reports beside the result (result.eval4500k.json.gz) and replace them in result.json.
What cannot be recomputed from predicted classes (the loss, and capture or detection scores built from probabilities)
keeps its 4.5M value and is listed in the report's "rescored" entry. The with-XGBoost arm's separate network scores
(network_evaluations) are left as they are.

    python slurm/rescore_eval.py run [--dry] [--limit N] [--workers N]   (as a Slurm job: slurm/rescore_eval.sbatch)
    python slurm/rescore_eval.py loop SECONDS                            (stragglers from workers on the older code)
"""
import collections
import gzip
import json
import multiprocessing
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

CACHE = T.RUNS_ROOT / "eval_cache_1m"
LOG = CACHE / "rescore_log.jsonl"
SIDE = "result.eval4500k.json.gz"
DATASETS = ("tls_year22", "quic22")  # CC25's evaluation partitions hold a few thousand windows: nothing to do there.
_LOADED = {}


def final_trials():
    """Identifiers of the final-experiment fits on the large datasets, current and archived."""
    seen = []
    for dataset in DATASETS:
        study = T.RUNS_ROOT / "studies" / f"final_{dataset}"
        for path in sorted(study.glob("trials*.jsonl")):
            for row in T.read_jsonl(path):
                if row.get("tags", {}).get("stage") == "final":
                    seen.append(row["id"])
    return list(dict.fromkeys(seen))


def data_key(data):
    return (data["dataset"], int(data["context"]), data["design"], int(data["split_index"]), bool(data.get("anchored", False)),
            data.get("isolated_context", False))


def cache_file(key, index_name):
    return CACHE / ("_".join(str(part) for part in key) + f"_{index_name}.npz")


def build_caches(key):
    """Labels, capture groups and capture-balanced weights of each large evaluation partition of one data split, on the
    4.5M sample, and the positions of the 1M sample within it."""
    dataset, context, design, index, anchored, isolated = key
    started = time.time()
    split = T.SplitData(dataset, context, design, index, anchored=anchored, isolated=isolated)
    y_all = np.asarray(split.pool.y)
    built = []
    for index_name in ("outer_val", "outer_test", "stack_meta"):
        path = cache_file(key, index_name)
        if path.exists():
            continue
        try:
            indices = split.indices(index_name)
        except Exception as error:
            built.append(f"{index_name}: no such partition ({type(error).__name__})")
            continue
        if len(indices) <= T.EVAL_MAX:
            built.append(f"{index_name}: {len(indices):,} windows, not sampled")
            continue
        first = T.stratified_subsample(y_all[indices], T.EVAL_MAX)
        kept, inner = T.final_evaluation_sample(y_all[indices])
        assert np.array_equal(kept, first[inner])
        y = y_all[indices[first]].astype(np.int64)
        groups = np.asarray(split.groups)[indices[first]]
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, y=y.astype(np.int16), groups=groups, inner=inner, full_size=len(indices),
                 weights_full=T.evaluation_capture_balanced_weights(groups, y),
                 weights_inner=T.evaluation_capture_balanced_weights(groups[inner], y[inner]),
                 class_names=np.asarray(split.class_names), excluded=json.dumps(split.pool.info.get("excluded_for_without_metrics") or []),
                 benign=json.dumps(split.pool.info.get("benign_id")))
        os.replace(temporary, path)
        built.append(f"{index_name}: {len(indices):,} -> {len(first):,} -> {len(inner):,} windows")
    return key, built, time.time() - started


def cache(key, index_name):
    path = cache_file(key, index_name)
    if path not in _LOADED:
        if len(_LOADED) >= 6:
            _LOADED.pop(next(iter(_LOADED)))
        with np.load(path, allow_pickle=False) as data:
            _LOADED[path] = {name: data[name] for name in data.files}
        entry = _LOADED[path]
        entry["y"] = entry["y"].astype(np.int64)
        entry["class_names"] = [str(name) for name in entry["class_names"]]
        entry["excluded"] = json.loads(str(entry["excluded"]))
    return _LOADED[path]


def macro_f1(confusion):
    """Macro F1 over all classes from a (weighted) confusion table, as f1_score(labels=all, zero_division=0)."""
    true, predicted, hit = confusion.sum(1), confusion.sum(0), np.diag(confusion)
    total = true + predicted
    return float(np.where(total > 0, 2 * hit / np.where(total > 0, total, 1), 0.0).mean())


def report_on(y_true, y_pred, groups, weights, class_names, excluded):
    """The parts of full_report (parts/p6_train.py) that follow from predicted classes, with the same calls."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    n = len(class_names)
    labels = np.arange(n)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "capture_balanced_accuracy": float(accuracy_score(y_true, y_pred, sample_weight=weights)),
        "capture_balanced_macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", sample_weight=weights, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
    }
    if excluded:
        keep = ~np.isin(np.asarray(class_names)[y_true], excluded)
        kept_labels = sorted(set(y_true[keep].tolist()))
        kept_weights = T.evaluation_capture_balanced_weights(np.asarray(groups)[keep], y_true[keep])
        tag = "_".join(name.lower() for name in excluded)
        metrics[f"capture_balanced_macro_f1_without_{tag}"] = float(f1_score(
            y_true[keep], y_pred[keep], labels=kept_labels, average="macro", sample_weight=kept_weights, zero_division=0))
    per_class = classification_report(y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0)
    return {"windows": int(len(y_true)), "metrics": metrics, "per_class": {name: per_class[name] for name in class_names},
            "confusion_counts": confusion_matrix(y_true, y_pred, labels=labels).tolist()}


def rescore(argument):
    identifier, dry = argument
    try:
        directory = T.trial_dir(identifier)
        path = directory / "result.json"
        if not path.exists():
            return identifier, "not finished", {}
        record = T.read_json(path)
        if record.get("status") != "ok":
            return identifier, "status " + str(record.get("status")), {}
        evaluations = (record.get("result") or {}).get("evaluations") or {}
        todo = [name for name, report in evaluations.items() if isinstance(report, dict) and report.get("windows", 0) > T.EVAL_KEEP]
        if not todo:
            return identifier, "already on 1M or smaller", {}
        data = record["spec"]["data"]
        partitions = T.SUBSETS[data.get("subset", "outer")][3]
        with np.load(directory / "predictions.npz") as saved:
            predicted = {name: saved[f"{name}_predicted"].astype(np.int64) for name in todo if f"{name}_predicted" in saved.files}
        new, change = {}, {}
        for name in todo:
            report = evaluations[name]
            if name not in predicted:
                return identifier, f"no saved predictions for {name}", {}
            entry = cache(data_key(data), partitions[name])
            y, n = entry["y"], len(entry["class_names"])
            if len(predicted[name]) != len(y) or report["windows"] != len(y):
                return identifier, f"{name}: {len(predicted[name]):,} predictions, {len(y):,} labels", {}
            pairs = y * n + predicted[name]
            if not np.array_equal(np.bincount(pairs, minlength=n * n).reshape(n, n), np.asarray(report["confusion_counts"])):
                return identifier, f"{name}: confusion table differs from the stored one", {}
            weighted = macro_f1(np.bincount(pairs, weights=entry["weights_full"], minlength=n * n).reshape(n, n))
            if abs(weighted - report["metrics"]["capture_balanced_macro_f1"]) > 1e-9:
                return identifier, f"{name}: capture-balanced F1 {weighted:.9f} against the stored {report['metrics']['capture_balanced_macro_f1']:.9f}", {}
            inner = entry["inner"]
            fresh = report_on(y[inner], predicted[name][inner], entry["groups"][inner], entry["weights_inner"], entry["class_names"], entry["excluded"])
            kept = sorted(key for key in report["metrics"] if key not in fresh["metrics"]) + sorted(
                key for key in report if key in ("capture_metrics", "detection", "inference_ms_per_window"))
            merged = {**report, **fresh, "metrics": {**report["metrics"], **fresh["metrics"]},
                      "rescored": {"from_windows": int(report["windows"]), "kept_from_the_larger_sample": kept,
                                   "at": T.utc_now(), "tool": "slurm/rescore_eval.py"}}
            new[name] = merged
            change[name] = merged["metrics"]["capture_balanced_macro_f1"] - report["metrics"]["capture_balanced_macro_f1"]
        if dry:
            return identifier, "would re-score", change
        side = directory / SIDE
        if not side.exists():  # The original reports, once.
            temporary = directory / (SIDE + ".tmp")
            with gzip.open(temporary, "wt", encoding="utf-8") as stream:
                json.dump({"evaluations": {name: evaluations[name] for name in todo}, "saved_utc": T.utc_now()}, stream)
            os.replace(temporary, side)
        record["result"]["evaluations"].update(new)
        temporary = directory / "result.json.rescore.tmp"
        T.write_json(temporary, record)
        os.replace(temporary, path)
        return identifier, "re-scored", change
    except Exception as error:
        return identifier, f"error {type(error).__name__}: {str(error)[:160]}", {}


def needed_keys(identifiers):
    keys = collections.Counter()
    for identifier in identifiers:
        spec = T.trial_dir(identifier) / "spec.json"
        if spec.exists():
            keys[data_key(T.read_json(spec)["data"])] += 1
    return keys


def run(dry, limit, workers, only_new=False, shard=(0, 1)):
    CACHE.mkdir(exist_ok=True)
    identifiers = final_trials()
    keys = needed_keys(identifiers)  # Of every fit, so that one first run builds all caches (shards never build the same one).
    known_path = CACHE / "checked_small.txt"  # Fits already found to be on 1M or fewer windows: not read again.
    if only_new:  # Straggler pass: only finished fits without the side file that were not checked before.
        known = set(known_path.read_text().split()) if known_path.exists() else set()
        identifiers = [i for i in identifiers if i not in known and (T.trial_dir(i) / "result.json").exists() and not (T.trial_dir(i) / SIDE).exists()]
    random.Random(0).shuffle(identifiers)
    identifiers = identifiers[shard[0]::shard[1]]
    if limit:
        identifiers = identifiers[:limit]
    missing = [key for key in keys if not all(cache_file(key, name).exists() for name in ("outer_val", "outer_test"))]
    print(f"{time.strftime('%F %T')} {len(identifiers):,} fits, {len(keys)} data splits, {len(missing)} without a cache; dry={dry}", flush=True)
    if missing:
        with multiprocessing.Pool(min(5, workers, len(missing))) as pool:
            for key, built, seconds in pool.imap_unordered(build_caches, missing):
                print(f"   cache {key}: {'; '.join(built)} ({seconds:.0f} s)", flush=True)
    counts, changes, started = collections.Counter(), collections.defaultdict(list), time.time()
    log_path = LOG if shard[1] == 1 else LOG.with_name(f"rescore_log_{shard[0]}of{shard[1]}.jsonl")  # One file per shard.
    with multiprocessing.Pool(workers) as pool, open(log_path, "a", encoding="utf-8") as log:
        for done, (identifier, status, change) in enumerate(pool.imap_unordered(rescore, [(i, dry) for i in identifiers], chunksize=4), 1):
            counts[status if status in ("re-scored", "would re-score", "already on 1M or smaller", "not finished") else "PROBLEM: " + status.split(":")[0]] += 1
            for name, value in change.items():
                changes[name].append(value)
            if only_new and status == "already on 1M or smaller":
                with open(known_path, "a", encoding="utf-8") as stream:
                    stream.write(identifier + "\n")
            if status not in ("already on 1M or smaller", "not finished"):
                log.write(json.dumps({"id": identifier, "status": status, "change": change, "dry": dry, "at": T.utc_now()}) + "\n")
            if status.startswith(("error", "no saved")) or ":" in status and not status.startswith("status"):
                print(f"   PROBLEM {identifier}: {status}", flush=True)
            if done % 500 == 0:
                print(f"   {done:,} of {len(identifiers):,} in {time.time() - started:.0f} s; {dict(counts)}", flush=True)
    print(f"{time.strftime('%F %T')} finished in {time.time() - started:.0f} s: {dict(counts)}")
    for name, values in sorted(changes.items()):
        values = np.asarray(values)
        print(f"   {name}: capture-balanced macro F1 on 1M minus on 4.5M over {len(values):,} fits: mean {values.mean():+.5f}, SD {values.std():.5f}, "
              f"largest {np.abs(values).max():.5f}, 95% within {np.percentile(np.abs(values), 95):.5f}", flush=True)
    return counts


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    option = lambda name, default: int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default  # noqa: E731
    if command == "run":
        run("--dry" in sys.argv, option("--limit", 0), option("--workers", 8), shard=(option("--shard", 0), option("--shards", 1)))
    elif command == "loop":
        while True:
            try:
                run(False, 0, 1, only_new=True)
            except Exception as error:
                print(time.strftime("%F %T"), "skipped:", type(error).__name__, error, flush=True)
            time.sleep(int(sys.argv[2]))
    else:
        sys.exit(__doc__)
