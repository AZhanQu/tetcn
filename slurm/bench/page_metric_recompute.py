"""Recompute, from saved predictions and the dataset's own labels, the scores the live page shows for a few fits
(user, Nov 17). Arguments: trial ids.  Prints stored vs recomputed plain and capture-balanced macro F1."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tetcn as T

for identifier in sys.argv[1:]:
    directory = T.RUNS_ROOT / "trials" / identifier[:2] / identifier
    spec = json.loads((directory / "spec.json").read_text())
    record = json.loads((directory / "result.json").read_text())
    data = spec["data"]
    split = T.SplitData(data["dataset"], data["context"], data["design"], data["split_index"], anchored=data.get("anchored", False),
                        isolated=data.get("isolated_context", False))
    y_all = np.asarray(split.pool.y)
    names = T.SUBSETS[data.get("subset", "outer")]
    train = split.indices(names[0])
    saved = np.load(directory / "predictions.npz")
    print(f"\n{identifier} {data['dataset']} context {data['context']} split {data['split_index']} seed {spec['seed']} "
          f"{spec['tags']['variant']} {spec['tags']['budget']} {spec['tags']['arm']} | pool {len(y_all)} windows x {split.steps} steps, "
          f"{len(split.class_names)} classes, groups {len(np.unique(split.groups))}")
    for part, index_name in names[3].items():
        indices = split.indices(index_name)
        overlap = len(np.intersect1d(indices, train))
        full = len(indices)
        if full > T.EVAL_MAX:
            indices = indices[T.stratified_subsample(y_all[indices], T.EVAL_MAX)]
        predicted = saved[f"{part}_predicted"] if f"{part}_predicted" in saved.files else saved[part].argmax(axis=1)
        truth, groups = y_all[indices], split.groups[indices]
        # Weights written out here from the definition: classes get equal total weight; within a class, its
        # groups get equal weight; within a (class, group) pair, windows get equal weight... as the pipeline states
        # it: N / (classes present x groups of the class x size of the window's group).
        frame = pd.DataFrame({"y": truth, "g": groups})
        group_size = frame.groupby("g")["y"].transform("size").to_numpy(float)
        groups_of_class = frame.drop_duplicates().groupby("y")["g"].nunique()
        weights = len(frame) / (len(groups_of_class) * frame["y"].map(groups_of_class).to_numpy(float) * group_size)
        labels = np.arange(len(split.class_names))
        plain = f1_score(truth, predicted, labels=labels, average="macro", zero_division=0)
        balanced = f1_score(truth, predicted, labels=labels, average="macro", sample_weight=weights, zero_division=0)
        stored = record["result"]["evaluations"][part]["metrics"]
        print(f"  {part}: {len(indices)} of {full} windows, {overlap} shared with training | page metric stored {stored['capture_balanced_macro_f1']:.6f} "
              f"recomputed {balanced:.6f} | plain macro F1 stored {stored['macro_f1']:.6f} recomputed {plain:.6f} | accuracy {np.mean(truth == predicted):.4f}")
