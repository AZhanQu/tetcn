"""User, Nov 25 (~5:40 PM PST): one fit each of three iGDNTE layouts at the same parameter budget (so wider), same rates
as the tuned iGDNTE, validation scores compared with our iGDNTE (3 groups of 3 GDN -> TE, then an attention residual).
TLS-Year22, 10K, context 15, split 0, seed 42, rates gdn 0.01 / encoder 0.01 (TLS iGDNTE 10K's tuned point).
Tags stage "probe": no driver, page or finish_first rule uses these fits. Usage: probe.py queue | report"""
import sys, json
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tetcn as T

LAYOUTS = {"ours (GDNx3->TE)x3 -> AR": (3, 3), "(GDNx2->TE)x2 -> AR": (2, 2), "(GDNx2->TE)x1 -> AR": (1, 2), "(GDNx1->TE)x2 -> AR": (2, 1), "(GDNx1->TE)x1 -> AR": (1, 1), "ours, width 8, ff 4": (3, 3, {"te_width": 8, "tcn_width": 8, "num_heads": 4, "feedforward_dim": 4})}
DATASET, BUDGET, CONTEXT, RUN, RATES = "tls_year22", 10_000, 15, (0, 42), {"gdn": 0.01, "encoder": 0.01}


def spec_for(groups, per_group, override=None):
    saved = (T.FINAL_TE_LAYERS, T.FINAL_GDN_PER_TE, T.FINAL_ATTNRES_EVERY)
    T.FINAL_TE_LAYERS, T.FINAL_GDN_PER_TE, T.FINAL_ATTNRES_EVERY = groups, per_group, groups
    try:
        spec = T.final_spec(DATASET, "igdnte+te", BUDGET, CONTEXT, RATES, RUN, stage="final" if (groups, per_group) == (3, 3) and not override else "probe")
        if override:  # User, Nov 25 (~6 PM PST): our layout made wider by shrinking the feed-forward instead of removing layers.
            features, classes = T.dataset_info(DATASET, DATASET in T.ANCHORED_DATASETS)
            model = {k: v for k, v in spec["model"].items() if not k.startswith("_")}
            spec["model"] = T.full_model_dict({**model, **override}, features, classes, CONTEXT)
    finally:
        T.FINAL_TE_LAYERS, T.FINAL_GDN_PER_TE, T.FINAL_ATTNRES_EVERY = saved
    return spec


def describe(spec):
    m = spec["model"]
    return f"width {m['te_width']}, heads {m['num_heads']}, feed-forward {m['feedforward_dim']}, TE layers {m['te_layers']}, GDN layers {m['gdn_layers']}, params {m['_parameters']:,}"


if __name__ == "__main__":
    for label, (groups, per_group, *override) in LAYOUTS.items():
        spec = spec_for(groups, per_group, override[0] if override else None)
        ident = T.trial_id({**spec, "pipeline_version": T.PIPELINE_VERSION})
        if sys.argv[1] == "queue" and ((groups, per_group) != (3, 3) or override):
            spec["resources"] = {"device": "cpuv11", "cpu_hours": 1.2}
            T.enqueue(spec, priority=10)
        res = T.trial_result(ident)
        score = "running/queued" if res is None else f"val F1 {T._val_f1(ident):.4f}  ({res['wall_seconds'] / 60:.0f} min on {res['device']})"
        print(f"{label:28s} {describe(spec)}  id {ident[:12]}  {score}")
