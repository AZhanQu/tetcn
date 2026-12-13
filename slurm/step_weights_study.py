"""Step-weighting study of the causal models at 10K (user, Nov 20): uniform, linear, sigmoid and mix per-step loss weights
(see step_weight_matrix), each at TE's tuned 10K rate on the same dataset and context and one factor of 3 either side,
15 fits per point (5 random-window splits x 3 seeds), CC25 + TLS-Year22 + QUIC22, contexts 15 and 30. Every fit also
records per-step F1 curves. Queue class v9 (new code only), band 50-69 (ahead of all other work, user), plus gpusmall
entries for the dedicated 10K/100K GPU worker. Run once: .venv/bin/python slurm/step_weights_study.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

BUDGET, BAND = 10_000, (50, 69)  # User, Nov 20: prioritise this study (ahead of all other work).
# User, Nov 20 (later): also the causal hybrids, on 3 splits x 2 seeds. User, Nov 20 (later still): "fix the GDN and
# TCN parts": a hybrid's GDN and TCN parts stay at the same-size base models' best rates (GDN, TCN at 10K, same dataset
# and context) and only its Transformer part moves, over the cTE study's three rates (TE's 10K best, one factor of 3
# either side). The first, joint-scaled hybrid design is archived in trials.jointscale_hybrids.jsonl.
CONTEXTS = [int(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--context=")] or list(T.FINAL_CONTEXTS)
# User, Nov 20 (2 AM PST): context 30 on one dataset, then the other: --dataset=quic22 --band=70,79, then
# --dataset=tls_year22 --band=80,89 (after the context-15 study's 1-69, before all other work).
DATASETS = [a.split("=")[1] for a in sys.argv[1:] if a.startswith("--dataset=")] or list(T.FINAL_DATASETS)
BAND = next((tuple(int(x) for x in a.split("=")[1].split(",")) for a in sys.argv[1:] if a.startswith("--band=")), BAND)
MODELS = {"causal_transformer": T.FINAL_RUNS,
          "causal_tetcn": [(split, seed) for split, seed in T.FINAL_RUNS if split in (0, 1, 2) and seed in (42, 43)],
          "causal_gdntetcn+te+tcn": [(split, seed) for split, seed in T.FINAL_RUNS if split in (0, 1, 2) and seed in (42, 43)]}
study = T.Study("stepweights_causal10k", priority=100)
total = 0
for dataset in DATASETS:
    decisions = T._final_decisions(dataset)
    for name, runs in MODELS.items():
        if [a for a in sys.argv[1:] if not a.startswith("--")] and name not in sys.argv[1:]:
            continue
        twin = name.removeprefix(T.FINAL_CAUSAL)
        minutes = T.final_cpu_minutes(name, BUDGET) * (1 if dataset == "cc25" else 8)
        for context in CONTEXTS:
            groups = T.final_groups(twin)
            centre = {g: decisions[(T.FINAL_BASE_OF_GROUP[g] if g != "all" else twin, BUDGET, context)]["rates"]["all"] for g in groups}
            source = "TE's best" if groups == ["all"] else "base-model bests; only the TE part moves"
            for step in (-1, 0, 1):
                exponents = tuple(step if g in ("all", "encoder") else 0 for g in sorted(centre))
                rates = T.final_rates(centre, exponents)
                for scheme in T.STEP_WEIGHTS:
                    for run in runs:
                        spec = T.final_spec(dataset, name, BUDGET, context, rates, run, "network", exponents=exponents,
                                            stage="step_weights", step_weights=scheme)
                        spec["tags"]["step_weights"] = scheme
                        identifier = T._queue_both(study, spec, minutes, True, BAND, version="v9")
                        T.final_small_entry(identifier, spec["tags"], minutes, BAND)
                        total += 1
            print(dataset, name, context, source, centre)
print(total, "fits queued (identical specs share one fit)")
