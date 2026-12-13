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
# User, Nov 20 (later): also the causal hybrids, on 3 splits x 2 seeds. A hybrid's parts are scaled together (one factor
# of 3 down, the centre, one up) around its non-causal twin's tuned 10K rates; where the twin is not tuned yet (TLS/QUIC
# GDNTETCN at 10K) around its parts' base-model bests, the usual hybrid start.
MODELS = {"causal_transformer": T.FINAL_RUNS,
          "causal_tetcn": [(split, seed) for split, seed in T.FINAL_RUNS if split in (0, 1, 2) and seed in (42, 43)],
          "causal_gdntetcn+te+tcn": [(split, seed) for split, seed in T.FINAL_RUNS if split in (0, 1, 2) and seed in (42, 43)]}
study = T.Study("stepweights_causal10k", priority=100)
total = 0
for dataset in T.FINAL_DATASETS:
    decisions = T._final_decisions(dataset)
    for name, runs in MODELS.items():
        if len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue
        twin = name.removeprefix(T.FINAL_CAUSAL)
        minutes = T.final_cpu_minutes(name, BUDGET) * (1 if dataset == "cc25" else 8)
        for context in T.FINAL_CONTEXTS:
            decision = decisions.get((twin, BUDGET, context))
            if decision is not None:
                centre, source = decision["rates"], "twin's best"
            else:
                bases = {g: decisions[(T.FINAL_BASE_OF_GROUP[g], BUDGET, context)]["rates"]["all"] for g in T.final_groups(twin)}
                centre, source = bases, "parts' base-model bests (twin not tuned yet)"
            for step in (-1, 0, 1):
                exponents = (step,) * len(centre)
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
