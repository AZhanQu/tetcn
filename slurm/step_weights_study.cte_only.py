"""Step-weighting study of the causal TE at 10K (user, Nov 20): uniform, linear, sigmoid and mix per-step loss weights
(see step_weight_matrix), each at TE's tuned 10K rate on the same dataset and context and one factor of 3 either side,
15 fits per point (5 random-window splits x 3 seeds), CC25 + TLS-Year22 + QUIC22, contexts 15 and 30. Every fit also
records per-step F1 curves. Queue class v9 (new code only), band 50-69 (ahead of all other work, user), plus gpusmall
entries for the dedicated 10K/100K GPU worker. Run once: .venv/bin/python slurm/step_weights_study.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

NAME, BUDGET, BAND = "causal_transformer", 10_000, (50, 69)  # User, Nov 20: prioritise this study (ahead of all other work).
study = T.Study("stepweights_causal10k", priority=100)
total = 0
for dataset in T.FINAL_DATASETS:
    decisions = T._final_decisions(dataset)
    minutes = T.final_cpu_minutes(NAME, BUDGET) * (1 if dataset == "cc25" else 8)
    for context in T.FINAL_CONTEXTS:
        centre = decisions[("transformer", BUDGET, context)]["rates"]
        for step in (-1, 0, 1):
            rates = T.final_rates(centre, (step,))
            for scheme in T.STEP_WEIGHTS:
                for run in T.FINAL_RUNS:
                    spec = T.final_spec(dataset, NAME, BUDGET, context, rates, run, "network", exponents=(step,), stage="step_weights")
                    if scheme != "uniform":  # Uniform is the current loss: the same spec as the main search's points.
                        spec["train"]["step_weights"] = scheme
                    spec["tags"]["step_weights"] = scheme
                    identifier = T._queue_both(study, spec, minutes, True, BAND, version="v9")
                    T.final_small_entry(identifier, spec["tags"], minutes, BAND)
                    total += 1
        print(dataset, context, "TE rate", centre["all"], "-> rates", [T.final_rates(centre, (s,))["all"] for s in (-1, 0, 1)])
print(total, "fits queued (identical specs share one fit)")
