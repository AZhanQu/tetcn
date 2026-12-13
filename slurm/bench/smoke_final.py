"""End-to-end smoke test of the final-experiment fits (shortened training). Run inside a Slurm job:
.venv/bin/python slurm/bench/smoke_final.py cc25|tls_year22|quic22"""
import json
import shutil
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import tetcn as T

dataset = sys.argv[1]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(8)
root = T.RUNS_ROOT / "smoke_final" / dataset
if len(sys.argv) > 2:  # Second argument: evaluate on at most this many windows per partition (the real runs use 4.5M).
    T.EVAL_MAX = int(sys.argv[2])
cases = [("tcn", 10_000, 15, "network"), ("gdntetcn+te+tcn", 100_000, 30, "network"), ("tetcn", 100_000, 30, "with_xgboost"),
         ("tcn", 100_000, 15, "with_xgboost")]
if dataset == "cc25":
    cases.append(("gdn", 10_000, 30, "with_xgboost"))
if len(sys.argv) > 3:  # Third argument: run only the cases of this arm.
    cases = [case for case in cases if case[3] == sys.argv[3]] + [case for case in cases if case[3] != sys.argv[3]]
for name, budget, context, arm in cases:
    rates = {group: 0.01 for group in T.final_groups(name)}
    spec = T.final_spec(dataset, name, budget, context, rates, (len(name) % 5, 42), arm, (0,) * len(rates))
    spec["train"].update(epochs=2, warmup_epochs=1, epoch_samples=2048)
    out = root / f"{name}_{budget}_{context}_{arm}"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    started = time.perf_counter()
    result = T.fit_and_evaluate(spec, out, device, lambda message: print("   ", message, flush=True))
    line = {"case": [name, budget, context, arm], "seconds": round(time.perf_counter() - started, 1),
            "parameters": result["parameter_count"], "network_parameters": result.get("network_parameter_count"),
            "val_f1": result["evaluations"]["val"]["metrics"]["capture_balanced_macro_f1"],
            "test_f1": result["evaluations"]["test"]["metrics"]["capture_balanced_macro_f1"],
            "xgboost": {k: v for k, v in (result.get("xgboost") or {}).items() if k != "config"},
            "network_val_f1": (result.get("network_evaluations") or {}).get("val", {}).get("metrics", {}).get("capture_balanced_macro_f1")}
    print("RESULT", json.dumps(line), flush=True)
print("SMOKE OK", dataset, device)
