"""Smoke test: one hybrid sweep spec (GDN->TCN->TE, both skips, context 60) through fit_and_evaluate for 2 short epochs."""
import sys, tempfile, json
from pathlib import Path
sys.path.insert(0, "/home/users/azq/tetcn")
import tetcn as T
spec = next(s for s in T.hybrid_sweep_specs() if s["tags"]["variant"] == "gdntcnte+tcn+te" and s["data"]["context"] == 60
            and s["data"]["design"] == "random_windows" and s["seed"] == 42)
spec.pop("_cost"); spec.pop("_cpu_ok")
spec["train"] = {**spec["train"], "epochs": 2, "epoch_samples": 1024}
print(json.dumps({k: spec[k] for k in ("model", "train")}, default=str)[:900], flush=True)
out = Path(tempfile.mkdtemp(dir="/scratch/users/azq"))
res = T.fit_and_evaluate(spec, out, __import__("torch").device("cpu"), print)
print("RESULT", {k: res.get(k) for k in ("best_epoch", "epochs_run")}, (res.get("evaluations") or {}).get("test", {}).get("metrics", {}).get("capture_balanced_macro_f1"))
