"""Width, depth and parameter count of every final-experiment model at every budget and dataset.
Writes results/final_architectures.json and .md. Run: .venv/bin/python slurm/final_architectures.py"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

rows = []
for dataset in T.FINAL_DATASETS:
    features, classes = T.dataset_info(dataset, dataset in T.ANCHORED_DATASETS)
    for name in T.FINAL_MODELS:
        for budget in T.FINAL_BUDGETS:
            for arm, share in T.final_arms(dataset, budget):
                model = T.final_model(name, budget, dataset, 30, share)
                stages = T.STAGES[model["variant"]]
                config = T.ModelConfig(**{**T._model_kwargs(model), "input_features": features, "num_classes": classes, "context": 30})
                interleaved = model["variant"] in T.INTERLEAVED  # Nov 25: drawn as groups of (GDN layers -> 1 Transformer layer).
                rows.append({
                    "dataset": dataset, "features": features, "classes": classes, "model": name, "budget": budget, "arm": arm,
                    "stages": stages, "skips": list(model.get("skips", [])), "repeats": model.get("repeats", 1),
                    "width": model["tcn_width"] if model["variant"] == "tcn" else model["te_width"],
                    "te_layers": model["te_layers"] if "te" in stages else 0, "heads": model["num_heads"], "feedforward": model["feedforward_dim"],
                    "gdn_layers": (model.get("gdn_layers") or model["te_layers"]) if "gdn" in stages else 0,
                    "tcn_blocks": model["tcn_blocks"] if "tcn" in stages else 0,
                    "dilations": config.dilations() if "tcn" in stages else [],
                    "attnres_layers": config.attnres_layers, "fourier_inputs": 2 * config.fourier_bands * len(config.fourier_features),
                    "causal": bool(model.get("causal")), "positions": model.get("positions", True), "per_step": bool(model.get("per_step")),
                    "parameters": model["_parameters"], "target": round(share * budget)})
                if interleaved:
                    groups = model["te_layers"]
                    rows[-1].update(groups=groups, stages=["gdn", "te"] * groups, gdn_layers=model["gdn_layers"] // groups, te_layers=1,
                                    # Second design (Nov 25 ~6:15 PM PST): one attention residual after the last repeat.
                                    attnres_final=bool(model.get("attnres_final")), attnres_every=0 if model.get("attnres_final") else groups)
out = Path(__file__).resolve().parents[1] / "results"
# Display names and order (user, Nov 20): causal models directly under their twins.
NAMES = {"tcn": "TCN", "transformer": "TE", "causal_transformer": "cTE", "gdn": "GDN", "tetcn": "TETCN",
         "causal_tetcn": "cTETCN", "gdntetcn+te+tcn": "GDNTETCN (skips)", "causal_gdntetcn+te+tcn": "GDNcTETCN (skips)",
         "igdnte+te": "iGDNTE (skip)", "causal_igdnte+te": "iGDNcTE (skip)"}
ORDER = [n for n in NAMES if n in T.FINAL_MODELS] + [n for n in T.FINAL_MODELS if n not in NAMES]
(out / "final_architectures.json").write_text(json.dumps(rows))
lines = ["# Final-experiment architectures (context 15 and 30 share them)", ""]
for dataset in T.FINAL_DATASETS:
    part = [r for r in rows if r["dataset"] == dataset]
    lines += [f"## {dataset} ({part[0]['features']} input features, {part[0]['classes']} classes)", "",
              "Each cell: repeats x shared width (ff = feed-forward width when not 4x the width; h2 = 2 heads instead of 4), actual parameters (deviation from target). Second line: the smaller network of the with-XGBoost arm (none at 10K on TLS and QUIC). "
              "c models (cTE, cTETCN, GDNcTETCN; added Nov 20): the same networks with causal Transformer layers (each step attends only to itself and earlier steps), no sinusoidal positions, and a loss at every step, weighted by a normalised softsign of the step's position (u = t/L, x = 2u - 1, w = x/(1 + |x|) + 1/2, normalised over the window); the window's answer is the last step's prediction.",
              "", "| Model | 10K | 100K | 1M | 10M |", "|---|---|---|---|---|"]
    for name in ORDER:
        cells = []
        for budget in T.FINAL_BUDGETS:
            pair = [r for r in part if r["model"] == name and r["budget"] == budget]
            cells.append("<br>".join(f"{r['repeats']}x w{r['width']}" + (f" ff{r['feedforward']}" if r['feedforward'] not in (0, 4 * r['width']) else "") + (" h2" if r['heads'] == 2 else "") + f", {r['parameters']:,} ({r['parameters'] / r['target'] - 1:+.0%})" for r in pair))
        lines.append(f"| {NAMES.get(name, name)} | " + " | ".join(cells) + " |")
    lines.append("")
(out / "final_architectures.md").write_text("\n".join(lines))
worst = max(rows, key=lambda r: abs(r["parameters"] / r["target"] - 1))
print(len(rows), "rows; worst deviation", worst["dataset"], worst["model"], worst["budget"], worst["arm"], worst["parameters"])
