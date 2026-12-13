"""Checks of the Nov 1 model changes: chunked/fla gated delta rule vs the recurrent form, parameter formula,
skips and LR groups of the GDN hybrids. Run: .venv/bin/python slurm/bench/test_hybrids.py [cuda]"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tetcn as T
from fla.ops.gated_delta_rule import naive_recurrent_gated_delta_rule

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
torch.manual_seed(0)
dtype = torch.float32 if device == "cuda" else torch.float64
for (B, L, H, K, V) in [(3, 15, 4, 8, 16), (2, 70, 4, 16, 32), (2, 240, 4, 32, 64)]:
    q = torch.nn.functional.normalize(torch.randn(B, L, H, K, dtype=dtype, device=device), dim=-1) * K ** -0.5
    k = torch.nn.functional.normalize(torch.randn(B, L, H, K, dtype=dtype, device=device), dim=-1)
    v = torch.randn(B, L, H, V, dtype=dtype, device=device)
    real = (torch.rand(B, L, 1, device=device) > 0.3).to(dtype)
    beta = torch.sigmoid(torch.randn(B, L, H, dtype=dtype, device=device)) * real
    g = -torch.rand(B, L, H, dtype=dtype, device=device) * 3 * real
    for x in (q, k, v, beta, g):
        x.requires_grad_(True)
    ref, _ = naive_recurrent_gated_delta_rule(q, k, v, beta, g, scale=1.0)
    ref = ref.to(dtype)
    fns = {"chunked": lambda: T.chunked_gated_delta_rule(q, k, v, g, beta)}
    if device == "cuda":
        fns["fla"] = lambda: T._fla()(q, k, v, g, beta, scale=1.0)[0]
    w = torch.randn_like(ref)
    gref = torch.autograd.grad((ref * w).sum(), (q, k, v, beta, g))
    for name, fn in fns.items():
        out = fn()
        gout = torch.autograd.grad((out * w).sum(), (q, k, v, beta, g))
        print(L, name, "out", f"{(out - ref).abs().max().item():.2e}", "grad",
              " ".join(f"{(a - b).abs().max().item() / (b.abs().max().item() + 1e-12):.1e}" for a, b in zip(gout, gref)))

for variant in ("tetcn", "tcnte", "gdntetcn", "gdntcnte", "gdn", "tcn", "transformer"):
    stages = T.STAGES[variant]
    for skips in [()] + ([tuple(stages[1:i + 1]) for i in range(1, len(stages))] + [tuple(stages[-1:])] if len(stages) > 1 else []):
        for tw, cw in ((24, 24), (24, 16)):
            try:
                cfg = T.ModelConfig(variant=variant, te_width=tw, tcn_width=cw, feedforward_dim=4 * tw, context=60,
                                    pool="masked_mean", skips=skips)
            except ValueError as error:
                assert skips and tw != cw, error
                continue
            model = T.build_model(cfg).to(device)
            assert T.count_parameters(cfg) == T.parameter_count_formula(cfg), (variant, skips)
            if len(stages) > 1:
                groups = T.lr_parameter_groups(model, {{"te": "encoder"}.get(s, s): 0.01 for s in stages})
            x = torch.randn(4, 60, 5, device=device)
            x[..., -1] = (torch.rand(4, 60, device=device) < 0.3).float()
            y = model(x)
            y.sum().backward()
            assert torch.isfinite(y).all() and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            print(variant, skips, tw, cw, T.count_parameters(cfg), "ok")
