"""Nov 1 benchmark: GDN recurrent vs chunked (CPU) vs fla kernel (GPU) training steps, and train-step time of
the hybrid sweep shapes. Run: srun ... .venv/bin/python slurm/bench/bench_hybrid.py cpu|cuda"""
import importlib.util, os, sys, time, torch
spec = importlib.util.spec_from_file_location("t", "/home/users/azq/tetcn/tetcn.py"); t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
dev = sys.argv[1]; torch.set_num_threads(2)
part = sys.argv[2] if len(sys.argv) > 2 else "all"
def sync():
    if dev == "cuda": torch.cuda.synchronize()
def time_step(m, c, impl=None, reps=3):
    t.GDN_IMPLEMENTATION = impl or ""
    cfg = t.ModelConfig(**{**t._model_kwargs(m), "input_features": 20, "num_classes": 7, "context": c})
    net = t.build_model(cfg).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3)
    x = torch.randn(128, c, 20, device=dev); x[..., -1] = (torch.rand(128, c, device=dev) < 0.2).float(); y = torch.randint(0, 7, (128,), device=dev)
    def step():
        opt.zero_grad(); torch.nn.functional.cross_entropy(net(x), y).backward(); opt.step()
    step(); sync(); t0 = time.time()
    for _ in range(reps): step()
    sync(); return (time.time() - t0) / reps
if part in ("all", "gdn"):
    specs = [s for s in t.context_sweep_specs() if s["seed"] == 42 and s["data"]["design"] == "temporal" and s["tags"]["variant"] == "gdn"]
    for c in [15, 60, 240]:
        for j in [0, 4]:
            s = next(x for x in specs if x["data"]["context"] == c and x["tags"]["target_parameters"] == t.sweep_targets(c)[j])
            impls = ["recurrent", "chunked"] + (["fla"] if dev == "cuda" else [])
            ms = {i: time_step(s["model"], c, i) * 1000 for i in impls}
            print(f"GDN {dev} ctx {c:3d} params {s['model']['_parameters']:8d} " + " ".join(f"{i} {v:8.1f} ms" for i, v in ms.items()), flush=True)
if part in ("all", "hybrid"):
    specs = [s for s in t.hybrid_sweep_specs() if s["seed"] == 42 and s["data"]["design"] == "temporal" and "+" not in s["tags"]["variant"]]
    for c in [15, 60, 240]:
        for j in [0, 2, 4]:
            for v in t.HYBRID_VARIANTS:
                s = next(x for x in specs if x["tags"]["variant"] == v and x["data"]["context"] == c and x["tags"]["target_parameters"] == t.sweep_targets(c)[j])
                st = time_step(s["model"], c)
                print(f"HYB {dev} {v:9s} ctx {c:3d} params {s['model']['_parameters']:8d} step_ms {st*1000:8.1f} est_cpu_min {st*64*120/60:7.0f}", flush=True)
