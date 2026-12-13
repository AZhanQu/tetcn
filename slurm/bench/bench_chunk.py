import importlib.util, sys, time, torch
spec = importlib.util.spec_from_file_location("t", "/home/users/azq/tetcn/tetcn.py"); t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
torch.set_num_threads(2)
exec(open("/home/users/azq/tetcn/slurm/bench/bench_hybrid.py").read().split("if part in")[0].split("dev = sys.argv[1]")[1].split("\n", 1)[1].replace("def sync", "dev='cpu'\ndef sync"))
specs = [s for s in t.context_sweep_specs() if s["seed"] == 42 and s["data"]["design"] == "temporal" and s["tags"]["variant"] == "gdn"]
for c in [15, 30, 60, 240]:
    for j in [0, 4]:
        s = next(x for x in specs if x["data"]["context"] == c and x["tags"]["target_parameters"] == t.sweep_targets(c)[j])
        out = {"rec": time_step(s["model"], c, "recurrent") * 1000}
        for cs in [8, 16, 32, 64]:
            t.chunked_gated_delta_rule.__defaults__ = (cs,)
            out[f"c{cs}"] = time_step(s["model"], c, "chunked") * 1000
        print(f"ctx {c:3d} params {s['model']['_parameters']:8d} " + " ".join(f"{k} {v:7.0f}" for k, v in out.items()), flush=True)
