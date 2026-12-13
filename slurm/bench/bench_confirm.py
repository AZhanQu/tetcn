"""Nov 3: training and inference time of the confirmation study's shapes (each model's best size per design and
context, slurm/bench + tetcn.confirm_selection) on fixed hardware, so models compare without the mix of CPU nodes
and GPUs the fits ran on. Per shape: one training step (batch 128, forward + backward + AdamW), inference per
window at batch 1024 (throughput) and at batch 1 (latency of one window). Random weights and inputs: timing only.
Writes results/confirm_timing_<device>.csv.
Run: srun ... .venv/bin/python slurm/bench/bench_confirm.py cpu|cuda [threads, default 2 as in the fits]"""
import csv, importlib.util, statistics, sys, time, torch
spec = importlib.util.spec_from_file_location("t", "/home/users/azq/tetcn/tetcn.py"); t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
dev = sys.argv[1]
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 2
torch.set_num_threads(threads)
features, classes = t.dataset_info("cc25", True)


def sync():
    if dev == "cuda":
        torch.cuda.synchronize()


def timed(function, seconds=2.0, minimum=3):
    """Median seconds of one call, repeated for about `seconds` after one warm-up call."""
    function(); sync()
    times = []
    while len(times) < minimum or sum(times) < seconds:
        start = time.perf_counter(); function(); sync(); times.append(time.perf_counter() - start)
    return statistics.median(times)


def inputs(batch, context):
    x = torch.randn(batch, context, features, device=dev)
    x[..., -1] = (torch.rand(batch, context, device=dev) < 0.2).float()
    return x


rows = []
for (name, design, context), (score, base) in sorted(t.confirm_selection().items()):
    config = t.ModelConfig(**{**t._model_kwargs(base["model"]), "input_features": features, "num_classes": classes, "context": context})
    net = t.build_model(config).to(dev)
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3)
    x, y = inputs(128, context), torch.randint(0, classes, (128,), device=dev)

    def step():
        optimizer.zero_grad(); torch.nn.functional.cross_entropy(net(x), y).backward(); optimizer.step()
    net.train(); train_ms = timed(step) * 1000
    net.eval()
    big, one = inputs(1024, context), inputs(1, context)
    with torch.inference_mode():
        throughput_us = timed(lambda: net(big)) * 1e6 / 1024
        latency_ms = timed(lambda: net(one)) * 1000
    row = {"model": name, "design": design, "context": context, "parameters": base["model"]["_parameters"], "device": dev,
           "threads": threads if dev == "cpu" else "", "train_step_ms": round(train_ms, 2), "epoch_s": round(train_ms * 64 / 1000, 2),
           "infer_us_per_window_b1024": round(throughput_us, 2), "latency_ms_b1": round(latency_ms, 3)}
    rows.append(row)
    print(row, flush=True)
    del net, optimizer
path = f"/home/users/azq/tetcn/results/confirm_timing_{dev}.csv"
with open(path, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
print("wrote", path)
