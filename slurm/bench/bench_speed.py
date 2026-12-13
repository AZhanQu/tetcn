"""Speed checks for the final models (Nov 25; user: can training be parallelised or made faster in general, and would
widths that are multiples of 8 train faster). TIMING ONLY: random inputs, no data, no fits, nothing written to the runs.
    python slurm/bench/bench_speed.py cpu|cuda [--smoke]
Parts: (1) the chunked gated delta rule with its unused work removed, checked bit for bit against the current one;
(2) the same with the two triangular solves replaced by matrix products; flash-linear-attention's kernel on GPU;
(3) widths and feed-forward sizes around multiples of 8; (4) CPU threads per fit; (5) several fits at once (CPU: 3 per
job; GPU: 6 per GPU, with and without CUDA MPS); (6) where a training step's time goes."""
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tetcn as T
import torch
import torch.nn.functional as F

CONTEXT, BATCH = 15, 128
ORIGINAL = T.chunked_gated_delta_rule


def chunked_lean(q, k, v, g, beta, chunk=T.GDN_CHUNK, product=False):
    """chunked_gated_delta_rule without the work whose result is never used: the `keys` solve is needed only from the
    second chunk on (the state is zero before the first), and the state update only when another chunk follows. At
    context 15 the window is one chunk, so one of the two triangular solves and the state update drop out.
    product=True also replaces each triangular solve by the inverse of the unit lower-triangular system as a product,
    (I + N)^-1 = (I - N)(I + N^2)(I + N^4)... (N strictly lower, so N^chunk = 0): matrix products only."""
    B, steps, H, K = q.shape
    V = v.shape[-1]
    pad = (-steps) % chunk
    q, k, v = (F.pad(x, (0, 0, 0, 0, 0, pad)).transpose(1, 2) for x in (q, k, v))
    g, beta = (F.pad(x, (0, 0, 0, pad)).transpose(1, 2) for x in (g, beta))
    n = (steps + pad) // chunk
    q, k, v = (x.reshape(B, H, n, chunk, x.shape[-1]) for x in (q, k, v))
    g, beta = (x.reshape(B, H, n, chunk) for x in (g, beta))
    cumulative = g.cumsum(-1)
    lower = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    decay = (cumulative[..., :, None] - cumulative[..., None, :]).masked_fill(~lower, float("-inf")).exp()
    k_beta = k * beta[..., None]
    strict = (k_beta @ k.transpose(-1, -2) * decay).masked_fill(lower.logical_not().logical_or(torch.eye(
        chunk, dtype=torch.bool, device=q.device)), 0)
    if product:
        eye = torch.eye(chunk, dtype=q.dtype, device=q.device)
        inverse, power, order = eye - strict, strict @ strict, 2
        while order < chunk:
            inverse = inverse @ (eye + power)
            power, order = power @ power, order * 2

        def solve(right):
            return inverse @ right
    else:
        system = strict + torch.eye(chunk, dtype=q.dtype, device=q.device)

        def solve(right):
            return torch.linalg.solve_triangular(system, right, upper=False, unitriangular=True)
    values = solve(v * beta[..., None])
    keys = solve(k_beta * cumulative.exp()[..., None]) if n > 1 else None
    scores = q @ k.transpose(-1, -2) * decay
    state, outputs = None, []
    for i in range(n):
        if state is None:
            new = values[:, :, i]
            outputs.append(scores[:, :, i] @ new)
        else:
            new = values[:, :, i] - keys[:, :, i] @ state
            outputs.append((q[:, :, i] * cumulative[:, :, i, :, None].exp()) @ state + scores[:, :, i] @ new)
        if i < n - 1:
            last = cumulative[:, :, i, -1]
            write = (k[:, :, i] * (last[..., None] - cumulative[:, :, i]).exp()[..., None]).transpose(-1, -2) @ new
            state = write if state is None else state * last.exp()[..., None, None] + write
    return torch.stack(outputs, dim=2).reshape(B, H, n * chunk, V)[:, :, :steps].transpose(1, 2)


VARIANTS = {"current": ORIGINAL, "lean": chunked_lean,
            "lean+product": lambda q, k, v, g, beta: chunked_lean(q, k, v, g, beta, product=True)}


def use(variant):
    """Select how the delta rule is computed: a chunked variant above, or "fla" / "recurrent" as coded in tetcn.py."""
    if variant in VARIANTS:
        T.GDN_IMPLEMENTATION = "chunked"
        T.chunked_gated_delta_rule = VARIANTS[variant]
    else:
        T.GDN_IMPLEMENTATION = variant
        T.chunked_gated_delta_rule = ORIGINAL


def model_kwargs(name, budget, dataset, **override):
    model = T.final_model(name, budget, dataset, CONTEXT)
    features, classes = T.dataset_info(dataset, dataset in T.ANCHORED_DATASETS)
    kwargs = {**T._model_kwargs(model), "input_features": features, "num_classes": classes, "context": CONTEXT}
    if "width" in override:
        kwargs["te_width"] = kwargs["tcn_width"] = override.pop("width")
    kwargs.update(override)
    return kwargs


def build(kwargs, device):
    config = T.ModelConfig(**kwargs)
    return T.build_model(config).to(device), config


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def batch_of(config, device, windows=BATCH, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(windows, CONTEXT, config.input_features, generator=generator)
    x[..., -1] = 0  # Anchored inputs flag padding in the last feature: none here.
    y = torch.randint(0, config.num_classes, (windows,), generator=generator)
    return x.to(device), y.to(device)


def step_ms(net, config, device, steps=15, autocast=False):
    """Median milliseconds of one training step as in fit_and_evaluate: forward, loss, backward, clip, AdamW."""
    x, y = batch_of(config, device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    net.train()
    times = []
    for _ in range(steps + 4):
        sync(device)
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=autocast):
            loss = F.cross_entropy(net(x).float(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        sync(device)
        times.append(time.perf_counter() - started)
    return 1000 * statistics.median(times[4:])


def windows_per_second(net, config, device, windows, repeats=3):
    x, _ = batch_of(config, device, windows)
    net.eval()
    best = None
    with torch.inference_mode():
        for _ in range(repeats + 1):
            sync(device)
            started = time.perf_counter()
            net(x)
            sync(device)
            seconds = time.perf_counter() - started
            best = seconds if best is None else min(best, seconds)
    return windows / best


def parameters_of(net):
    return sum(p.numel() for p in net.parameters())


def exactness(kwargs, device):
    """Logits and every gradient of one training step under the current rule and under the lean one."""
    got = {}
    for variant in ("current", "current", "lean", "lean+product"):
        use(variant)
        torch.manual_seed(0)
        net, config = build(kwargs, device)
        x, y = batch_of(config, device)
        net.train()
        torch.manual_seed(1)  # Same dropout masks.
        logits = net(x)
        F.cross_entropy(logits, y).backward()
        result = [logits.detach().clone()] + [p.grad.detach().clone() for p in net.parameters() if p.grad is not None]
        if variant in got:  # Second run of "current": is the computation itself repeatable?
            same = all(torch.equal(a, b) for a, b in zip(got[variant], result))
            print(f"      current vs current again: bit-identical {same}")
            continue
        got[variant] = result
    for variant in ("lean", "lean+product"):
        same = all(torch.equal(a, b) for a, b in zip(got["current"], got[variant]))
        worst = max(float((a - b).abs().max()) for a, b in zip(got["current"], got[variant]))
        scale = max(float(a.abs().max()) for a in got["current"])
        print(f"      current vs {variant}: bit-identical {same}; largest difference {worst:.3g} (largest value {scale:.3g})")
    use("current")


def child(arguments):
    """One of several processes run at once: prints its training step time and inference speed as JSON."""
    kwargs, device, variant, threads, steps, windows = json.loads(arguments)
    torch.set_num_threads(threads)
    use(variant)
    net, config = build(kwargs, device)
    out = {"step_ms": step_ms(net, config, device, steps)}
    if windows:
        out["windows_per_second"] = windows_per_second(net, config, device, windows, repeats=1)
    print("CHILD " + json.dumps(out), flush=True)


def together(kwargs, device, variant, threads, count, steps, windows, env=None):
    """Run `count` processes at once and return their mean step time (ms) and summed inference speed."""
    arguments = json.dumps([kwargs, device, variant, threads, steps, windows])
    processes = [subprocess.Popen([sys.executable, __file__, "--child", arguments], stdout=subprocess.PIPE, text=True, env=env)
                 for _ in range(count)]
    results = []
    for process in processes:
        output, _ = process.communicate(timeout=900)
        results += [json.loads(line[6:]) for line in output.splitlines() if line.startswith("CHILD ")]
    if len(results) < count:
        return None
    return (statistics.mean(r["step_ms"] for r in results), sum(r.get("windows_per_second", 0) for r in results))


def main(device, smoke):
    steps = 3 if smoke else 15
    torch.set_num_threads(2)
    print(f"device {device}; torch {torch.__version__}; host {os.uname().nodename}; cores visible {len(os.sched_getaffinity(0))}"
          + (f"; GPU {torch.cuda.get_device_name(0)}" if device == "cuda" else ""), flush=True)
    shapes = {"TLS 100K GDNTETCN": model_kwargs("gdntetcn+te+tcn", 100_000, "tls_year22"),
              "CC25 1M GDNTETCN": model_kwargs("gdntetcn+te+tcn", 1_000_000, "cc25"),
              "TLS 100K TE": model_kwargs("transformer", 100_000, "tls_year22"),
              "CC25 1M TE": model_kwargs("transformer", 1_000_000, "cc25")}
    infer_windows = 256 if smoke else (2048 if device == "cuda" else 4096)

    print("\n(1, 2) Delta rule: current, lean (unused work removed), lean + matrix products" + (", fla kernel" if device == "cuda" else ""))
    for label in ("TLS 100K GDNTETCN", "CC25 1M GDNTETCN"):
        print(f"   {label}: exactness of one training step")
        exactness(shapes[label], device)
        variants = ["current", "lean", "lean+product"] + (["fla"] if device == "cuda" and T._fla() is not None else [])
        base = None
        for variant in variants:
            try:
                use(variant)
                net, config = build(shapes[label], device)
                big = device == "cpu" and "1M" in label
                ms = step_ms(net, config, device, steps)
                speed = windows_per_second(net, config, device, infer_windows // 4 if big else infer_windows)
                base = base or (ms, speed)
                print(f"      {variant:13} training step {ms:8.1f} ms ({base[0] / ms:4.2f}x)   inference {speed:9,.0f} windows/s ({speed / base[1]:4.2f}x)", flush=True)
            except Exception as error:
                print(f"      {variant:13} failed: {type(error).__name__}: {str(error)[:160]}", flush=True)
        use("current")
    for label in ("TLS 100K TE", "CC25 1M TE"):
        net, config = build(shapes[label], device)
        print(f"   {label} for reference: training step {step_ms(net, config, device, steps):8.1f} ms   inference "
              f"{windows_per_second(net, config, device, infer_windows):9,.0f} windows/s", flush=True)
    if device == "cuda":
        net, config = build(shapes["CC25 1M GDNTETCN"], device)
        print(f"   CC25 1M GDNTETCN with bfloat16 autocast: training step {step_ms(net, config, device, steps, autocast=True):8.1f} ms", flush=True)

    print("\n(3) Multiples of 8: training step and inference around them (ms per step; * = multiple of 8)")
    sweeps = [("TLS 100K GDNTETCN shape, width (feed-forward 4x width, 2 heads)", "TLS 100K GDNTETCN", "width", [12, 14, 16, 18, 20], lambda w: {"width": w, "feedforward_dim": 4 * w, "num_heads": 2}),
              ("TLS 100K GDNTETCN shape, feed-forward (width 16, 2 heads)", "TLS 100K GDNTETCN", "ff", [60, 62, 64, 66, 68], lambda f: {"width": 16, "feedforward_dim": f, "num_heads": 2}),
              ("CC25 1M GDNTETCN shape, width (feed-forward 4x width, 4 heads)", "CC25 1M GDNTETCN", "width", [28, 32, 36, 40], lambda w: {"width": w, "feedforward_dim": 4 * w, "num_heads": 4}),
              ("CC25 1M GDNTETCN shape, feed-forward (width 32, 4 heads)", "CC25 1M GDNTETCN", "ff", [96, 100, 102, 104, 108], lambda f: {"width": 32, "feedforward_dim": f, "num_heads": 4}),
              ("CC25 1M TE shape, width (feed-forward 4x width, 4 heads)", "CC25 1M TE", "width", [68, 72, 76, 80], lambda w: {"width": w, "feedforward_dim": 4 * w, "num_heads": 4})]
    if smoke:
        sweeps = sweeps[:1]
    for title, label, what, values, change in sweeps:
        print(f"   {title}")
        for value in values:
            kwargs = {**shapes[label]}
            override = change(value)
            if "width" in override:
                kwargs["te_width"] = kwargs["tcn_width"] = override.pop("width")
            kwargs.update(override)
            net, config = build(kwargs, device)
            big = device == "cpu" and "1M" in label
            ms = min(step_ms(net, config, device, 8 if big and not smoke else steps) for _ in range(1 if smoke or big else 2))
            speed = windows_per_second(net, config, device, infer_windows // 4 if big else infer_windows, repeats=2)
            count = parameters_of(net)
            print(f"      {what} {value:>4}{'*' if value % 8 == 0 else ' '} {count:>10,} parameters: step {ms:8.1f} ms = {1e6 * ms / count:7.2f} ns per parameter;"
                  f" inference {speed:9,.0f} windows/s", flush=True)

    if device == "cpu":
        print("\n(4) CPU threads per fit, one fit alone (TLS 100K GDNTETCN, current rule)")
        net, config = build(shapes["TLS 100K GDNTETCN"], device)
        for threads in (1, 2, 3, 4, 6):
            torch.set_num_threads(threads)
            print(f"      {threads} threads: training step {step_ms(net, config, device, steps):8.1f} ms   inference "
                  f"{windows_per_second(net, config, device, infer_windows):9,.0f} windows/s", flush=True)
        torch.set_num_threads(2)
        print("\n(5) Three fits at once in this job, as the CPU workers run them (TLS 100K GDNTETCN)")
        for variant, count, threads in (("current", 3, 2), ("lean", 3, 2), ("current", 3, 3), ("current", 5, 2), ("current", 5, 1), ("current", 9, 1)):
            result = together(shapes["TLS 100K GDNTETCN"], device, variant, threads, count, steps, infer_windows)
            print(f"      {count} fits x {threads} threads, {variant:8}: " + (f"training step {result[0]:8.1f} ms each = {count * 1000 / result[0]:6.1f} steps/s in total; "
                  f"inference {result[1]:9,.0f} windows/s in total" if result else "failed"), flush=True)
    else:
        print("\n(5) Several fits at once on this GPU (CC25 1M GDNTETCN, training steps)")
        gpu_steps = 3 if smoke else 30
        for variant, count in (("current", 1), ("current", 6), ("lean", 6), ("current", 12)):
            result = together(shapes["CC25 1M GDNTETCN"], device, variant, 2, count, gpu_steps, 0)
            print(f"      {count:>2} fits, {variant:8}, no MPS: " + (f"{result[0]:8.1f} ms per step each = {count * 1000 / result[0]:7.1f} steps/s in total" if result else "failed"), flush=True)
        folder = tempfile.mkdtemp(prefix="mps_")
        env = dict(os.environ, CUDA_MPS_PIPE_DIRECTORY=folder + "/pipe", CUDA_MPS_LOG_DIRECTORY=folder + "/log")
        try:
            started = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, capture_output=True, text=True, timeout=60)
            print(f"      MPS daemon start: exit {started.returncode} {started.stderr.strip()[:200]}", flush=True)
            if started.returncode == 0:
                time.sleep(2)
                for variant, count in (("current", 6), ("lean", 6), ("current", 12)):
                    result = together(shapes["CC25 1M GDNTETCN"], device, variant, 2, count, gpu_steps, 0, env=env)
                    print(f"      {count:>2} fits, {variant:8}, with MPS: " + (f"{result[0]:8.1f} ms per step each = {count * 1000 / result[0]:7.1f} steps/s in total" if result else "failed"), flush=True)
        except Exception as error:
            print(f"      MPS not tested: {type(error).__name__}: {str(error)[:200]}", flush=True)
        finally:
            try:
                subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", env=env, capture_output=True, text=True, timeout=60)
            except Exception:
                pass

    print("\n(6) Where one training step goes (CC25 1M GDNTETCN, current rule): self time by operation")
    use("current")
    net, config = build(shapes["CC25 1M GDNTETCN"], device)
    x, y = batch_of(config, device)
    net.train()
    activities = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if device == "cuda" else [])
    with torch.profiler.profile(activities=activities) as profile:
        for _ in range(2):
            net.zero_grad(set_to_none=True)
            F.cross_entropy(net(x), y).backward()
        sync(device)
    events = profile.key_averages()
    total = sum(e.self_cpu_time_total for e in events)
    print(f"      operations run per step: {sum(e.count for e in events) // 2:,}")
    for event in sorted(events, key=lambda e: -e.self_cpu_time_total)[:12]:
        print(f"      {event.key[:44]:44} {100 * event.self_cpu_time_total / total:5.1f}% of CPU time, {event.count // 2:>6} calls per step")
    print("\ndone", flush=True)


if __name__ == "__main__":
    if "--child" in sys.argv:
        child(sys.argv[sys.argv.index("--child") + 1])
    else:
        main(sys.argv[1], "--smoke" in sys.argv)
