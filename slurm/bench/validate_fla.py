"""Validate flash-linear-attention's chunk_gated_delta_rule (the fused GPU routine; TETCN_GDN=fla) against our gated
delta rule at context 15, and time both (user, Nov 25: "Can you validate it and estimate the gain on context 15?").
GPU only, a few minutes, random inputs: no data, no fits, nothing written to the runs.
It is meant to run as an extra step inside a running GPU worker job (no idle GPU exists), so it caps its own GPU memory
and the timings are taken while the worker's six fits share the GPU, as real fits do.
    srun --jobid=<gpu worker job> --overlap -n1 -c2 .venv/bin/python slurm/bench/validate_fla.py"""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch

torch.cuda.set_per_process_memory_fraction(0.12, 0)  # About 5.5 GB of the L40S at most: it fails before the fits can.
import tetcn as T
import torch.nn.functional as F

DEVICE, CONTEXT, BATCH = "cuda", 15, 128
fla = T._fla()


def recurrence(q, k, v, g, beta):
    """The definition, one step at a time (as the "recurrent" branch of gated_delta_rule in parts/p5_models.py)."""
    state = q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3])
    decay, outputs = g.exp(), []
    for t in range(q.shape[1]):
        state = state * decay[:, t, :, None, None]
        update = (v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], state)) * beta[:, t, :, None]
        state = state + k[:, t, :, :, None] * update[:, :, None, :]
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], state))
    return torch.stack(outputs, dim=1)


RULES = {"current": lambda q, k, v, g, beta: T.chunked_gated_delta_rule(q, k, v, g, beta),
         "fused": lambda q, k, v, g, beta: fla(q, k, v, g, beta, scale=1.0)[0]}


def layer_inputs(batch, steps, heads, key, value, padded, seed):
    """q, k, v, g, beta as GatedDeltaNetLayer makes them at initialisation (float64), optionally with padded tail steps."""
    generator = torch.Generator().manual_seed(seed)
    def normal(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)
    q = F.normalize(F.silu(normal(batch, steps, heads, key)), dim=-1) * key ** -0.5
    k = F.normalize(F.silu(normal(batch, steps, heads, key)), dim=-1)
    v = F.silu(normal(batch, steps, heads, value))
    beta = torch.sigmoid(normal(batch, steps, heads))
    a_log = torch.log(torch.rand(heads, generator=generator, dtype=torch.float64) * 16)
    g = -a_log.exp() * F.softplus(normal(batch, steps, heads) + 0.01)
    if padded:  # A padded step neither writes nor decays: the layer zeroes beta and g there.
        real_steps = torch.randint(steps // 3, steps + 1, (batch,), generator=generator)
        real = (torch.arange(steps)[None, :] < real_steps[:, None]).to(torch.float64)[..., None]
        beta, g = beta * real, g * real
    return [x.to(DEVICE) for x in (q, k, v, g, beta)]


def rule_check():
    print("(1) The rule itself at initialisation-like inputs. Reference: the step-by-step definition in float64.")
    print("    error = largest |difference| divided by the largest |reference value|, for outputs and for gradients")
    shapes = [("10K hybrids   (width 6, 2 heads)", BATCH, 15, 2, 3, 6), ("100K hybrids  (width 14, 2 heads)", BATCH, 15, 2, 7, 14),
              ("1M hybrids    (width 32, 4 heads)", BATCH, 15, 4, 8, 16), ("10M hybrids   (width 68, 4 heads)", BATCH, 15, 4, 17, 34),
              ("1M GDN        (width 76, 4 heads)", BATCH, 15, 4, 19, 38), ("evaluation batch, 1M hybrids", 4096, 15, 4, 8, 16),
              ("context 30, 1M hybrids", BATCH, 30, 4, 8, 16)]
    worst = {name: 0.0 for name in RULES}
    for label, batch, steps, heads, key, value in shapes:
        for padded in (False, True):
            inputs64 = [x.requires_grad_(True) for x in layer_inputs(batch, steps, heads, key, value, padded, seed=steps + heads + key)]
            reference = recurrence(*inputs64)
            weights = torch.randn(reference.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64).to(DEVICE)
            reference_grads = torch.autograd.grad((reference * weights).sum(), inputs64)
            line = []
            for name, rule in RULES.items():
                inputs32 = [x.detach().float().requires_grad_(True) for x in inputs64]
                try:
                    output = rule(*inputs32)
                    grads = torch.autograd.grad((output * weights.float()).sum(), inputs32)
                except Exception as error:
                    line.append(f"{name}: FAILED {type(error).__name__}: {str(error)[:90]}")
                    worst[name] = float("inf")
                    continue
                out_error = float((output.double() - reference).abs().max() / reference.abs().max())
                grad_error = max(float((a.double() - b).abs().max() / b.abs().max()) for a, b in zip(grads, reference_grads))
                worst[name] = max(worst[name], out_error, grad_error)
                line.append(f"{name}: output {out_error:.1e}, gradient {grad_error:.1e}")
            print(f"    {label:34} {'padded flows' if padded else 'full flows  '} | " + " | ".join(line), flush=True)
    print("    worst error: " + ", ".join(f"{name} {value:.1e}" for name, value in worst.items()), flush=True)


def use(name):
    T.GDN_IMPLEMENTATION = "fla" if name == "fused" else "chunked"


def build(model_name, budget, dataset, seed=0):
    model = T.final_model(model_name, budget, dataset, CONTEXT)
    features, classes = T.dataset_info(dataset, dataset in T.ANCHORED_DATASETS)
    config = T.ModelConfig(**{**T._model_kwargs(model), "input_features": features, "num_classes": classes, "context": CONTEXT})
    torch.manual_seed(seed)
    return T.build_model(config).to(DEVICE), config


def batch_of(config, windows, seed):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(windows, CONTEXT, config.input_features, generator=generator)
    if config.pool == "masked_mean":  # Anchored inputs: the last feature flags padded steps (a third of the flows here).
        real_steps = torch.where(torch.rand(windows, generator=generator) < 0.33,
                                 torch.randint(3, CONTEXT, (windows,), generator=generator), torch.full((windows,), CONTEXT))
        x[..., -1] = (torch.arange(CONTEXT)[None, :] >= real_steps[:, None]).float()
    y = torch.randint(0, config.num_classes, (windows,), generator=generator)
    return x.to(DEVICE), y.to(DEVICE)


def one_step(net, x, y):
    net.zero_grad(set_to_none=True)
    torch.manual_seed(7)  # Same dropout masks under both rules.
    logits = net(x)
    F.cross_entropy(logits, y).backward()
    return [logits.detach().clone()] + [p.grad.detach().clone() for p in net.parameters() if p.grad is not None]


def train_some(model_name, budget, dataset, name, steps):
    """Train a fresh copy for `steps` steps on a fixed sequence of random batches; returns the losses."""
    use(name)
    net, config = build(model_name, budget, dataset)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    net.train()
    losses = []
    for step in range(steps):
        x, y = batch_of(config, BATCH, seed=100 + step)
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(1000 + step)
        loss = F.cross_entropy(net(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
    return losses


def step_seconds(net, optimizer, x, y, steps):
    times = []
    for _ in range(steps):
        torch.cuda.synchronize()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
    return times


def model_check(label, model_name, budget, dataset):
    print(f"\n(2) {label}")
    use("current")
    net, config = build(model_name, budget, dataset)
    count = sum(p.numel() for p in net.parameters())
    x, y = batch_of(config, BATCH, seed=3)
    net.train()
    current = one_step(net, x, y)
    use("fused")
    started = time.perf_counter()
    fused = one_step(net, x, y)
    first = time.perf_counter() - started
    logit_error = float((current[0] - fused[0]).abs().max() / current[0].abs().max())
    grad_error = max(float((a - b).abs().max()) for a, b in zip(current[1:], fused[1:])) / max(float(a.abs().max()) for a in current[1:])
    print(f"    {count:,} parameters, pooling {config.pool}. One training step, same weights and batch: logits differ by {logit_error:.1e} "
          f"of their size, gradients by {grad_error:.1e}. First fused call (compiling) took {first:.0f} s.", flush=True)
    for name in ("current", "fused"):
        losses = train_some(model_name, budget, dataset, name, 40)
        print(f"    40 training steps from the same start, {name:7}: loss {losses[0]:.4f} -> {statistics.mean(losses[-5:]):.4f} (last five)", flush=True)
    # Timing, alternating the two rules so both see the same load from the worker's fits.
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    train_times, speeds = {"current": [], "fused": []}, {"current": [], "fused": []}
    big, _ = batch_of(config, 4096, seed=5)
    for name in ("current", "fused"):  # Warm-up.
        use(name)
        net.train()
        step_seconds(net, optimizer, x, y, 3)
    for _ in range(5):
        for name in ("current", "fused"):
            use(name)
            net.train()
            train_times[name] += step_seconds(net, optimizer, x, y, 12)
            net.eval()
            with torch.inference_mode():
                for _ in range(2):
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    net(big)
                    torch.cuda.synchronize()
                    speeds[name].append(4096 / (time.perf_counter() - started))
    step = {name: 1000 * statistics.median(values) for name, values in train_times.items()}
    speed = {name: statistics.median(values) for name, values in speeds.items()}
    print(f"    training step: current {step['current']:.0f} ms, fused {step['fused']:.0f} ms -> {step['current'] / step['fused']:.2f}x faster "
          f"(fastest steps {1000 * min(train_times['current']):.0f} / {1000 * min(train_times['fused']):.0f} ms)")
    print(f"    evaluation:    current {speed['current']:,.0f} windows/s, fused {speed['fused']:,.0f} windows/s -> {speed['fused'] / speed['current']:.2f}x faster", flush=True)
    return step["current"] / step["fused"], speed["fused"] / speed["current"]


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(f"{time.strftime('%F %T')} on {torch.cuda.get_device_name(0)}; fused routine {'found' if fla else 'NOT INSTALLED'}; "
          f"GPU memory in use by others {torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0] >> 20} MiB", flush=True)
    if fla is None:
        sys.exit(1)
    rule_check()
    model_check("CC25 1M GDNTETCN (5 repeats, width 32)", "gdntetcn+te+tcn", 1_000_000, "cc25")
    model_check("TLS 1M GDNTETCN (5 repeats, width 32, padded flows)", "gdntetcn+te+tcn", 1_000_000, "tls_year22")
    model_check("TLS 100K GDNTETCN (2 repeats, width 14, padded flows)", "gdntetcn+te+tcn", 100_000, "tls_year22")
    model_check("CC25 1M GDN (5 repeats of 2 layers, width 76)", "gdn", 1_000_000, "cc25")
    print(f"\n{time.strftime('%F %T')} done; peak GPU memory of this test {torch.cuda.max_memory_allocated() >> 20} MiB", flush=True)
