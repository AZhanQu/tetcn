"""Dec 21: memory and speed of one 10M fit of a model the 10M study has not run yet. The real spec (T.final_spec) and data, about
a minute of training steps and one validation pass on the device the job has. Nothing is written to the runs root. Slurm only.
Usage: measure.py <variant> <context> [dataset]      (prints one JSON line; a job killed for memory prints none)"""
import json, resource, sys, time
sys.path.insert(0, "/home/users/azq/tetcn"); sys.dont_write_bytecode = True
import numpy as np, torch, tetcn as T
variant, context = sys.argv[1], int(sys.argv[2]); dataset = sys.argv[3] if len(sys.argv) > 3 else "tls_year22"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type == "cpu": torch.set_num_threads(4)
rates = {group: 0.001 for group in T.final_groups(variant)}  # Memory and speed do not depend on the rates.
spec = T.final_spec(dataset, variant, 10_000_000, context, rates, (0, 42))
d, tr = spec["data"], spec["train"]
split = T.SplitData(d["dataset"], d["context"], d["design"], d["split_index"], anchored=d.get("anchored", False), isolated=d.get("isolated_context", False))
name, stop, stack, _ = T.SUBSETS[d.get("subset", "outer")]
split.scaler(stack=stack); source = split.source(stack=stack); y = np.asarray(split.pool.y)
ti, si = split.indices(name), split.indices(stop)
feed = T.Feeder(source, ti, dev)                                              # The whole training part, as a real fit holds it.
val = T.Feeder(source, si[T.stratified_subsample(y[si], 50_000)], dev)         # The per-epoch validation sample.
cfg = T.ModelConfig(**{**T._model_kwargs(spec["model"]), "input_features": source.features, "num_classes": len(split.class_names), "context": split.steps})
T.seed_everything(0); m = T.build_model(cfg).to(dev)
opt = torch.optim.AdamW(T.lr_parameter_groups(m, tr["learning_rates"]), weight_decay=tr["weight_decay"])
B = min(int(tr["batch_size"]), int(tr.get("micro_batch", 128)))
if dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
times, begin, k = [], time.time(), 0
while time.time() - begin < 60 or len(times) < 4:
    s = time.perf_counter(); p = np.arange(k * B, (k + 1) * B); x = feed.batch(p); target = torch.as_tensor(y[ti[p]]).to(dev); opt.zero_grad(set_to_none=True)
    if cfg.per_step:
        l = m.step_logits(x); loss = torch.nn.functional.cross_entropy(l.reshape(-1, l.shape[-1]), target.repeat_interleave(l.shape[1]))
    else:
        loss = torch.nn.functional.cross_entropy(m(x), target)
    loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if dev.type == "cuda": torch.cuda.synchronize()
    times.append(time.perf_counter() - s); k += 1
step = float(np.median(times[1:])); train_gb = torch.cuda.max_memory_reserved() / 2 ** 30 if dev.type == "cuda" else None
n = 8192 if dev.type == "cuda" else 2048; s = time.perf_counter()
T.predict_probabilities(m, T.Feeder(source, si[:n], dev))                     # The real batch rule (512 windows under TETCN_CPU_10M).
val_s = (time.perf_counter() - s) / n; steps = -(-int(tr["epoch_samples"]) // B); epoch = steps * step + 50_000 * val_s
out = {"host": T.environment_record()["host"], "device": dev.type, "dataset": dataset, "variant": variant, "context": context,
       "parameters": spec["model"]["_parameters"], "width": spec["model"].get("te_width") or spec["model"].get("tcn_width"),
       "repeats": spec["model"].get("repeats", 1), "formula_gb": round(T._fit_need_gb(spec), 2), "step_s": round(step, 4),
       "epoch_s": round(epoch), "fit_h_120": round(epoch * 120 / 3600, 1), "val_min_per_50k": round(50_000 * val_s / 60, 1),
       "host_peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)}
if dev.type == "cuda":  # reserved = what the process holds; used = what nvidia-smi shows for the whole GPU (this job alone on it).
    free, total = torch.cuda.mem_get_info()
    out.update(gpu_train_reserved_gb=round(train_gb, 2), gpu_peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
               gpu_peak_allocated_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), gpu_used_now_gb=round((total - free) / 2 ** 30, 2))
print(json.dumps(out), flush=True)
