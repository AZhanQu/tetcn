"""Checks of the final-experiment model form (StackedClassifier): parameter counts, unchanged old models,
attention residuals, Fourier features, learning-rate groups, and (Dec 3) the 10M settings and the queue.
Run: .venv/bin/python slurm/bench/test_final.py [module_folder [before_folder]]
module_folder: the folder holding the tetcn.py to test (default: the repository's, i.e. the live one).
before_folder: the folder holding the tetcn.py built before the Dec 3 change; enables the comparisons of section 6."""
import importlib.util
import json
import sys
import types
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
MODULE_FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
SCRATCH = Path(sys.argv[1]).parent / "unit_scratch" if len(sys.argv) > 1 else None  # Unit tests write here only.
BEFORE_FOLDER = Path(sys.argv[2]) if len(sys.argv) > 2 else None
sys.path.insert(0, str(MODULE_FOLDER))
import torch
import tetcn as T

torch.manual_seed(0)
x = torch.randn(3, 30, 6)
x[..., -1] = 0

# 1. Old models: same class, same count as before, new fields absent from their dicts. The interleaved models (Nov 25) have
#    no unstacked form; they are checked in section 1b.
for variant in [v for v in T.MODEL_VARIANTS if v not in T.INTERLEAVED]:
    config = T.ModelConfig(variant=variant, input_features=6, te_width=16, tcn_width=16, feedforward_dim=64)
    model = T.build_model(config)
    assert type(model).__name__ == "Classifier" and not config.stacked
    assert T.count_parameters(config) == T.parameter_count_formula(config)
old = T.full_model_dict({"variant": "gdntetcn", "te_width": 16, "tcn_width": 16, "feedforward_dim": 64}, 6, 7, 30)
assert not {"repeats", "gdn_layers", "attnres_every", "fourier_features"} & set(old)

# 1b. Interleaved models, second design (user, Nov 25 ~6:15 PM PST): (1 GDN -> 1 TE) per repeat, ONE attention residual at
#     the end over the projected input and every layer's output (1 + 2 x repeats sources); counts match the formula, both
#     learning-rate parts present, causal twin builds, and the final_model sizes land within 2% of every budget.
for repeats in (1, 2, 3, 9):
    for causal in (False, True):
        extra = dict(causal=True, positions=False, per_step=True) if causal else {}
        config = T.ModelConfig(variant="igdnte", input_features=6, te_width=12, tcn_width=12, feedforward_dim=24, te_layers=1,
                               gdn_layers=1, repeats=repeats, attnres_final=True, skips=("te",), **extra)
        model = T.build_model(config)
        assert sum(p.numel() for p in model.parameters()) == T.parameter_count_formula(config)
        assert len(model.attnres) == 1
        seen = []
        model.attnres[0].register_forward_hook(lambda module, args, out: seen.append(len(args[0])))
        out = model(x)
        assert out.shape == (3, 7) and torch.isfinite(out).all() and seen == [1 + 2 * repeats], seen
        out.sum().backward()
        assert all(p.grad is not None for p in model.parameters())
        assert {model.lr_group_of(n) for n, _ in model.named_parameters()} == {"gdn", "encoder"}
for dataset in T.FINAL_DATASETS:
    for budget in (10_000, 100_000, 1_000_000):
        for arm, share in T.final_arms(dataset, budget):
            m = T.final_model("igdnte+te", budget, dataset, 15, share)
            assert m["attnres_final"] and m["te_layers"] == 1 and m["gdn_layers"] == 1
            assert m.get("repeats", 1) == T.FINAL_INTERLEAVED_REPEATS[budget]
            assert 1.5 <= m["feedforward_dim"] / m["te_width"] <= 2.5 and abs(m["_parameters"] / (share * budget) - 1) <= 0.02, (dataset, budget, arm)
try:
    T.ModelConfig(variant="igdnte", te_width=12, tcn_width=12, gdn_layers=1, te_layers=1, attnres_final=True, attnres_every=1)
    raise AssertionError("attnres_final with attnres_every must be refused")
except ValueError:
    pass

# 2. Stacked counts match the formula for every variant, skip set and depth.
checked = 0
for variant in [v for v in T.MODEL_VARIANTS if v not in ("tetcn_attention",) + T.INTERLEAVED]:
    for repeats in (1, 2, 5):
        for fourier in ((), (1, 2)):
            for gdn_layers in (0, 6):
                for skips in ((), tuple(T.STAGES[variant][1:])):
                    config = T.ModelConfig(variant=variant, input_features=6, te_width=12, tcn_width=12, feedforward_dim=48,
                                           repeats=repeats, gdn_layers=gdn_layers, attnres_every=3,
                                           fourier_features=fourier, skips=skips)
                    if not config.stacked:
                        continue
                    model = T.build_model(config)
                    count = sum(p.numel() for p in model.parameters())
                    assert count == T.parameter_count_formula(config), (variant, repeats, count)
                    out = model(x)
                    assert out.shape == (3, 7) and torch.isfinite(out).all()
                    expected = repeats * 2 // 3 if "te" in T.STAGES[variant] else 0
                    assert len(model.attnres) == expected
                    groups = {model.lr_group_of(n) for n, _ in model.named_parameters()}
                    want = {{"te": "encoder", "tcn": "tcn", "gdn": "gdn"}[s] for s in T.STAGES[variant]}
                    assert groups == want, (variant, groups)
                    checked += 1

# 3. A stacked model with one repeat and only Fourier features set equals the old model fed the same
#    weights when the Fourier input weights are zero (same stages, same order).
for variant in ("tcn", "transformer", "gdn", "tetcn", "tcnte", "gdntetcn", "gdntcnte"):
    kw = dict(variant=variant, input_features=6, te_width=16, tcn_width=16, feedforward_dim=64, dropout=0.0,
              skips=tuple(T.STAGES[variant][1:]))
    old_model = T.build_model(T.ModelConfig(**kw)).eval()
    new_model = T.build_model(T.ModelConfig(**kw, fourier_features=(1,))).eval()
    names = {"transformer.position": None}
    state = {}
    for name, value in old_model.state_dict().items():
        if name.startswith("transformer.encoder.layers."):
            name = "units.0.te.layers." + name[len("transformer.encoder.layers."):]
        elif name.startswith("transformer.encoder.norm."):
            name = "units.0.te.norm." + name[len("transformer.encoder.norm."):]
        elif name.startswith(("tcn.", "gdn.")):
            name = "units.0." + name
        state[name] = value
    weight = torch.zeros_like(new_model.input_projection.weight)
    weight[:, :6] = state["input_projection.weight"]
    state["input_projection.weight"] = weight
    missing = new_model.load_state_dict(state, strict=True)
    with torch.no_grad():
        difference = (old_model(x) - new_model(x)).abs().max().item()
    assert difference < 1e-5, (variant, difference)

# 4. Attention residual: zero query = uniform mean of its sources; gradients reach the query.
config = T.ModelConfig(variant="transformer", input_features=6, te_width=16, feedforward_dim=64, repeats=3, attnres_every=3)
model = T.build_model(config)
layer = model.attnres[0]
sources = [torch.randn(2, 5, 16) for _ in range(3)]
assert torch.allclose(layer(sources), torch.stack(sources).mean(0), atol=1e-6)
model(x).sum().backward()
assert all(a.query.grad is not None and a.query.grad.abs().sum() > 0 for a in model.attnres)
def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def queue_entries(module, dataset, name, budget, context, arm):
    """(device, priority, entry name) of the queue entries final_queue writes for one fit (module as given)."""
    rates = {g: 0.01 for g in module.final_groups(name)}
    spec = module.final_spec(dataset, name, budget, context, rates, (0, 42), arm, None)
    band = (100, 399) if name in module.FINAL_BASE else (500, 899)
    queued = []
    with fake_queue(module, queued, forbid_writes=False):
        module.final_queue(types.SimpleNamespace(name="cmp"), dataset, spec, band)
    return queued


class fake_queue:
    """Replaces module.ensure and module.write_json while a fit is queued: records (device, priority, entry name)."""

    def __init__(self, module, queued, forbid_writes):
        self.module, self.queued, self.forbid = module, queued, forbid_writes

    def __enter__(self):
        self.saved = (self.module.ensure, self.module.write_json)

        def ensure(specs, study, priority=50, wait=True, poll_seconds=30):
            self.queued.append((specs[0]["resources"]["device"], int(priority), None))
            return [self.module.trial_id({**s, "pipeline_version": self.module.PIPELINE_VERSION}) for s in specs]

        def write(path, data, *args, **kwargs):
            if self.forbid:
                raise AssertionError(f"final_queue wrote {path} for a 10M fit")
            self.queued.append((data.get("device"), int(data.get("priority", -1)), Path(path).name))

        self.module.ensure, self.module.write_json = ensure, write
        return self

    def __exit__(self, *exc):
        self.module.ensure, self.module.write_json = self.saved
        return False


# 5. Dec 3 (user, Dec 3 2026): staged. The 12 planned 10M settings are FINAL_10M_PLANNED; only the settings of FINAL_10M_STAGE are
#    active (final_paused). Every other 10M setting stays paused; without a dataset 10M counts as paused, as before. The initial
#    queue prefix of every 10M fit is 990 (context 15) or 991 (context 30), GPU class only, no CPU, gpusec or gpusmall entry.
PLANNED_EXPECTED = {(d, n, 10_000_000, c) for d in ("tls_year22", "quic22") for n in ("gdn", "igdnte+te", "causal_igdnte+te") for c in (15, 30)}
if hasattr(T, "FINAL_10M_SETTINGS"):
    assert set(T.FINAL_10M_PLANNED) == PLANNED_EXPECTED and len(PLANNED_EXPECTED) == 12
    assert set(T.FINAL_10M_STAGES[T.FINAL_10M_STAGE]) == set(T.FINAL_10M_SETTINGS) and set(T.FINAL_10M_SETTINGS) <= PLANNED_EXPECTED
    for dataset in T.FINAL_DATASETS:
        for name in T.FINAL_MODELS:
            for context in (15, 30):
                paused = T.final_paused((name, 10_000_000, context), dataset)
                assert paused == ((dataset, name, 10_000_000, context) not in T.FINAL_10M_SETTINGS), (dataset, name, context)
    assert all(T.final_paused((name, 10_000_000, c)) for name in T.FINAL_MODELS for c in (15, 30))
    expected_device = {"gdn": "gpuv7", "igdnte+te": "gpuv12", "causal_igdnte+te": "gpuv12"}
    checked_queue = 0
    for dataset, name, _, context in sorted(T.FINAL_10M_PLANNED):
        rates = {g: 0.01 for g in T.final_groups(name)}
        for arm in ("network", "with_xgboost"):
            queued = []
            spec = T.final_spec(dataset, name, 10_000_000, context, rates, (0, 42), arm, None)
            with fake_queue(T, queued, forbid_writes=True):
                T.final_queue(types.SimpleNamespace(name="test_10m"), dataset, spec, (960, 979))
            assert len(queued) == 1, queued
            device, priority, _ = queued[0]
            assert device == expected_device[name] and device.startswith("gpu"), (dataset, name, arm, device)
            assert priority == (990 if context == 15 else 991), (dataset, name, context, arm, priority)
            checked_queue += 1
    checked_10m = len(T.FINAL_10M_PLANNED)
else:
    checked_10m = checked_queue = 0
    print("skipped section 5 (10M): this module has no FINAL_10M_SETTINGS")

# 6. Dec 3: with the folder of the tetcn.py built before the change (before_folder): final_paused for every 10K/100K/1M setting
#    (and the stem model's) is identical; the queue prefixes (entry names) of a sample of 10K/100K/1M fits are identical; and the
#    trial id of each existing spec is unchanged.
checked_before = checked_priority = 0
if BEFORE_FOLDER is not None:
    spec_file = importlib.util.spec_from_file_location("tetcn_before", BEFORE_FOLDER / "tetcn.py")
    B = importlib.util.module_from_spec(spec_file)
    sys.modules["tetcn_before"] = B
    spec_file.loader.exec_module(B)
    assert not hasattr(B, "FINAL_10M_SETTINGS")
    for dataset in T.FINAL_DATASETS:
        for name in T.FINAL_MODELS + [T.FINAL_STEM]:
            for budget in (10_000, 100_000, 1_000_000):
                for context in T.FINAL_CONTEXTS:
                    key = (name, budget, context)
                    assert T.final_paused(key, dataset) == B.final_paused(key, dataset), (dataset, key)
                    assert T.final_paused(key) == B.final_paused(key), key
                    checked_before += 1
    for name in T.FINAL_MODELS:  # 10M without a dataset counts as paused, before and after.
        for context in T.FINAL_CONTEXTS:
            assert T.final_paused((name, 10_000_000, context)) and B.final_paused((name, 10_000_000, context)), (name, context)
    for dataset in T.FINAL_DATASETS:  # Queue prefixes (and entry names) of 10K/100K/1M fits: unchanged.
        for name in ("tcn", "gdn", "transformer", "tetcn", "igdnte+te", "causal_igdnte+te", "gdntetcn+te+tcn", "causal_transformer"):
            for budget in (10_000, 100_000, 1_000_000):
                for context in (15, 30):
                    for arm in ("network", "with_xgboost"):
                        if arm not in dict(T.final_arms(dataset, budget)):  # TLS/QUIC 10K have no with-XGBoost arm.
                            continue
                        assert queue_entries(T, dataset, name, budget, context, arm) == queue_entries(B, dataset, name, budget, context, arm), \
                            (dataset, name, budget, context, arm)
                        checked_priority += 1
    for dataset in T.FINAL_DATASETS:  # Starts of 10K/100K/1M settings from the decisions on disk: unchanged (Dec 3 changed 10M only).
        finished = {tuple(d["cell"]): d for d in T._final_decisions(dataset).values()}
        for name in T.FINAL_MODELS:
            for budget in (10_000, 100_000, 1_000_000):
                for context in T.FINAL_CONTEXTS:
                    results = []
                    for module in (T, B):
                        try:
                            results.append(module.final_start(dataset, (name, budget, context), finished))
                        except Exception as error:  # Both must fail the same way.
                            results.append(f"error {type(error).__name__}")
                    assert results[0] == results[1], (dataset, name, budget, context, results)
                    checked_before += 1
    existing = [("cc25", "tcn", 1_000_000, 15), ("tls_year22", "gdn", 100_000, 30), ("tls_year22", "igdnte+te", 1_000_000, 15),
                ("quic22", "causal_igdnte+te", 100_000, 30), ("quic22", "gdntetcn+te+tcn", 10_000, 15), ("cc25", "transformer", 100_000, 30)]
    for dataset, name, budget, context in existing:
        rates = {g: 0.01 for g in T.final_groups(name)}
        ids = []
        for module in (T, B):
            spec = module.final_spec(dataset, name, budget, context, rates, (0, 42), "network", None)
            ids.append(module.trial_id({**spec, "pipeline_version": module.PIPELINE_VERSION}))
        assert ids[0] == ids[1], (dataset, name, budget, context)
        checked_before += 1

# 7. Dec 3: the three lists of 10M settings agree (this module, slurm/finish_first.py, slurm/bench/page_audit.py); the memory
#    reservation arithmetic and the 10M time threshold (F1, F2) on fake numbers and fake files in a scratch folder.
checked_guards = 0
if hasattr(T, "FINAL_10M_SETTINGS"):
    F = load_file("finish_first", ROOT / "slurm" / "finish_first.py")
    A = load_file("page_audit", ROOT / "slurm" / "bench" / "page_audit.py")
    from_page = {(d, m, 10_000_000, c) for d, m, c in A.RESUMED_10M_SETTINGS}
    assert set(F.FINAL_10M_ACTIVE) == set(T.FINAL_10M_SETTINGS) == from_page, (sorted(F.FINAL_10M_ACTIVE), sorted(T.FINAL_10M_SETTINGS), sorted(from_page))
    assert T.FINAL_10M_SETTINGS == T.FINAL_10M_STAGES[T.FINAL_10M_STAGE]
    checked_guards += 1
if MODULE_FOLDER != ROOT and SCRATCH is not None:
    scratch = SCRATCH / "unit_guards"
    scratch.mkdir(parents=True, exist_ok=True)
    # Arithmetic: the margin is the one _fits_this_gpu uses (need + 4 GB against free memory).
    assert T._fits_with_reservations(10, 20, 0) is True and T._fits_with_reservations(10, 20, 7) is False
    assert T._fits_with_reservations(10, 20, 6) is True and T._fits_with_reservations(10, 14, 0) is True
    assert T._fits_with_reservations(10, 13.9, 0) is False
    # Reservation files: other live processes on the same GPU count; own pid, other GPUs, old and malformed records do not.
    folder = scratch / "reservations"
    folder.mkdir(exist_ok=True)
    for path in folder.glob("*.json"):
        path.unlink()
    now = 1_000_000.0
    records = {"a.json": {"gpu": "h:0", "gb": 5.0, "time": now - 60, "pid": 11},
               "own.json": {"gpu": "h:0", "gb": 9.0, "time": now - 60, "pid": 22},
               "other_gpu.json": {"gpu": "h:1", "gb": 9.0, "time": now - 60, "pid": 33},
               "old.json": {"gpu": "h:0", "gb": 9.0, "time": now - 901, "pid": 44},
               "young.json": {"gpu": "h:0", "gb": 1.5, "time": now - 899, "pid": 55}}
    for name, record in records.items():
        (folder / name).write_text(json.dumps(record))
    (folder / "broken.json").write_text("{not json")
    assert abs(T._reserved_gb(folder, "h:0", 22, now) - 6.5) < 1e-9, T._reserved_gb(folder, "h:0", 22, now)
    assert T._reserved_gb(folder, "h:0", 22, now) == T._reserved_gb(folder, "h:0", 22, now)
    assert T._reserved_gb(scratch / "missing", "h:0", 22, now) == 0.0
    checked_guards += 3
    # F1: the threshold comes from the file (two numbers) and falls back to 30 and 36 when the file is missing or unreadable.
    real_file = T.TENM_HOURS_FILE
    try:
        T.TENM_HOURS_FILE = scratch / "missing_hours"
        assert T._tenm_hours_pair() == (30.0, 36.0)
        (scratch / "hours").write_text("28 35\n")
        T.TENM_HOURS_FILE = scratch / "hours"
        assert T._tenm_hours_pair() == (28.0, 35.0)
        (scratch / "hours").write_text("junk")
        assert T._tenm_hours_pair() == (30.0, 36.0)
    finally:
        T.TENM_HOURS_FILE = real_file
    checked_guards += 1
    # Fallbacks: a fit whose spec cannot be read falls back to today's behaviour (no guard, no reservation), without raising.
    assert T._tenm_time_short("no-such-trial", 5.0) is False and T._reserve_gpu("no-such-trial") is None
    checked_guards += 1
# 8. Dec 3 (items 2a, 3, 5): the pure decisions of the claim loop and of the scoring step, on fake numbers and fake result files
#    in the scratch folder (the runs root is pointed there for the duration).
if MODULE_FOLDER != ROOT and SCRATCH is not None:
    assert T.tenm_waits(10_000_000, 15, 25.0, (28.0, 35.0)) is True and T.tenm_waits(10_000_000, 15, 28.0, (28.0, 35.0)) is False
    assert T.tenm_waits(10_000_000, 30, 30.0, (28.0, 35.0)) is True and T.tenm_waits(10_000_000, 30, 35.5, (28.0, 35.0)) is False
    assert T.tenm_waits(1_000_000, 15, 0.5, (28.0, 35.0)) is False and T.tenm_waits(None, 15, 0.5, (28.0, 35.0)) is False
    # Reservations keyed on the job: the same job's other processes count; another job on the same node does not.
    res = SCRATCH / "unit_scratch_res"
    if res.exists():
        import shutil
        shutil.rmtree(res)
    res.mkdir(parents=True)
    now = 2_000_000.0
    for name, record in {"mine.json": {"gpu": "900:0", "gb": 4.0, "time": now - 10, "pid": 101},
                         "same_job_other_pid.json": {"gpu": "900:0", "gb": 5.0, "time": now - 10, "pid": 102},
                         "same_job_me.json": {"gpu": "900:0", "gb": 7.0, "time": now - 10, "pid": 101},
                         "other_job.json": {"gpu": "901:0", "gb": 9.0, "time": now - 10, "pid": 103}}.items():
        (res / name).write_text(json.dumps(record))
    assert abs(T._reserved_gb(res, "900:0", 101, now) - 5.0) < 1e-9
    assert abs(T._reserved_gb(res, "901:0", 101, now) - 9.0) < 1e-9
    assert T._fits_with_reservations(10, 20, T._reserved_gb(res, "900:0", 101, now)) is True   # 10 + 4 <= 20 - 5
    assert T._fits_with_reservations(10, 19, T._reserved_gb(res, "900:0", 101, now)) is True    # 10 + 4 <= 19 - 5
    assert T._fits_with_reservations(10, 18, T._reserved_gb(res, "900:0", 101, now)) is False   # 14 > 18 - 5
    # Scoring (E): point_outcome is the code final_study calls. Fake results in a scratch runs root.
    runs = SCRATCH / "unit_scratch_runs"
    if runs.exists():
        import shutil
        shutil.rmtree(runs)
    runs.mkdir(parents=True)
    real_root = T.RUNS_ROOT
    T.RUNS_ROOT = runs
    try:
        def trial(identifier, record):
            folder = runs / "trials" / identifier[:2] / identifier
            folder.mkdir(parents=True)
            (folder / "result.json").write_text(json.dumps(record))
        ok_record = {"status": "ok", "result": {"evaluations": {"val": {"metrics": {"capture_balanced_macro_f1": 0.5}}}}}
        trial("aa01", ok_record)
        trial("aa02", {"status": "oom"})
        trial("aa03", {"status": "failed"})
        trial("aa04", {"status": "ok", "result": {"evaluations": {"val": {"metrics": {"capture_balanced_macro_f1": 0.7}}}}})
        assert T.point_outcome(["aa01", "aa02"], 10_000_000) == (["aa02"], None, None)
        assert T.point_outcome(["aa01", "aa02"], 1_000_000) == ([], -1.0, 0.0)
        assert T.point_outcome(["aa01", "aa03"], 10_000_000) == ([], -1.0, 0.0)  # A failed fit keeps -1 at 10M too.
        unrun, score, spread = T.point_outcome(["aa01", "aa04"], 10_000_000)
        assert unrun == [] and abs(score - 0.6) < 1e-9 and abs(spread - 0.1) < 1e-9, (score, spread)
        logged, lines = set(), []
        for _ in range(2):
            T.report_unrun(logged, lines.append, ("tls_year22", "gdn", 10_000_000, 15), (0,), {"all": 0.01}, ["aa02"])
        assert len(lines) == 1 and "aa02" in lines[0] and "requeue_oom" in lines[0], lines
    finally:
        T.RUNS_ROOT = real_root
    checked_guards += 4
print(f"ok: {checked} stacked configurations, old models unchanged, attention residual checks pass; "
      f"10M planned settings checked: {checked_10m}, initial queue entries checked: {checked_queue}; before/after comparisons: {checked_before}, "
      f"queue prefixes compared: {checked_priority}; guard checks: {checked_guards}")
