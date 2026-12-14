"""Checks of the final-experiment model form (StackedClassifier): parameter counts, unchanged old models,
attention residuals, Fourier features, learning-rate groups, and (Dec 3) the 10M settings and the queue.
Run: .venv/bin/python slurm/bench/test_final.py [module_folder [before_folder]]
module_folder: the folder holding the tetcn.py to test (default: the repository's, i.e. the live one).
before_folder: the folder holding the tetcn.py built before the Dec 13 change (10M length 8, stage 1); enables the comparisons of
section 6 and 6b (10K-1M trial ids, queue entries and starts unchanged; 10M trial ids changed; 10M hybrid starts on the own-1M rule)."""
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
    # Dec 13 (user: "Start all 12 now", "Double it for 10M now"): all twelve planned settings are active, and every 10M spec has
    # training length 16 (epoch samples 8192 x 16; the TLS and QUIC settings only).
    assert T.FINAL_10M_STAGE == 3 and len(T.FINAL_10M_SETTINGS) == 12 and set(T.FINAL_10M_SETTINGS) == PLANNED_EXPECTED
    assert T.FINAL_LENGTH[10_000_000] == 16 and T.FINAL_10M_CPU_FACTOR == 40
    for dataset, name, _, context in sorted(T.FINAL_10M_PLANNED):
        rates = {g: 0.01 for g in T.final_groups(name)}
        for arm in ("network", "with_xgboost"):
            spec_10m = T.final_spec(dataset, name, 10_000_000, context, rates, (0, 42), arm, None)
            assert spec_10m["train"]["epoch_samples"] == 8192 * 16, (dataset, name, context, spec_10m["train"]["epoch_samples"])
    checked_10m = len(T.FINAL_10M_PLANNED)
else:
    checked_10m = checked_queue = 0
    print("skipped section 5 (10M): this module has no FINAL_10M_SETTINGS")

# 6. Dec 3: with the folder of the tetcn.py built before the change (before_folder): final_paused for every 10K/100K/1M setting
#    (and the stem model's) is identical; the queue prefixes (entry names) of a sample of 10K/100K/1M fits are identical; and the
#    trial id of each existing spec is unchanged.
checked_before = checked_priority = 0
B = None  # The before build (section 6); None when no before_folder is given.
if BEFORE_FOLDER is not None:
    spec_file = importlib.util.spec_from_file_location("tetcn_before", BEFORE_FOLDER / "tetcn.py")
    B = importlib.util.module_from_spec(spec_file)
    sys.modules["tetcn_before"] = B
    spec_file.loader.exec_module(B)
    # Dec 13: the before folder is the build of the Dec 3 to Dec 13 state (it has the 10M settings, at length 8 and stage 1).
    assert B.FINAL_LENGTH == {10_000: 1, 100_000: 2, 1_000_000: 4, 10_000_000: 8}, B.FINAL_LENGTH
    assert T.FINAL_LENGTH == {10_000: 1, 100_000: 2, 1_000_000: 4, 10_000_000: 16}, T.FINAL_LENGTH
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

# 6b. Dec 13 (user: "Double it for 10M now", "Own 1M rate, one step down"): every 10K/100K/1M spec (all models, both arms, both
#     contexts, every dataset that runs the arm) has the same trial id in both builds, so nothing already tuned is re-keyed; the
#     10M trial ids change with the length; GDN 10M starts are unchanged; the 10M hybrid starts are one grid step below the same
#     hybrid's 1M rate for each part (checked on fake 1M rates and on the decisions on disk, read only).
checked_ids = checked_10m_ids = checked_starts = 0
if BEFORE_FOLDER is not None:  # Dec 13: these comparisons need the before build (no B without it).
    for dataset in T.FINAL_DATASETS:
        for name in T.FINAL_MODELS + [T.FINAL_STEM]:
            for budget in (10_000, 100_000, 1_000_000):
                for context in T.FINAL_CONTEXTS:
                    for arm in ("network", "with_xgboost"):
                        if arm not in dict(T.final_arms(dataset, budget)):
                            continue
                        rates = {g: 0.01 for g in T.final_groups(name)}
                        ids = []
                        for module in (T, B):
                            spec = module.final_spec(dataset, name, budget, context, rates, (0, 42), arm, None)
                            ids.append(module.trial_id({**spec, "pipeline_version": module.PIPELINE_VERSION}))
                        assert ids[0] == ids[1], (dataset, name, budget, context, arm)
                        checked_ids += 1
    for dataset, name, _, context in sorted(T.FINAL_10M_PLANNED):
        rates = {g: 0.01 for g in T.final_groups(name)}
        for arm in ("network", "with_xgboost"):
            ids = []
            for module in (T, B):
                spec = module.final_spec(dataset, name, 10_000_000, context, rates, (0, 42), arm, None)
                ids.append(module.trial_id({**spec, "pipeline_version": module.PIPELINE_VERSION}))
            assert ids[0] != ids[1], ("10M trial id must change with the length", dataset, name, context, arm)
            checked_10m_ids += 1
assert T.FINAL_10M_HYBRID_OWN_START is True
for dataset, name, _, context in sorted(T.FINAL_10M_PLANNED):
    key = (name, 10_000_000, context)
    # (a) the rule on fake 1M rates: each part one grid step below its 1M rate (steps n -> n - 1), for every hybrid setting.
    if name not in T.FINAL_BASE:
        fake = {(name, 1_000_000, context): {"rates": {"encoder": 0.01, "gdn": 0.03}}}
        got = T.final_start(dataset, key, fake)
        assert got.keys() == {"encoder", "gdn"} and abs(got["encoder"] / (0.01 / 3) - 1) < 1e-12 and abs(got["gdn"] / 0.01 - 1) < 1e-12, (dataset, name, context, got)
    # (b) on the decisions on disk: GDN unchanged from the before build; a hybrid one step below its 1M rate for each part.
    finished = T._final_decisions(dataset)
    after = T.final_start(dataset, key, finished)
    if name in T.FINAL_BASE and B is not None:
        assert after == B.final_start(dataset, key, finished), (dataset, name, context, after)
    else:
        one_m = finished[(name, 1_000_000, context)]["rates"]
        assert set(after) == set(one_m) == set(T.final_groups(name)), (dataset, name, context, after, one_m)
        for group in one_m:
            assert T.final_on_grid(after[group]), (dataset, name, context, group, after[group])
            assert round(T.final_grid_steps(after[group])) == round(T.final_grid_steps(one_m[group])) - 1, (dataset, name, context, group)
    checked_starts += 1
print(f"6b: trial ids unchanged for {checked_ids} specs at 10K-1M; 10M trial ids changed for {checked_10m_ids} specs; 10M starts checked {checked_starts}")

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
# 9. Dec 13 (user: "Double it for 10M now"): slurm/final_10m_length_archive.py on a throwaway runs folder holding copies of real rows
#    (the real runs folder is only read). A dry run changes nothing; --apply is refused while a driver runs (the check is injected);
#    with no driver: rows move, backups are full copies, queue entries of those fits move (unclaimed, running, held folders),
#    other entries stay, and a rerun adds nothing.
import os
import shutil
import subprocess
import tempfile

A10 = load_file("final_10m_length_archive", ROOT / "slurm" / "final_10m_length_archive.py")
quiet = lambda *args: None  # noqa: E731
real_runs = A10.default_runs()
real_study = real_runs / "studies" / "final_tls_year22"
NOW = 1_700_000_000.0  # Fixed clock for the fixtures; claim and log ages are set relative to it.


def snapshot(root):
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None) for p in sorted(root.rglob("*"))}


def jsonl(path):
    """The JSON rows of a study file; a line that does not parse is skipped here (section 9 checks such lines are kept)."""
    rows = []
    for line in open(path, encoding="utf-8") if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def real_spec(identifier):
    path = real_runs / "trials" / identifier[:2] / identifier / "spec.json"
    assert path.exists(), f"real spec missing for {identifier}: the fixture cannot be built"
    return json.loads(path.read_text(encoding="utf-8"))


def fake_run(ps=(0, "", ""), squeue=(0, "", "")):
    """A stand-in for subprocess.run: (exit code, stdout, stderr) for ps and for squeue."""
    def run(args, **kwargs):
        code, out, err = ps if args[0] == "ps" else squeue
        return subprocess.CompletedProcess(args, code, out, err)
    return run


def ten_m_source():
    """Six real 10M trial rows of length 8: from trials.jsonl; after --apply, from the archive file, else from the before backup."""
    # Dec 13: the archive file first, and only length-8 fits (after go-live trials.jsonl holds length-16 10M rows).
    for name in (f"trials.{A10.TAG}.jsonl", "trials.jsonl", f"trials.{A10.BACKUP}.jsonl"):
        rows = [r for r in jsonl(real_study / name) if r.get("tags", {}).get("budget") == 10_000_000
                and A10.fit_length(real_study.parent.parent, r["id"]) == 8]
        if len(rows) >= 6:
            return rows[:6]
    raise AssertionError("the real studies folder has no six 10M rows (trials, archive or backup): the fixture cannot be built")


def build_fixture(root):
    """A throwaway runs folder: six length-8 10M trial rows (real rows, real spec.json copies), one length-16 10M row (its own setting),
    a malformed line, real non-10M rows, real grid/decision/extra rows, a finished fit, a running fit, a stale claim, queue entries."""
    runs = root / "runs"
    study = runs / "studies" / "final_tls_year22"
    study.mkdir(parents=True)
    real_rows = jsonl(real_study / "trials.jsonl")
    ten = ten_m_source()
    other = [r for r in real_rows if r["tags"]["budget"] != 10_000_000][:40]
    chosen = [r["id"] for r in ten]
    for r in ten:  # Real spec.json copies: length 8.
        folder = runs / "trials" / r["id"][:2] / r["id"]
        folder.mkdir(parents=True)
        (folder / "spec.json").write_text(json.dumps(real_spec(r["id"])))
    long_id = "ab" + "16" * 11
    long_row = {"added_utc": "2026-12-13T00:00:00Z", "id": long_id, "tags": {**ten[5]["tags"], "variant": "igdnte+te", "context": 30}}
    long_spec = real_spec(ten[5]["id"])
    long_spec["train"]["epoch_samples"] = 8192 * 16  # Length 16.
    folder = runs / "trials" / long_id[:2] / long_id
    folder.mkdir(parents=True)
    (folder / "spec.json").write_text(json.dumps(long_spec))
    lines = [json.dumps(r) for r in other[:20]] + ["{this line is not json"] + [json.dumps(r) for r in other[20:]]
    (study / "trials.jsonl").write_text("\n".join(lines + [json.dumps(r) for r in ten] + [json.dumps(long_row)]) + "\n")
    grid = [json.loads(line) for line in open(real_study / "grid_starts.jsonl") if line.strip()]
    if not any(r["cell"][1] == 10_000_000 for r in grid):  # Dec 13: after --apply the 10M grid rows are in the archive file.
        archive = real_study / f"grid_starts.{A10.TAG}.jsonl"
        grid += [json.loads(line) for line in open(archive) if line.strip() and json.loads(line)["cell"][1] == 10_000_000] if archive.exists() else []
    grid.append({"cell": ["igdnte+te", 10_000_000, 30], "steps": {"all": 0}, "source": "fixture"})  # Length 16 setting: stays.
    (study / "grid_starts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in grid))
    real_decisions = [json.loads(line) for line in open(real_study / "decisions.jsonl") if line.strip()][:5]
    fake_decision = {"cell": ["gdn", 10_000_000, 15], "rates": {"all": 0.001111}, "best": [0], "points": 1, "val_f1": 0.5, "start": {"all": 0.001111}}
    long_decision = {"cell": ["igdnte+te", 10_000_000, 30], "rates": {"all": 0.01}, "best": [0], "points": 1, "val_f1": 0.5, "start": {"all": 0.01}}
    (study / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in real_decisions + [fake_decision, long_decision]))
    (study / "extra_points.jsonl").write_text(json.dumps({"cell": ["gdn", 10_000_000, 15], "exponents": [1]}) + "\n" +
                                              json.dumps({"cell": ["igdnte+te", 10_000_000, 30], "exponents": [1]}) + "\n" +
                                              json.dumps({"cell": ["tcn", 10_000, 15], "exponents": [-2]}) + "\n")
    (study / "driver.log").write_text("old log line\n")
    os.utime(study / "driver.log", (NOW - 3600, NOW - 3600))  # An hour old: no driver activity.
    for identifier in chosen[:2]:  # Finished: a result next to the spec.
        (runs / "trials" / identifier[:2] / identifier / "result.json").write_text(json.dumps({"status": "ok"}))
    spec_only = "aa" + "55" * 11  # A 10M final spec with no trial row in any study file: not one of those fits, so it stays.
    folder = runs / "trials" / spec_only[:2] / spec_only
    folder.mkdir(parents=True)
    (folder / "spec.json").write_text(json.dumps({"tags": {"budget": 10_000_000, "stage": "final"}}))
    (runs / "claims").mkdir()
    (runs / "claims" / chosen[2]).write_text("")  # Running: a fresh claim.
    (runs / "claims" / chosen[3]).write_text("")  # Stale: a claim older than 20 minutes.
    os.utime(runs / "claims" / chosen[3], (NOW - 5000, NOW - 5000))
    for folder_name, identifier in (("queue", chosen[4]), ("queue", chosen[2]), ("queue", chosen[3]), ("queue", long_id),
                                    ("queue_paused_10m_20261203", chosen[5]), ("queue_paused_10m", spec_only)):
        target = runs / folder_name
        target.mkdir(exist_ok=True)
        (target / f"500_gpuv7_{identifier}.json").write_text("{}")
    (runs / "queue" / f"500_gpuv7_{other[0]['id']}.json").write_text("{}")  # Not 10M: stays.
    return runs, chosen, long_id, other, real_decisions, grid


class Fault(RuntimeError):
    pass


def archive_with_faults(runs, fail_at):
    """Runs --apply. The fail_at-th file operation fails (None: no fault): a write (Path.write_text) writes half of its text and
    then raises, so a file written in place would be left half written; a replace or rename raises before it happens.
    Returns the number of file operations."""
    calls = {"n": 0}
    real = {"replace": os.replace, "rename": os.rename, "write_text": Path.write_text}

    def guard(name):
        def wrapped(src, dst, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == fail_at:
                raise Fault(f"injected fault at call {fail_at} ({name} {Path(src).name})")
            return real[name](src, dst, *args, **kwargs)
        return wrapped

    def write_text(self, data, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == fail_at:
            real["write_text"](self, data[: len(data) // 2], *args, **kwargs)  # Half of the text reaches the file.
            raise Fault(f"injected fault at call {fail_at} (write_text {self.name}): half written")
        return real["write_text"](self, data, *args, **kwargs)

    os.replace, os.rename, Path.write_text = guard("replace"), guard("rename"), write_text
    try:
        A10.archive(runs, True, driver_check=lambda: [], log=quiet, now=NOW)
    finally:
        os.replace, os.rename, Path.write_text = real["replace"], real["rename"], real["write_text"]
    return calls["n"]


def study_files_whole(runs):
    """After a fault and before the rerun: every study row file still parses, except the malformed line of the fixture."""
    for path in sorted((runs / "studies").glob("final_*/*.jsonl")):
        for line in open(path, encoding="utf-8"):
            if line.strip() and line.strip() != "{this line is not json":
                json.loads(line)


checked_archive = 0
assert (real_study / "trials.jsonl").exists(), "no real studies folder: section 9 cannot build its fixture"
work = (Path(sys.argv[1]).parent / "unit_scratch" / "archive_test") if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="len16_archive_"))
shutil.rmtree(work, ignore_errors=True)
work.mkdir(parents=True)
try:
    # The driver check on fake ps, squeue and log listings (the real subprocess is not used here).
    pid = 4242
    ok_ps = f"  {pid} python slurm/final_10m_length_archive.py\n  78 bash\n"  # Lists this process: a trusted listing.
    ps_listing = f"  {pid} python slurm/final_10m_length_archive.py --apply\n  77 python tetcn.py study final_quic22 x\n  78 bash\n  79 python slurm/finish_first.py --loop 600\n"
    blockers = A10.driver_blockers(work, NOW, run=fake_run(ps=(0, ps_listing, ""), squeue=(0, "", "")), uid=1, pid=pid)
    assert len(blockers) == 2 and "process 77" in blockers[0] and "process 79" in blockers[1], blockers
    assert A10.driver_blockers(work, NOW, run=fake_run(ps=(0, ok_ps, ""), squeue=(0, "", "")), uid=1, pid=pid) == []
    for ps_result, squeue_result in (((1, "", "no such user"), (0, "", "")), ((0, "  78 bash\n", ""), (0, "", "")),
                                     ((0, "", ""), (0, "", "")), ((0, "  78 bash\n", ""), (1, "", "slurm down"))):
        try:
            A10.driver_blockers(work, NOW, run=fake_run(ps=ps_result, squeue=squeue_result), uid=1, pid=pid)
            raise AssertionError(f"the driver check must fail closed: {ps_result} {squeue_result}")
        except A10.Refused:
            pass
    assert A10.driver_blockers(work, NOW, run=fake_run(ps=(0, ok_ps, ""), squeue=(0, "1234 RUNNING\n", "")), uid=1, pid=pid)
    study_fixture = work / "studies" / "final_x"
    study_fixture.mkdir(parents=True)
    (study_fixture / "driver.log").write_text("x")
    os.utime(study_fixture / "driver.log", (NOW - 35 * 60 + 60, NOW - 35 * 60 + 60))  # 34 minutes old: a driver may run elsewhere.
    assert A10.driver_blockers(work, NOW, run=fake_run(ps=(0, ok_ps, ""), squeue=(0, "", "")), uid=1, pid=pid)
    os.utime(study_fixture / "driver.log", (NOW - 36 * 60, NOW - 36 * 60))
    assert A10.driver_blockers(work, NOW, run=fake_run(ps=(0, ok_ps, ""), squeue=(0, "", "")), uid=1, pid=pid) == []
    shutil.rmtree(work / "studies" / "final_x")

    # The fixture.
    runs, chosen, long_id, other, real_decisions, grid = build_fixture(work / "a")
    grid_10m = sum(1 for r in grid if r["cell"][1] == 10_000_000 and r["cell"][0] != "igdnte+te")
    before = snapshot(work / "a")
    # Dry run: prints, writes nothing; a failing check is shown, not raised.
    dry = A10.archive(runs, False, driver_check=lambda: ["process 77: python tetcn.py study final_quic22 x"], now=NOW, log=quiet)
    assert snapshot(work / "a") == before, "the dry run wrote something"
    assert dry["datasets"]["tls_year22"]["files"]["trials.jsonl"] == (len(other) + 2, 6), dry["datasets"]["tls_year22"]["files"]
    assert dry["datasets"]["tls_year22"]["files"]["grid_starts.jsonl"] == (len(grid) - grid_10m, grid_10m), dry["datasets"]["tls_year22"]["files"]
    assert dry["datasets"]["tls_year22"]["running"] == 1 and dry["datasets"]["tls_year22"]["finished"] == 2
    assert [i for _, i in dry["running"]] == [chosen[2]]
    notes = dry["datasets"]["tls_year22"]["notes"]
    assert any(note.startswith(long_id) and "kept (length 16)" in note for note in notes), notes
    assert any(note.startswith("grid_starts.jsonl: kept (length 16)") for note in notes), notes
    # Refused while a driver may run; nothing changes.
    try:
        A10.archive(runs, True, driver_check=lambda: ["python tetcn.py study final_tls_year22 --x"], log=quiet, now=NOW)
        raise AssertionError("--apply must refuse while a driver runs")
    except A10.Refused:
        pass
    assert snapshot(work / "a") == before, "a refused apply wrote something"
    # A failing check (ps errors) refuses --apply too.
    try:
        A10.archive(runs, True, driver_check=lambda: (_ for _ in ()).throw(A10.Refused("ps failed")), log=quiet, now=NOW)
        raise AssertionError("--apply must refuse when the check fails")
    except A10.Refused:
        pass
    original_trials = (runs / "studies" / "final_tls_year22" / "trials.jsonl").read_bytes()
    original_grid = (runs / "studies" / "final_tls_year22" / "grid_starts.jsonl").read_bytes()
    # Apply with no driver.
    done = A10.archive(runs, True, driver_check=lambda: [], log=quiet, now=NOW)
    study = runs / "studies" / "final_tls_year22"
    kept_trials = [line for line in open(study / "trials.jsonl", encoding="utf-8").read().splitlines() if line.strip()]
    assert "{this line is not json" in kept_trials, "a malformed line must be kept"
    kept = [json.loads(line) for line in kept_trials if line.startswith("{\"")]
    assert [r["id"] for r in kept if r.get("tags", {}).get("budget") == 10_000_000] == [long_id], "only the length-16 row stays"
    assert [r["id"] for r in kept if r.get("tags", {}).get("budget") != 10_000_000] == [r["id"] for r in other]
    archived = jsonl(study / "trials.10m_len8_20261213.jsonl")
    assert [r["id"] for r in archived] == chosen, "the archive holds the six length-8 rows"
    assert (study / "trials.before_10m_len16_20261213.jsonl").read_bytes() == original_trials  # A full copy, byte for byte.
    assert (study / "grid_starts.before_10m_len16_20261213.jsonl").read_bytes() == original_grid
    grid_after = jsonl(study / "grid_starts.jsonl")
    assert [r for r in grid_after if r["cell"] == ["igdnte+te", 10_000_000, 30]] and all(r["cell"][1] != 10_000_000 or r["cell"][0] == "igdnte+te" for r in grid_after)
    assert len(jsonl(study / "grid_starts.10m_len8_20261213.jsonl")) == grid_10m
    assert [r["cell"] for r in jsonl(study / "decisions.jsonl")] == [r["cell"] for r in real_decisions] + [["igdnte+te", 10_000_000, 30]]
    assert [r["cell"] for r in jsonl(study / "decisions.10m_len8_20261213.jsonl")] == [["gdn", 10_000_000, 15]]
    assert [r["cell"] for r in jsonl(study / "extra_points.jsonl")] == [["igdnte+te", 10_000_000, 30], ["tcn", 10_000, 15]]
    aside = runs / "queue_10m_len8_20261213"
    assert sorted(p.name for p in aside.iterdir()) == sorted(f"500_gpuv7_{i}.json" for i in (chosen[4], chosen[2], chosen[3], chosen[5]))
    assert sorted(p.name for p in (runs / "queue").iterdir()) == sorted([f"500_gpuv7_{other[0]['id']}.json", f"500_gpuv7_{long_id}.json"])
    assert (runs / "queue_paused_10m" / f"500_gpuv7_{'aa' + '55' * 11}.json").exists()  # Not one of those fits: left in place.
    assert not (runs / "queue_paused_10m_20261203" / f"500_gpuv7_{chosen[5]}.json").exists()
    assert done["running"] and [i for _, i in done["running"]] == [chosen[2]]  # Printed; its entry moved too (finishes, not restarted).
    assert (runs / "trials" / chosen[0][:2] / chosen[0] / "result.json").exists()  # Trial folders are never touched.
    assert not any(p.name.endswith(".tmp") for p in runs.rglob("*"))
    # Rerun: nothing is added twice, and nothing of length 16 moves.
    again = A10.archive(runs, True, driver_check=lambda: [], log=quiet, now=NOW)
    assert again["entries"] == 0 and len(jsonl(study / "trials.10m_len8_20261213.jsonl")) == 6
    assert len(jsonl(study / "decisions.10m_len8_20261213.jsonl")) == 1
    assert [r["id"] for r in jsonl(study / "trials.jsonl") if r.get("tags", {}).get("budget") == 10_000_000] == [long_id]
    clean_after = snapshot(work / "a")
    # A later rerun that finds a length-8 row again (a copy appended by hand): the row is archived once, and the backup is never rewritten.
    with open(study / "trials.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(archived[0]) + "\n")
    third = A10.archive(runs, True, driver_check=lambda: [], log=quiet, now=NOW)
    assert third["datasets"]["tls_year22"]["files"]["trials.jsonl"][1] == 1 and third["entries"] == 0, third["datasets"]
    assert (study / "trials.before_10m_len16_20261213.jsonl").read_bytes() == original_trials, "the backup was rewritten"
    assert len(jsonl(study / "trials.10m_len8_20261213.jsonl")) == 6  # Already archived: not added twice.
    assert [r["id"] for r in jsonl(study / "trials.jsonl") if r.get("tags", {}).get("budget") == 10_000_000] == [long_id]
    print("archive dry run on the throwaway copy (the real folder is untouched):")
    A10.archive(runs, False, driver_check=lambda: [], now=NOW)

    # Interrupted runs: a fault at every write or rename of a clean run; the rerun must end in the same state as the clean run.
    total = archive_with_faults(build_fixture(work / "clean")[0], None)
    clean = snapshot(work / "clean")
    assert clean == clean_after, "the fixture of the clean run and the one of the checks differ"
    for k in range(1, total + 1):
        runs_k = build_fixture(work / f"fault_{k}")[0]
        try:
            archive_with_faults(runs_k, k)
            raise AssertionError(f"the fault at call {k} did not happen")
        except Fault:
            pass
        study_files_whole(runs_k)  # Nothing is left half written before the rerun.
        A10.archive(runs_k, True, driver_check=lambda: [], log=quiet, now=NOW)  # The rerun.
        assert snapshot(work / f"fault_{k}") == clean, f"rerun after a fault at call {k} differs from a clean run"
    checked_archive = total

    # A mutant-style check on the length rule: the same fixture with every 10M row at length 16 moves nothing.
    flat, _, _, _, _, flat_grid = build_fixture(work / "none")
    for path in (flat / "trials").glob("*/*/spec.json"):
        spec = json.loads(path.read_text(encoding="utf-8"))
        if "train" in spec and "epoch_samples" in spec["train"]:
            spec["train"]["epoch_samples"] = 8192 * 16
            path.write_text(json.dumps(spec))
    nothing = A10.archive(flat, True, driver_check=lambda: [], log=quiet, now=NOW)
    assert nothing["datasets"]["tls_year22"]["files"]["trials.jsonl"] == (len(other) + 8, 0) and nothing["entries"] == 0, nothing["datasets"]
    # Grid rows move only when their setting has no kept 10M trial row: here every 10M setting of the fixture is kept at length 16.
    kept_settings = {(r["tags"]["variant"], 10_000_000, r["tags"]["context"]) for r in jsonl(flat / "studies" / "final_tls_year22" / "trials.jsonl")
                     if r.get("tags", {}).get("budget") == 10_000_000}
    gone = [r for r in flat_grid if r["cell"][1] == 10_000_000 and tuple(r["cell"][:3]) not in kept_settings]
    assert nothing["datasets"]["tls_year22"]["files"]["grid_starts.jsonl"][1] == len(gone), nothing["datasets"]["tls_year22"]["files"]
    assert all(tuple(r["cell"][:3]) in kept_settings for r in jsonl(flat / "studies" / "final_tls_year22" / "grid_starts.jsonl")
               if r["cell"][1] == 10_000_000), "a 10M grid row of a length-16 setting moved"
finally:
    shutil.rmtree(work, ignore_errors=True)
print(f"archive checks (throwaway runs folder): {checked_archive} injected faults, each rerun equal to a clean run")
print(f"ok: {checked} stacked configurations, old models unchanged, attention residual checks pass; "
      f"10M planned settings checked: {checked_10m}, initial queue entries checked: {checked_queue}; before/after comparisons: {checked_before}, "
      f"queue prefixes compared: {checked_priority}; guard checks: {checked_guards}; archive checks: {checked_archive} (fault reruns)")
