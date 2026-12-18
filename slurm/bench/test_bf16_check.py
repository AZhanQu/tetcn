"""Checks of the Dec 18 bf16 check: trial ids unchanged for specs without train.precision, the autocast-only branches of
the models (CPU autocast stands in for CUDA: a few tiny steps), the check specs and their ids, and queue_status counting.
Run: .venv/bin/python slurm/bench/test_bf16_check.py [module_folder]
module_folder: a folder holding a built tetcn.py. Without it, the parts are concatenated (build.sh order) into a temporary
folder; nothing is written to the runs folder, and no fit is trained (the CPU steps are a few tiny batches)."""
import argparse
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARTS = ["p1_core", "p2_cc25", "p3_ppi_ts", "p4_splits", "p5_models", "p6_train", "p7_baselines", "p8_trials", "p9_specs",
         "p10_studies", "p11_cli"]
RUNS = Path(os.environ.get("TETCN_RUNS", "/scratch/users/azq/tetcn_runs"))  # Read only: the stored specs of finished fits.

if len(sys.argv) > 1:
    FOLDER = Path(sys.argv[1]).resolve()
else:
    FOLDER = Path(tempfile.mkdtemp(prefix="bf16_test_"))
    (FOLDER / "tetcn.py").write_text("".join((ROOT / "parts" / f"{name}.py").read_text(encoding="utf-8") for name in PARTS),
                                     encoding="utf-8")
sys.path.insert(0, str(FOLDER))
import torch  # noqa: E402
import tetcn as T  # noqa: E402

# The check script, loaded under the name "tetcn" it imports (the module above, not a second copy).
spec_ = importlib.util.spec_from_file_location("bf16_check", ROOT / "slurm" / "bf16_check.py")
C = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(C)

passed = []


def check(name):
    def wrap(function):
        function()
        passed.append(name)
        return function
    return wrap


# 1. Trial ids: a stored spec (no precision key) still hashes to its own directory name; precision changes the id only
#    when it is present; the bf16 and fp32 ids differ from each other and from the stored one.
REFS = ["5be0c7fdd95e107f7ef77e57", "1965d253e1748062b2a8c25e", "c5d3d35f1f5d7fc13b5cf192"]


@check("ids of stored specs unchanged")
def _ids():
    for ref in REFS:
        stored = T.read_json(RUNS / "trials" / ref[:2] / ref / "spec.json")
        assert "precision" not in stored["train"], ref
        core = {k: v for k, v in stored.items() if k not in ("id", "queued_utc")}
        assert T.trial_id(core) == ref, ref
        assert "precision" not in C.base_spec(ref)[1]["train"]
        bf16, fp32 = C.check_spec(ref, "bf16"), C.check_spec(ref, "fp32")
        ids = {ref, C.planned_id(bf16), C.planned_id(fp32)}
        assert len(ids) == 3, ids
        assert C.planned_id(C.check_spec(ref, "bf16")) == C.planned_id(bf16)  # Deterministic.


# 2. Absent precision: the check specs differ from the stored spec only in the train precision, tags and device class.
@check("check spec differs from the stored spec only where intended")
def _spec_diff():
    ref = REFS[0]
    _, base = C.base_spec(ref)
    spec = C.check_spec(ref, "bf16")
    assert spec["train"].pop("precision") == "bf16"
    assert spec["train"] == base["train"] and {k: v for k, v in spec.items() if k not in ("train", "tags", "resources")} == \
        {k: v for k, v in base.items() if k not in ("train", "tags", "resources")}
    assert spec["tags"]["stage"] == "bf16_check" and spec["resources"] == {"device": "gpuv14"}


# 3. The gpuv14 class: accepted and preferred by GPU workers only; the CPU tuples never contain it.
@check("gpuv14 only for GPU workers")
def _classes():
    import inspect
    source = inspect.getsource(T.worker_loop)
    assert '"gpu": ("gpuv14", "gpuv13"' in source
    assert 'preferred = {"gpu": ("gpuv14", "gpuv13"' in source
    assert '"cpu": ("cpuv13"' in source and '"gpuv14"' not in source.split('"cpu": ("cpuv13"')[1].split("}")[0]


# 4. queue_status counts fresh claims without a dot only.
@check("queue_status counts fresh undotted claims")
def _status():
    import tempfile as tf
    original_root = T.RUNS_ROOT
    with tf.TemporaryDirectory() as directory:
        root = Path(directory)
        T.RUNS_ROOT = root
        try:
            (root / "queue").mkdir()
            (root / "queue" / "900_gpuv14_abc.json").write_text("{}")
            (root / "claims").mkdir()
            (root / "claims" / "fresh").write_text("")
            (root / "claims" / "fresh.stale.abc").write_text("")
            (root / "claims" / "old").write_text("")
            old_time = time.time() - 3 * T.STALE_CLAIM_SECONDS
            os.utime(root / "claims" / "old", (old_time, old_time))
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                T.queue_status()
            text = buffer.getvalue().splitlines()[0]
            assert text == "queued: 1  running (fresh claims): 1  old claim files: 2", text
        finally:
            T.RUNS_ROOT = original_root


# 5. Models under CPU autocast (bf16): finite loss and gradients for a few tiny steps; the GDN recurrence stays float32.
def tiny_loss(config, steps=3, context=20):
    torch.manual_seed(0)
    model = T.build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(4, context, config.input_features)
    x[..., -1] = 0  # Padding flag column (unused unless pool is masked_mean).
    y = torch.randint(0, config.num_classes, (4,))
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model.step_logits(x) if config.per_step else model(x)
        logits = logits.float()
        if config.per_step:
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.repeat_interleave(context))
        else:
            loss = torch.nn.functional.cross_entropy(logits, y)
        assert torch.isfinite(loss), loss
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


@check("GDN under bf16 autocast: finite loss and gradients")
def _gdn():
    losses = tiny_loss(T.ModelConfig(variant="gdn", input_features=6, te_width=16, tcn_width=16, feedforward_dim=32, te_layers=1))
    assert len(losses) == 3


@check("iGDNTE (interleaved, causal, per-step) under bf16 autocast: finite loss and gradients")
def _igdnte():
    config = T.ModelConfig(variant="igdnte", input_features=6, te_width=12, tcn_width=12, feedforward_dim=24, te_layers=1,
                           gdn_layers=1, repeats=1, attnres_final=True, skips=("te",), causal=True, positions=False, per_step=True)
    tiny_loss(config)


@check("causal transformer under bf16 autocast (boolean mask path): finite loss")
def _causal():
    tiny_loss(T.ModelConfig(variant="transformer", input_features=6, te_width=16, feedforward_dim=32, te_layers=1,
                            causal=True, positions=True, per_step=True))


@check("GDN layer: autocast output close to float32 output")
def _gdn_close():
    torch.manual_seed(1)
    model = T.build_model(T.ModelConfig(variant="gdn", input_features=6, te_width=16, feedforward_dim=32, te_layers=1))
    layer = model.gdn.mixers[0]
    x = torch.randn(2, 20, 16)
    with torch.no_grad():
        plain = layer(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            mixed = layer(x)
    assert mixed.dtype == torch.bfloat16  # The projections ran in bf16.
    relative = float((mixed.float() - plain).norm() / plain.norm())
    assert relative < 0.05, relative  # bf16 projections only; the recurrence is float32 in both.


@check("absent precision: no autocast, no extra result keys (code path of the stored fits)")
def _absent():
    source = Path(FOLDER / "tetcn.py").read_text(encoding="utf-8")
    body = source[source.index("def fit_and_evaluate("):]
    body = body[:body.index("\ndef ", 10)]
    assert 'precision = precision_guard(train_spec.get("precision"), device.type)' in body
    assert 'if precision != "bf16":' in body  # Every existing spec takes the plain call.
    assert body.count("torch.autocast") == 1
    # The precision keys are written only inside the "precision is not None" branch.
    assert body.index("if precision is not None:") < body.index('result["precision"] = precision') < body.index('result["peak_gpu_gb"]')


# 6. The precision guard of fit_and_evaluate (a plain function: no data loaded). bf16 needs CUDA; unknown values raise.
@check("precision guard: absent/fp32 pass, bf16 needs cuda, unknown raises")
def _guard():
    assert T.precision_guard(None, "cpu") is None
    assert T.precision_guard("fp32", "cpu") == "fp32"
    assert T.precision_guard("fp32", "cuda") == "fp32"
    assert T.precision_guard("bf16", "cuda") == "bf16"
    for precision, device_type in (("bf16", "cpu"), ("fp16", "cuda"), ("FP32", "cuda"), ("", "cpu")):
        try:
            T.precision_guard(precision, device_type)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for {precision!r} on {device_type}")


# ---- Temporary runs root for the rest: stored specs are copied in from the runs folder (read only), results are synthetic.
@contextlib.contextmanager
def temp_root():
    original_root = T.RUNS_ROOT
    with tempfile.TemporaryDirectory(prefix="bf16_runs_") as directory:
        T.RUNS_ROOT = Path(directory)
        try:
            yield Path(directory)
        finally:
            T.RUNS_ROOT = original_root


def seed_specs(refs):
    for ref in refs:
        source = RUNS / "trials" / ref[:2] / ref / "spec.json"
        target = T.trial_dir(ref) / "spec.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")


def metrics(val, test):
    def split(value):
        return {"metrics": {"capture_balanced_macro_f1": value}}
    return {"evaluations": {"val": split(val), "test": split(test)}, "epochs_run": 120, "best_epoch": 50, "diverged": False,
            "peak_gpu_gb": 1.5}


def write_record(identifier, status, result=None, error=None):
    record = {"id": identifier, "device": "cuda", "status": status, "started_utc": "2026-12-18T10:00:00.000000Z",
              "finished_utc": "2026-12-18T10:10:00.000000Z"}
    if result is not None:
        record["result"] = result
    if error is not None:
        record["error"] = error
    T.write_json(T.trial_dir(identifier) / "result.json", record)


def write_epoch_log(identifier, seconds):
    """history.csv (epoch, epoch_seconds) and a log.txt with one stamped epoch line per epoch, one attempt."""
    directory = T.trial_dir(identifier)
    lines = ["2026-12-18T10:00:00.000000Z start on host device=cuda threads=1 code=abc"]
    lines += [f"2026-12-18T10:0{epoch}:00.000000Z epoch {epoch:02d} train_loss=0.1" for epoch in range(1, len(seconds) + 1)]
    (directory / "log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    body = "epoch,epoch_seconds\n" + "".join(f"{epoch},{value}\n" for epoch, value in enumerate(seconds, start=1))
    (directory / "history.csv").write_text(body, encoding="utf-8")


def run_compare(refs, bf16_status, control_status, bf16_val=0.8005, control_val=0.8001, with_control=True):
    """Synthetic results for `refs`: original fp32 (0.80 / 0.78), bf16 and fp32 control. Returns (verdict, printed text)."""
    saved = C.REFS
    C.REFS = refs
    buffer = io.StringIO()
    try:
        seed_specs(refs)
        for ref in refs:
            write_record(ref, "ok", metrics(0.80, 0.78))
            bf16_id = C.planned_id(C.check_spec(ref, "bf16"))
            if bf16_status == "ok":
                write_record(bf16_id, "ok", metrics(bf16_val, 0.7802))
                write_epoch_log(bf16_id, [10.0, 20.0, 30.0])
            else:
                write_record(bf16_id, bf16_status, error="RuntimeError: synthetic failure")  # No 'result' key (run_trial)
            if with_control:
                control_id = C.planned_id(C.check_spec(ref, "fp32"))
                if control_status == "ok":
                    write_record(control_id, "ok", metrics(control_val, 0.7799))
                    write_epoch_log(control_id, [10.0, 20.0, 30.0])
                else:
                    write_record(control_id, control_status, error="OutOfMemoryError: synthetic")
        with contextlib.redirect_stdout(buffer):
            verdict = C.cmd_compare(argparse.Namespace())
    finally:
        C.REFS = saved
    return verdict, buffer.getvalue()


# 7. compare() on synthetic result.json files (temporary runs root).
@check("compare: ok fits with an ok control pass")
def _compare_ok():
    with temp_root():
        verdict, text = run_compare(REFS[:2], "ok", "ok")
    assert verdict is True and "VERDICT: PASS" in text, text
    assert "median epoch_seconds in the shared period" in text, text


@check("compare: failed bf16 fit (no result key) reports the error, no KeyError, verdict fails")
def _compare_failed():
    with temp_root():
        verdict, text = run_compare(REFS[:2], "failed", "ok")
    assert verdict is False and "VERDICT: NOT PASS" in text, text
    assert "bf16 error: RuntimeError: synthetic failure" in text, text


@check("compare: control absent is allowed (verdict on the original alone)")
def _compare_no_control():
    with temp_root():
        verdict, text = run_compare(REFS[:2], "ok", None, with_control=False)
    assert verdict is True, text
    assert "control fp32" not in text, text


@check("compare: an oom control is flagged as not usable and fails the verdict")
def _compare_bad_control():
    with temp_root():
        verdict, text = run_compare(REFS[:2], "ok", "oom")
    assert verdict is False and "not usable" in text and "status oom" in text, text


@check("compare: a bf16 value off by more than the tolerance fails")
def _compare_off():
    with temp_root():
        verdict, text = run_compare(REFS[:2], "ok", "ok", bf16_val=0.81)
    assert verdict is False, text


@check("compare: an unfinished bf16 fit is reported and fails")
def _compare_missing():
    with temp_root():
        saved = C.REFS
        C.REFS = REFS[:2]
        buffer = io.StringIO()
        try:
            seed_specs(REFS[:2])
            with contextlib.redirect_stdout(buffer):
                verdict = C.cmd_compare(argparse.Namespace())
        finally:
            C.REFS = saved
    assert verdict is False and "not finished" in buffer.getvalue(), buffer.getvalue()


# 8. Epoch stamps: only the last attempt of log.txt counts, and a row without a stamp inside the shared window is dropped.
@check("overlap median: last attempt's stamps only, unstamped rows dropped")
def _overlap():
    with temp_root():
        first, second = "a" * 24, "b" * 24
        for identifier in (first, second):
            T.trial_dir(identifier).mkdir(parents=True, exist_ok=True)
        # first: attempt 1 (stale stamps for epochs 1-4), attempt 2 (epoch 1 at 10:01, epoch 2 at 10:02, epoch 3 at 10:20 = after
        # the window, epoch 4 has no line in attempt 2). Only epochs 1 and 2 count: median(10, 20) = 15.
        (T.trial_dir(first) / "log.txt").write_text(
            "2026-12-18T09:59:00.000000Z start on h device=cuda threads=1 code=abc\n"
            "2026-12-18T09:59:30.000000Z epoch 01 train_loss=0.1\n"
            "2026-12-18T09:59:40.000000Z epoch 02 train_loss=0.1\n"
            "2026-12-18T10:05:00.000000Z epoch 04 train_loss=0.1\n"
            "2026-12-18T10:00:00.000000Z start on h device=cuda threads=1 code=abc\n"
            "2026-12-18T10:01:00.000000Z epoch 01 train_loss=0.1\n"
            "2026-12-18T10:02:00.000000Z epoch 02 train_loss=0.1\n"
            "2026-12-18T10:20:00.000000Z epoch 03 train_loss=0.1\n", encoding="utf-8")
        (T.trial_dir(first) / "history.csv").write_text("epoch,epoch_seconds\n1,10\n2,20\n3,30\n4,40\n", encoding="utf-8")
        write_epoch_log(second, [5.0, 5.0])
        record_first = {"id": first, "started_utc": "2026-12-18T10:00:00.000000Z", "finished_utc": "2026-12-18T10:10:00.000000Z"}
        record_second = {"id": second, "started_utc": "2026-12-18T10:00:00.000000Z", "finished_utc": "2026-12-18T10:10:00.000000Z"}
        assert C.overlap_median_epoch_seconds(record_first, record_second) == [15.0, 5.0]


# 9. queue --go idempotence: run twice (and once more with the controls and one finished fit) on a temporary runs root.
def queue_files(root):
    return sorted(p.name for p in (root / "queue").glob("*.json")) if (root / "queue").exists() else []


@check("queue --go is idempotent: re-runs add no entries, a finished fit is skipped, a differing spec refuses")
def _queue():
    with temp_root() as root:
        seed_specs(C.REFS + [C.CANARY_REF])
        canary = C.planned_id(C.check_spec(C.CANARY_REF, "bf16", epochs=C.CANARY_EPOCHS, canary=True))
        write_record(canary, "ok", {**metrics(0.5, 0.5), "precision": "bf16"})  # precision sits inside the fit's result
        T.write_json(root / "studies" / C.STUDY / "canary.json", {"id": canary, "queued_utc": T.utc_now()})

        def run(controls):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                C.cmd_queue(argparse.Namespace(go=True, controls=controls))
            return buffer.getvalue()

        first = run(False)
        assert first.count("queued bf16") == 6 and len(queue_files(root)) == 6, (first, queue_files(root))
        second = run(False)  # Same six fits again: no new queue entries.
        assert second.count("queued bf16") == 6 and len(queue_files(root)) == 6, second

        done = C.planned_id(C.check_spec(C.REFS[0], "bf16"))
        write_record(done, "ok", metrics(0.8, 0.78))
        third = run(True)  # One bf16 fit finished: skipped; five bf16 re-asked; six controls newly queued.
        assert f"{'bf16 ' + C.REFS[0][:8]} {done} already has a result; skipped" in third, third
        assert len(queue_files(root)) == 12, queue_files(root)

        # A stored spec.json that differs from the plan is an error: nothing is queued for it.
        other = C.planned_id(C.check_spec(C.REFS[1], "bf16"))
        stored = T.read_json(T.trial_dir(other) / "spec.json")
        stored["train"]["epochs"] = 999
        T.write_json(T.trial_dir(other) / "spec.json", stored)
        try:
            run(True)
        except SystemExit:
            pass
        else:
            raise AssertionError("a differing spec.json did not refuse")
        assert len(queue_files(root)) == 12, queue_files(root)


# 10. Timing fits: the same idempotence on the two speed-only 10M fits (the reference spec is read from the runs folder).
@check("timing10m --go queues two fits once, then skips them")
def _timing():
    with temp_root() as root:
        seed_specs([C.TIMING_REF])
        argument = argparse.Namespace(go=True)
        for _ in range(2):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                C.cmd_timing(argument)
            assert buffer.getvalue().count("queued timing") == 2 and len(queue_files(root)) == 2, buffer.getvalue()
        bf16 = C.planned_id(C.check_spec(C.TIMING_REF, "bf16", epochs=C.TIMING_EPOCHS, budget=10_000_000))
        write_record(bf16, "ok", metrics(0.5, 0.5))
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            C.cmd_timing(argument)
        assert "already has a result; skipped" in buffer.getvalue() and len(queue_files(root)) == 2, buffer.getvalue()


print("bf16 check tests passed:", len(passed))
for name in passed:
    print(" -", name)
