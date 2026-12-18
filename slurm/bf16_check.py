"""bf16 check (user, Dec 18): does training the hybrids under bf16 autocast reproduce the float32 results?

  .venv/bin/python slurm/bf16_check.py plan                       print the plan (writes nothing)
  .venv/bin/python slurm/bf16_check.py canary --go                queue ONE short bf16 fit; it must pass before queue
  .venv/bin/python slurm/bf16_check.py queue --go [--controls]    queue the 6 bf16 fits (--controls: the 6 explicit fp32 reruns too)
  .venv/bin/python slurm/bf16_check.py timing10m --go             queue a short bf16 and a short fp32 10M GDN fit (speed only)
  .venv/bin/python slurm/bf16_check.py compare                    print the comparison and the verdict

Every check fit lives in studies/bf16_check and carries stage "bf16_check" (never "final"). final_study (parts/p10_studies.py),
finish_first and final_lr_live read only stage "final" (or FINAL_STEM_STAGE) rows of their own studies, and the registry
estimates in finish_first key on those ids, so they ignore the check fits. Check fits are queued in the gpuv14 class, which
only GPU workers built from the Dec 18 code accept.
"""
import argparse
import copy
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T  # noqa: E402

STUDY = "bf16_check"
STAGE = "bf16_check"
DEVICE_CLASS = "gpuv14"
OLD_CODE_SHA256 = "7cf8082a2d0eb8a462a16b8db854baef7ea9e3fabac5ba845717944e11faf769"  # The build without precision support.
TOLERANCE = 0.003          # Per fit, on validation and test capture_balanced_macro_f1 (about 3 seed SDs, see the plan).
CANARY_EPOCHS = 2          # The canary is a smoke test of the bf16 code path, not a result.
TIMING_EPOCHS = 2          # Speed-only 10M fits.
TIMING_REF = "a986659d23d90392241be74b"  # A final 10M GDN fit on TLS-Year22, context 15 (budget 10M): its spec is the base.
CANARY_REF = "a471ebf719bc109a73453613"  # TLS causal iGDNTE+TE, split 2, seed 44: exercises GDN, causal mask and the attention residual.
# The six 1M context-15 fits at the tuned best rates (fp32 on cuda, status ok). Order = priority order.
REFS = [
    "5be0c7fdd95e107f7ef77e57",  # TLS GDN, split 0, seed 42
    "1965d253e1748062b2a8c25e",  # TLS iGDNTE+TE, split 1, seed 43
    "a471ebf719bc109a73453613",  # TLS causal iGDNTE+TE, split 2, seed 44
    "36de8530ad751231578d3e45",  # QUIC GDN, split 3, seed 43
    "cd09d955d5affd77e933532c",  # QUIC iGDNTE+TE, split 4, seed 42
    "c5d3d35f1f5d7fc13b5cf192",  # QUIC causal iGDNTE+TE, split 0, seed 43
]
BASE_PRIORITY = 900        # Check pairs take 900-905, ahead of the 10M fits (961-981) on the next free GPU slot.
TIMING_PRIORITY = 910      # Speed-only 10M fits after the 1M checks.
STRIP = ("id", "queued_utc", "pipeline_version", "tags", "resources")


def base_spec(ref):
    """The stored spec of a finished fit, without the keys that are not part of its trial id."""
    old = T.read_json(T.trial_dir(ref) / "spec.json")
    return old, copy.deepcopy({k: v for k, v in old.items() if k not in STRIP})


def check_spec(ref, precision, epochs=None, canary=False, budget=None):
    """The spec of a bf16 or explicit fp32 rerun of a finished fit. `epochs` shortens training for the canary and the
    timing fits only; the rates and everything else stay as in the reference fit."""
    old, spec = base_spec(ref)
    if spec["kind"] != "fit" or old["data"]["dataset"] not in ("tls_year22", "quic22"):
        raise SystemExit(f"{ref}: not a TLS/QUIC fit")
    spec["train"]["precision"] = precision
    if epochs is not None:
        spec["train"]["epochs"] = epochs
        spec["train"]["warmup_epochs"] = min(int(spec["train"]["warmup_epochs"]), epochs)
    tags = {"stage": STAGE, "precision": precision, "ref": ref, "variant": old["tags"]["variant"],
            "budget": int(budget or old["tags"]["budget"]), "context": old["tags"]["context"],
            "design": old["tags"]["design"], "split": old["tags"]["split"], "seed": old["seed"]}
    if canary:
        tags["canary"] = True
    if epochs is not None:
        tags["epochs"] = epochs
    spec["tags"] = tags
    spec["resources"] = {"device": DEVICE_CLASS}
    return spec


def planned_id(spec):
    """The trial id enqueue gives this spec (it adds pipeline_version before hashing)."""
    return T.trial_id({**spec, "pipeline_version": T.PIPELINE_VERSION})


def assert_planned(spec, identifier):
    """Idempotence. An existing spec.json must be exactly the planned one (else SystemExit: nothing is queued).
    Returns False when the fit already has a result (the caller skips it), True when it should be queued."""
    directory = T.trial_dir(identifier)
    if (directory / "spec.json").exists():
        stored = T.read_json(directory / "spec.json")
        if {k: v for k, v in stored.items() if k not in ("id", "queued_utc")} != {**spec, "pipeline_version": T.PIPELINE_VERSION}:
            raise SystemExit(f"{identifier}: the stored spec.json differs from the planned spec; refusing to queue")
    return not (directory / "result.json").exists()


def guard_build():
    """--go only with a built tetcn.py that has the gpuv14 class (otherwise nothing would ever claim the check fits)."""
    source = Path(T.__file__).read_text(encoding="utf-8", errors="replace")
    if T.CODE_SHA256 == OLD_CODE_SHA256 or '"gpuv14"' not in source:
        raise SystemExit("The built tetcn.py has no bf16 support (build it from the Dec 18 parts first); nothing queued.")


def pairs():
    """(label, spec, priority) for the six bf16 fits and, when asked, their fp32 controls (same priority: one job runs a pair)."""
    out = []
    for number, ref in enumerate(REFS):
        out.append((f"bf16 {ref[:8]}", check_spec(ref, "bf16"), BASE_PRIORITY + number))
    return out


def controls():
    return [(f"fp32 {ref[:8]}", check_spec(ref, "fp32"), BASE_PRIORITY + number) for number, ref in enumerate(REFS)]


def status_of(identifier):
    if (T.trial_dir(identifier) / "result.json").exists():
        return "result " + str(T.trial_result(identifier).get("status"))
    if (T.trial_dir(identifier) / "queued").exists():
        return "queued"
    return "not queued"


def canary_record():
    path = T.RUNS_ROOT / "studies" / STUDY / "canary.json"
    return T.read_json(path) if path.exists() else None


def cmd_plan(args):
    print("Study folder:", T.RUNS_ROOT / "studies" / STUDY, "| stage tag:", STAGE, "| device class:", DEVICE_CLASS)
    print("Code: build", T.CODE_SHA256[:12], "(old build %s)" % OLD_CODE_SHA256[:12])
    canary = check_spec(CANARY_REF, "bf16", epochs=CANARY_EPOCHS, canary=True)
    print(f"canary: bf16 {CANARY_REF} epochs {CANARY_EPOCHS} priority {BASE_PRIORITY - 1}: {planned_id(canary)} [{status_of(planned_id(canary))}]")
    for label, spec, priority in pairs():
        identifier = planned_id(spec)
        print(f"{label} priority {priority}: {identifier} [{status_of(identifier)}]")
    for label, spec, priority in controls():
        identifier = planned_id(spec)
        print(f"{label} (control, --controls) priority {priority}: {identifier} [{status_of(identifier)}]")
    for precision in ("bf16", "fp32"):
        spec = check_spec(TIMING_REF, precision, epochs=TIMING_EPOCHS, budget=10_000_000)
        print(f"timing10m {precision} priority {TIMING_PRIORITY + (precision == 'fp32')}: {planned_id(spec)} [{status_of(planned_id(spec))}]")
    print("Order: canary first (queue refuses until it passed), then the six bf16 fits; controls only with --controls.")


def cmd_canary(args):
    spec = check_spec(CANARY_REF, "bf16", epochs=CANARY_EPOCHS, canary=True)
    identifier = planned_id(spec)
    if args.go:
        guard_build()
        if assert_planned(spec, identifier):
            T.ensure([spec], STUDY, priority=BASE_PRIORITY - 1, wait=False)
            print("queued canary", identifier)
        else:
            print("canary", identifier, "already has a result; skipped")
        record = T.RUNS_ROOT / "studies" / STUDY / "canary.json"
        if not record.exists():
            T.write_json(record, {"id": identifier, "queued_utc": T.utc_now()})
    else:
        print("would queue canary", identifier, "(add --go)")


def cmd_queue(args):
    if args.go:
        guard_build()
        canary = canary_record()
        result = T.trial_result(canary["id"]) if canary else None
        # run_trial keeps the fit's own keys (precision) inside the record's "result"; the record has status and device.
        if not result or result.get("status") != "ok" or (result.get("result") or {}).get("precision") != "bf16":
            raise SystemExit("The canary has not passed (result status ok, precision bf16); run it first.")
    planned = pairs() + (controls() if args.controls else [])
    for label, spec, priority in planned:
        identifier = planned_id(spec)
        if args.go:
            if not assert_planned(spec, identifier):
                print(label, identifier, "already has a result; skipped")
                continue
            T.ensure([spec], STUDY, priority=priority, wait=False)  # enqueue is idempotent: one queue entry per trial
            print("queued", label, identifier, "priority", priority)
        else:
            print("would queue", label, identifier, "priority", priority, "[%s]" % status_of(identifier))
    if not args.go:
        print("add --go to queue", len(planned), "fits")


def cmd_timing(args):
    if args.go:
        guard_build()
    specs = [(precision, check_spec(TIMING_REF, precision, epochs=TIMING_EPOCHS, budget=10_000_000),
              TIMING_PRIORITY + (precision == "fp32")) for precision in ("bf16", "fp32")]
    for precision, spec, priority in specs:
        identifier = planned_id(spec)
        if args.go:
            if not assert_planned(spec, identifier):
                print("timing", precision, identifier, "already has a result; skipped")
                continue
            T.ensure([spec], STUDY, priority=priority, wait=False)
            print("queued timing", precision, identifier, "priority", priority)
        else:
            print("would queue timing", precision, identifier, "priority", priority)
    if not args.go:
        print("add --go to queue the two speed-only 10M fits")


def epoch_ends(identifier):
    """{epoch: end time} from the UTC stamps of the epoch lines of the LAST attempt in the trial's log.txt. Every attempt
    begins with a 'start on' line (run_trial), and history.csv holds the last attempt's epochs, so the stamps must too."""
    ends = {}
    path = T.trial_dir(identifier) / "log.txt"
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if re.match(r"\S+ start on ", line):
                ends = {}
                continue
            match = re.match(r"(\S+) epoch (\d+) ", line)
            if match:
                ends[int(match.group(2))] = datetime.fromisoformat(match.group(1).replace("Z", "+00:00"))
    return ends


def overlap_median_epoch_seconds(first, second):
    """Median epoch time of each of two runs over the epochs that ended inside their shared running period."""
    import pandas as pd
    start = max(datetime.fromisoformat(first["started_utc"].replace("Z", "+00:00")),
                datetime.fromisoformat(second["started_utc"].replace("Z", "+00:00")))
    end = min(datetime.fromisoformat(first["finished_utc"].replace("Z", "+00:00")),
              datetime.fromisoformat(second["finished_utc"].replace("Z", "+00:00")))
    out = []
    for record in (first, second):
        history = pd.read_csv(T.trial_dir(record["id"]) / "history.csv")
        ends = epoch_ends(record["id"])
        seconds = []
        for row in history.itertuples():
            stamp = ends.get(int(row.epoch))  # No stamp (no log line for this epoch) means the row cannot be placed in time.
            if stamp is not None and start <= stamp <= end:
                seconds.append(float(row.epoch_seconds))
        out.append(round(float(pd.Series(seconds).median()), 2) if seconds else None)
    return out


def load(identifier):
    record = T.trial_result(identifier)
    return record


def score(record, split):
    try:
        return record["result"]["evaluations"][split]["metrics"]["capture_balanced_macro_f1"]
    except (KeyError, TypeError):
        return None


def cmd_compare(args):
    verdicts = []
    for ref in REFS:
        original = load(ref)
        bf16_id = planned_id(check_spec(ref, "bf16"))
        control_id = planned_id(check_spec(ref, "fp32"))
        bf16, control = load(bf16_id), load(control_id)
        print(f"\n{ref[:8]} ({T.trial_dir(ref).name}) dataset {T.read_json(T.trial_dir(ref) / 'spec.json')['data']['dataset']}")
        if bf16 is None:
            print("  bf16 fit: not finished", status_of(bf16_id))
            verdicts.append(False)
            continue
        # A failed or oom record has no 'result' key (run_trial): read it through `or {}` and report the error text.
        res = bf16.get("result") or {}
        fit_ok = bf16.get("status") == "ok" and not res.get("diverged") and res.get("epochs_run") == 120
        print(f"  bf16: status {bf16.get('status')} epochs {res.get('epochs_run')} best {res.get('best_epoch')}"
              f" peak_gpu_gb {res.get('peak_gpu_gb')} device {bf16.get('device')}")
        if bf16.get("status") != "ok":
            print("  bf16 error:", str(bf16.get("error") or "(none recorded)")[:200])
        has_control = control is not None and control.get("status") == "ok"
        if control is not None and not has_control:
            print(f"  control fp32: status {control.get('status')}, error {str(control.get('error') or '')[:200]}; not usable")
            fit_ok = False
        for split in ("val", "test"):
            value = score(bf16, split)
            base = score(original, split) if original else None
            line = f"  {split}: bf16 {value} original fp32 {base} diff {None if value is None or base is None else round(value - base, 5)}"
            within = value is not None and base is not None and abs(value - base) <= TOLERANCE
            if has_control:
                cvalue = score(control, split)
                line += f" | control fp32 {cvalue} bf16-minus-control {None if cvalue is None or value is None else round(value - cvalue, 5)}"
                within = within and cvalue is not None and value is not None and abs(value - cvalue) <= TOLERANCE
            fit_ok = fit_ok and within
            print(line)
        if has_control and original and bf16.get("status") == "ok":  # Epoch timing needs the bf16 history.csv
            floor = [None if score(control, s) is None or score(original, s) is None else round(score(control, s) - score(original, s), 5)
                     for s in ("val", "test")]
            print("  noise floor control minus original (val, test):", floor)
            ratio = overlap_median_epoch_seconds(bf16, control)
            print("  median epoch_seconds in the shared period (bf16, control):", ratio)
        verdicts.append(fit_ok)
    passed = len(verdicts) == len(REFS) and all(verdicts)
    print(f"\nVERDICT: {'PASS' if passed else 'NOT PASS (or not finished)'}  (|diff| <= {TOLERANCE} on val and test for each fit)")
    return passed


def main(argv=None):
    """Parse the subcommand and run it. Returns the compare verdict (True for PASS) when compare is run, else None."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    canary = commands.add_parser("canary")
    canary.add_argument("--go", action="store_true")
    queue = commands.add_parser("queue")
    queue.add_argument("--go", action="store_true")
    queue.add_argument("--controls", action="store_true")
    timing = commands.add_parser("timing10m")
    timing.add_argument("--go", action="store_true")
    commands.add_parser("compare")
    args = parser.parse_args(argv)
    return {"plan": cmd_plan, "canary": cmd_canary, "queue": cmd_queue, "timing10m": cmd_timing, "compare": cmd_compare}[args.command](args)


if __name__ == "__main__":
    main()
