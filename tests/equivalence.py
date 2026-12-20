#!/usr/bin/env python3
"""Equivalence harness: proves that an edited tetcn.py (the CANDIDATE) behaves exactly like the REFERENCE
(tetcn.py at git tag baseline-live-20261213: the live code of Dec 13 2026, build 7cf8082a2d0e; the registry lines were
produced by the code before it, tag baseline-live, which stays available with --ref-tag baseline-live).

Run (from anywhere; CPU only, 4 threads by default):
    $PY tests/equivalence.py                      # all layers; reference extracted from the git tag
    $PY tests/equivalence.py --layers 1,2,3       # only the cheap layers (no data needed)
    $PY tests/equivalence.py --cand /tmp/x/tetcn.py --removed old_helper,OTHER_NAME
    $PY tests/equivalence.py --rebuild-fixtures   # only on the machine that holds the live run directory
Exit status 0 = every check passed. One PASS/FAIL/SKIP line per check; counts and timings at the end.

Safety. The harness never writes outside its own temporary directory (and tests/fixtures with
--rebuild-fixtures). TETCN_RUNS is replaced by a fresh temporary directory BEFORE either file is loaded, and
every loaded module is checked to point there. TETCN_DATA (default /scratch/users/azq/tetcn_data) is only read:
a fit reads pools, splits, scalers and anchors; the three caches a fit would create when missing
(group_codes.npy, row_owner.npy, periodic_rows.parquet) are checked first, and if one is missing the needed
CC25 files are copied to the temporary directory and used from there (also with --copy-data). The live run
directory (TETCN_LIVE_RUNS, default /scratch/users/azq/tetcn_runs) is only read, and only by layer 3.
No Slurm command is run, no worker or driver is started against live directories, no GPU is used.

Layers (cheapest first; --layers picks, --skip-N drops):
 1 API      Every top-level name of the reference that slurm/, tests/ or the command line use still exists in
            the candidate with the same signature (functions, classes and their methods, dataclass fields) or
            the same value (plain constants). Same --help text for every sub-command. Names removed on purpose:
            --removed a,b. Other names that disappeared are listed as a NOTE (FAIL with --strict-api).
 2 Specs    Every spec and model-dict builder on a wide grid (prepare_spec, train_settings, full_model_dict,
            fit_spec, x3_model, solve_grid_model, grid_fit_spec, the TCN/context/hybrid sweeps, confirm
            selection, learning-rate points, final_model, final_spec, ...): identical canonical JSON,
            spec_hash, trial id (also against an independent SHA-256 written here) and default queue class.
            dataset_info / dataset_scale are replaced in both modules by the recorded table
            tests/fixtures/dataset_table.json (so no data is needed); with data present the real functions are
            compared with the table too.
 3 Replay   Real finished trials (tests/fixtures/registry_sample.jsonl: a stratified sample of every model
            family that ever ran, small models preferred; plus, when the live run directory is readable, a
            random sample read from it): the stored spec re-hashes to its trial id; the model built from it
            under the same torch seed has identical state_dict keys, shapes and tensors, the recorded parameter
            count, identical outputs on a fixed batch (eval mode, train mode with dropout, gradients, pooled
            and per-step outputs) and identical learning-rate groups. Also the numeric helpers on synthetic
            data: sampling weights, samplers, subsamples, metrics, step weights, the gated delta rule. And the
            pool, anchor-store and split builders of CC25 and TimeSeries24, run by both modules on made-up
            archives in the temporary directory: every file they write is compared.
 4 Training Needs the CC25 derived data (skipped with a message otherwise). First the data pipeline (SplitData,
            sources, feeders) is compared in-process, and four splits are rebuilt by both modules on private
            copies of the real context-30 pool (identical files; identical to the stored splits when those
            are there). Then one short deterministic fit per model family, plus
            logistic and stack-combiner trials, a resumed trial, a failing trial and one pass of the worker
            loop, run through enqueue + run_trial by reference and candidate in two processes, each in its own
            temporary TETCN_RUNS: identical history, metrics, predictions, checkpoint tensors, logs, registry
            lines, queue and file names (everything except times, hosts, durations and the code hash).
 5 Drivers  (a) The pure decision functions of the studies on grids of inputs, and the queue entries
            final_queue writes for every final setting. (b) The study drivers themselves, through the command
            line entry point, in an EMPTY temporary TETCN_RUNS, with time.sleep replaced by a simulated worker
            that finishes queued trials with synthetic results (a fixed function of the trial's spec and id):
            reproduction, reverse, two grid searches, the TCN/context/hybrid sweeps, confirm, lr_tune, lr_grid,
            confirm_temporal, lr_tune_seeds, then final_cc25, final_tls_year22 and final_quic22 and a restart
            of final_cc25, then summarize and status. Required: the same trial ids and specs, the same queue
            entry names (final studies: also round by round), the same files under studies/ and results.
            HOW FAR THIS REACHES: the drivers run to their natural end (or until nothing more can happen:
            paused settings never finish), so every round is compared, not only the first. But the results are
            synthetic, SplitData / dataset_info / dataset_scale are stand-ins and final_model is memoised
            (its uncached output is compared in layer 2), so only the decisions these synthetic results lead to
            are exercised; lr_wide (34,000 fits) runs only with --sim-full; the live studies' real state
            (their trials.jsonl, decisions made under older rules) is not replayed.

What a pass does NOT prove: GPU numerics (CPU only here), TLS/QUIC/TimeSeries24 data paths in a fit, the
prepare step on the real archives (the CC25 and TimeSeries24 builders run on made-up data only, the TLS/QUIC
builder not at all beyond its packet parser), the periodic baseline (200 s), and code paths no test input reaches.
"""
import sys

sys.dont_write_bytecode = True  # Loading a file with importlib would otherwise leave __pycache__ beside it.

import argparse
import contextlib
import copy
import csv
import dataclasses
import hashlib
import importlib.util
import inspect
import io
import itertools
import json
import math
import os
import random
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FIXTURES = HERE / "fixtures"
SAMPLE_FILE = FIXTURES / "registry_sample.jsonl"
TABLE_FILE = FIXTURES / "dataset_table.json"
LIVE_RUNS = Path(os.environ.get("TETCN_LIVE_RUNS", "/scratch/users/azq/tetcn_runs"))
DEFAULT_DATA = "/scratch/users/azq/tetcn_data"
REFERENCE_TAG = "baseline-live-20261213"  # Dec 13: the live code after the Dec 13 changes (was "baseline-live", build a89ddb4df326).
PREVIOUS_REFERENCE_TAG = "baseline-live"
_LOADED = itertools.count()
_TEMP_ROOTS = []


# ----------------------------------------------------------------------------------------------- helpers

def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def plain(value):
    """Any result as JSON-compatible data (tuples as lists, sets sorted, arrays and tensors as digests)."""
    import numpy as np
    if isinstance(value, dict):
        return {(key if isinstance(key, str) else repr(key)): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return {"__set__": sorted((plain(item) for item in value), key=canon)}
    if isinstance(value, Path):
        return {"__path__": str(value)}
    if isinstance(value, np.ndarray):
        data = np.ascontiguousarray(value)
        return {"__array__": [list(data.shape), str(data.dtype), hashlib.sha256(data.tobytes()).hexdigest()]}
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"__float__": repr(value)}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if type(value).__module__.startswith("torch") and hasattr(value, "detach"):
        data = value.detach().cpu().contiguous().numpy()
        return {"__tensor__": [list(data.shape), str(data.dtype), hashlib.sha256(data.tobytes()).hexdigest()]}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return plain(dataclasses.asdict(value))
    if hasattr(value, "to_dict") and type(value).__module__.startswith("pandas"):
        return {"__frame__": plain(json.loads(value.to_json(orient="split")))}
    return {"__opaque__": type(value).__name__}


def is_plain(value, depth=0):
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if depth > 8:
        return False
    if isinstance(value, (list, tuple, set, frozenset)):
        return all(is_plain(item, depth + 1) for item in value)
    if isinstance(value, dict):
        return all(is_plain(key, depth + 1) and is_plain(item, depth + 1) for key, item in value.items())
    return False


def first_difference(a, b, path="$"):
    """Where two JSON values first differ (short text)."""
    if type(a) is not type(b):
        return f"{path}: {type(a).__name__} {str(a)[:60]!r} != {type(b).__name__} {str(b)[:60]!r}"
    if isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a:
                return f"{path}.{key}: only in candidate"
            if key not in b:
                return f"{path}.{key}: missing in candidate"
            found = first_difference(a[key], b[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for index, (x, y) in enumerate(zip(a, b)):
            found = first_difference(x, y, f"{path}[{index}]")
            if found:
                return found
        return None
    return None if a == b else f"{path}: {str(a)[:80]!r} != {str(b)[:80]!r}"


def independent_trial_id(spec):
    """The trial id rule written out here, independent of both modules: SHA-256 of the canonical spec without
    tags, resources and priority (and without the id and queue time that spec.json adds), 24 hex digits."""
    core = {k: v for k, v in spec.items() if k not in ("tags", "resources", "priority", "id", "queued_utc")}
    return hashlib.sha256(canon(core).encode()).hexdigest()[:24]


def stable_fraction(*parts):
    """A fixed pseudo-random number in [0, 1) from the given parts (same on every machine and run)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16) / 16 ** 12


class Report:
    def __init__(self):
        self.rows, self.layer, self.notes = [], "", []

    def check(self, name, condition, detail="", failure=""):
        ok = bool(condition)
        self.rows.append((self.layer, name, "PASS" if ok else "FAIL"))
        text = detail if ok else (failure or detail)
        print(f"{'PASS' if ok else 'FAIL'}  [{self.layer}] {name}" + (f" - {text}" if text else ""), flush=True)
        return ok

    def skip(self, name, why):
        self.rows.append((self.layer, name, "SKIP"))
        print(f"SKIP  [{self.layer}] {name} - {why}", flush=True)

    def note(self, text):
        self.notes.append(text)
        print(f"NOTE  [{self.layer}] {text}", flush=True)

    def compare_maps(self, name, ref, cand, unit="items", show=3):
        """ref, cand: label -> canonical JSON text."""
        bad = []
        for label in sorted(set(ref) | set(cand)):
            if label not in ref:
                bad.append(f"{label}: only in candidate")
            elif label not in cand:
                bad.append(f"{label}: missing in candidate")
            elif ref[label] != cand[label]:
                bad.append(f"{label}: {first_difference(json.loads(ref[label]), json.loads(cand[label]))}")
        return self.check(name, not bad, f"{len(ref):,} {unit} identical",
                          f"{len(bad):,} of {len(set(ref) | set(cand)):,} {unit} differ, e.g. " + " | ".join(bad[:show]))

    def failed(self):
        return [row for row in self.rows if row[2] == "FAIL"]


def temp_root(base=None):
    root = Path(tempfile.mkdtemp(prefix="tetcn_equivalence_", dir=base))
    _TEMP_ROOTS.append(root)
    return root


def load_module(path, runs_dir, tag):
    """Load a tetcn.py as its own module with TETCN_RUNS pointing at runs_dir (set before the file runs)."""
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    if LIVE_RUNS.exists() and runs_dir.resolve() == LIVE_RUNS.resolve():
        raise SystemExit("refusing to load a module against the live run directory")
    os.environ["TETCN_RUNS"] = str(runs_dir)
    name = f"tetcn_{tag}_{next(_LOADED)}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if module.RUNS_ROOT != runs_dir.resolve():
        raise SystemExit(f"{path}: RUNS_ROOT is {module.RUNS_ROOT}, not the temporary {runs_dir}")
    return module


def extract_reference(target, tag=REFERENCE_TAG):
    """tetcn.py at the reference tag, written to target (a file in the temporary directory)."""
    done = subprocess.run(["git", "-C", str(REPO), "show", f"{tag}:tetcn.py"], capture_output=True)
    if done.returncode != 0:
        raise SystemExit(f"cannot read {tag}:tetcn.py from git ({done.stderr.decode()[:200]}); pass --ref")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(done.stdout)
    return target


def load_table():
    return json.loads(TABLE_FILE.read_text())


def install_table(module, table):
    """Replace dataset_info and dataset_scale (which read the data directory) by the recorded table."""
    info, scale = table["dataset_info"], table["dataset_scale"]

    def dataset_info(dataset, anchored=False):
        features, classes = info[dataset]
        return features + (1 if anchored else 0), classes

    def dataset_scale(dataset):
        return scale[dataset]

    module.dataset_info, module.dataset_scale = dataset_info, dataset_scale


def memoize_final_model(module):
    """final_spec solves the model size again for every fit; cache it (the uncached solver is compared in layer 2)."""
    real, cache = module.final_model, {}

    def final_model(name, budget, dataset, context, network_share=1.0):
        key = (name, budget, dataset, context, network_share)
        if key not in cache:
            cache[key] = real(name, budget, dataset, context, network_share)
        return copy.deepcopy(cache[key])

    module.final_model = final_model


# ----------------------------------------------------------------------------------------------- synthetic results

GROUP_PEAK = {"tcn": 0.03, "encoder": 0.01, "gdn": 0.01}


def fake_score(spec, identifier):
    """Synthetic validation F1 of a fit: a smooth hill over the learning rates (so searches converge), a mild
    preference for a model size and context, and a little per-trial noise. Depends on the spec and id only."""
    data, model, train, tags = spec.get("data") or {}, spec.get("model") or {}, spec.get("train") or {}, spec.get("tags") or {}
    final = str(tags.get("stage", "")).startswith("final")
    cell = canon([data.get("dataset"), tags.get("variant") or model.get("variant"), data.get("context"), tags.get("budget"),
                  data.get("design")])
    parameters = max(1, int(model.get("_parameters") or 1))
    distance = 0.0
    for group, rate in sorted((train.get("learning_rates") or {}).items()):
        base = GROUP_PEAK.get(group) or (0.03 if model.get("variant") == "tcn" else 0.01)
        shift = int(stable_fraction("peak", cell, group) * 3) - 1
        peak = base * 2.0 ** shift * (parameters / 1e4) ** (-0.25 if final else 0.0)
        distance += (math.log(float(rate) / peak) / math.log(3.0)) ** 2
    curvature = 0.0005 if final and stable_fraction("flat", cell) < 0.25 else 0.03
    size = -0.02 * abs(math.log(parameters / 77301.0) / math.log(3.0))
    context = -0.01 * abs(math.log(max(1, int(data.get("context") or 30)) / 30.0) / math.log(3.0))
    noise = 0.01 * (stable_fraction("noise", identifier) - 0.5)
    return max(0.0, min(1.0, 0.85 - curvature * distance + size + context + noise))


def fake_record(spec, identifier, allow_oom=True):
    """A result record as run_trial writes it, with synthetic numbers."""
    kind, tags = spec.get("kind"), spec.get("tags") or {}
    record = {"id": identifier, "spec": spec, "device": "sim", "environment": {"host": "sim"}, "wall_seconds": 1.0,
              "started_utc": "sim", "finished_utc": "sim"}
    if kind == "prepare":
        return {**record, "status": "ok", "result": {"feasible": True, "evaluations": {"prepared": True}}}
    if kind == "fit" and allow_oom and tags.get("budget") == 10_000_000 and stable_fraction("oom", identifier) < 0.2:
        return {**record, "status": "oom", "error": "simulated out of memory"}
    if kind == "fit" and stable_fraction("fail", identifier) < 0.004:
        return {**record, "status": "failed", "error": "SimulatedError: synthetic failure"}
    score = fake_score(spec, identifier) if kind == "fit" else 0.5 + 0.4 * stable_fraction("score", identifier)

    def evaluation(value):
        return {"windows": 1000, "metrics": {"capture_balanced_macro_f1": value, "macro_f1": value - 0.01, "accuracy": value + 0.01,
                                             "loss": 1.0 - value, "capture_balanced_macro_f1_without_kaiji": value + 0.02},
                "per_class": {"Kaiji": {"recall": round(value / 2, 6)}},
                "detection": {"balanced_recall": value, "balanced_false_positive_rate": 1 - value, "balanced_roc_auc": value,
                              "benign_unseen_dependency_false_positive_rate": (1 - value) / 2}}

    names = {"stack": ["stack_val", "stack_test", "softvote_val", "softvote_test"], "periodic": ["periodic_logistic_test"]}.get(
        kind, ["val", "test"])
    evaluations = {name: evaluation(round(score - 0.02 * index, 6)) for index, name in enumerate(names)}
    result = {"parameter_count": (spec.get("model") or {}).get("_parameters"), "best_epoch": 1, "epochs_run": 2,
              "fit_seconds": 1.0, "evaluations": evaluations}
    return {**record, "status": "ok", "result": result}


def write_fake_result(runs_root, identifier, record):
    directory = Path(runs_root) / "trials" / identifier[:2] / identifier
    directory.mkdir(parents=True, exist_ok=True)
    pending = directory / "result.json.sim"
    pending.write_text(json.dumps(record))
    os.replace(pending, directory / "result.json")


# ----------------------------------------------------------------------------------------------- layer 1: API

ALIASES = ("T", "t", "tetcn", "B", "module")
NOT_COMPARED = {"CODE_SHA256", "CODE_PATH", "RUNS_ROOT", "DATA_ROOT", "DERIVED_ROOT"}  # Differ by construction.
SUBCOMMANDS = ["prepare", "worker", "study", "status", "summarize", "run-trial"]


def scan_used_names():
    """Attribute names read from the tetcn module by the scripts under slurm/ and tests/: name -> files."""
    used = {}
    attribute = re.compile(r"(?<![\w.])(?:%s)\.([A-Za-z_]\w*)" % "|".join(ALIASES))
    imported = re.compile(r"from\s+tetcn\s+import\s+([^\n#]+)")
    looked_up = re.compile(r"(?:getattr|hasattr)\(\s*(?:%s)\s*,\s*[\"'](\w+)[\"']" % "|".join(ALIASES))
    for folder in ("slurm", "tests"):
        for path in sorted((REPO / folder).rglob("*")):
            if not path.is_file() or path.suffix not in (".py", ".sh", ".sbatch") or "fixtures" in path.parts \
                    or path.name == Path(__file__).name:
                continue
            text = path.read_text(errors="replace")
            names = set(attribute.findall(text)) | set(looked_up.findall(text))
            for group in imported.findall(text):
                names |= {part.split(" as ")[0].strip(" ()") for part in group.split(",")}
            for name in names:
                used.setdefault(name, set()).add(str(path.relative_to(REPO)))
    return used


def own_names(module):
    """Top-level names a tetcn module defines itself (no imported modules, classes or functions)."""
    names = {}
    for name, value in vars(module).items():
        if name.startswith("__") or inspect.ismodule(value):
            continue
        if (inspect.isfunction(value) or inspect.isclass(value)) and value.__module__ != module.__name__:
            continue
        if inspect.isbuiltin(value):
            continue
        names[name] = value
    return names


def describe(value):
    """What must stay the same about a top-level name."""
    if inspect.isclass(value):
        out = {"kind": "class", "signature": _signature(value)}
        if dataclasses.is_dataclass(value):
            out["fields"] = [[f.name, repr(f.default)] for f in dataclasses.fields(value)]
        out["members"] = {name: (_signature(member) if callable(member) else type(member).__name__)
                          for name, member in sorted(vars(value).items())
                          if not name.startswith("__") or name in ("__init__", "__len__", "__post_init__")}
        return out
    if inspect.isfunction(value):
        return {"kind": "function", "signature": _signature(value)}
    if is_plain(value):
        return {"kind": "constant", "value": plain(value)}
    return {"kind": type(value).__name__}


def _signature(value):
    try:
        return str(inspect.signature(value))
    except (TypeError, ValueError):
        return "?"


def cli_text(module, arguments):
    """What `tetcn.py <arguments>` prints (the module docstring, shown by --help, is taken out)."""
    stream = io.StringIO()
    code = 0
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        try:
            module.main(arguments)
        except SystemExit as error:
            code = error.code
    text = stream.getvalue().replace((module.__doc__ or "\0").strip(), "<module docstring>")
    return [code, text.replace(str(module.RUNS_ROOT), "<runs>")]


def layer_api(report, args, ref_path, cand_path, tmp):
    R = load_module(ref_path, tmp / "l1_ref", "ref")
    C = load_module(cand_path, tmp / "l1_cand", "cand")
    used = scan_used_names()
    ref_names, cand_names = own_names(R), own_names(C)
    cli_names = set(R.main.__code__.co_names) & set(ref_names)
    wanted = sorted((set(used) | cli_names) & set(ref_names))
    missing = [n for n in wanted if n not in cand_names and n not in args.removed]
    report.check("names used by slurm/, tests/ and the command line exist in the candidate", not missing,
                 f"{len(wanted)} names ({len(cli_names)} from the command line)",
                 f"{len(missing)} missing: " + ", ".join(f"{n} ({sorted(used.get(n, ['command line']))[0]})" for n in missing[:8]))
    changed = []
    for name in wanted:
        if name in cand_names and name not in NOT_COMPARED:
            a, b = describe(ref_names[name]), describe(cand_names[name])
            if a != b:
                changed.append(f"{name}: {first_difference(a, b)}")
    report.check("used names keep their signature / value", not changed, f"{len(wanted)} names compared",
                 f"{len(changed)} changed: " + " | ".join(changed[:5]))
    constants = [n for n, v in ref_names.items() if n in cand_names and n not in NOT_COMPARED and is_plain(v)
                 and not n.startswith("_")]
    different = [f"{n}: {first_difference(plain(ref_names[n]), plain(cand_names[n]))}" for n in constants
                 if plain(ref_names[n]) != plain(cand_names[n])]
    report.check("every shared top-level constant has the same value", not different, f"{len(constants)} constants",
                 f"{len(different)} differ: " + " | ".join(different[:5]))
    others = sorted(n for n in ref_names if n not in cand_names and n not in wanted and n not in args.removed)
    drifted = sorted(n for n in ref_names if n in cand_names and n not in wanted and n not in NOT_COMPARED
                     and (inspect.isfunction(ref_names[n]) or inspect.isclass(ref_names[n]))
                     and describe(ref_names[n]) != describe(cand_names[n]))
    added = sorted(n for n in cand_names if n not in ref_names)
    if args.strict_api:
        report.check("no other top-level name removed or changed (--strict-api)", not others and not drifted,
                     "none", f"removed: {others[:10]}; signature changed: {drifted[:10]}")
    else:
        if others:
            report.note(f"{len(others)} top-level names no script uses are gone from the candidate and not in --removed: "
                        + ", ".join(others[:40]))
        if drifted:
            report.note(f"{len(drifted)} unused functions/classes changed signature: " + ", ".join(drifted[:40]))
    if added:
        report.note(f"{len(added)} new top-level names in the candidate: " + ", ".join(added[:40]))
    unknown = sorted(n for n in args.removed if n not in ref_names)
    if unknown:
        report.note(f"--removed names the reference does not define: {unknown}")
    still = sorted(n for n in args.removed if n in cand_names)
    if still:
        report.note(f"--removed names still present in the candidate: {still}")
    saved = sys.argv[0]
    sys.argv[0] = "tetcn.py"
    try:
        commands = [["--help"]] + [[name, "--help"] for name in SUBCOMMANDS] + [["status"], ["no-such-command"], ["study", "nope"],
                                                                                 ["worker"], ["prepare", "--dataset", "x"]]
        ref_cli = {" ".join(c): canon(cli_text(R, c)) for c in commands}
        cand_cli = {" ".join(c): canon(cli_text(C, c)) for c in commands}
    finally:
        sys.argv[0] = saved
    report.compare_maps("command line: help of every sub-command, argument errors, status on an empty run directory",
                        ref_cli, cand_cli, "command outputs")


# ----------------------------------------------------------------------------------------------- layer 2: specs

DATASETS = ["cc25", "tls_year22", "quic22", "timeseries24"]
FLOW_DATASETS = ["tls_year22_flows", "quic22_flows"]
SHAPES = [(5, 7, 30), (6, 7, 15), (6, 7, 30), (6, 7, 60), (6, 7, 240), (3, 180, 15), (3, 180, 30), (3, 105, 15), (3, 105, 30),
          (18, 237, 30), (19, 237, 90), (6, 160, 30)]
RATE_SETS = [{"all": 1e-3}, {"all": 0.03}, {"all": 0.0033}, {"encoder": 0.01, "tcn": 0.03}, {"encoder": 0.0033, "gdn": 0.01, "tcn": 0.09},
             {"encoder": 0.01, "gdn": 0.01}]
SCALES = [1.0, 2, 4, 8, 0.5, 41.881328559323, 16.164035277634007]


def model_partials(stages, count):
    """Partial model dicts covering every variant and option, generated here (the same list for both modules)."""
    rng = random.Random(20261212)
    variants = list(stages)
    partials = []
    for variant in variants:
        partials.append({"variant": variant})
        for width in (8, 16, 24, 32, 64):
            partials.append({"variant": variant, "te_width": width, "tcn_width": width, "feedforward_dim": 4 * width})
            partials.append({"variant": variant, "te_width": width, "tcn_width": width, "feedforward_dim": 2 * width, "te_layers": 1,
                             "gdn_layers": 1, "attnres_final": True, "skips": ["te"], "repeats": 2, "tcn_dilations": [1, 2]})
    for _ in range(count):
        variant = rng.choice(variants)
        partial = {"variant": variant}
        width = rng.choice([4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128])
        if rng.random() < 0.85:
            partial["te_width"] = width
        if rng.random() < 0.85:
            partial["tcn_width"] = width if rng.random() < 0.7 else rng.choice([8, 16, 24, 32, 48])
        if rng.random() < 0.6:
            partial["te_layers"] = rng.choice([1, 2, 3, 4, 6])
        if rng.random() < 0.5:
            partial["num_heads"] = rng.choice([2, 4, 4, 8])
        if rng.random() < 0.7:
            partial["feedforward_dim"] = rng.choice([width, 2 * width, 3 * width, 4 * width, 96, 128])
        if rng.random() < 0.5:
            partial["tcn_blocks"] = rng.choice([1, 2, 3, 4, 5, 6, 8])
        if rng.random() < 0.1:
            partial["tcn_kernel_size"] = rng.choice([3, 5])
        if rng.random() < 0.15:
            partial["tcn_dilations"] = rng.choice([[], [1, 2], [1, 2, 4], [1, 2, 4, 8]])
        if rng.random() < 0.2:
            partial["dropout"] = rng.choice([0.0, 0.1, 0.2])
        if rng.random() < 0.2:
            partial["pool"] = rng.choice(["mean", "masked_mean", "masked_mean", "max"])
        later = stages[variant][1:]
        if later and rng.random() < 0.5:
            partial["skips"] = [stage for stage in later if rng.random() < 0.6] or rng.choice([[], ["nope"], [stages[variant][0]]])
        if rng.random() < 0.3:
            partial["repeats"] = rng.choice([2, 3, 5, 9])
        if rng.random() < 0.3:
            layers = partial.get("te_layers", 2)
            partial["gdn_layers"] = rng.choice([0, layers, 2 * layers, 3 * layers, 3])
        if rng.random() < 0.3:
            partial["attnres_every"] = rng.choice([0, partial.get("te_layers", 2), 3])
        if rng.random() < 0.15:
            partial["attnres_final"] = rng.choice([True, True, False])
        if rng.random() < 0.3:
            partial["fourier_features"] = rng.choice([[], [1], [1, 2], [2], [7]])
            if rng.random() < 0.2:
                partial["fourier_bands"] = rng.choice([2, 4, 6])
        if rng.random() < 0.2:
            partial.update(causal=True, positions=rng.random() < 0.3, per_step=rng.random() < 0.8)
        partials.append(partial)
    return partials


class Collector:
    """Results of one module: label -> canonical JSON. Exceptions are results too (they must match)."""

    def __init__(self, module, removed):
        self.M, self.removed, self.out, self.specs, self.hash_errors = module, removed, {}, 0, []

    def put(self, label, function, needs=()):
        if any(name in self.removed for name in needs):
            return None
        try:
            value = function()
        except Exception as error:  # noqa: BLE001 - the error text is the compared result
            text = f"{type(error).__name__}: {error}".replace(str(self.M.RUNS_ROOT), "<runs>")  # Each module has its own.
            self.out[label] = canon({"__error__": text})
            return None
        self.out[label] = canon(plain(value))
        return value

    def spec(self, label, spec):
        """A trial spec: its JSON, the module's canonical form, hash, trial id and queue class."""
        M = self.M
        core = {k: v for k, v in spec.items() if not k.startswith("_")}
        queued = {**core, "pipeline_version": M.PIPELINE_VERSION}
        self.specs += 1
        self.put(label, lambda: {"spec": spec, "canonical": M.canonical_json(core), "hash": M.spec_hash(core),
                                 "id": M.trial_id(queued), "resources": core.get("resources") or M.default_resources(queued)})
        try:
            if M.trial_id(queued) != independent_trial_id(queued):
                self.hash_errors.append(label)
        except Exception:  # noqa: BLE001
            self.hash_errors.append(label)


def collect_primitives(K, count):
    M = K.M
    for dataset in DATASETS + FLOW_DATASETS:
        for context in (10, 15, 30, 60, 90, 270, 810, 2430):
            for anchors in (False, True):
                spec = K.put(f"prepare_spec/{dataset}/{context}/{anchors}", lambda: M.prepare_spec(dataset, context, anchors=anchors),
                             ["prepare_spec"])
                if spec:
                    K.spec(f"prepare/{dataset}/{context}/{anchors}", spec)
    for design in ("temporal", "random_windows", "time_blocks"):
        K.put(f"design_splits/{design}", lambda: M.design_splits(design))
    trains = []
    for schedule in ("early_stop", "warmup_linear"):
        for index, rates in enumerate(RATE_SETS):
            for scale in SCALES:
                train = K.put(f"train_settings/{schedule}/{index}/{scale}", lambda: M.train_settings(schedule, dict(rates), scale),
                              ["train_settings"])
                if train:
                    trains.append(train)
    K.put("train_settings/default_scale", lambda: M.train_settings("warmup_linear", {"all": 0.01}))
    stages = {k: list(v) for k, v in M.STAGES.items()}
    rng = random.Random(7)
    models = []
    for index, partial in enumerate(model_partials(stages, count)):
        features, classes, context = SHAPES[index % len(SHAPES)] if index % 3 else rng.choice(SHAPES)
        label = f"model/{index:05d}"
        model = K.put(f"full_model_dict/{index:05d}", lambda: M.full_model_dict(dict(partial), features, classes, context),
                      ["full_model_dict"])
        if model is None:
            continue
        models.append((label, model, features, classes, context))

        def config_view():
            config = M.ModelConfig(**{**M._model_kwargs(model), "input_features": features, "num_classes": classes, "context": context})
            return {"config": dataclasses.asdict(config), "stacked": config.stacked, "attnres_layers": config.attnres_layers,
                    "uses_te": config.uses_te, "uses_tcn": config.uses_tcn, "dilations": config.dilations() if config.uses_tcn else None,
                    "formula": M.parameter_count_formula(config)}
        K.put(f"model_config/{index:05d}", config_view)
    K.put("full_model_dict/defaults", lambda: M.full_model_dict({"variant": "tetcn"}), ["full_model_dict"])
    for name in sorted(M.COMPACT_MODELS):
        K.put(f"x3_model/{name}", lambda: M.x3_model(name), ["x3_model"])
    K.put("cc25_models", lambda: M.cc25_models(), ["cc25_models"])
    designs = ["temporal", "random_windows", "time_blocks"]
    for index, (label, model, features, classes, context) in enumerate(models[:3000]):
        dataset = DATASETS[index % 4]
        train = copy.deepcopy(trains[index % len(trains)]) if trains else {}
        tags = [None, {}, {"stage": "grid", "variant": model["variant"], "cell": [0, 1, -1]}, {"budget": 10_000, "stage": "final"}][index % 4]
        subset = "stack" if index % 7 == 0 else "outer"
        spec = K.put(f"fit_spec/{index:05d}", lambda: M.fit_spec(dataset, context, designs[index % 3], index % 5, model, train,
                                                                42 + index % 9, subset=subset, tags=tags), ["fit_spec"])
        if spec:
            if index % 11 == 0:
                spec["data"]["anchored"] = True
            if index % 13 == 0:
                spec["xgboost"] = {"node_cap": 2500, "max_depth": 3}
            K.spec(f"fit/{index:05d}", spec)
    for design, index in [("temporal", 0), ("random_windows", 3), ("time_blocks", 1)]:
        base = {"data": {"dataset": "cc25", "context": 30, "design": design, "split_index": index}, "model": {}, "seed": 42}
        K.spec(f"logistic/{design}", {"kind": "logistic", **base, "tags": {"stage": "logistic", "design": design, "split": index}})
        K.spec(f"stack/{design}", {"kind": "stack", **base, "member_trials": ["a" * 24, "b" * 24, "c" * 24],
                                   "tags": {"stage": "stack", "design": design, "split": index, "ensemble_seed": 42}})
    for index in (None, 0, 4):
        K.spec(f"periodic/{index}", {"kind": "periodic", "data": {"dataset": "cc25", "design": "temporal" if index is None else "random_rows",
                                                                  "split_index": 0 if index is None else index}, "model": {}, "seed": 42,
                                     "tags": {"stage": "periodic", "split": index}})
    tricky = {"float": 0.1 + 0.2, "tiny": 1e-300, "big": 12345678901234567890, "nested": {"b": [1, 2.5, None, True], "a": {"z": "é", "y": []}},
              "text": "x\ny\t\"q\"", "neg": -0.0}
    K.put("canonical_json/tricky", lambda: [M.canonical_json(tricky), M.spec_hash(tricky), M.spec_hash(tricky, 12), M.json_plain(tricky)])
    import numpy as np
    K.put("json_plain/numpy", lambda: M.canonical_json({"a": np.float32(0.1), "b": np.arange(4), "c": Path("/x/y"), "d": np.int64(7),
                                                        "e": np.float64(1) / 3}))


def collect_older_studies(K, table):
    M = K.M
    K.put("hybrid_models", lambda: [[v, list(s), M.hybrid_name(v, s)] for v, s in M.hybrid_models()], ["hybrid_models"])
    for dataset in DATASETS:
        K.put(f"scaled_base_models/{dataset}", lambda: M.scaled_base_models(dataset), ["scaled_base_models"])
    rng = random.Random(11)
    for dataset in DATASETS:
        anchored = dataset in M.ANCHORED_DATASETS
        features, classes = M.dataset_info(dataset, anchored)
        scale = M.dataset_scale(dataset)
        for variant in M.FOUR_MODELS:
            axes = M.GRID_AXES[variant]
            groups = ["all"] if variant in ("tcn", "transformer") else ["encoder", "tcn"]
            cells = [tuple(0 for _ in axes)]
            for position, axis in enumerate(axes):
                low, high = M.PARAM_BOUNDS if axis == "params" else M.SHAPE_BOUNDS
                for step in range(low, high + 1):
                    if step:
                        cells.append(tuple(step if i == position else 0 for i in range(len(axes))))
            if dataset == "cc25":
                for _ in range(20):
                    cells.append(tuple(rng.randint(*(M.PARAM_BOUNDS if axis == "params" else M.SHAPE_BOUNDS)) for axis in axes))
            for cell in cells:
                multipliers = {axis: M.step_value(step) for axis, step in zip(axes, cell)}
                target = M.BASE_PARAMETERS * multipliers.pop("params") * scale
                name = f"{dataset}/{variant}/{','.join(map(str, cell))}"
                solved = K.put(f"solve_grid_model/{name}", lambda: M.solve_grid_model(variant, multipliers, target, features, classes,
                                                                                    width_scale=math.sqrt(scale)), ["solve_grid_model"])
                if not solved or solved[0] is None:
                    continue
                model, context = solved
                rates = {group: 1e-3 * 3.0 ** (index - 1) for index, group in enumerate(groups)}
                for design in ("temporal", "time_blocks"):
                    tags = {"stage": "grid", "variant": variant, "cell": list(cell)}
                    spec = K.put(f"grid_fit_spec/{name}/{design}", lambda: M.grid_fit_spec(dataset, context, design, 0, model, rates, scale, 42,
                                                                                         anchored, tags), ["grid_fit_spec"])
                    if spec:
                        K.spec(f"grid/{name}/{design}", spec)
    for context in M.SWEEP_CONTEXTS:
        K.put(f"sweep/{context}", lambda: [M.sweep_targets(context), M.sweep_blocks(context)])
    sweeps = {}
    for name in ("sweep_specs", "context_sweep_specs", "hybrid_sweep_specs"):
        specs = K.put(f"{name}/count", lambda: getattr(M, name)(), [name]) or []
        sweeps[name] = specs
        for index, spec in enumerate(specs):
            K.spec(f"{name}/{index:04d}", spec)
    bases = [s for s in sweeps["context_sweep_specs"] + sweeps["hybrid_sweep_specs"] if s["seed"] == 42][::9]
    for index, base in enumerate(bases):
        groups = len(base["train"]["learning_rates"])
        for number, exponents in enumerate([(0,) * groups, (1,) + (0,) * (groups - 1), (-1,) * groups, (2, -1, 0)[:groups], (0.5,) * groups]):
            for seed, stage in ((42, "lr_tune"), (45, "lr_grid"), (46, "lr_wide"), (50, "confirm_temporal")):
                spec = K.put(f"_lr_point_spec/{index:03d}/{number}/{seed}", lambda: M._lr_point_spec(base, exponents, seed, stage),
                             ["_lr_point_spec"])
                if spec:
                    K.spec(f"lr_point/{index:03d}/{number}/{seed}", spec)
    # Confirmation picks need results on disk: synthetic ones (the same for both modules), in the temporary run directory.
    for spec in sweeps["context_sweep_specs"] + sweeps["hybrid_sweep_specs"]:
        core = {**{k: v for k, v in spec.items() if not k.startswith("_")}, "pipeline_version": M.PIPELINE_VERSION}
        identifier = independent_trial_id(core)
        write_fake_result(M.RUNS_ROOT, identifier, fake_record(core, identifier))
    selection = K.put("confirm_selection", lambda: {repr(k): [v[0], v[1]] for k, v in M.confirm_selection().items()}, ["confirm_selection"])
    K.put("confirm_selection/lr_grid_models", lambda: {repr(k): v[0] for k, v in M.confirm_selection(M.LR_GRID_MODELS).items()},
          ["confirm_selection"])
    confirm = K.put("confirm_specs/count", lambda: M.confirm_specs(), ["confirm_specs"]) or []
    for index, spec in enumerate(confirm):
        K.spec(f"confirm_specs/{index:04d}", spec)
    return bool(selection)


def collect_final(K):
    M = K.M
    names = list(M.FINAL_MODELS) + list(M.FINAL_EARMARKED) + [M.FINAL_STEM]
    for name in names:
        K.put(f"final_names/{name}", lambda: [M.final_parts(name), M.final_groups(name), M.final_cycle_order(name)])
    for dataset in M.FINAL_DATASETS:
        for budget in M.FINAL_BUDGETS:
            K.put(f"final_arms/{dataset}/{budget}", lambda: M.final_arms(dataset, budget))
    settings = [(d, n, b, c) for d in M.FINAL_DATASETS for n in names for b in M.FINAL_BUDGETS for c in M.FINAL_CONTEXTS]
    for dataset, name, budget, context in settings:
        for arm, share in M.final_arms(dataset, budget):
            K.put(f"final_model/{dataset}/{name}/{budget}/{context}/{arm}", lambda: M.final_model(name, budget, dataset, context, share),
                  ["final_model"])
    memoize_final_model(M)
    runs = [tuple(run) for run in M.FINAL_RUNS]
    for dataset, name, budget, context in settings:
        groups = M.final_groups(name)
        zero = (0,) * len(groups)
        start = {group: 0.01 * 3.0 ** (index - 1) for index, group in enumerate(sorted(groups))}
        where = f"{dataset}/{name}/{budget}/{context}"
        for arm, _ in M.final_arms(dataset, budget):
            for run in runs:
                spec = K.put(f"final_spec/{where}/{arm}/{run}", lambda: M.final_spec(dataset, name, budget, context,
                                                                                    M.final_rates(start, zero), run, arm, zero), ["final_spec"])
                if spec:
                    K.spec(f"final/{where}/{arm}/{run}", spec)
        for number, exponents in enumerate([(1,) + zero[1:], (-1,) * len(zero), (2,) + (-1,) * (len(zero) - 1)]):
            spec = K.put(f"final_spec/{where}/exp{number}", lambda: M.final_spec(dataset, name, budget, context,
                                                                                  M.final_rates(start, exponents), (1, 43), "network", exponents),
                         ["final_spec"])
            if spec:
                K.spec(f"final/{where}/exp{number}", spec)
        spec = K.put(f"final_spec/{where}/horizon", lambda: M.final_spec(dataset, name, budget, context, M.final_rates(start, zero), (0, 42),
                                                                           "network", zero, length=2, stage="final_horizon"), ["final_spec"])
        if spec:
            K.spec(f"final/{where}/horizon", spec)
        spec = K.put(f"final_spec/{where}/no_exponents", lambda: M.final_spec(dataset, name, budget, context, dict(start), (2, 44)),
                     ["final_spec"])
        if spec:
            K.spec(f"final/{where}/no_exponents", spec)
        if M.final_parts(name)[2] and budget == 10_000:
            for scheme in list(M.STEP_WEIGHTS) + [None]:
                spec = K.put(f"final_spec/{where}/weights/{scheme}", lambda: M.final_spec(
                    dataset, name, budget, context, dict(start), (0, 42), "network", zero, stage="stepweights", step_weights=scheme),
                    ["final_spec"])
                if spec:
                    K.spec(f"final/{where}/weights/{scheme}", spec)


def layer_specs(report, args, ref_path, cand_path, tmp):
    table = load_table()
    collected = []
    selections = []
    for tag, path in (("ref", ref_path), ("cand", cand_path)):
        M = load_module(path, tmp / f"l2_{tag}", tag)
        if Path(M.DATA_ROOT, "derived").exists() and not args.no_data:
            real = {}
            for dataset in table["dataset_info"]:
                if (M.DERIVED_ROOT / dataset / "context30" / "info.json").exists():
                    real[dataset] = [list(M.dataset_info(dataset)), list(M.dataset_info(dataset, True))]
                    with contextlib.suppress(FileNotFoundError):
                        real[dataset].append(M.dataset_scale(dataset))
            expected = {d: [table["dataset_info"][d], [table["dataset_info"][d][0] + 1, table["dataset_info"][d][1]]]
                        + ([table["dataset_scale"][d]] if len(real[d]) == 3 else []) for d in real}
            report.check(f"{tag}: real dataset_info / dataset_scale equal the recorded table", real == expected,
                         f"{len(real)} datasets on disk", first_difference(expected, real) or "")
        install_table(M, table)
        K = Collector(M, args.removed)
        collect_primitives(K, args.model_grid)
        selections.append(collect_older_studies(K, table))
        collect_final(K)
        collected.append(K)
    ref, cand = collected
    for prefix, title in [("prepare", "prepare specs"), ("train_settings", "train_settings"), ("full_model_dict", "full_model_dict grid"),
                          ("model_config", "ModelConfig views of the grid models (fields, dilations, parameter formula)"),
                          ("fit", "fit_spec grid, baseline and combiner specs"), ("solve_grid_model", "architecture-grid model solver"),
                          ("grid", "architecture-grid fit specs"), ("sweep_specs", "TCN sweep specs"),
                          ("context_sweep_specs", "context sweep specs"), ("hybrid_sweep_specs", "hybrid sweep specs"),
                          ("lr_point", "learning-rate point specs (lr_tune / lr_grid / lr_wide / confirm_temporal)"),
                          ("confirm", "confirmation picks and specs (synthetic sweep results)"),
                          ("final_model", "final-experiment model solver, every setting and arm"),
                          ("final", "final-experiment specs (15 runs per setting and arm, exponents, horizon, step weights)")]:
        def pick(mapping):
            return {k: v for k, v in mapping.items() if k.split("/")[0] in (prefix, prefix + "_spec", "_" + prefix + "_spec")
                    or (prefix == "fit" and k.split("/")[0] in ("fit_spec", "logistic", "stack", "periodic"))
                    or (prefix == "grid" and k.split("/")[0] == "grid_fit_spec")
                    or (prefix == "confirm" and k.split("/")[0] in ("confirm_selection", "confirm_specs"))
                    or (prefix == "final" and k.split("/")[0] in ("final_spec", "final_names", "final_arms"))}
        report.compare_maps(title, pick(ref.out), pick(cand.out), "results")
    report.compare_maps("ALL spec-layer results together (canonical JSON, spec_hash, trial id, queue class)", ref.out, cand.out, "results")
    report.check("trial ids equal the independent SHA-256 of the canonical spec (reference and candidate)",
                 not ref.hash_errors and not cand.hash_errors, f"{ref.specs:,} specs hashed per module",
                 f"reference {len(ref.hash_errors)} / candidate {len(cand.hash_errors)} mismatches, e.g. {(ref.hash_errors + cand.hash_errors)[:3]}")
    report.check("the synthetic sweep results produced a non-empty confirmation selection", all(selections) or "confirm_selection" in args.removed)
    errors = sum(1 for v in ref.out.values() if v.startswith('{"__error__"'))
    print(f"      specs compared: {ref.specs:,} trial specs, {len(ref.out):,} results in all ({errors:,} of them expected errors "
          f"from invalid grid points)", flush=True)


# ----------------------------------------------------------------------------------------------- layer 3: replay

FORWARD_LIMIT = 3_000_000  # Parameters above which only weights (not outputs) are compared.


def family_key(spec):
    data, model, train = spec["data"], spec["model"], spec["train"]
    bridge = bool(model.get("te_width") and model.get("tcn_width") and model["te_width"] != model["tcn_width"])
    return canon([data["dataset"], model["variant"], model.get("skips", []), model.get("pool", "mean"), model.get("repeats", 1) > 1,
                  model.get("gdn_layers", 0) > 0, model.get("attnres_every", 0), bool(model.get("attnres_final")),
                  bool(model.get("fourier_features")), bool(model.get("causal")), bool(model.get("tcn_dilations")),
                  bool(data.get("anchored")), data.get("isolated_context", False), bool(spec.get("xgboost")), train["schedule"],
                  train.get("step_weights", ""), data.get("subset", "outer"), bridge, model.get("num_heads"), "micro_batch" in train,
                  train.get("monitor", "")])


def trim_result(record):
    result = record.get("result") or {}
    return {"status": record.get("status"), **{key: result[key] for key in (
        "parameter_count", "network_parameter_count", "model_config", "input_features", "receptive_field", "dilations",
        "steps_per_epoch", "train_windows") if key in result}}


def rebuild_fixtures(ref_path, tmp):
    """Read the live run directory (read-only) and write tests/fixtures: the stratified sample and the dataset table."""
    from concurrent.futures import ThreadPoolExecutor
    if not (LIVE_RUNS / "registry.jsonl").exists():
        raise SystemExit(f"{LIVE_RUNS} has no registry.jsonl; fixtures can only be rebuilt where the live run directory is")
    FIXTURES.mkdir(exist_ok=True)
    R = load_module(ref_path, tmp / "fixtures_ref", "ref")
    table = {"source": "dataset_info(dataset) and dataset_scale(dataset) of the reference on the real derived data",
             "dataset_info": {}, "dataset_scale": {}}
    for dataset in DATASETS + FLOW_DATASETS:
        with contextlib.suppress(FileNotFoundError):
            table["dataset_info"][dataset] = list(R.dataset_info(dataset))
            table["dataset_scale"][dataset] = R.dataset_scale(dataset)
    TABLE_FILE.write_text(json.dumps(table, indent=1) + "\n")
    status, lines = {}, 0
    with open(LIVE_RUNS / "registry.jsonl") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                status[row["id"]] = row["status"]
                lines += 1
    identifiers = sorted(status)
    print(f"registry: {lines:,} lines, {len(identifiers):,} distinct trials; reading every spec.json (read-only) ...", flush=True)

    def read(identifier):
        try:
            return identifier, json.loads((LIVE_RUNS / "trials" / identifier[:2] / identifier / "spec.json").read_text())
        except (OSError, ValueError):
            return identifier, None

    families, others, unhashed = {}, {}, 0
    with ThreadPoolExecutor(4) as pool:
        for identifier, spec in pool.map(read, identifiers, chunksize=64):
            if spec is None:
                continue
            if independent_trial_id(spec) != identifier:
                unhashed += 1
            if spec["kind"] != "fit":
                others.setdefault(spec["kind"], []).append(identifier)
                continue
            cost = int(spec["model"].get("_parameters", 0)) * int(spec["data"]["context"])
            families.setdefault((family_key(spec), status[identifier] == "ok"), []).append((cost, identifier))
    print(f"{len(families)} families (ok / not ok kept apart); {unhashed} stored specs do not re-hash to their id", flush=True)
    def has_result(identifier):  # A few registry lines belong to trials whose result was removed for a re-run.
        return (LIVE_RUNS / "trials" / identifier[:2] / identifier / "result.json").exists()

    chosen = []
    for index, ((key, ok), items) in enumerate(sorted(families.items())):
        items.sort()
        cheapest = next((item for item in items if has_result(item[1])), None)
        if cheapest is None or (not ok and index % 4):  # Every fourth family of failed fits is kept (they must fail alike).
            continue
        picks = [cheapest]
        if ok and len(items) > 1:  # A second, middle-sized member when it is cheap enough to build.
            middle = items[len(items) // 2]
            second = middle if middle[0] <= 1_200_000 * 60 else items[1]
            if second != cheapest and has_result(second[1]):
                picks.append(second)
        chosen += [identifier for _, identifier in picks]
    for kind, items in sorted(others.items()):
        chosen += [identifier for identifier in sorted(items) if has_result(identifier)][:5]
    rows = []
    for identifier in sorted(set(chosen)):
        directory = LIVE_RUNS / "trials" / identifier[:2] / identifier
        rows.append({"id": identifier, "spec": json.loads((directory / "spec.json").read_text()),
                     "result": trim_result(json.loads((directory / "result.json").read_text()))})
    text = "".join(canon(row) + "\n" for row in rows)
    SAMPLE_FILE.write_text(text)
    print(f"wrote {SAMPLE_FILE} ({len(rows)} trials, {len(text) / 1e6:.2f} MB) and {TABLE_FILE}", flush=True)
    if len(text) > 3_000_000:
        raise SystemExit("fixture larger than 3 MB")


def live_sample(count, seed=20261212):
    """Random finished trials read from the live run directory: (id, spec) pairs, and results for the first 40 small fits."""
    rows = []
    with open(LIVE_RUNS / "registry.jsonl") as stream:
        identifiers = sorted({json.loads(line)["id"] for line in stream if line.strip()})
    for identifier in random.Random(seed).sample(identifiers, min(count, len(identifiers))):
        directory = LIVE_RUNS / "trials" / identifier[:2] / identifier
        try:
            rows.append({"id": identifier, "spec": json.loads((directory / "spec.json").read_text())})
        except (OSError, ValueError):
            continue
    replayed = 0
    for row in rows:
        spec = row["spec"]
        if replayed < 40 and spec["kind"] == "fit" and spec["model"].get("_parameters", 0) * spec["data"]["context"] <= 6e6:
            with contextlib.suppress(OSError, ValueError):
                row["result"] = trim_result(json.loads((LIVE_RUNS / "trials" / row["id"][:2] / row["id"] / "result.json").read_text()))
                replayed += 1
    return rows


def model_view(M, spec, shape, torch):
    """Everything layer 3 compares about the model a stored fit spec describes, built by module M."""
    features, classes, context = shape
    config = M.ModelConfig(**{**M._model_kwargs(spec["model"]), "input_features": features, "num_classes": classes, "context": context})
    M.seed_everything(int(spec["seed"]))
    model = M.build_model(config)
    state = model.state_dict()
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    view = {"config": dataclasses.asdict(config), "keys": list(state), "state": state, "parameters": parameters,
            "formula": M.parameter_count_formula(config), "class": type(model).__name__,
            "receptive_field": model.tcn.receptive_field if getattr(model, "tcn", None) is not None else None,
            "dilations": config.dilations() if config.uses_tcn else None}
    try:
        groups = M.lr_parameter_groups(model, spec["train"]["learning_rates"])
        names = {id(p): n for n, p in model.named_parameters()}
        view["lr_groups"] = [[g["group"], g["lr"], [names[id(p)] for p in g["params"]]] for g in groups]
    except Exception as error:  # noqa: BLE001
        view["lr_groups"] = f"{type(error).__name__}: {error}"
    if parameters <= FORWARD_LIMIT and context <= 1000:
        generator = torch.Generator().manual_seed(1234)
        x = torch.randn(3, context, features, generator=generator)
        if config.pool == "masked_mean":  # The last feature flags left padding: 0, 1 and context // 2 padded steps.
            x[..., -1] = 0.0
            x[1, :1, -1] = 1.0
            x[2, :context // 2, -1] = 1.0
        outputs = {}
        model.eval()
        with torch.no_grad():
            outputs["eval"] = model(x)
            outputs["pooled"] = model.pooled(x)
            if config.per_step:
                outputs["step_logits"] = model.step_logits(x)
        model.train()
        torch.manual_seed(99)
        logits = model.step_logits(x) if config.per_step else model(x)
        outputs["train"] = logits.detach().clone()
        logits.square().mean().backward()
        outputs["gradients"] = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        view["outputs"] = outputs
    return view


def tensors_equal(a, b, torch):
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(tensors_equal(a[k], b[k], torch) for k in a)
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


def replay_one(R, C, row, table, torch, need_result=True):
    """Problems (texts) found for one stored fit; empty when reference and candidate agree with each other and the record."""
    spec, result = row["spec"], row.get("result") or {}
    stored = result.get("model_config")
    features, classes = table["dataset_info"][spec["data"]["dataset"]]
    features += 1 if spec["data"].get("anchored") else 0
    if stored:
        features, classes = stored["input_features"], stored["num_classes"]
    shape = (features, classes, int(spec["data"]["context"]))
    views = []
    for M in (R, C):
        try:
            views.append(model_view(M, spec, shape, torch))
        except Exception as error:  # noqa: BLE001 - an old spec the code refuses must be refused by both
            views.append(f"{type(error).__name__}: {error}")
    ref, cand = views
    if isinstance(ref, str) or isinstance(cand, str):
        return ([] if ref == cand else [f"build differs: reference {str(ref)[:120]} / candidate {str(cand)[:120]}"]), False
    problems = []
    for key in ("config", "keys", "parameters", "formula", "class", "receptive_field", "dilations", "lr_groups"):
        if ref[key] != cand[key]:
            problems.append(f"{key}: {first_difference(plain(ref[key]), plain(cand[key]))}")
    if not tensors_equal(ref["state"], cand["state"], torch):
        bad = [k for k in ref["state"] if k not in cand["state"] or not tensors_equal(ref["state"][k], cand["state"][k], torch)]
        problems.append(f"initial weights differ in {len(bad)} of {len(ref['state'])} tensors, e.g. {bad[:2]}")
    if ("outputs" in ref) != ("outputs" in cand):
        problems.append("outputs computed by one module only")
    elif "outputs" in ref:
        for key in ref["outputs"]:
            if key not in cand["outputs"] or not tensors_equal(ref["outputs"][key], cand["outputs"][key], torch):
                problems.append(f"{key} output differs")
    recorded = result.get("network_parameter_count", result.get("parameter_count"))
    if result.get("status") == "ok" and need_result:
        if recorded is None:
            problems.append("no parameter count in the stored result")
        elif recorded != cand["parameters"]:
            problems.append(f"parameter count {cand['parameters']} != recorded {recorded}")
    if spec["model"].get("_parameters") not in (None, cand["parameters"]):
        problems.append(f"parameter count {cand['parameters']} != spec _parameters {spec['model']['_parameters']}")
    if cand["formula"] != cand["parameters"]:
        problems.append("parameter_count_formula != built count")
    if stored:
        drift = {k: (v, cand["config"].get(k)) for k, v in stored.items() if plain(cand["config"].get(k)) != v}
        if drift:
            problems.append(f"model_config differs from the stored one: {drift}")
    for key in ("receptive_field", "dilations"):
        if result.get("status") == "ok" and key in result and result[key] != cand[key]:
            problems.append(f"{key} {cand[key]} != recorded {result[key]}")
    return problems, "outputs" in ref


def same_value(a, b):
    """Exact equality of numeric results (arrays, tensors, floats, containers)."""
    import numpy as np
    if type(a).__module__.startswith("torch") and hasattr(a, "detach"):
        import torch
        return type(b) is type(a) and a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return type(a) is type(b) and a == b


def numeric_helper_results(M, big):
    """Numeric helpers of one module on fixed synthetic inputs: name -> value."""
    import numpy as np
    import torch
    rng = np.random.default_rng(0)
    n, classes = 6000, 7
    labels = rng.integers(0, classes, n)
    groups = labels * 100 + rng.integers(0, 12, n)
    names = ["Benign", "Gafgyt", "Kaiji", "Mirai", "Mozi", "Hajime", "Other"]
    probabilities = rng.dirichlet(np.ones(classes), n).astype(np.float32)
    probabilities[np.arange(n), labels] += 0.5
    probabilities /= probabilities.sum(1, keepdims=True)
    seen = rng.random(n) < 0.5
    out = {}

    def put(name, function):
        try:
            out[name] = function()
        except Exception as error:  # noqa: BLE001
            out[name] = {"__error__": f"{type(error).__name__}: {error}"}

    put("capture_balanced_weights", lambda: M.capture_balanced_weights(groups, labels))
    put("capture_balanced_weights/text groups", lambda: M.capture_balanced_weights(np.array([f"g{g % 7}" for g in groups]), labels))
    put("evaluation_capture_balanced_weights", lambda: M.evaluation_capture_balanced_weights(groups, labels))
    put("detection_balanced_weights", lambda: M.detection_balanced_weights(groups, labels, 0))
    for limit in (50, 700, n + 1):
        for seed in (0, 1):
            put(f"stratified_subsample/{limit}/{seed}", lambda: M.stratified_subsample(labels, limit, seed=seed))
    saved = M.EVAL_MAX, M.EVAL_KEEP
    try:
        for maximum, keep in ((4000, 1000), (10 ** 7, 1500), (10 ** 7, 10 ** 7)):
            M.EVAL_MAX, M.EVAL_KEEP = maximum, keep
            put(f"final_evaluation_sample/{maximum}/{keep}", lambda: M.final_evaluation_sample(labels))
    finally:
        M.EVAL_MAX, M.EVAL_KEEP = saved
    put("selection_metrics", lambda: M.selection_metrics(labels, probabilities, groups, classes))
    put("detection_metrics", lambda: M.detection_metrics(labels, probabilities, groups, 0, seen))
    put("detection_metrics/no seen", lambda: M.detection_metrics(labels, probabilities, groups, 0))
    put("full_report", lambda: M.full_report(labels, probabilities, groups, names, {"benign_id": 0, "excluded_for_without_metrics": ["Kaiji"]}, seen))
    put("full_report/plain", lambda: M.full_report(labels, probabilities, groups, names, {}))
    put("score_records", lambda: M.score_records([None, {"status": "failed"}, fake_record({"kind": "fit"}, "ab" * 12, False)]))
    put("test_summary", lambda: M.test_summary([fake_record({"kind": "fit"}, "cd" * 12, False), None]))
    put("mean_sd", lambda: [M.mean_sd([0.5, 0.75, None, 0.625]), M.mean_sd([0.5]), M.mean_sd([])])

    def sampler():
        drawn = M.BalancedSampler(labels, groups, 42)
        return [drawn.draw(500), drawn.draw(300)]
    put("BalancedSampler/exact", sampler)
    if big:  # Above 2**24 windows (TLS/QUIC) the sampler draws hierarchically with NumPy.
        count = 2 ** 24 + 4096
        many = (np.arange(count, dtype=np.int64) * 2654435761 % 180).astype(np.int64)

        def big_sampler():
            drawn = M.BalancedSampler(many, many, 43)
            return [drawn.exact, drawn.draw(2000), drawn.draw(100)]
        put("BalancedSampler/hierarchical", big_sampler)
    generator = torch.Generator().manual_seed(5)
    inputs = torch.randn(6, 15, 3, generator=generator)
    pad = torch.tensor([-0.5, 0.25, -1.0])
    inputs[0, 9:] = pad
    inputs[1, 1:] = pad
    for scheme in list(M.STEP_WEIGHTS) + ["nope"]:
        put(f"step_weight_matrix/{scheme}", lambda: M.step_weight_matrix(inputs, scheme, pad))
    for steps in (15, 30, 70):
        q, k = (torch.nn.functional.normalize(torch.randn(2, steps, 4, 8, generator=generator), dim=-1) for _ in range(2))
        v = torch.randn(2, steps, 4, 16, generator=generator)
        g = -torch.rand(2, steps, 4, generator=generator)
        beta = torch.sigmoid(torch.randn(2, steps, 4, generator=generator))
        put(f"chunked_gated_delta_rule/{steps}", lambda: M.chunked_gated_delta_rule(q * 8 ** -0.5, k, v, g, beta))
    X = rng.normal(size=(400, 30, 5)).astype(np.float32)
    scaler = {"mean": X.mean((0, 1)).tolist(), "scale": X.std((0, 1)).tolist()}
    put("window_statistics", lambda: M.window_statistics(X, np.arange(0, 400, 3), 15, scaler, chunk=64))
    put("scaler_state_from", lambda: M.scaler_state_from(X, np.arange(0, 400, 2), 15, "synthetic"))
    put("array_digest", lambda: M.array_digest(X, labels))
    packets = ["[[0, 12, 3.5], [1, -1, 1], [100, 1400, 60]]", "[[], [], []]", "[[5], [1], [0], [True]]",
               "[[" + ", ".join(["7"] * 40) + "], [" + ", ".join(["-1"] * 40) + "], [" + ", ".join(["900"] * 40) + "]]"]
    put("_parse_ppi", lambda: M._parse_ppi(np.array(packets, dtype=object)))
    parts = {"train": np.arange(0, 3000), "val": np.arange(3000, 4000), "test": np.arange(4000, n)}
    for name, ids in (("int64", rng.integers(-2 ** 62, 2 ** 62, 900)[rng.integers(0, 900, n)]),
                      ("text", np.array([f"d{g}" for g in groups], dtype=object))):
        put(f"_seen_flags/{name}", lambda: M._seen_flags(ids, parts))

    def seeded():
        M.seed_everything(123)
        return [random.random(), float(np.random.rand()), torch.rand(3)]
    put("seed_everything", seeded)
    return out


# The pool, anchor-store and split builders write files; they run on made-up data under a temporary TETCN_DATA.

def load_with_data(path, runs_dir, tag, data_root):
    """load_module with TETCN_DATA pointing at data_root for this module only."""
    saved = os.environ["TETCN_DATA"]
    os.environ["TETCN_DATA"] = str(data_root)
    try:
        module = load_module(path, runs_dir, tag)
    finally:
        os.environ["TETCN_DATA"] = saved
    if module.DATA_ROOT != Path(data_root).resolve():
        raise SystemExit(f"{path}: DATA_ROOT is {module.DATA_ROOT}, not the temporary {data_root}")
    return module


def frame_view(frame):
    return {name: [str(column.dtype), plain(column.to_numpy()) if column.dtype.kind in "biuf" else [repr(item) for item in column.tolist()]]
            for name, column in frame.items()}


def file_view(path):
    """One built file in comparable form: arrays and tables by content, JSON without times and code hash, others by bytes."""
    import numpy as np
    import pandas as pd
    if path.suffix == ".npy":
        return plain(np.load(path))
    if path.suffix == ".parquet":
        return frame_view(pd.read_parquet(path))
    if path.suffix == ".json":
        return {key: value for key, value in json.loads(path.read_text()).items() if key not in ("code_sha256", "created_utc", "mtime_ns")}
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_view(root):
    return {str(path.relative_to(root)): file_view(path) for path in sorted(Path(root).rglob("*")) if path.is_file()}


def synthetic_data(M, root):
    """A made-up TETCN_DATA under root: small CC25 flow archives (every capture, a benign part) with their manifest,
    and a TimeSeries24 hourly store with its subnet table. M only supplies constants and the pair hash."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(7)
    second, origin = M.NS_PER_SECOND, pd.Timestamp("2025-03-01").value

    def stamp(times):
        return pd.to_datetime(times).strftime("%Y-%m-%dT%H:%M:%S.%f")

    def flows(source, destination, start, stop):
        """One TCP flow per entry of source/destination in [start, stop) seconds; some arrive as two or three
        one-way records of alternating direction (to be merged), some as a single one-way record."""
        count = len(source)
        kind = rng.choice(4, count, p=[0.7, 0.2, 0.05, 0.05])  # biflow, two one-way records, three, one
        copies = np.array([1, 2, 3, 1])[kind]
        row = np.repeat(np.arange(count), copies)
        part = np.arange(len(row)) - np.repeat(np.cumsum(copies) - copies, copies)
        back = part == 1
        first = (origin + rng.integers(start * second, stop * second, count))[row] + part * (second // 5)
        packets = rng.integers(1, 40, len(row))
        reverse = np.where(kind[row] == 0, rng.integers(1, 40, len(row)), 0)
        port = 40000 + row % 3
        return pd.DataFrame({
            "SRC_IP": np.where(back, destination[row], source[row]), "SRC_PORT": np.where(back, 23, port),
            "DST_IP": np.where(back, source[row], destination[row]), "DST_PORT": np.where(back, port, 23), "PROTOCOL": 6,
            "TIME_FIRST": stamp(first), "TIME_LAST": stamp(first + rng.integers(0, 3 * second, len(row))),
            "PACKETS": packets, "PACKETS_REV": reverse, "BYTES": packets * rng.integers(40, 1500, len(row)), "BYTES_REV": reverse * 60})

    def add(archive, name, frame):
        data = frame.to_csv(index=False).encode()
        member = tarfile.TarInfo(name)
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))

    # Publisher files: train = hours 0-10, test = hours 10.5-14; the first capture's test file starts inside its train file.
    folder = root / "cc25" / "ipflow"
    folder.mkdir(parents=True)
    with tarfile.open(folder / "botnet.tar.gz", "w:gz") as archive:
        for position, capture in enumerate(M.CAPTURE_FAMILY):
            source, destination = np.array([f"10.{position}.0.1", f"10.{position}.0.2"]), np.array([f"192.168.{position}.1"] * 2)
            add(archive, f"botnet/{capture}/train.csv", flows(source.repeat(700), destination.repeat(700), 0, 36000))
            add(archive, f"botnet/{capture}/test.csv", flows(source.repeat(250), destination.repeat(250), 37800 if position else 35400, 50400))
    # Benign: 4000 IP pairs with a few flows each (2% are hash-sampled), and five sampled pairs with many flows.
    source = np.array([f"172.16.{i // 250}.{i % 250 + 1}" for i in range(4000)] + ["172.16.99.9"], dtype=object)
    destination = np.array([f"8.8.{i % 7}.{i % 11 + 1}" for i in range(4000)] + ["172.16.99.9"], dtype=object)
    sampled = np.flatnonzero(M.pair_hash(source, destination, M.CC25_CONFIG["benign"]["hash_key"]) % np.uint64(1000) < np.uint64(20))
    with tarfile.open(folder / "benign.tar.gz", "w:gz") as archive:
        for name, start, stop, heavy in (("train", 0, 36000, [1500, 800, 800, 500, 80]), ("test", 37800, 50400, [1100, 300, 300, 150, 50])):
            counts = rng.integers(1, 13, len(source))
            counts[sampled[:5]] = heavy
            frame = flows(source.repeat(counts), destination.repeat(counts), start, stop)
            frame["PROTOCOL"] = np.where(rng.random(len(frame)) < 0.1, 17, 6)
            add(archive, f"benign/{name}.csv", frame)
    (folder / "manifest.txt").write_text("".join(
        f"{path.name} {path.stat().st_size} md5:{hashlib.md5(path.read_bytes()).hexdigest()} made-up\n" for path in sorted(folder.glob("*.gz"))))
    # TimeSeries24: (subnet, IP addresses, first and last active hour). Subnet 3 starts late (no early training windows:
    # the temporal stacking split is unavailable), 4 has too few addresses, 5 ends before validation; address 999 has no subnet.
    columns = ["n_flows", "n_packets", "tcp_udp_ratio_packets", "avg_duration"]
    ips, hours, values, relation = [], [], [], []
    for subnet, addresses, low, high in ((1, 12, 0, M.TS24_HOURS), (2, 12, 0, M.TS24_HOURS), (3, 11, 2700, M.TS24_HOURS),
                                         (4, 4, 0, M.TS24_HOURS), (5, 10, 0, 3000), (None, 1, 0, M.TS24_HOURS)):
        for address in range(addresses):
            ip = 100 * subnet + address if subnet else 999
            active = np.sort(rng.choice(np.arange(low, high), size=int(rng.integers(3, 900)), replace=False))
            ips.append(np.full(len(active), ip, dtype=np.int32))
            hours.append(active.astype(np.int16))
            values.append(np.column_stack([rng.gamma(2.0, 50.0, len(active)), rng.gamma(2.0, 500.0, len(active)) - 5.0,
                                           rng.random(len(active)), rng.gamma(2.0, 3.0, len(active))]).astype(np.float32))
            if subnet:
                relation.append((ip, subnet))
    store = root / "derived" / "timeseries24" / "hourly_store"
    store.mkdir(parents=True)
    (root / "timeseries24").mkdir()
    for name, chunks in (("ip", ips), ("time", hours), ("values", values)):
        np.save(store / f"{name}.npy", np.concatenate(chunks))
    (store / "done.json").write_text(json.dumps({"columns": columns, "archive_checksum": "made-up"}))
    pd.DataFrame(relation, columns=["id_ip", "id_institution_subnet"]).to_csv(root / "timeseries24" / "ids_relationship.csv", index=False)


def builder_results(M):
    """The builders of one module on its copy of the made-up data: what they wrote, and what failed."""
    out = {}

    def run(name, function):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                value = function()
            if isinstance(value, tuple):
                out[name] = [frame_view(frame) for frame in value]
        except Exception as error:  # noqa: BLE001
            out[name] = {"__error__": f"{type(error).__name__}: {error}".replace(str(M.DATA_ROOT), "<data>")}

    benign = M.DATA_ROOT / "cc25" / "ipflow" / "benign.tar.gz"  # 3 MB per member: read in several chunks here, in one by prepare.
    run("sample_benign_flows/1 MiB chunks", lambda: M.sample_benign_flows(benign, {**M.CC25_CONFIG["benign"], "read_chunk_bytes": 2 ** 20}))
    run("prepare_cc25/30", lambda: M.prepare_cc25(30))
    run("prepare_cc25/5", lambda: M.prepare_cc25(5))
    run("build_cc25_anchor_store", M.build_cc25_anchor_store)
    run("prepare_ts24/30", lambda: M.prepare_ts24(30))
    run("build_ts24_anchor_store", M.build_ts24_anchor_store)
    for dataset in ("cc25", "timeseries24"):
        for design in ("temporal", "random_windows", "time_blocks"):
            run(f"build_split/{dataset}/{design}", lambda: M.build_split(M.Pool(dataset, 30), design, 0, 30))
    # An existing split gains the scalers of another step count (as TLS/QUIC contexts 10 and 15 do).
    run("build_split/cc25/random_windows/15 steps", lambda: M.build_split(M.Pool("cc25", 30), "random_windows", 0, 15))
    run("row_owner", lambda: M.SplitData("cc25", 60, "random_windows", 0, anchored=True, isolated=True).row_owner())
    out["files"] = tree_view(M.DATA_ROOT)
    return out


def compare_builders(report, ref_path, cand_path, tmp):
    started = time.time()
    roots = [tmp / "l3_ref_data", tmp / "l3_cand_data"]
    R = load_with_data(ref_path, tmp / "l3_ref_builders", "ref", roots[0])
    synthetic_data(R, roots[0])
    shutil.copytree(roots[0], roots[1])
    ref, cand = builder_results(R), builder_results(load_with_data(cand_path, tmp / "l3_cand_builders", "cand", roots[1]))
    errors = [(name, value["__error__"][:120]) for name, value in ref.items() if "__error__" in value]
    report.check("pool, anchor-store and split builders on made-up CC25 archives and a made-up TimeSeries24 store (every file written)",
                 ref == cand and not errors, f"{len(ref['files'])} files identical ({time.time() - started:.0f} s)",
                 f"{first_difference(ref, cand)}; reference errors: {errors[:3]}")
    files = {name: json.loads((roots[0] / "derived" / name).read_text()) if name.endswith(".json") else (roots[0] / "derived" / name).read_text()
             for name in ("cc25/context30/merge_audit.csv", "cc25/context30/recordings.csv", "cc25/context30/window_audit.csv",
                          "timeseries24/context30/splits/temporal_0/info.json", "cc25/context30/splits/temporal_0/info.json")
             if (roots[0] / "derived" / name).exists()}
    reached = []
    with contextlib.suppress(Exception):
        import pandas as pd
        tables = {name: pd.read_csv(io.StringIO(text)) for name, text in files.items() if name.endswith(".csv")}
        windows = tables["cc25/context30/window_audit.csv"]
        reached = [tables["cc25/context30/merge_audit.csv"]["merged_pairs"].sum() > 0,
                   tables["cc25/context30/recordings.csv"]["publisher_overlap_seconds"].max() > 0,
                   (windows["candidate_windows"] > windows["retained_windows"]).any(),
                   bool(files["timeseries24/context30/splits/temporal_0/info.json"]["stacking_unavailable"]),
                   files["cc25/context30/splits/temporal_0/info.json"]["stacking_unavailable"] is None]
    report.check("the made-up data reaches the special cases (merged one-way records, overlapping publisher files, capped benign "
                 "windows, a split with and one without stacking part)", reached and all(reached), failure=str(reached))


def layer_replay(report, args, ref_path, cand_path, tmp):
    import torch
    torch.set_num_threads(args.threads)
    table = load_table()
    R = load_module(ref_path, tmp / "l3_ref", "ref")
    C = load_module(cand_path, tmp / "l3_cand", "cand")
    if not SAMPLE_FILE.exists():
        report.check("fixture tests/fixtures/registry_sample.jsonl present", False, failure="missing; run --rebuild-fixtures where the run directory is")
        rows = []
    else:
        rows = [json.loads(line) for line in SAMPLE_FILE.read_text().splitlines() if line.strip()]
    sources = [("fixture sample", rows, True)]
    if (LIVE_RUNS / "registry.jsonl").exists() and not args.no_live and args.live_sample:
        started = time.time()
        sources.append((f"live sample ({LIVE_RUNS}, read-only)", live_sample(args.live_sample), False))
        print(f"      read {len(sources[-1][1]):,} random live specs in {time.time() - started:.0f} s", flush=True)
    else:
        report.skip("live registry sample", "live run directory not readable here (or --no-live): the fixtures stand in")
    for title, items, fixture in sources:
        wrong = []
        for row in items:
            core = {k: v for k, v in row["spec"].items() if k not in ("id", "queued_utc")}
            ids = [row["spec"].get("id"), independent_trial_id(core), R.trial_id(core), C.trial_id(core),
                   C.spec_hash({k: v for k, v in core.items() if k not in ("tags", "resources", "priority")})]
            if set(ids) != {row["id"]}:
                wrong.append(f"{row['id']}: {ids}")
        report.check(f"{title}: every stored spec re-hashes to its trial id (candidate, reference, independent rule)", not wrong,
                     f"{len(items):,} specs", f"{len(wrong)} differ, e.g. {wrong[:2]}")
        fits = [row for row in items if row["spec"]["kind"] == "fit" and (fixture or "result" in row)]
        problems, forwarded, families, variants, refused = [], 0, set(), set(), 0
        started = time.time()
        for row in fits:
            found, forward = replay_one(R, C, row, table, torch)
            forwarded += bool(forward)
            refused += not forward and not found and row.get("result", {}).get("status") != "ok"
            families.add(family_key(row["spec"]))
            variants.add(row["spec"]["model"]["variant"])
            problems += [f"{row['id']} ({row['spec']['model']['variant']}): {text}" for text in found]
        report.check(f"{title}: models rebuilt from stored specs are identical (weights, recorded parameter count, outputs, gradients, "
                     f"learning-rate groups)", not problems and fits,
                     f"{len(fits)} fits, {len(families)} families, {len(variants)} variants; outputs compared for {forwarded} "
                     f"({time.time() - started:.0f} s)", f"{len(problems)} problems, e.g. " + " | ".join(problems[:3]))
    # Final-experiment models that never ran (earmarked, stem at other sizes) and every final model at 10K and 100K.
    install_table(R, table)
    install_table(C, table)
    zoo, problems = 0, []
    for dataset in R.FINAL_DATASETS:
        for name in list(R.FINAL_MODELS) + list(R.FINAL_EARMARKED) + [R.FINAL_STEM]:
            for budget, context in ((10_000, 15), (10_000, 30), (100_000, 15)):
                model = R.final_model(name, budget, dataset, context)
                groups = R.final_groups(name)
                row = {"id": f"{dataset}/{name}/{budget}/{context}",
                       "spec": {"kind": "fit", "seed": 42 + zoo % 3, "model": model, "train": {"learning_rates": {g: 0.01 for g in groups}},
                                "data": {"dataset": dataset, "context": context, "anchored": dataset in R.ANCHORED_DATASETS}}}
                found, _ = replay_one(R, C, row, table, torch, need_result=False)
                problems += [f"{row['id']}: {text}" for text in found]
                zoo += 1
    report.check("final-experiment models (every name incl. earmarked and stem, 10K/100K, each dataset) build identically", not problems,
                 f"{zoo} models", f"{len(problems)} problems, e.g. " + " | ".join(problems[:3]))
    started = time.time()
    ref, cand = numeric_helper_results(R, not args.skip_big_sampler), numeric_helper_results(C, not args.skip_big_sampler)
    bad = [name for name in ref if name not in cand or not same_value(ref[name], cand[name])]
    errors = [name for name, value in ref.items() if isinstance(value, dict) and "__error__" in value and name != "step_weight_matrix/nope"]
    report.check("numeric helpers on synthetic data (weights, samplers, subsamples, metrics, reports, step weights, gated delta rule)",
                 not bad and not errors, f"{len(ref)} results identical ({time.time() - started:.0f} s)",
                 f"differ: {bad[:6]}; reference errors: {[(n, ref[n]['__error__'][:80]) for n in errors[:3]]}")
    compare_builders(report, ref_path, cand_path, tmp)


# ----------------------------------------------------------------------------------------------- layer 4: training

CC25_BASE = Path("derived") / "cc25" / "context30"
PIPELINE_CASES = [  # (context, design, split, anchored, isolated)
    (30, "temporal", 0, False, False), (30, "random_windows", 0, False, False), (30, "time_blocks", 3, False, False),
    (15, "random_windows", 1, True, False), (30, "time_blocks", 2, True, False), (60, "random_windows", 0, True, "strict"),
    (90, "time_blocks", 0, True, True), (240, "temporal", 0, True, False)]
SPLIT_BUILDS = [("temporal", 0), ("random_windows", 0), ("time_blocks", 0), ("time_blocks", 3)]
VOLATILE = {"time_utc", "host", "pid", "code_sha256", "code_path", "slurm_job_id", "slurm_array_task", "started_utc", "finished_utc",
            "wall_seconds", "fit_seconds", "inference_ms_per_window", "queued_utc", "traceback", "seconds", "epoch_seconds",
            "combiner_fit_seconds", "since", "at"}


def data_caches(data_root, cases):
    """Cache files a fit would CREATE under TETCN_DATA when they are missing (so they must exist for read-only use)."""
    base = Path(data_root) / CC25_BASE
    needed = {base / "group_codes.npy"}
    for case in cases:
        data = case.get("spec", {}).get("data", {})
        if data.get("isolated_context"):
            needed.add(base / "splits" / f"{data['design']}_{data['split_index']}" / "row_owner.npy")
    for context, design, split, anchored, isolated in PIPELINE_CASES:
        if isolated:
            needed.add(base / "splits" / f"{design}_{split}" / "row_owner.npy")
    return sorted(needed)


def tree_signature(root):
    out = []
    for folder, _, files in os.walk(root):
        for name in files:
            stat = os.stat(os.path.join(folder, name))
            out.append((os.path.relpath(os.path.join(folder, name), root), stat.st_size, stat.st_mtime_ns))
    return sorted(out)


def build_train_cases(R):
    """The trials layer 4 runs, built once with the reference's own builders (the same specs go to both processes)."""
    cases = []

    def short(spec, epochs=2, samples=512, **more):
        spec = copy.deepcopy({k: v for k, v in spec.items() if not k.startswith("_")})
        spec["train"].update(epochs=epochs, epoch_samples=samples, **more)
        if "warmup_epochs" in spec["train"]:
            spec["train"]["warmup_epochs"] = 1
        return spec

    def add(name, spec, **extra):
        cases.append({"name": name, "op": "run", "spec": spec, **extra})

    models = R.cc25_models()
    constant = R.train_settings("early_stop", {"all": 1e-3})
    add("repro tcn early_stop temporal", short(R.fit_spec("cc25", 30, "temporal", 0, models["tcn"], constant, 42,
                                                          tags={"stage": "singles", "variant": "tcn", "design": "temporal", "split": 0})))
    cases.append({"name": "resume: evaluation again from the saved checkpoint", "op": "rerun", "of": "repro tcn early_stop temporal"})
    add("repro transformer warmup random_windows", short(R.fit_spec("cc25", 30, "random_windows", 1, models["transformer"],
                                                                    R.train_settings("warmup_linear", {"all": 3e-3}), 43)))
    add("repro tetcn_attention time_blocks", short(R.fit_spec("cc25", 30, "time_blocks", 0, models["tetcn_attention"], constant, 44)))
    add("repro tcn_x3 two-group refusal", short(R.fit_spec("cc25", 30, "temporal", 0, models["tcn_x3"],
                                                            R.train_settings("warmup_linear", {"encoder": 0.01, "tcn": 0.01}), 42)))
    members = []
    for member in range(3):
        name = f"stack member {member}"
        add(name, short(R.fit_spec("cc25", 30, "random_windows", 0, models["tetcn"], constant, 42000 + member, subset="stack",
                                   tags={"stage": "stack_member", "design": "random_windows", "split": 0, "ensemble_seed": 42})))
        members.append(name)
    add("stack combiner (XGBoost on 3 members)", {"kind": "stack", "data": {"dataset": "cc25", "context": 30, "design": "random_windows",
                                                                           "split_index": 0}, "model": {}, "seed": 42,
                                                  "tags": {"stage": "stack", "design": "random_windows", "split": 0, "ensemble_seed": 42}},
        members=members)
    add("logistic baseline", {"kind": "logistic", "data": {"dataset": "cc25", "context": 30, "design": "time_blocks", "split_index": 2},
                              "model": {}, "seed": 42, "tags": {"stage": "logistic", "design": "time_blocks", "split": 2}})
    features, classes = R.dataset_info("cc25", True)
    grid_model, grid_context = R.solve_grid_model("tcnte", {"context": 3.0, "te_width": 1 / 3}, R.BASE_PARAMETERS, features, classes)
    add("grid tcnte with bridge, anchored context 90, isolated", short(R.grid_fit_spec(
        "cc25", grid_context, "time_blocks", 0, grid_model, {"encoder": 3e-3, "tcn": 1e-2}, 1.0, 42, True,
        {"stage": "grid", "variant": "tcnte", "cell": [1, 0, -1, 0, 0, 0]}), samples=384))
    hybrid = next(s for s in R.hybrid_sweep_specs() if s["tags"]["variant"] == "gdntcnte+tcn+te" and s["data"]["context"] == 60
                  and s["data"]["design"] == "random_windows" and s["seed"] == 42)
    add("hybrid sweep gdntcnte+tcn+te context 60, micro-batches", short(hybrid, samples=256, micro_batch=48))
    sweep = next(s for s in R.context_sweep_specs() if s["tags"]["variant"] == "gdn" and s["data"]["context"] == 15
                 and s["data"]["design"] == "temporal" and s["seed"] == 43)
    add("context sweep gdn context 15 (monitor loss)", short(sweep))
    tcn_sweep = next(s for s in R.sweep_specs() if s["data"]["context"] == 120 and s["data"]["design"] == "time_blocks" and s["seed"] == 44)
    add("tcn sweep context 120 masked_mean, early stop on loss", short(tcn_sweep, epochs=3, samples=256))
    finals = [("tcn", 10_000, 15), ("transformer", 10_000, 30), ("gdn", 10_000, 15), ("tetcn", 10_000, 30), ("gdntetcn+te+tcn", 10_000, 15),
              ("causal_transformer", 10_000, 15), ("causal_tetcn", 10_000, 30), ("causal_gdntetcn+te+tcn", 10_000, 15),
              ("igdnte+te", 10_000, 30), ("causal_igdnte+te", 10_000, 15), ("sigdnte+te", 10_000, 30), ("tcnte+te", 10_000, 15),
              ("tetcn", 100_000, 15), ("igdnte+te", 100_000, 15)]
    for index, (name, budget, context) in enumerate(finals):
        groups = R.final_groups(name)
        rates = {group: [0.01, 0.0033, 0.03][position] for position, group in enumerate(sorted(groups))}
        spec = R.final_spec("cc25", name, budget, context, rates, (index % 5, 42 + index % 3), "network", (0,) * len(groups))
        add(f"final {name} {budget} context {context}", short(spec))
    for name, budget, context in (("tcn", 10_000, 15), ("causal_igdnte+te", 10_000, 15), ("gdn", 100_000, 30)):
        groups = R.final_groups(name)
        spec = R.final_spec("cc25", name, budget, context, {g: 0.01 for g in groups}, (1, 43), "with_xgboost", (0,) * len(groups))
        add(f"final {name} {budget} context {context} with XGBoost", short(spec))
    spec = R.final_spec("cc25", "tcn", 1_000_000, 15, {"all": 0.09}, (2, 44), "network", (0,))
    add("final tcn 1M: stop-after rule (6 epochs, a third without improvement)", short(spec, epochs=6, samples=256))
    spec = R.final_spec("cc25", "causal_transformer", 10_000, 15, {"all": 0.01}, (0, 42), "network", (0,), step_weights="mix")
    add("final causal_transformer with the mix step weighting", short(spec))
    bad = short(R.final_spec("cc25", "transformer", 10_000, 15, {"all": 0.01}, (0, 42), "network", (0,)))
    bad["train"]["step_weights"] = "linear"
    add("failing fit (step weights on a model without per-step outputs)", bad)
    diverging = short(R.fit_spec("cc25", 30, "temporal", 0, models["tcn"], R.train_settings("warmup_linear", {"all": 1e6}), 45))
    add("fit at an absurd learning rate (divergence handling)", diverging)
    cases.append({"name": "worker loop: one pass over the queue", "op": "worker",
                  "spec": short(R.fit_spec("cc25", 30, "temporal", 0, models["tcn"], constant, 77), samples=256)})
    return cases


# Dec 20 2026: records added with the resumable fits (how many parts a fit ran in, and on what). The checkpoint also gained
# "diverged" then. The reference has none of them, so they are left out here; everything else must be identical.
RESUME_KEYS = ("segments", "devices")


def snapshot_trial(directory):
    """What a trial left on disk, in comparable form."""
    import numpy as np
    import torch
    out = {}
    for path in sorted(directory.iterdir()):
        name = path.name
        if name in ("result.json", "spec.json") or name.startswith("result."):
            out[name] = json.loads(path.read_text())
            if name.startswith("result") and isinstance(out[name].get("result"), dict):
                for key in RESUME_KEYS:
                    out[name]["result"].pop(key, None)
        elif name == "history.csv":
            with path.open(newline="") as stream:
                out[name] = list(csv.reader(stream))
        elif name == "log.txt":
            out[name] = path.read_text().splitlines()
        elif name == "predictions.npz":
            with np.load(path) as saved:
                out[name] = {key: plain(saved[key]) for key in saved.files}
        elif name == "checkpoint.pt":
            saved = torch.load(path, map_location="cpu", weights_only=False)
            for key in (*RESUME_KEYS, "diverged"):
                saved.pop(key, None)
            out[name] = {key: ({k: plain(v) for k, v in value.items()} if key == "state_dict" else plain(value))
                         for key, value in saved.items()}
        elif name.endswith((".ubj", ".joblib")):
            out[name] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if name.endswith(".ubj") else None}
        else:
            out[name] = path.read_text(errors="replace") if path.is_file() else "<directory>"
    return out


def child_train(args):
    for name in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID"):  # Outside Slurm the worker asks squeue nothing.
        os.environ.pop(name, None)
    M = load_module(args.module, args.runs, "child")
    import torch
    torch.set_num_threads(args.threads)
    cases = json.loads(Path(args.cases).read_text())
    out, ids = {"cases": []}, {}
    for case in cases:
        started = time.time()
        entry = {"name": case["name"]}
        try:
            if case["op"] == "run":
                spec = case["spec"]
                if case.get("members"):
                    spec = {**spec, "member_trials": [ids[name] for name in case["members"]]}
                identifier = M.enqueue(spec, priority=case.get("priority", 50))
                ids[case["name"]] = identifier
                record = M.run_trial(identifier, "cpu", args.threads)
                entry.update(id=identifier, status=record["status"], files=snapshot_trial(M.trial_dir(identifier)))
            elif case["op"] == "rerun":
                identifier = ids[case["of"]]
                (M.trial_dir(identifier) / "result.json").unlink()
                record = M.run_trial(identifier, "cpu", args.threads)
                entry.update(id=identifier, status=record["status"], files=snapshot_trial(M.trial_dir(identifier)))
            elif case["op"] == "worker":
                identifier = M.enqueue(case["spec"], priority=7)
                (M.RUNS_ROOT / "workers").mkdir(exist_ok=True)
                before = sorted(os.listdir(M.RUNS_ROOT / "queue"))
                M.worker_loop("cpu", args.threads, idle_exit_minutes=0, deadline_hours=1.0)
                workers = [json.loads(p.read_text()) for p in sorted((M.RUNS_ROOT / "workers").iterdir())]
                entry.update(id=identifier, status=(M.trial_result(identifier) or {}).get("status"),
                             files=snapshot_trial(M.trial_dir(identifier)), queue_before=before,
                             queue_after=sorted(os.listdir(M.RUNS_ROOT / "queue")), claims=sorted(os.listdir(M.RUNS_ROOT / "claims")),
                             workers=workers, worker_files=len(workers))
        except BaseException as error:  # noqa: BLE001 - reported and compared
            entry["exception"] = f"{type(error).__name__}: {error}"
        entry["seconds"] = round(time.time() - started, 1)
        print(f"{entry['seconds']:7.1f} s  {case['name']}: {entry.get('status') or entry.get('exception')}", flush=True)
        out["cases"].append(entry)
    out["registry"] = [json.loads(line) for line in (M.RUNS_ROOT / "registry.jsonl").read_text().splitlines()]
    out["queue"] = sorted(os.listdir(M.RUNS_ROOT / "queue"))
    out["tree"] = sorted(str(Path(folder, name).relative_to(M.RUNS_ROOT)) for folder, _, files in os.walk(M.RUNS_ROOT) for name in files
                         if not name.endswith(".lock") and "workers" not in Path(folder).parts)
    Path(args.out).write_text(json.dumps(out))


def scrub(value):
    """Drop the fields that legitimately differ between two runs (times, hosts, durations, code hash)."""
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items() if key not in VOLATILE}
    if isinstance(value, list):
        return [scrub(item) for item in value]
    return value


def structure(value):
    """Keys and types only (the record structure, volatile fields included)."""
    if isinstance(value, dict):
        return {key: structure(item) for key, item in value.items()}
    if isinstance(value, list):
        return [structure(item) for item in value[:1]]
    return type(value).__name__


def normal_log(lines):
    out = []
    for line in lines:
        line = line.split(" ", 1)[1] if " " in line else line
        line = re.sub(r"code=[0-9a-f]{12}", "code=<hash>", line)
        line = re.sub(r"start on \S+", "start on <host>", line)
        line = re.sub(r" in \d+\.\d+ s", " in <t> s", line)
        out.append(line)
    return out


def normal_history(rows):
    if not rows:
        return rows
    keep = [index for index, name in enumerate(rows[0]) if name != "epoch_seconds"]
    return [[row[index] for index in keep] for row in rows]


def normal_trial(files):
    out = {}
    for name, value in files.items():
        if name == "log.txt":
            out[name] = normal_log(value)
        elif name == "history.csv":
            out[name] = normal_history(value)
        elif name.endswith(".joblib"):
            out[name] = "present"
        else:
            out[name] = scrub(value)
    return out


def compare_pipeline(report, R, C, data_root):
    """Data pipeline of reference and candidate on the real CC25 files (read-only)."""
    import numpy as np
    import torch
    problems, compared = [], 0
    for context, design, split, anchored, isolated in PIPELINE_CASES:
        where = f"context {context} {design}_{split} anchored={anchored} isolated={isolated}"
        views = []
        for M in (R, C):
            try:
                data = M.SplitData("cc25", context, design, split, anchored=anchored, isolated=isolated)
                view = {"steps": data.steps, "scaler_steps": data.scaler_steps, "class_names": data.class_names, "info": data.info,
                        "groups": data.groups, "seen": data.dependency_seen, "pool_info": data.pool.info}
                for name in ("outer_train", "outer_val", "outer_test", "stack_train", "stack_val", "stack_meta"):
                    view[name] = data.indices(name)
                for stack in (False, True):
                    source = data.source(stack=stack)
                    rows = np.sort(view["stack_train" if stack else "outer_train"][::37][:160])
                    feeder = M.Feeder(source, view["outer_val"][:300], torch.device("cpu"))
                    view[f"source/{stack}"] = {"scaler": data.scaler(stack), "mean": source.mean, "scale": source.scale,
                                               "features": source.features, "steps": source.steps, "gather": source.gather(rows),
                                               "batch": feeder.batch(np.arange(0, 300, 7)), "len": len(feeder)}
                labels = np.asarray(data.pool.y)[view["outer_train"]]
                view["sampler"] = M.BalancedSampler(labels, data.groups[view["outer_train"]], 42).draw(256)
                views.append(view)
            except Exception as error:  # noqa: BLE001
                views.append(f"{type(error).__name__}: {error}")
        compared += 1
        if isinstance(views[0], str) or not same_value(views[0], views[1]):
            keys = [k for k in views[0] if not same_value(views[0][k], views[1][k])] if isinstance(views[0], dict) and isinstance(views[1], dict) else views
            problems.append(f"{where}: {str(keys)[:200]}")
    report.check("data pipeline on real CC25 data (splits, scalers, groups, plain and anchored sources, feeders, sampler)", not problems,
                 f"{compared} split configurations identical", " | ".join(problems[:3]))


def compare_split_builds(report, ref_path, cand_path, tmp, data_root):
    """build_split of reference and candidate on private copies of the real context-30 pool, and against the stored splits."""
    started = time.time()
    views = []
    for tag, path in (("ref", ref_path), ("cand", cand_path)):
        private = tmp / f"l4_{tag}_split_data"
        (private / CC25_BASE).mkdir(parents=True)
        for name in ("X.npy", "y.npy", "meta.parquet", "info.json"):
            shutil.copy2(data_root / CC25_BASE / name, private / CC25_BASE / name)
        try:
            M = load_with_data(path, tmp / f"l4_{tag}_split_runs", tag, private)
            for design, index in SPLIT_BUILDS:
                M.build_split(M.Pool("cc25", 30), design, index, 30)
                M.build_split(M.Pool("cc25", 30), design, index, 15)  # An existing split gains the scalers of another step count.
            views.append(tree_view(private / CC25_BASE / "splits"))
        except Exception as error:  # noqa: BLE001
            views.append({"__error__": f"{type(error).__name__}: {error}"})
    ref, cand = views
    report.check("build_split on private copies of the real CC25 context-30 pool (indices, signature, seen flags, scalers, audit)",
                 ref == cand and "__error__" not in ref, f"{len(SPLIT_BUILDS)} splits, {len(ref)} files identical ({time.time() - started:.0f} s)",
                 str(cand.get("__error__") or first_difference(ref, cand) or ref))
    stored = {name: file_view(data_root / CC25_BASE / "splits" / name) for name in ref if (data_root / CC25_BASE / "splits" / name).exists()}
    if "__error__" in ref or not stored:
        report.skip("rebuilt splits against the stored ones", "no stored splits to compare with")
        return
    scalers = [name for name in stored if "scaler" in name and stored[name] != ref[name]]
    if scalers:  # Floating-point sums may differ in the last digit on another machine; indices and flags may not.
        report.note(f"scalers computed here differ from the stored ones: {scalers}")
    exact = {name: value for name, value in stored.items() if "scaler" not in name}
    # Of info.json the keys the stored file has: splits built by older code lack the newer keys.
    mine = {name: {key: ref[name].get(key) for key in value} if name.endswith(".json") else ref[name] for name, value in exact.items()}
    report.check("the rebuilt splits equal the stored ones (indices, signature, sizes, seen flags, audit)", mine == exact,
                 f"{len(exact)} stored files", str(first_difference(exact, mine)))


def run_children(report, title, commands, env, logs):
    """Run reference and candidate child processes side by side; True when both ended normally."""
    processes = []
    for command, log in zip(commands, logs):
        processes.append(subprocess.Popen(command, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT))
    codes = [process.wait() for process in processes]
    if any(codes):
        tails = [Path(log).read_text(errors="replace")[-600:] for log in logs]
        report.check(title, False, failure=f"exit codes {codes}; reference log tail: {tails[0]!r}; candidate log tail: {tails[1]!r}")
        return False
    return True


def layer_training(report, args, ref_path, cand_path, tmp):
    data_root = Path(os.environ.get("TETCN_DATA", DEFAULT_DATA))
    if args.no_data or not (data_root / CC25_BASE / "info.json").exists() or not (data_root / CC25_BASE / "anchors" / "info.json").exists():
        report.skip("training equivalence", f"no CC25 derived data under {data_root} (needs {CC25_BASE} with splits and anchors); "
                                            "layers 1, 2, 3 and 5 do not need data")
        return
    probe = load_module(ref_path, tmp / "l4_probe", "ref")
    cases = build_train_cases(probe)
    caches = data_caches(data_root, cases)
    missing = [str(path) for path in caches if not path.exists()]
    live_data = not missing and not args.copy_data
    if not live_data:  # A fit would create these caches: work on a private copy instead of the real data directory.
        private = tmp / "data"
        shutil.copytree(data_root / CC25_BASE, private / CC25_BASE)
        report.note(f"using a private copy of {CC25_BASE} ({'--copy-data' if args.copy_data else 'missing caches: ' + ', '.join(missing)})")
        data_root = private
    os.environ["TETCN_DATA"] = str(data_root)
    before = tree_signature(data_root / CC25_BASE) if live_data else None
    R = load_module(ref_path, tmp / "l4_ref_inproc", "ref")
    C = load_module(cand_path, tmp / "l4_cand_inproc", "cand")
    compare_pipeline(report, R, C, data_root)
    compare_split_builds(report, ref_path, cand_path, tmp, data_root)
    cases_file = tmp / "train_cases.json"
    cases_file.write_text(json.dumps(cases))
    threads = max(1, args.threads // 2)
    env = {**os.environ, "TETCN_DATA": str(data_root), "PYTHONDONTWRITEBYTECODE": "1",
           **{name: str(threads) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    outs = [tmp / "train_ref.json", tmp / "train_cand.json"]
    logs = [tmp / "train_ref.log", tmp / "train_cand.log"]
    commands = [[sys.executable, str(Path(__file__).resolve()), "--child", "train", "--module", str(path), "--runs", str(tmp / f"l4_{tag}_runs"),
                 "--out", str(out), "--cases", str(cases_file), "--threads", str(threads)]
                for tag, path, out in (("ref", ref_path, outs[0]), ("cand", cand_path, outs[1]))]
    started = time.time()
    if not run_children(report, "training children ran", commands, env, logs):
        return
    ref, cand = (json.loads(path.read_text()) for path in outs)
    print(f"      {len(cases)} trials per module, two processes x {threads} threads, {time.time() - started:.0f} s", flush=True)
    statuses = {}
    for a, b in zip(ref["cases"], cand["cases"]):
        name = a["name"]
        problems = []
        for key in ("id", "status", "exception", "queue_before", "queue_after", "claims", "worker_files"):
            if a.get(key) != b.get(key):
                problems.append(f"{key}: {a.get(key)!r} != {b.get(key)!r}")
        if scrub(a.get("workers")) != scrub(b.get("workers")):
            problems.append(f"worker status files: {first_difference(scrub(a.get('workers')), scrub(b.get('workers')))}")
        fa, fb = a.get("files") or {}, b.get("files") or {}
        if sorted(fa) != sorted(fb):
            problems.append(f"files {sorted(fa)} != {sorted(fb)}")
        for file_name in sorted(set(fa) & set(fb)):
            if file_name.endswith(".json") and structure(fa[file_name]) != structure(fb[file_name]):
                problems.append(f"{file_name} structure: {first_difference(structure(fa[file_name]), structure(fb[file_name]))}")
        na, nb = normal_trial(fa), normal_trial(fb)
        for file_name in sorted(set(na) & set(nb)):
            if na[file_name] != nb[file_name]:
                problems.append(f"{file_name}: {first_difference(na[file_name], nb[file_name])}")
        statuses[a.get("status") or "exception"] = statuses.get(a.get("status") or "exception", 0) + 1
        epochs = len((fa.get("history.csv") or [[]])) - 1
        report.check(f"trial: {name}", not problems,
                     f"status {a.get('status') or a.get('exception')}" + (f", {epochs} epochs" if epochs > 0 else "") + f", {a.get('seconds')} s",
                     " | ".join(problems[:4]))
    report.check("same list of trials ran", [c["name"] for c in ref["cases"]] == [c["name"] for c in cand["cases"]] == [c["name"] for c in cases])
    report.check("registry.jsonl: same lines (structure and values but times and hosts)",
                 structure(ref["registry"]) == structure(cand["registry"]) and scrub(ref["registry"]) == scrub(cand["registry"]),
                 f"{len(ref['registry'])} lines", first_difference(scrub(ref["registry"]), scrub(cand["registry"])) or "structure differs")
    report.check("run directory: same queue entries and file names", ref["queue"] == cand["queue"] and ref["tree"] == cand["tree"],
                 f"{len(ref['tree'])} files, {len(ref['queue'])} queue entries",
                 first_difference(ref["tree"], cand["tree"]) or first_difference(ref["queue"], cand["queue"]) or "")
    wanted = {"ok", "failed", "no_valid_epoch"}
    report.check("the trials covered the ok, failed and no-valid-epoch outcomes in the reference", wanted <= set(statuses), str(statuses),
                 f"statuses seen: {statuses}")
    if live_data:
        report.check("the real data directory was only read (same files, sizes and modification times as before)",
                     tree_signature(data_root / CC25_BASE) == before, str(data_root / CC25_BASE))


# ----------------------------------------------------------------------------------------------- layer 5: drivers

def decision_results(M, removed):
    """Pure decision functions of the studies on grids of inputs: label -> canonical JSON."""
    K = Collector(M, removed)
    names = list(M.FINAL_MODELS) + list(M.FINAL_EARMARKED) + [M.FINAL_STEM]
    bands = [(100, 399), (500, 899), (400, 499), (900, 999)]
    for name in names:
        for budget in M.FINAL_BUDGETS:
            K.put(f"final_cpu_minutes/{name}/{budget}", lambda: [M.final_cpu_minutes(name, budget), M.final_axis_only(name, budget)])
            for dataset in list(M.FINAL_DATASETS) + [None]:
                for context in M.FINAL_CONTEXTS:
                    where = f"{dataset}/{name}/{budget}/{context}"
                    K.put(f"final_paused/{where}", lambda: [M.final_paused((name, budget, context), dataset),
                                                           M.final_10m_resumed((name, budget, context), dataset)])
                    if dataset is None:
                        continue
                    for arm in ("network", "with_xgboost"):
                        for length in (1, 2):
                            tags = {"budget": budget, "variant": name, "context": context, "arm": arm, **({"length": length} if length > 1 else {})}
                            K.put(f"final_cpu_plan/{where}/{arm}/{length}", lambda: M.final_cpu_plan(dataset, tags))
                            K.put(f"final_band/{where}/{arm}/{length}", lambda: [[M.final_band(dataset, tags, band),
                                                                                  M.final_context_band(M.final_band(dataset, tags, band), context)]
                                                                                 for band in bands])
            for dataset in M.FINAL_DATASETS:
                K.put(f"final_start_offsets/{dataset}/{name}/{budget}", lambda: M.final_start_offsets(dataset, name, budget))
        for group in M.final_groups(name):
            if group != "all":
                K.put(f"final_base_of/{name}/{group}", lambda: M.final_base_of(name, group))
    for priority in range(0, 1000, 37):
        K.put(f"final_context_priority/{priority}", lambda: [M.final_context_priority(priority, 15), M.final_context_priority(priority, 30)])
    for steps in range(-9, 6):
        rate = 0.01 * 3.0 ** steps
        K.put(f"grid/{steps}", lambda: [M.final_grid_steps(rate), M.final_on_grid(rate), M.final_on_grid(rate * 1.02), M.final_on_grid(rate * 2),
                                        M.final_grid_rates({"all": steps, "tcn": steps + 1}), M.step_value(steps), M.step_label(steps),
                                        M.final_rates({"encoder": rate, "gdn": rate / 3, "tcn": 0.02}, (steps, -1, 2)),
                                        M.final_on_grid(float(f"{rate:.4g}"))])
    rng = random.Random(5)
    for case in range(400):
        dims = 1 + case % 3
        points = {tuple(rng.randint(-2, 2) for _ in range(dims)) for _ in range(rng.randint(1, 3 + 12 * dims))} | ({(0,) * dims} if case % 5 else set())
        scores = {point: round(0.8 - 0.02 * sum(abs(v - (case % 3 - 1)) for v in point) + 0.03 * rng.random(), 6) for point in sorted(points)}
        spreads = {point: round(0.03 * rng.random(), 6) for point in sorted(points)}
        order = [(i + case) % dims for i in range(dims)]
        K.put(f"final_plateau/{case}", lambda: M.final_plateau(scores, spreads))
        K.put(f"final_hybrid_step/{case}", lambda: [M.final_hybrid_step(scores, spreads), M.final_hybrid_step(scores, spreads, axis_only=True)])
        K.put(f"final_cycle_step/{case}", lambda: [M.final_cycle_step(scores, order), sorted(M.final_cycle_need(scores, order))])
        K.put(f"neighbours/{case}", lambda: [M._axis_neighbours(sorted(points)[0]), M._grid_neighbours(sorted(points)[0])])
    for case in range(60):  # The search routine of the learning-rate studies and the architecture grid.
        dims = 1 + case % 4
        centre = [rng.randint(-1, 2) for _ in range(dims)]
        bounds = [(-2, 3) if (case + i) % 3 else None for i in range(dims)]
        journal = []

        def evaluate(cells):
            return {cell: (float("-inf") if sum(cell) == 5 else round(1.0 - 0.1 * sum((a - b) ** 2 for a, b in zip(cell, centre))
                                                                    + 0.01 * stable_fraction(case, cell), 6)) for cell, _ in cells}
        K.put(f"extend_search/{case}", lambda: M.extend_search(evaluate, [[0] * dims], bounds, steps_beyond=1 + case % 2,
                                                               diagonals=bool(case % 3), max_rounds=12, label="t", log=journal.append))
        K.put(f"extend_search_log/{case}", lambda: journal)
    for budget in (None, 1_000_000, 10_000_000):
        for context in (15, 30):
            for hours in (0.5, 29.9, 30.0, 35.9, 36.0, 47.0):
                K.put(f"tenm_waits/{budget}/{context}/{hours}", lambda: M.tenm_waits(budget, context, hours, (30.0, 36.0)))
    for need, free, reserved in itertools.product((0.5, 10, 30), (8, 14, 20, 44), (0, 5, 9.5)):
        K.put(f"_fits_with_reservations/{need}/{free}/{reserved}", lambda: M._fits_with_reservations(need, free, reserved))
    finished = {}
    for dataset in M.FINAL_DATASETS:  # Start rules with nothing on disk, then with synthetic decisions of the smaller budgets.
        for stage in range(3):
            for name in names:
                for budget in M.FINAL_BUDGETS:
                    for context in M.FINAL_CONTEXTS:
                        key = (name, budget, context)
                        K.put(f"final_start/{dataset}/{stage}/{key}", lambda: M.final_start(dataset, key, finished))
                        K.put(f"final_predicted_rate/{dataset}/{stage}/{key}", lambda: M.final_predicted_rate(dataset, name, budget, context, finished))
                        K.put(f"final_component_point/{dataset}/{stage}/{key}", lambda: M.final_component_point(
                            dataset, key, {g: 0.01 for g in M.final_groups(name)}, finished))
                        if budget == 10_000_000:
                            K.put(f"final_10m_hybrid_start/{dataset}/{stage}/{key}", lambda: M.final_10m_hybrid_start(dataset, name, context, finished))
            budget = M.FINAL_BUDGETS[stage]
            for name in names:
                for context in M.FINAL_CONTEXTS:
                    finished[(name, budget, context)] = {"rates": {g: float(f"{0.01 * 3.0 ** (int(stable_fraction(name, g, budget) * 4) - 2):.4g}")
                                                                   for g in M.final_groups(name)}}
        finished = {}
    return K


def queue_results(M, removed):
    """The queue entries, trial list and specs final_queue writes for every final setting (into the module's temporary run directory)."""
    memoize_final_model(M)
    names = list(M.FINAL_MODELS) + list(M.FINAL_EARMARKED) + [M.FINAL_STEM]
    out, refused = {}, 0
    for dataset in M.FINAL_DATASETS:
        study = M.Study(f"final_{dataset}", priority=100)
        for name in names:
            groups = M.final_groups(name)
            for budget in M.FINAL_BUDGETS:
                for context in M.FINAL_CONTEXTS:
                    for arm, _ in M.final_arms(dataset, budget):
                        rates = M.final_rates({g: 0.01 for g in groups}, (0,) * len(groups))
                        band = ((100, 399) if name in M.FINAL_BASE else (500, 899)) if arm == "network" else \
                            ((400, 499) if name in M.FINAL_BASE else (900, 999))
                        for run in ((0, 42), (3, 44)):
                            spec = M.final_spec(dataset, name, budget, context, rates, run, arm, (0,) * len(groups))
                            try:
                                out[f"{dataset}/{name}/{budget}/{context}/{arm}/{run}"] = M.final_queue(study, dataset, spec, band)
                            except Exception as error:  # noqa: BLE001
                                out[f"{dataset}/{name}/{budget}/{context}/{arm}/{run}"] = f"{type(error).__name__}: {error}"
        spec = M.final_spec(dataset, "tcn", 10_000, 15, {"all": 0.02}, (0, 42), "network", (0,))
        try:
            M.final_queue(study, dataset, spec, (100, 399))
        except RuntimeError as error:
            refused += 1
            out[f"{dataset}/off-grid"] = str(error)
    return out, refused


def run_state(runs_root, sort_studies=()):
    """A run directory in comparable form: queue entries, trial specs, study files (times taken out)."""
    runs_root = Path(runs_root)
    state = {"queue": {}, "trials": {}, "studies": {}, "other": []}
    queue = runs_root / "queue"
    for name in sorted(os.listdir(queue)) if queue.exists() else []:
        state["queue"][name] = canon(json.loads((queue / name).read_text()))
    # A threaded driver may ask for one trial from two threads with different tags; spec.json keeps the tags of
    # whichever thread came first (a race in the reference itself). Both requests are in trials.jsonl, compared below.
    requested = {}
    for path in sorted((runs_root / "studies").glob("*/trials.jsonl")) if sort_studies else []:
        if path.parent.name.startswith(tuple(sort_studies)):
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    requested.setdefault(row["id"], set()).add(canon(row.get("tags", {})))
    for folder, _, files in os.walk(runs_root / "trials"):
        if "spec.json" in files:
            spec = json.loads(Path(folder, "spec.json").read_text())
            spec.pop("queued_utc", None)
            if len(requested.get(Path(folder).name, ())) > 1:
                spec["tags"] = "<requested with several tag sets>"
            marker = Path(folder, "queued")
            state["trials"][Path(folder).name] = canon({"spec": spec, "queued": marker.read_text() if marker.exists() else None})
    for path in sorted((runs_root / "studies").rglob("*")) if (runs_root / "studies").exists() else []:
        if not path.is_file() or path.name.endswith(".lock"):
            continue
        relative = str(path.relative_to(runs_root / "studies"))
        ordered = not any(relative.startswith(prefix) for prefix in sort_studies)
        state["studies"][relative] = canon(normal_study_file(path, ordered))
    for name in sorted(os.listdir(runs_root)):
        if name not in ("queue", "trials", "studies", "claims") and not name.endswith(".lock"):
            path = runs_root / name
            state["other"].append(name if path.is_dir() else [name, normal_study_file(path, False)])
    return state


def normal_study_file(path, ordered):
    text = path.read_text(errors="replace")
    if path.suffix == ".jsonl":
        lines = [canon(scrub_times(json.loads(line))) for line in text.splitlines() if line.strip()]
        return lines if ordered else sorted(lines)
    if path.suffix == ".json":
        return scrub_times(json.loads(text))
    if path.suffix == ".log":
        lines = [line.split(" ", 1)[1] if " " in line else line for line in text.splitlines()]
        return lines if ordered else sorted(lines)
    return text


def scrub_times(value):
    if isinstance(value, dict):
        return {k: scrub_times(v) for k, v in value.items() if k not in ("added_utc", "time_utc", "queued_utc")}
    if isinstance(value, list):
        return [scrub_times(v) for v in value]
    return value


class SimStop(BaseException):
    """Ends a simulated driver (not an Exception, so the drivers' own handlers do not swallow it)."""


class SimWorker:
    """Stands in for time.sleep inside a driver: finishes queued trials with synthetic results."""

    def __init__(self, runs_root):
        self.runs = Path(runs_root)
        self.lock = threading.Lock()
        self.cap, self.threaded, self.round_log = None, False, None
        self.steps = self.idle = self.completed = 0
        self.seen, self.oom = set(), {}

    def begin(self, cap, threaded, log_rounds):
        self.cap, self.threaded, self.round_log = cap, threaded, [] if log_rounds else None
        self.steps = self.idle = 0

    def step(self):
        with self.lock:
            self.steps += 1
            queue = self.runs / "queue"
            # Only finished entries: a driver thread may be half-way through writing one (<name>.json.<uuid>.tmp).
            names = sorted(name for name in os.listdir(queue) if name.endswith(".json")) if queue.exists() else []
            self.seen.update(names)
            if self.round_log is not None:
                self.round_log.append([len(names), hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]])
            entries = {}
            for name in names:
                entries.setdefault(name[:-5].split("_")[-1], []).append(name)
            done = 0
            for identifier, files in entries.items():
                if self.cap and done >= self.cap:
                    break
                directory = self.runs / "trials" / identifier[:2] / identifier
                if not (directory / "result.json").exists():
                    spec = json.loads((directory / "spec.json").read_text())
                    record = fake_record(spec, identifier)
                    if record["status"] == "oom":
                        self.oom[identifier] = self.steps
                    write_fake_result(self.runs, identifier, record)
                    done += 1
                for name in files:
                    with contextlib.suppress(FileNotFoundError):
                        (queue / name).unlink()
            for identifier, since in list(self.oom.items()):  # A fit that ran out of memory is run again two rounds later.
                if self.steps - since >= 2:
                    spec = json.loads((self.runs / "trials" / identifier[:2] / identifier / "spec.json").read_text())
                    write_fake_result(self.runs, identifier, fake_record(spec, identifier, allow_oom=False))
                    del self.oom[identifier]
                    done += 1
            self.completed += done
            self.idle = 0 if done or self.oom else self.idle + 1
            limit = 20_000 if self.threaded else 3
            if self.idle >= limit:
                raise SimStop(f"nothing left to run after {self.steps} rounds")
            if self.steps > 200_000:
                raise SimStop("round limit")
        if self.threaded and not done:
            time.sleep(0.0005)


class FakeTime:
    """The time module as a driver sees it: sleep hands over to the simulated worker, the rest is real."""

    def __init__(self, worker):
        self._worker = worker

    def __getattr__(self, name):
        return getattr(time, name)

    def sleep(self, seconds):
        self._worker.step()


class StubSplit:
    """final_study only checks that the splits exist; the simulation has no data."""

    def __init__(self, *args, **kwargs):
        pass


THREADED_STUDIES = ("repro_cc25", "reverse", "grid_")


def table_digest(path):
    """Digest of a file summarize wrote: its bytes, except for the tables of threaded studies and the milestone list,
    whose row order (and with it pandas' column order) depends on thread timing: those as a sorted set of rows."""
    if path.suffix == ".csv" and (path.name.startswith(THREADED_STUDIES) or path.name == "milestones.csv"):
        with path.open(newline="") as stream:
            rows = sorted(canon({k: v for k, v in row.items() if v != "" and k != "time_utc"}) for row in csv.DictReader(stream))
        return "rows:" + hashlib.sha256("\n".join(rows).encode()).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def child_sim(args):
    os.environ["TETCN_DATASETS"] = "cc25"  # The reverse stage for CC25 only (as on the first days of the project).
    M = load_module(args.module, args.runs, "child")
    install_table(M, load_table())
    memoize_final_model(M)
    worker = SimWorker(M.RUNS_ROOT)
    M.time = FakeTime(worker)
    M.SplitData = StubSplit
    (M.RUNS_ROOT / "queue").mkdir(exist_ok=True)
    (M.RUNS_ROOT / "claims").mkdir(exist_ok=True)
    plan = [("study repro", ["study", "repro"], None, True), ("study reverse", ["study", "reverse"], None, True),
            ("grid_search cc25 temporal tcn", lambda: M.grid_search("cc25", "temporal", "tcn"), None, True),
            ("grid_search cc25 time_blocks transformer", lambda: M.grid_search("cc25", "time_blocks", "transformer"), None, True),
            ("study tcn_sweep", ["study", "tcn_sweep"], None, False), ("study context_sweep", ["study", "context_sweep"], None, False),
            ("study context_horizon", ["study", "context_horizon"], None, False), ("study hybrid_sweep", ["study", "hybrid_sweep"], None, False),
            ("study confirm", ["study", "confirm"], None, False), ("study lr_tune", ["study", "lr_tune"], None, False),
            ("study lr_grid", ["study", "lr_grid"], None, False), ("study confirm_temporal", ["study", "confirm_temporal"], None, False),
            ("study lr_tune_seeds", ["study", "lr_tune_seeds"], None, False)]
    if args.sim_full:
        plan.append(("study lr_wide", ["study", "lr_wide"], None, False))
    plan += [("study final_cc25", ["study", "final_cc25"], args.sim_per_round, False),
             ("study final_tls_year22", ["study", "final_tls_year22"], args.sim_per_round, False),
             ("study final_quic22", ["study", "final_quic22"], args.sim_per_round, False),
             ("study final_cc25 (restart)", ["study", "final_cc25"], args.sim_per_round, False),
             ("study final_quic22 (restart)", ["study", "final_quic22"], args.sim_per_round, False)]
    if args.sim_only:
        plan = [item for item in plan if any(word in item[0] for word in args.sim_only.split(","))]
    out = {"drivers": [], "rounds": {}}
    for title, call, cap, threaded in plan:
        started, trials_before = time.time(), worker.completed
        worker.begin(cap, threaded, log_rounds=not threaded)
        try:
            M.main(call) if isinstance(call, list) else call()
            outcome = "finished"
        except SimStop as stop:
            outcome = f"stopped: {stop}" if not threaded else "stopped"
        except SystemExit as error:
            outcome = f"SystemExit: {error.code}"
        except Exception as error:  # noqa: BLE001 - must be the same in both modules
            outcome = f"{type(error).__name__}: {error}"
        fits = worker.completed - trials_before
        out["drivers"].append([title, outcome, fits])
        out["rounds"][title] = worker.round_log if not threaded else None
        print(f"{time.time() - started:7.1f} s  {title}: {outcome}; {fits} simulated results, {worker.steps} rounds", file=sys.__stdout__, flush=True)
    results = M.RUNS_ROOT.parent / (M.RUNS_ROOT.name + "_results")
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        for call in (["summarize", "--out", str(results)], ["status"]):
            try:
                M.main(call)
            except Exception as error:  # noqa: BLE001
                print(f"{call[0]}: {type(error).__name__}: {error}")
    out["printed"] = stream.getvalue().replace(str(results), "<results>").splitlines()
    out["results"] = {path.name: table_digest(path) for path in sorted(results.glob("*"))} if results.exists() else {}
    out["causal_study_best"] = canon(plain([M.final_causal_study_best(d, c, "softsign") for d in M.FINAL_DATASETS for c in (15, 30)])) \
        if hasattr(M, "final_causal_study_best") else None
    out["queue_names_seen"] = sorted(worker.seen)
    out["state"] = run_state(M.RUNS_ROOT, THREADED_STUDIES)
    out["completed"] = worker.completed
    Path(args.out).write_text(json.dumps(out))


def layer_drivers(report, args, ref_path, cand_path, tmp):
    table = load_table()
    results = []
    for tag, path in (("ref", ref_path), ("cand", cand_path)):
        M = load_module(path, tmp / f"l5_{tag}_decisions", tag)
        install_table(M, table)
        results.append((decision_results(M, args.removed), M))
    (ref, R), (cand, C) = results
    report.compare_maps("pure decision functions (pause rules, bands, CPU plans, start rules, plateau / hybrid / one-part steps, "
                        "extend_search, 10M guards)", ref.out, cand.out, "results")
    queued = []
    for tag, path in (("ref", ref_path), ("cand", cand_path)):
        M = load_module(path, tmp / f"l5_{tag}_queue", tag)
        install_table(M, table)
        ids, refused = queue_results(M, args.removed)
        queued.append((ids, refused, run_state(M.RUNS_ROOT)))
    (ref_ids, ref_refused, ref_state), (cand_ids, _, cand_state) = queued
    report.check("final_queue: same trial ids for every final setting, arm and run; off-grid rates refused",
                 ref_ids == cand_ids and ref_refused == 3, f"{len(ref_ids):,} fits queued", first_difference(ref_ids, cand_ids) or "refusals")
    report.compare_maps("final_queue: same queue entry names and contents (class, priority)", ref_state["queue"], cand_state["queue"], "queue entries")
    report.compare_maps("final_queue: same spec.json (resources, tags) and queued markers", ref_state["trials"], cand_state["trials"], "trials")
    report.compare_maps("final_queue: same study trial lists", ref_state["studies"], cand_state["studies"], "files")
    if args.skip_sim:
        report.skip("study drivers under simulated results", "--skip-sim")
        return
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
           **{name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    outs = [tmp / "sim_ref.json", tmp / "sim_cand.json"]
    logs = [tmp / "sim_ref.log", tmp / "sim_cand.log"]
    commands = [[sys.executable, str(Path(__file__).resolve()), "--child", "sim", "--module", str(path), "--runs", str(tmp / f"l5_{tag}_sim"),
                 "--out", str(out), "--sim-per-round", str(args.sim_per_round)] + (["--sim-full"] if args.sim_full else [])
                + (["--sim-only", args.sim_only] if args.sim_only else [])
                for tag, path, out in (("ref", ref_path, outs[0]), ("cand", cand_path, outs[1]))]
    started = time.time()
    if not run_children(report, "driver simulations ran", commands, env, logs):
        return
    ref, cand = (json.loads(path.read_text()) for path in outs)
    print(f"      simulated drivers (reference): {ref['completed']:,} synthetic results in {time.time() - started:.0f} s", flush=True)
    for (title, outcome, fits), other in zip(ref["drivers"], cand["drivers"] + [None] * len(ref["drivers"])):
        rounds = ref["rounds"].get(title)
        same_rounds = rounds == cand["rounds"].get(title)
        report.check(f"driver {title}: same outcome, number of trials" + (" and queue contents round by round" if rounds is not None else ""),
                     other == [title, outcome, fits] and same_rounds,
                     f"{outcome}; {fits:,} trials" + (f", {len(rounds)} rounds" if rounds is not None else ""),
                     f"reference {[outcome, fits]} / candidate {other[1:] if other else None}; rounds equal: {same_rounds}")
    expected_errors = [d for d in ref["drivers"] if d[1] != "finished" and not d[1].startswith("stopped")]
    report.check("every simulated driver of the reference ended normally (finished, or nothing left to run)", not expected_errors,
                 f"{len(ref['drivers'])} drivers", str(expected_errors)[:400])
    report.compare_maps("simulation: same trials requested (ids, specs, tags, resources, queued markers)", ref["state"]["trials"],
                        cand["state"]["trials"], "trials")
    report.check("simulation: same queue entry names over the whole run (priority, class, id)",
                 ref["queue_names_seen"] == cand["queue_names_seen"], f"{len(ref['queue_names_seen']):,} entries",
                 first_difference(ref["queue_names_seen"], cand["queue_names_seen"]) or "")
    report.compare_maps("simulation: same files under studies/ (trial lists, decisions, starts, points, optimum, logs; times taken out)",
                        ref["state"]["studies"], cand["state"]["studies"], "files")
    report.check("simulation: same other files in the run directory (milestones, queue left over)",
                 ref["state"]["other"] == cand["state"]["other"] and ref["state"]["queue"] == cand["state"]["queue"],
                 f"{len(ref['state']['other'])} entries", first_difference(ref["state"]["other"], cand["state"]["other"]) or "queue")
    report.check("summarize and status: same tables and printed text", ref["results"] == cand["results"] and ref["printed"] == cand["printed"]
                 and ref["causal_study_best"] == cand["causal_study_best"] and len(ref["results"]) > 10,
                 f"{len(ref['results'])} result files", first_difference(ref["results"], cand["results"])
                 or first_difference(ref["printed"], cand["printed"]) or f"only {len(ref['results'])} files written: {ref['printed'][-3:]}")
    decisions = sum(len(json.loads(text)) for name, text in ref["state"]["studies"].items() if name.endswith("decisions.jsonl"))
    print(f"      depth reached (reference): {decisions:,} search decisions written, {len(ref['state']['studies'])} study files, "
          f"{len(ref['state']['trials']):,} trials", flush=True)


# ----------------------------------------------------------------------------------------------- main

LAYERS = {1: ("L1 api", layer_api), 2: ("L2 specs", layer_specs), 3: ("L3 replay", layer_replay), 4: ("L4 training", layer_training),
          5: ("L5 drivers", layer_drivers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", help=f"reference tetcn.py (default: extracted from git tag {REFERENCE_TAG})")
    parser.add_argument("--ref-tag", default=REFERENCE_TAG, help=f"git tag of the reference (default {REFERENCE_TAG}; {PREVIOUS_REFERENCE_TAG} = the Dec 3-12 code)")
    parser.add_argument("--cand", default=str(REPO / "tetcn.py"), help="candidate tetcn.py (default: the one next to tests/)")
    parser.add_argument("--removed", default="", help="comma-separated top-level names the cleanup removed on purpose")
    parser.add_argument("--layers", default="1,2,3,4,5", help="layers to run, e.g. 1,2,3")
    for number in LAYERS:
        parser.add_argument(f"--skip-{number}", action="store_true", help=f"skip layer {number}")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4") or 4))
    parser.add_argument("--strict-api", action="store_true", help="fail on ANY removed or changed top-level name not in --removed")
    parser.add_argument("--model-grid", type=int, default=4000, help="random model dicts in the spec grid")
    parser.add_argument("--live-sample", type=int, default=2000, help="random specs read from the live run directory (0 = none)")
    parser.add_argument("--no-live", action="store_true", help="do not read the live run directory even if present")
    parser.add_argument("--no-data", action="store_true", help="behave as on a machine without TETCN_DATA")
    parser.add_argument("--copy-data", action="store_true", help="layer 4 on a private copy of the CC25 derived files")
    parser.add_argument("--skip-big-sampler", action="store_true", help="skip the 16.8M-window sampler check (1 GB of memory)")
    parser.add_argument("--skip-sim", action="store_true", help="layer 5 without the simulated drivers")
    parser.add_argument("--sim-full", action="store_true", help="also simulate lr_wide (34,000 fits)")
    parser.add_argument("--sim-only", default="", help="simulate only drivers whose title contains one of these comma-separated words")
    parser.add_argument("--sim-per-round", type=int, default=400, help="fits the simulated worker finishes per round of a final study")
    parser.add_argument("--rebuild-fixtures", action="store_true", help="rewrite tests/fixtures from the live run directory (read-only there)")
    parser.add_argument("--tmp", help="parent folder for the temporary directory (default: the system's)")
    parser.add_argument("--keep", action="store_true", help="keep the temporary directory")
    parser.add_argument("--child", choices=["train", "sim"], help=argparse.SUPPRESS)
    for name in ("--module", "--runs", "--out", "--cases"):
        parser.add_argument(name, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.setdefault("TETCN_DATA", DEFAULT_DATA)
    if args.child:
        return child_train(args) if args.child == "train" else child_sim(args)
    args.removed = {name.strip() for name in args.removed.split(",") if name.strip()}
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    tmp = temp_root(args.tmp)
    report = Report()
    started = time.time()
    try:
        ref_path = Path(args.ref).resolve() if args.ref else extract_reference(tmp / "reference" / "tetcn.py", args.ref_tag)
        cand_path = Path(args.cand).resolve()
        digest = {tag: hashlib.sha256(path.read_bytes()).hexdigest() for tag, path in (("reference", ref_path), ("candidate", cand_path))}
        print(f"reference {ref_path} sha256 {digest['reference'][:12]}\ncandidate {cand_path} sha256 {digest['candidate'][:12]}"
              + ("  (byte-identical to the reference)" if digest["reference"] == digest["candidate"] else ""), flush=True)
        print(f"temporary run directories under {tmp}; data {os.environ['TETCN_DATA']} (read-only); {args.threads} threads", flush=True)
        if args.rebuild_fixtures:
            rebuild_fixtures(ref_path, tmp)
            return 0
        wanted = [int(n) for n in args.layers.split(",") if n.strip() and not getattr(args, f"skip_{int(n)}")]
        timings = []
        for number in sorted(wanted):
            report.layer, function = LAYERS[number]
            began = time.time()
            try:
                function(report, args, ref_path, cand_path, tmp)
            except Exception as error:  # noqa: BLE001 - a crash of a layer is a failure of that layer
                import traceback
                traceback.print_exc()
                report.check("layer ran to the end", False, failure=f"{type(error).__name__}: {error}")
            timings.append((report.layer, time.time() - began))
        counts = {state: sum(1 for row in report.rows if row[2] == state) for state in ("PASS", "FAIL", "SKIP")}
        print("\n" + "  ".join(f"{name}: {seconds:.0f} s" for name, seconds in timings) + f"  total: {time.time() - started:.0f} s")
        print(f"checks: {counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped")
        for layer, name, _ in report.failed():
            print(f"  FAILED [{layer}] {name}")
        verdict = "EQUIVALENT" if not counts["FAIL"] else "NOT EQUIVALENT"
        print(f"RESULT: {verdict} (layers {','.join(map(str, sorted(wanted)))})")
        return 1 if counts["FAIL"] else 0
    finally:
        if args.keep:
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
