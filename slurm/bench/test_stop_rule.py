"""Checks of the Dec 18 stop rule for 10M learning-rate points (stop after the probe of 5 fits): the probe, the limit and verdict,
stopped points never being best, decisions unchanged when a stopped point's full mean would also be below the limit, oom and
failed fits, and the idempotent move of queue entries aside; then final_study itself on fixtures (a stopped point's stragglers,
the set-aside on a re-run, the decision line, the short-point requeue). Everything runs in a temporary runs root, never the live one;
the root is removed when every check passes.
Run: .venv/bin/python slurm/bench/test_stop_rule.py [module_folder]
module_folder: the folder holding the tetcn.py to test (default: the repository's)."""
import json
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULE_FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
RUNS = Path(tempfile.mkdtemp(prefix="stop_rule_runs_"))
os.environ["TETCN_RUNS"] = str(RUNS)  # Must be set before tetcn is imported: RUNS_ROOT is read at import.
sys.dont_write_bytecode = True
sys.path.insert(0, str(MODULE_FOLDER))
import tetcn as T  # noqa: E402

assert T.RUNS_ROOT == RUNS, T.RUNS_ROOT
assert T.FINAL_STOP_BUDGETS == {10_000_000} and T.FINAL_STOP_FITS == len(T.FINAL_SPLITS) == 5


def make_fit(identifier, split, seed, f1=None, status="ok", finished=True, claimed=False, queued=False, mtime=None):
    """A fit on disk: spec.json with tags (as enqueue writes it), result.json when finished, claim and queue entry as asked."""
    directory = T.trial_dir(identifier)
    directory.mkdir(parents=True, exist_ok=True)
    tags = {"stage": "final", "arm": "network", "variant": "gdn", "budget": 10_000_000, "context": 15, "seed": seed,
            "split": split, "lr_exponents": [0], "design": "random_windows"}
    (directory / "spec.json").write_text(json.dumps({"tags": tags, "id": identifier}), encoding="utf-8")
    if finished:
        metrics = {"capture_balanced_macro_f1": f1} if f1 is not None else {}
        (directory / "result.json").write_text(json.dumps({"status": status, "result": {"evaluations": {"val": {"metrics": metrics}}}}),
                                              encoding="utf-8")
    if claimed:
        claim = T.RUNS_ROOT / "claims" / identifier
        claim.parent.mkdir(parents=True, exist_ok=True)
        claim.write_text("", encoding="utf-8")
        if mtime is not None:
            os.utime(claim, (mtime, mtime))
    if queued:
        queue = T.RUNS_ROOT / "queue"
        queue.mkdir(parents=True, exist_ok=True)
        (queue / f"990_gpu_{identifier}.json").write_text("{}", encoding="utf-8")
    return identifier


def fits_of_point(prefix, values, seeds=(42, 43, 44), status_of=None):
    """15 fits of one point: values[(split, seed)] gives the F1 (None for a failed fit). Returns (split, seed, identifier) tuples."""
    fits = []
    for split in T.FINAL_SPLITS:
        for seed in seeds:
            identifier = f"{prefix}{split}{seed:03d}"
            fits.append((split, seed, make_fit(identifier, split, seed, f1=values[(split, seed)], status=(status_of or {}).get((split, seed), "ok"))))
    return fits


def constant_point(prefix, value, spread=0.0, seed_offsets=None):
    """A complete point whose 15 fits have a population SD of about spread around value (deterministic)."""
    values = {}
    for index, (split, seed) in enumerate(T.FINAL_RUNS):
        sign = 1 if index % 2 == 0 else -1
        values[(split, seed)] = value + sign * spread
    return fits_of_point(prefix, values)


def score_of(fits):
    """point_outcome's (score, spread) for a complete point (no oom)."""
    unrun, score, spread = T.point_outcome([i for _, _, i in fits], 10_000_000)
    assert not unrun
    return score, spread


def test_probe():
    values = {(s, seed): 0.90 for s in T.FINAL_SPLITS for seed in (42, 43, 44)}
    fits = fits_of_point("probe_full_", values)
    probe = T.final_stop_probe(fits)
    assert probe is not None and [i for i, _ in probe] == [f"probe_full_{s}042" for s in T.FINAL_SPLITS], probe
    assert all(abs(v - 0.90) < 1e-12 for _, v in probe)
    # Incomplete: one seed-42 fit not finished yet (its probe is not decided, whatever the others say).
    part = [f for f in fits if not (f[0] == 2 and f[1] == 42)]
    assert T.final_stop_probe(part) is None
    unfinished = [(s, seed, make_fit(f"probe_unfin_{s}{seed:03d}", s, seed, f1=0.5, finished=(not (s == 3 and seed == 42))))
                  for s in T.FINAL_SPLITS for seed in (42, 43, 44)]
    assert T.final_stop_probe(unfinished) is None
    # oom: a probe fit that did not run makes the probe incomplete; an oom fit of another seed does not.
    oom_probe = fits_of_point("probe_oom_", values, status_of={(1, 42): "oom"})
    assert T.final_stop_probe(oom_probe) is None
    oom_other = fits_of_point("probe_oomother_", values, status_of={(1, 43): "oom"})
    assert T.final_stop_probe(oom_other) is not None
    # A failed probe fit counts -1, as point_outcome counts it.
    failed = fits_of_point("probe_failed_", {**values, (4, 42): None}, status_of={(4, 42): "failed"})
    probe = T.final_stop_probe(failed)
    assert probe is not None and dict(probe)["probe_failed_4042"] == -1.0
    # Finish order does not matter: reversed file times give the same probe.
    later = fits_of_point("probe_order_", values)
    for index, (_, _, identifier) in enumerate(later):
        os.utime(T.trial_dir(identifier) / "result.json", (1_000_000 - index, 1_000_000 - index))
    assert T.final_stop_probe(later) == T.final_stop_probe(list(reversed(later)))


def test_limit_and_verdict():
    scores = {(0,): 0.90, (1,): 0.92, (-1,): 0.80}
    spreads = {(0,): 0.002, (1,): 0.002, (-1,): 0.001}
    limit, reference = T.final_stop_threshold(scores, spreads, set())
    assert reference == (-1,) and abs(limit - (0.80 - 5 * 0.001)) < 1e-12, (limit, reference)
    scores2 = {(0,): 0.90, (1,): 0.92}
    spreads2 = {(0,): 0.002, (1,): 0.002}
    limit2, reference2 = T.final_stop_threshold(scores2, spreads2, set())
    assert reference2 == (0,) and abs(limit2 - 0.89) < 1e-12, (limit2, reference2)
    # A stopped point is never part of the limit.
    limit, reference = T.final_stop_threshold({(0,): 0.90, (1,): 0.10}, {(0,): 0.002, (1,): 0.0}, {(1,)})
    assert reference == (0,) and abs(limit - 0.89) < 1e-12, (limit, reference)
    # No complete point: no limit, no stop.
    assert T.final_stop_threshold({}, {}, set()) == (None, None)
    stop, mean, sd = T.final_stop_verdict([0.8899] * 5, 0.8900)
    assert stop and abs(mean - 0.8899) < 1e-12 and sd == 0.0
    assert not T.final_stop_verdict([0.8900] * 5, 0.8900)[0]  # Strictly below stops; equal keeps.
    assert not T.final_stop_verdict([0.8901] * 5, 0.8900)[0]
    assert not T.final_stop_verdict([0.1] * 5, None)[0]  # No limit: never a stop.


def test_stopped_point_never_best():
    scores = {(0,): 0.90, (1,): 0.92, (-1,): 0.50}  # (-1,) is stopped: its probe mean stands in for its 15 fits.
    assert max(scores, key=scores.get) == (1,)
    assert max(scores, key=scores.get) != (-1,)
    # The search takes the better side of the centre; a stopped side is never moved to, and its value never stands as the top.
    move = T.final_cycle_step(scores, [0])
    assert move == ("want", [(2,)]) or move[0] == "want" and (-1,) not in move[1]
    scores[(2,)] = 0.80  # The other side of (1,) is run: no side beats (1,), so the search ends there.
    assert T.final_cycle_step(scores, [0]) == ("done", (1,))
    # Any complete point below the best: the stopped point is never the answer whatever the walk.
    for stopped_value in (0.10, 0.50, 0.88):
        scores[(-1,)] = stopped_value
        assert T.final_cycle_step(scores, [0]) == ("done", (1,))


def test_decision_unchanged_when_full_mean_also_below():
    """Property: a stopped point whose full 15-fit mean is also below the limit gives the same search decision as its probe
    mean. Every complete point scores at least its limit plus 5 SD, so no comparison the search makes can see the difference."""
    rng = random.Random(7)
    for _ in range(400):
        grid = [(e,) for e in range(-2, 3)]
        scores = {p: rng.uniform(0.85, 0.95) for p in grid}
        spreads = {p: rng.uniform(0.0005, 0.003) for p in grid}
        zero = (0,)
        scores[zero] = max(scores.values())  # The centre is a complete point at the top of the search.
        stopped_point = rng.choice([p for p in grid if p != zero])
        others = {p: s for p, s in scores.items() if p != stopped_point}
        limit, _ = T.final_stop_threshold(others, {p: spreads[p] for p in others}, set())
        full_mean = limit - rng.uniform(1e-6, 0.01)  # Below the limit: the full mean would also stop it.
        probe_mean = full_mean - rng.uniform(0.0, 0.01)
        with_probe = dict(scores)
        with_probe[stopped_point] = probe_mean
        with_full = dict(scores)
        with_full[stopped_point] = full_mean
        assert T.final_cycle_step(with_probe, [0]) == T.final_cycle_step(with_full, [0]), (stopped_point, probe_mean)


def test_queue_move_idempotent():
    queue = T.RUNS_ROOT / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    open_fit = make_fit("moveopen00000000000000001", 0, 42, finished=False, queued=True)
    done_fit = make_fit("movedone00000000000000002", 1, 42, f1=0.9, queued=True)
    fresh = make_fit("movefresh0000000000000003", 2, 42, finished=False, queued=True, claimed=True, mtime=time.time())
    stale = make_fit("movestale0000000000000004", 3, 42, finished=False, queued=True, claimed=True, mtime=time.time() - 7200)
    before = sorted(p.name for p in queue.iterdir())
    moved = T.final_stop_set_aside([open_fit, done_fit, fresh, stale])
    assert sorted(moved) == sorted([f"990_gpu_{open_fit}.json", f"990_gpu_{stale}.json"]), moved
    left = sorted(p.name for p in queue.iterdir())
    assert left == sorted(n for n in before if open_fit not in n and stale not in n), left
    folder = T.RUNS_ROOT / T.FINAL_STOP_FOLDER
    assert sorted(p.name for p in folder.iterdir()) == sorted(moved)  # Moved, not deleted.
    again = T.final_stop_set_aside([open_fit, done_fit, fresh, stale])
    assert again == [] and sorted(p.name for p in folder.iterdir()) == sorted(moved)
    assert sorted(p.name for p in queue.iterdir()) == left
    assert (T.trial_dir(open_fit) / "queued").exists() is False  # Nothing wrote the trial's marker either.


def test_remote_and_journaled_fits_not_moved():
    """Fits that run on another cluster (a remote queue entry) or have a coord journal are never moved aside."""
    queue = T.RUNS_ROOT / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    remote = make_fit("moveremote0000000000006", 0, 42, finished=False)
    (queue / f"990_remote_{remote}.json").write_text("{}", encoding="utf-8")
    journaled = make_fit("movejournal000000000007", 1, 42, finished=False, queued=True)
    (T.RUNS_ROOT / "coord" / "journal").mkdir(parents=True, exist_ok=True)
    (T.RUNS_ROOT / "coord" / "journal" / f"{journaled}.json").write_text("{}", encoding="utf-8")
    moved = T.final_stop_set_aside([remote, journaled])
    assert moved == [], moved
    assert (queue / f"990_remote_{remote}.json").exists() and (queue / f"990_gpu_{journaled}.json").exists()


def test_stopped_points_record_roundtrip():
    class Study:
        directory = T.RUNS_ROOT / "studies" / "final_test"
    Study.directory.mkdir(parents=True, exist_ok=True)
    record = {"cell": ["gdn", 10_000_000, 15], "exponents": [-1], "probe_mean": 0.5, "probe_sd": 0.01}
    T.append_jsonl(Study.directory / "stopped_points.jsonl", record)
    stopped = T._final_stopped_points(Study)
    assert stopped == {(("gdn", 10_000_000, 15), (-1,)): record}, stopped


class _Study:
    """The part of Study that final_stop_pass uses: a directory and a log that is kept in a list."""

    def __init__(self, name):
        self.directory = T.RUNS_ROOT / "studies" / name
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lines = []

    def log(self, message):
        self.lines.append(message)


def point_on_disk(prefix, values, finished_runs=None, queued=True, claimed=()):
    """A 10M point of GDN at context 15 on disk: values[(split, seed)] is its F1; a fit whose run is not in finished_runs has no
    result (it has a queue entry when queued, and a fresh claim when its run is in claimed). Returns (split, seed, id) tuples."""
    fits = []
    for split, seed in T.FINAL_RUNS:
        identifier = f"{prefix}{split}{seed:03d}"
        done = finished_runs is None or (split, seed) in finished_runs
        fits.append((split, seed, make_fit(identifier, split, seed, f1=values[(split, seed)], finished=done, queued=(queued and not done),
                                           claimed=((split, seed) in claimed and not done), mtime=time.time() if (split, seed) in claimed else None)))
    return fits


def test_stop_pass():
    study = _Study("final_stoptest")
    key, start = ("gdn", 10_000_000, 15), {"all": 0.01}
    reference_fits = point_on_disk("refzero", {run: 0.90 + (0.001 if i % 2 else -0.001) for i, run in enumerate(T.FINAL_RUNS)})
    scores, spreads = {}, {}
    scores[(0,)], spreads[(0,)] = score_of(reference_fits)
    probe_runs = {(s, 42) for s in T.FINAL_SPLITS}
    stopped_values = {run: 0.85 for run in T.FINAL_RUNS}
    points = {(0,): [i for _, _, i in reference_fits], (1,): [i for _, _, i in point_on_disk("stopA", stopped_values, probe_runs)]}
    stopped = T._final_stopped_points(study)
    set_aside_done = set()
    T.final_stop_pass(study, key, start, {e: list(ids) for e, ids in points.items()}, scores, spreads, stopped, set_aside_done)
    records = [json.loads(line) for line in (study.directory / "stopped_points.jsonl").read_text().splitlines()]
    assert len(records) == 1 and records[0]["exponents"] == [1] and records[0]["rule"] == "stop_5sd_seed42", records
    assert abs(records[0]["probe_mean"] - 0.85) < 1e-12 and records[0]["limit"] < 0.90 - 5 * spreads[(0,)] + 1e-9
    assert records[0]["probe_ids"] == [f"stopA{s}042" for s in T.FINAL_SPLITS] and records[0]["reference"] == [0]
    assert scores[(1,)] == records[0]["probe_mean"] and any("STOPPED" in line for line in study.lines), study.lines
    # Its ten unfinished fits left the queue (moved, not deleted); its probe fits are finished, so none of those moved.
    folder = T.RUNS_ROOT / T.FINAL_STOP_FOLDER
    moved_names = [p.name for p in folder.iterdir() if "stopA" in p.name]
    assert len(moved_names) == 10 and not any("stopA" in p.name for p in (T.RUNS_ROOT / "queue").iterdir()), moved_names
    # A second pass from the file scores the stopped point as recorded and writes nothing more.
    stopped_again = T._final_stopped_points(study)
    scores2, spreads2 = {(0,): scores[(0,)]}, {(0,): spreads[(0,)]}
    T.final_stop_pass(study, key, start, {e: list(ids) for e, ids in points.items()}, scores2, spreads2, stopped_again, set())
    assert list(stopped_again) == [(key, (1,))], stopped_again  # The record is read back, as the driver reads it at each start.
    assert len((study.directory / "stopped_points.jsonl").read_text().splitlines()) == 1
    assert len([p.name for p in folder.iterdir() if "stopA" in p.name]) == 10
    # Probe incomplete (one seed-42 fit not finished): no stop.
    incomplete_runs = probe_runs - {(2, 42)}
    points2 = [i for _, _, i in point_on_disk("stopB", stopped_values, incomplete_runs)]
    scores3, spreads3 = {(0,): scores[(0,)]}, {(0,): spreads[(0,)]}
    T.final_stop_pass(study, key, start, {(2,): points2}, scores3, spreads3, T._final_stopped_points(study), set())
    assert (2,) not in scores3 and len((study.directory / "stopped_points.jsonl").read_text().splitlines()) == 1
    # Every fit finished or freshly claimed (nothing would be saved): the point is left to complete.
    all_but_claim = {run: 0.85 for run in T.FINAL_RUNS}
    fits = point_on_disk("stopC", all_but_claim, finished_runs=set(T.FINAL_RUNS) - {(4, 44)}, claimed=((4, 44),))
    scores4, spreads4 = {(0,): scores[(0,)]}, {(0,): spreads[(0,)]}
    T.final_stop_pass(study, key, start, {(3,): [i for _, _, i in fits]}, scores4, spreads4, T._final_stopped_points(study), set())
    assert (3,) not in scores4 and len((study.directory / "stopped_points.jsonl").read_text().splitlines()) == 1
    # oom among the probe (the point is still running: its other 10 fits are open): no decision while the oom stands.
    oom_study = _Study("final_stoptest_oom")
    oom = point_on_disk("stopD", {run: 0.85 for run in T.FINAL_RUNS}, finished_runs=probe_runs, queued=True)
    oom = [(s, sd, (make_fit(i, s, sd, f1=None, status="oom") if (s, sd) == (1, 42) else i)) for s, sd, i in oom]
    oom_ids = [i for _, _, i in oom]
    scores5, spreads5 = {(0,): scores[(0,)]}, {(0,): spreads[(0,)]}
    T.final_stop_pass(oom_study, key, start, {(-1,): oom_ids}, scores5, spreads5, {}, set())
    assert (-1,) not in scores5 and not (oom_study.directory / "stopped_points.jsonl").exists()
    assert sum(1 for p in (T.RUNS_ROOT / "queue").iterdir() if "stopD" in p.name) == 10  # Nothing stopped, nothing moved.
    # The oom fit is rewritten as ok (0.85): the probe is now complete and the stop fires. The cache is cleared as a rewrite in
    # the same clock tick could keep the old mtime (the cache key is result.json's st_mtime_ns).
    oom = [(s, sd, (make_fit(i, s, sd, f1=0.85) if (s, sd) == (1, 42) else i)) for s, sd, i in oom]
    T._FINAL_FIT_CACHE.clear()
    scores6, spreads6 = {(0,): scores[(0,)]}, {(0,): spreads[(0,)]}
    T.final_stop_pass(oom_study, key, start, {(-1,): [i for _, _, i in oom]}, scores6, spreads6, {}, set())
    assert (-1,) in scores6 and len((oom_study.directory / "stopped_points.jsonl").read_text().splitlines()) == 1
    assert len([p for p in (T.RUNS_ROOT / T.FINAL_STOP_FOLDER).iterdir() if "stopD" in p.name]) == 10
    T._FINAL_FIT_CACHE.clear()
    # No complete point yet: nothing is stopped.
    scores6 = {}
    T.final_stop_pass(study, key, start, {(-2,): [i for _, _, i in point_on_disk("stopE", stopped_values, probe_runs)]}, scores6, {}, {}, set())
    assert scores6 == {} and len((study.directory / "stopped_points.jsonl").read_text().splitlines()) == 1


# final_study itself, driven by fixtures in the temporary runs root. The queue and the worker are faked: final_queue writes a
# fit's spec as enqueue does, a fit whose result or queue entry is already there is not queued again, a fit in FX["auto"] finishes
# when it is queued (its F1 from FX["f1"]), and any other fit gets a queue entry until release() finishes it.
FX = {"f1": {}, "auto": set(), "ids": {}, "calls": [], "created": []}
ZERO, MINUS, PLUS = (0,), (-1,), (1,)
GDN_CELL = ("gdn", 10_000_000, 15)
HYBRID = "igdnte+te"
HYBRID_CELL = (HYBRID, 10_000, 15)


class StopLoop(Exception):
    """Raised by the fake sleep once the script of a driver run is spent (the real loop sleeps after each pass)."""


def queued_entries(identifier):
    return list((T.RUNS_ROOT / "queue").glob(f"*_{identifier}.json")) if (T.RUNS_ROOT / "queue").exists() else []


def finish(identifier, f1):
    directory = T.trial_dir(identifier)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "result.json").write_text(json.dumps({"status": "ok", "result": {"evaluations": {"val": {"metrics": {
        "capture_balanced_macro_f1": f1}}}}}), encoding="utf-8")
    for entry in queued_entries(identifier):
        entry.unlink()


def release(exponents, runs, f1):
    """The fits (split, seed) of a point finish now with F1 f1 (a straggler that completes after its point was stopped)."""
    for split, seed in runs:
        finish(FX["ids"][(exponents, split, seed)], f1)


def fake_final_queue(study, dataset, spec, band):
    tags = spec["tags"]
    exponents = tuple(tags.get("lr_exponents", ()))
    key = (exponents, tags["split"], tags["seed"])
    identifier = T.trial_id({**spec, "pipeline_version": T.PIPELINE_VERSION})
    directory = T.trial_dir(identifier)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    FX["ids"][key] = identifier
    FX["calls"].append({"key": key, "rates": spec["train"]["learning_rates"], "band": band})
    if (directory / "result.json").exists() or queued_entries(identifier):
        return identifier  # Enqueue does not queue a fit twice.
    if key in FX["auto"]:
        finish(identifier, FX["f1"][key])
        return identifier
    (T.RUNS_ROOT / "queue").mkdir(parents=True, exist_ok=True)
    (T.RUNS_ROOT / "queue" / f"{band[0]}_gpu_{identifier}.json").write_text("{}", encoding="utf-8")
    FX["created"].append(identifier)
    return identifier


def run_driver(dataset, models, budgets, script=()):
    """final_study(dataset) over the given settings. script: callables run after each pass (in place of the sleep).
    Returns "finished" when the study completes, "script spent" when the script ran out first."""
    pending = list(script)

    def fake_sleep(seconds):
        if not pending:
            raise StopLoop()
        pending.pop(0)()

    names = ("final_queue", "SplitData", "FINAL_MODELS", "FINAL_BUDGETS", "FINAL_CONTEXTS", "FINAL_STEM_SETTINGS")
    saved = {name: getattr(T, name) for name in names}
    saved_sleep = time.sleep
    T.final_queue, T.SplitData = fake_final_queue, (lambda *args, **kwargs: None)
    T.FINAL_MODELS, T.FINAL_BUDGETS, T.FINAL_CONTEXTS, T.FINAL_STEM_SETTINGS = list(models), list(budgets), (15,), set()
    time.sleep = fake_sleep
    try:
        T.final_study(dataset)
        return "finished"
    except StopLoop:
        return "script spent"
    finally:
        for name, value in saved.items():
            setattr(T, name, value)
        time.sleep = saved_sleep


def reset_study(dataset):
    for path in (T.RUNS_ROOT / "studies" / f"final_{dataset}", T.RUNS_ROOT / "queue", T.RUNS_ROOT / T.FINAL_STOP_FOLDER):
        shutil.rmtree(path, ignore_errors=True)
    T._FINAL_FIT_CACHE.clear()
    FX["calls"].clear()
    FX["created"].clear()


def study_dir(dataset):
    return T.RUNS_ROOT / "studies" / f"final_{dataset}"


def test_final_study_stop_pass():
    """A 10M gdn setting: the point at +1 has its five seed-42 probe fits at 0.85 (its other ten fits stay queued) against a
    reference point at 0.90 and one at 0.89. The point is stopped in the second pass and its ten queued fits are set aside."""
    dataset = "tls_year22"
    reset_study(dataset)
    FX["f1"], FX["auto"] = {}, set()
    for i, (split, seed) in enumerate(T.FINAL_RUNS):
        FX["f1"][(ZERO, split, seed)] = 0.90 + (0.001 if i % 2 else -0.001)
        FX["f1"][(MINUS, split, seed)] = 0.89 + (0.001 if i % 2 else -0.001)
        FX["f1"][(PLUS, split, seed)] = 0.85
        FX["auto"] |= {(ZERO, split, seed), (MINUS, split, seed)}
        if seed == T.FINAL_STOP_SEED:
            FX["auto"].add((PLUS, split, seed))
    (study_dir(dataset)).mkdir(parents=True, exist_ok=True)
    grid = {"all": round(T.final_grid_steps(0.01))}
    assert T.final_on_grid(T.final_grid_rates(grid)["all"]), grid
    T.append_jsonl(study_dir(dataset) / "grid_starts.jsonl", {"cell": list(GDN_CELL), "steps": grid, "source": "test"})
    assert run_driver(dataset, ["gdn"], [10_000_000], script=[lambda: None]) == "finished"
    records = T.read_jsonl(study_dir(dataset) / "stopped_points.jsonl")
    assert len(records) == 1 and records[0]["exponents"] == [1] and abs(records[0]["probe_mean"] - 0.85) < 1e-9, records
    assert records[0]["probe_ids"] == [FX["ids"][(PLUS, s, T.FINAL_STOP_SEED)] for s in T.FINAL_SPLITS], records[0]
    stragglers = [FX["ids"][(PLUS, s, seed)] for s, seed in T.FINAL_RUNS if seed != T.FINAL_STOP_SEED]
    moved = [p.name for p in (T.RUNS_ROOT / T.FINAL_STOP_FOLDER).iterdir()]
    assert len(moved) == 10 and all(any(i in name for name in moved) for i in stragglers), moved
    assert not any(i in p.name for p in (T.RUNS_ROOT / "queue").iterdir() for i in stragglers)
    decisions = T.read_jsonl(study_dir(dataset) / "decisions.jsonl")
    assert len(decisions) == 1 and decisions[0]["best"] == [0] and decisions[0]["stopped_points"] == [[1]], decisions
    assert abs(decisions[0]["val_f1"] - 0.90) < 0.002, decisions[0]
    assert any("STOPPED" in line for line in (study_dir(dataset) / "driver.log").read_text().splitlines())
    # Re-run from disk (a restart, with the stragglers now finished at 0.95 and one queue entry back for an open straggler):
    # the stopped point still scores its probe mean, so the decision is the same; the open entry is set aside; nothing is queued.
    T._FINAL_FIT_CACHE.clear()
    FX["calls"].clear()
    FX["created"].clear()
    back = FX["ids"][(PLUS, 0, 43)]
    (T.RUNS_ROOT / "queue").mkdir(parents=True, exist_ok=True)
    (T.RUNS_ROOT / "queue" / f"100_gpu_{back}.json").write_text("{}", encoding="utf-8")
    release(PLUS, [run for run in T.FINAL_RUNS if run[1] != T.FINAL_STOP_SEED and run != (0, 43)], 0.95)
    assert run_driver(dataset, ["gdn"], [10_000_000], script=[lambda: None]) == "finished"
    assert T.read_jsonl(study_dir(dataset) / "stopped_points.jsonl") == records, "a re-run must not write a second stop record"
    decisions = T.read_jsonl(study_dir(dataset) / "decisions.jsonl")
    assert len(decisions) == 2 and all(
        decisions[1][k] == decisions[0][k] for k in ("best", "rates", "val_f1", "stopped_points")), decisions
    assert FX["created"] == [], "a stopped point's fits are not queued again"
    assert any(back in p.name for p in (T.RUNS_ROOT / T.FINAL_STOP_FOLDER).iterdir())
    assert not any(back in p.name for p in (T.RUNS_ROOT / "queue").iterdir())


def test_final_study_short_point():
    """A hybrid setting with a point listed with 10 of its 15 fits: the five missing fits are queued again (the same runs, in
    FINAL_RUNS order, at the rates the listed fits were queued with). A complete point is not touched. A setting with a decision on
    file keeps its list; a stopped point is not requeued."""
    groups = T.final_groups(HYBRID)
    zero = (0,) * len(groups)
    rates = {group: 0.01 for group in groups}
    short_runs = T.FINAL_RUNS[:10]
    dataset = "quic22"
    for case in ("requeue", "decided"):
        reset_study(dataset)
        study = study_dir(dataset)
        study.mkdir(parents=True, exist_ok=True)
        # The zero point (the start) is listed with 10 fits; (0, 1) with all 15. Written as enqueue writes them.
        for exponents, runs in ((zero, short_runs), (zero[:-1] + (1,), T.FINAL_RUNS)):
            for run in runs:
                spec = T.final_spec(dataset, HYBRID, 10_000, 15, T.final_rates(rates, exponents), run, "network", exponents)
                identifier = T.trial_id({**spec, "pipeline_version": T.PIPELINE_VERSION})
                T.trial_dir(identifier).mkdir(parents=True, exist_ok=True)
                (T.trial_dir(identifier) / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
                T.append_jsonl(study / "trials.jsonl", {"id": identifier, "tags": spec["tags"]})
        if case == "decided":
            T.append_jsonl(study / "decisions.jsonl", {"cell": list(HYBRID_CELL), "rule": "one_part_cycle", "best": list(zero),
                                                       "rates": rates, "val_f1": 0.5, "start": rates})
        assert run_driver(dataset, [HYBRID], [10_000], script=[]) == "script spent"
        log = (study / "driver.log").read_text().splitlines()
        short_lines = [line for line in log if "HAS 10 OF 15 FITS LISTED" in line]
        if case == "requeue":
            assert len(short_lines) == 1 and not any("HAS 15" in line for line in log), log
            requeued = [c for c in FX["calls"] if c["key"][0] == zero]
            assert [c["key"][1:] for c in requeued] == T.FINAL_RUNS[10:], requeued
            assert all(c["rates"] == T.final_rates(rates, zero) for c in requeued), requeued
            assert all(c["key"][0] == zero for c in FX["calls"]), FX["calls"]
        else:
            assert short_lines == [] and FX["calls"] == [], (log, FX["calls"])
    # A stopped point is not requeued: its record stands and nothing is queued for it.
    dataset = "quic22"
    reset_study(dataset)
    study = study_dir(dataset)
    study.mkdir(parents=True, exist_ok=True)
    spec = T.final_spec(dataset, HYBRID, 10_000, 15, T.final_rates(rates, zero), T.FINAL_RUNS[0], "network", zero)
    identifier = T.trial_id({**spec, "pipeline_version": T.PIPELINE_VERSION})
    T.trial_dir(identifier).mkdir(parents=True, exist_ok=True)
    (T.trial_dir(identifier) / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    T.append_jsonl(study / "trials.jsonl", {"id": identifier, "tags": spec["tags"]})
    T.append_jsonl(study / "stopped_points.jsonl", {"cell": list(HYBRID_CELL), "exponents": list(zero), "rates": T.final_rates(rates, zero),
                                                    "rule": T.FINAL_STOP_RULE, "probe_ids": [], "probe_mean": 0.1, "probe_sd": 0.0,
                                                    "limit": 0.5, "reference": list(zero), "reference_mean": 0.9, "reference_sd": 0.0})
    assert run_driver(dataset, [HYBRID], [10_000], script=[]) == "script spent"
    assert not [c for c in FX["calls"] if c["key"][0] == zero], FX["calls"]


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("ok", name)
    shutil.rmtree(RUNS)  # Removed only when every check passed (a failure leaves the folder for inspection).
    print("all stop-rule checks passed; temporary runs root removed")
