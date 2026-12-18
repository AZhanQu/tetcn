#!/usr/bin/env python3
"""Dec 18: read-only replay of one driver pass of final_study, the go-live gate for the 10M stop rule.

Usage: .venv/bin/python slurm/bench/replay_final.py <path to a tetcn.py> [--datasets cc25,tls_year22,quic22] [--json OUT]

The module is imported from the file given (the candidate, or the live tetcn.py for a baseline). For each dataset its
final_study runs once against the live runs root, with every write replaced by a recorder: queue entries (ensure), decisions,
stopped points, grid starts, queue moves (_final_move_aside) and the study log. A file-system audit hook refuses (PermissionError)
any write under the replayed runs root and counts every write it sees. Nothing is queued, moved, appended or written. Reports, per dataset:
- decided settings against the last decision on file (cell, best, rates, val F1 and rule must match exactly);
- settings decided only by this pass (new) and settings on file that this pass does not reach (missing);
- points wanted per undecided setting, and the fits among them that have no queue entry yet;
- stops that would fire now, and queue entries that would be moved aside.
Exit status 1 when a decided setting differs, a decision is missing, or a real write was attempted."""

import argparse
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True  # Importing the candidate must not write a __pycache__ beside it.


class _EndPass(Exception):
    """Raised by the replaced time.sleep: final_study sleeps only when it has not finished, so one pass ends here."""


WRITES = []  # Real writes seen by the audit hook (must stay empty).
GUARD = {"root": None}  # The runs root being replayed (set once the candidate is loaded): a write under it is refused.
_WRITE_EVENTS = {"os.rename", "os.replace", "os.remove", "os.unlink", "os.rmdir", "shutil.rmtree", "os.truncate", "os.symlink",
                 "os.link", "os.chmod", "os.utime"}


def _under_guard(*paths):
    """True when one of the paths is the replayed runs root or inside it."""
    root = GUARD["root"]
    if root is None:
        return False
    for path in paths:
        if isinstance(path, (str, bytes, os.PathLike)):
            text = os.path.abspath(os.fsdecode(path))
            if text == root or text.startswith(root + os.sep):
                return True
    return False


def _record(entry, paths):
    """Keeps the write for the report; a write under the replayed runs root is also refused at once (PermissionError), so
    that no code path of the candidate can change the live runs root during a replay (the recorder replaces the known writes;
    this catches the rest)."""
    WRITES.append(entry)
    if _under_guard(*paths):
        raise PermissionError(f"replay_final: write refused under the live runs root: {entry}")


def _audit(event, args):
    if event == "open" and len(args) >= 3:
        path, mode, flags = args[0], args[1], args[2]
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
        if writing and isinstance(path, (str, bytes, os.PathLike)):
            _record(("open", str(path)), [path])
    elif event == "os.mkdir" and args and isinstance(args[0], (str, bytes, os.PathLike)) and not os.path.exists(args[0]):
        _record(("mkdir", str(args[0])), [args[0]])
    elif event in _WRITE_EVENTS:
        paths = [a for a in args[:2] if isinstance(a, (str, bytes, os.PathLike))]
        _record((event, " -> ".join(str(a) for a in paths)), paths)


def load_module(path):
    path = Path(path).resolve()
    name = "tetcn_replay_" + path.stem.replace(".", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def live_decisions(T, dataset):
    """The last decision on file per setting: {cell: record}."""
    path = T.RUNS_ROOT / "studies" / f"final_{dataset}" / "decisions.jsonl"
    last = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                last[tuple(record["cell"])] = record
    return last


def replay_dataset(T, dataset):
    """Runs final_study once with every write recorded instead of done. Returns the recorded pass."""
    recorded = {"decisions": [], "stops": [], "grid": [], "queued": [], "log": [], "other": [], "moves": []}
    original = {name: getattr(T, name) for name in ("append_jsonl", "ensure")}
    original_sleep, original_log, original_milestone = time.sleep, T.Study.log, T.Study.milestone
    queue_dir = T.RUNS_ROOT / "queue"

    def fake_append(path, value):
        name = Path(path).name
        bucket = {"decisions.jsonl": "decisions", "stopped_points.jsonl": "stops", "grid_starts.jsonl": "grid"}.get(name, "other")
        recorded[bucket].append(value if bucket != "other" else (str(path), value))

    def fake_ensure(specs, study, priority=50, wait=True, poll_seconds=30):
        identifiers = []
        for spec in specs:
            identifier = T.trial_id({**spec, "pipeline_version": T.PIPELINE_VERSION})  # The id enqueue would compute.
            directory = T.trial_dir(identifier)
            recorded["queued"].append({"id": identifier, "study": study, "tags": spec.get("tags", {}), "priority": priority,
                                       "result": (directory / "result.json").exists(), "queued": (directory / "queued").exists()})
            identifiers.append(identifier)
        return identifiers

    def fake_log(self, message):
        recorded["log"].append(f"[{self.name}] {message}")

    # A driver pass only sees the points it queued itself, so base settings are decided over several passes (each pass queues
    # the next round, and the results on disk score it). The driver would sleep here; the replay runs another pass while the last
    # one queued, decided or stopped something, and ends at the first pass that changed nothing (or after 200 passes).
    progress = {"last": -1, "passes": 0}

    def no_sleep(seconds):
        now = len(recorded["decisions"]) + len(recorded["queued"]) + len(recorded["stops"])
        if now == progress["last"] or progress["passes"] >= 200:
            raise _EndPass()
        progress.update(last=now, passes=progress["passes"] + 1)

    T.append_jsonl, T.ensure = fake_append, fake_ensure
    T.Study.log, T.Study.milestone = fake_log, (lambda self, title, payload: None)
    time.sleep = no_sleep
    if hasattr(T, "_final_move_aside"):
        # Every move goes through _final_move_aside (final_stop_set_aside and _final_settle call it): it is replaced by the
        # same selection, without the rename, and the lock.
        original["_final_move_aside"] = T._final_move_aside

        def would_move(identifiers):
            journal_dir = T.RUNS_ROOT / "coord" / "journal"
            journaled = {p.stem for p in journal_dir.glob("*.json")} if journal_dir.exists() else set()
            wanted = {i for i in identifiers if T._final_fit_open(i) and i not in journaled}
            names = []
            if queue_dir.exists():
                for entry in sorted(queue_dir.iterdir()):
                    if entry.name.rsplit(".", 1)[0].split("_")[-1] in wanted and entry.name.split("_", 2)[1:2] != ["remote"]:
                        names.append(entry.name)
            recorded["moves"].append(names)
            return names

        T._final_move_aside = would_move
    try:
        T.final_study(dataset)
        recorded["ended"] = "finished"
    except _EndPass:
        recorded["ended"] = "one pass"
    finally:
        for name, value in original.items():
            setattr(T, name, value)
        T.Study.log, T.Study.milestone, time.sleep = original_log, original_milestone, original_sleep
    return recorded


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("module", help="path to the tetcn.py to replay")
    parser.add_argument("--datasets", default="cc25,tls_year22,quic22")
    parser.add_argument("--json", help="also write the report here (a file outside the live runs root)")
    args = parser.parse_args()

    sys.addaudithook(_audit)
    T = load_module(args.module)
    GUARD["root"] = os.path.abspath(str(T.RUNS_ROOT))  # From here on, any write under the live runs root is refused.
    report, failed = {"module": str(Path(args.module).resolve()), "datasets": {}}, False
    for dataset in [d for d in args.datasets.split(",") if d]:
        file_decisions = live_decisions(T, dataset)
        recorded = replay_dataset(T, dataset)
        new = {tuple(r["cell"]): r for r in recorded["decisions"]}
        matched, differ, missing = [], [], []
        for cell, record in sorted(file_decisions.items()):
            if cell not in new:
                missing.append(list(cell))
                continue
            now = new[cell]
            if all(now.get(k) == record.get(k) for k in ("best", "rates", "val_f1", "rule", "start")):
                matched.append(list(cell))
            else:
                differ.append({"cell": list(cell), "file": {k: record.get(k) for k in ("best", "rates", "val_f1", "rule")},
                               "replay": {k: now.get(k) for k in ("best", "rates", "val_f1", "rule")}})
        newly = [list(cell) for cell in sorted(set(new) - set(file_decisions))]
        wanted = defaultdict(lambda: {"points": set(), "fits_without_entry": 0})
        for item in recorded["queued"]:
            tags = item["tags"]
            cell = (tags["variant"], tags["budget"], tags["context"])
            wanted[cell]["points"].add(tuple(tags.get("lr_exponents", ())))
            if not item["result"] and not item["queued"]:
                wanted[cell]["fits_without_entry"] += 1
        undecided = {cell: {"points": len(v["points"]), "fits_without_entry": v["fits_without_entry"]}
                     for cell, v in wanted.items() if cell not in new}
        summary = {"ended": recorded["ended"], "decided_on_file": len(file_decisions), "matched": len(matched),
                   "differ": differ, "missing_from_replay": missing, "newly_decided": newly,
                   "queue_calls": len(recorded["queued"]),
                   "new_queue_entries": sum(1 for q in recorded["queued"] if not q["result"] and not q["queued"]),
                   "wanted_points_by_undecided_setting": {repr(list(k)): v for k, v in sorted(undecided.items())},
                   "stops_that_would_fire_now": recorded["stops"], "moves_that_would_happen": [m for m in recorded["moves"] if m],
                   "grid_starts_added": recorded["grid"], "other_writes_recorded": recorded["other"],
                   "log_lines": len(recorded["log"]), "log": recorded["log"]}
        report["datasets"][dataset] = summary
        failed = failed or bool(differ) or bool(missing)
        print(f"== {dataset}: pass {summary['ended']}; decided on file {summary['decided_on_file']}, matched {summary['matched']}, "
              f"differ {len(differ)}, missing {len(missing)}, newly decided {len(newly)}")
        for item in differ:
            print("  DIFFERS", json.dumps(item, sort_keys=True))
        for cell in missing:
            print("  MISSING", cell)
        for cell in newly:
            print("  NEW DECISION", cell)
        print(f"  queue calls {summary['queue_calls']}, fits without a queue entry {summary['new_queue_entries']}")
        for cell, v in summary["wanted_points_by_undecided_setting"].items():
            print(f"  wanted {cell}: {v['points']} points, {v['fits_without_entry']} fits without a queue entry")
        for stop in recorded["stops"]:
            print(f"  STOP {stop['cell']} {stop['rates']} probe mean {stop['probe_mean']:.4f} limit {stop['limit']:.4f}")
        print(f"  moves that would happen: {len(summary['moves_that_would_happen'])}")
    writes = list(WRITES)  # Taken before the report file is written below (that write is not part of the pass).
    report["real_writes"] = writes
    print(f"real writes seen by the audit hook: {len(writes)}" + (f" {writes[:5]}" if writes else ""))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, sort_keys=True, default=str), encoding="utf-8")
    sys.exit(1 if failed or writes else 0)


if __name__ == "__main__":
    main()
