"""Dec 13 (user, Dec 13 2026: "Double it for 10M now": the 10M training length goes from 8 to 16, and "stage 1 restarts on the
new length; new trial ids"). The length-8 10M fits leave the final studies, so the restarted searches start from the usual rules,
and their queue entries leave the queues, so no worker starts a length-8 fit again. Trial folders are never touched.

  .venv/bin/python slurm/final_10m_length_archive.py                 dry run: prints what --apply would do; writes nothing
  .venv/bin/python slurm/final_10m_length_archive.py --apply         does it; refused while a search driver ("tetcn.py study final_")
                                                                     or slurm/finish_first.py runs under the current user, or while
                                                                     the drivers' logs or the tetcn-driver jobs show activity
  .venv/bin/python slurm/final_10m_length_archive.py --runs-root DIR  another runs folder (tests); default $TETCN_RUNS or the scratch folder

Only LENGTH-8 10M fits move. A 10M trial row moves when its trials/<id>/spec.json has the length-8 training (TLS/QUIC: epoch_samples
8192 x 8; CC25: epochs 120 x 8). A 10M row of any other length, or whose spec cannot be read, is kept and printed as "kept (length 16)"
or "kept (length unknown)". The grid_starts, decisions and extra_points rows have no trial id: a 10M row of those files moves only
when its setting (model, budget, context) has no kept 10M trial row. A rerun therefore never touches the new length-16 search.

For each studies/final_<dataset> (cc25, tls_year22, quic22):
  - every length-8 row of budget 10000000 leaves trials.jsonl and the same 10M rows leave grid_starts.jsonl, decisions.jsonl and
    extra_points.jsonl (cell[1]), and is appended to <name>.10m_len8_20261213.jsonl (no line is appended twice). Before the first
    move a full copy of each file is kept as <name>.before_10m_len16_20261213.jsonl (an existing copy is never overwritten). Each file
    is rewritten through a temporary file and os.replace. A line that does not parse is kept where it is.
  - every queue entry of those fits (the ids of the length-8 rows above, in trials.jsonl or in the archive file, so a rerun after an
    interrupted run still finds them) moves from queue/ and from every other queue_* folder to <runs>/queue_10m_len8_20261213/.
    Running fits (a claim touched within 1200 s) are included: they finish, because their workers unlink their entries with
    missing_ok, but no worker can start them again. Their ids are printed. Their results land only in their own trial folders and
    registry.jsonl.

Driver check (host-local, fails closed; see driver_blockers): ps for this user must succeed and list this process; no line of it may
name a search driver or finish_first; squeue -u <user> -n tetcn-driver must succeed and list no job; and no studies/final_*/driver.log
may have changed in the last 35 minutes (drivers log every 30 min, which also catches drivers on other hosts). Dry run prints the
blockers; --apply refuses while any exist."""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

DATASETS = ("cc25", "tls_year22", "quic22")
BUDGET = 10_000_000
LENGTH_OLD = 8                    # The length of the fits that move (FINAL_LENGTH 10M before Dec 13, 2026).
EPOCH_SAMPLES_PER_LENGTH = 8192   # TLS/QUIC: train.epoch_samples = 8192 x length (p10 final_spec).
CONTEXT_SWEEP_EPOCHS = 120        # CC25: train.epochs = 120 x length, warmup_epochs = length.
FILES = ("trials.jsonl", "grid_starts.jsonl", "decisions.jsonl", "extra_points.jsonl")
TAG, BACKUP = "10m_len8_20261213", "before_10m_len16_20261213"
ASIDE = f"queue_{TAG}"
RUNNING_SECONDS = 1200            # A claim touched within 20 minutes is a running fit (workers touch theirs every minute).
DRIVER_LOG_SECONDS = 35 * 60      # The drivers log every 30 minutes.
DRIVER_MARKERS = ("tetcn.py study final_", "finish_first.py")
SQUEUE_JOB = "tetcn-driver"


class Refused(RuntimeError):
    """--apply was asked while a driver may hold the old rows in memory, or the check itself could not run."""


def default_runs():
    return Path(os.environ.get("TETCN_RUNS", "/scratch/users/azq/tetcn_runs"))


def parse(line):
    """The row of a JSON-object line, or None (the line is then kept where it is)."""
    try:
        row = json.loads(line)
    except ValueError:
        return None
    return row if isinstance(row, dict) else None


def budget_of(row):
    """Budget of a study row: trial rows keep it in tags, decision, grid-start and extra-point rows as cell = [model, budget, context]."""
    if isinstance(row.get("tags"), dict) and "budget" in row["tags"]:
        return row["tags"]["budget"]
    cell = row.get("cell")
    return cell[1] if isinstance(cell, list) and len(cell) > 1 else None


def setting_of(row):
    """(model, budget, context) of a study row, the same key for trial rows (tags) and the other rows (cell)."""
    if isinstance(row.get("tags"), dict) and "variant" in row["tags"]:
        tags = row["tags"]
        return (tags.get("variant"), tags.get("budget"), tags.get("context"))
    cell = row.get("cell")
    return tuple(cell[:3]) if isinstance(cell, list) and len(cell) >= 3 else None


def driver_processes(listing):
    """The lines of a `ps -o args=` listing that name a search driver or finish_first."""
    return [line.strip() for line in listing.splitlines() if any(marker in line for marker in DRIVER_MARKERS)]


def driver_blockers(runs, now, run=subprocess.run, uid=None, pid=None):
    """Reasons not to apply (an empty list when there are none). Fails closed: raises Refused when ps or squeue fails, or when
    the ps listing does not contain this process. HOST-LOCAL: ps sees only the processes of this host. The squeue check and the
    driver.log age check are what catch drivers on other hosts (rice-02, rice-03, compute nodes)."""
    uid = os.getuid() if uid is None else uid
    pid = os.getpid() if pid is None else pid
    ps = run(["ps", "-u", str(uid), "-o", "pid=,args="], capture_output=True, text=True)
    if ps.returncode != 0:
        raise Refused(f"ps failed (exit {ps.returncode}): {ps.stderr.strip()}")
    blockers, own = [], False
    for line in ps.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if not parts or not parts[0].isdigit():
            continue
        if int(parts[0]) == pid:
            own = True
        elif len(parts) == 2 and any(marker in parts[1] for marker in DRIVER_MARKERS):
            blockers.append(f"process {parts[0]} on this host: {parts[1]}")
    if not own:
        raise Refused("the ps listing does not contain this process, so it cannot be trusted; refusing")
    squeue = run(["squeue", "-u", str(uid), "-h", "-n", SQUEUE_JOB], capture_output=True, text=True)
    if squeue.returncode != 0:
        raise Refused(f"squeue failed (exit {squeue.returncode}): {squeue.stderr.strip()}")
    blockers += [f"slurm job {SQUEUE_JOB}: {line.strip()}" for line in squeue.stdout.splitlines() if line.strip()]
    for path in sorted(runs.glob("studies/final_*/driver.log")):
        age = now - path.stat().st_mtime
        if age < DRIVER_LOG_SECONDS:
            blockers.append(f"{path} changed {age / 60:.0f} min ago (drivers log every 30 min; a driver may run on another host)")
    return blockers


def read_lines(path):
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def write_atomic(path, lines):
    """Writes the lines to a temporary file beside path, then renames it over path (one step)."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    os.replace(temporary, path)


def trial_folder(runs, identifier):
    return runs / "trials" / identifier[:2] / identifier


def fit_length(runs, identifier):
    """Training length of a 10M trial from its spec.json (8 for the old fits, 16 for the new), or None when it cannot be read."""
    try:
        train = json.loads((trial_folder(runs, identifier) / "spec.json").read_text(encoding="utf-8"))["train"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if "epoch_samples" in train:  # TLS and QUIC: the epochs stay at 120 and the samples per epoch grow.
        value, unit = train["epoch_samples"], EPOCH_SAMPLES_PER_LENGTH
    elif "epochs" in train:       # CC25: the number of epochs grows.
        value, unit = train["epochs"], CONTEXT_SWEEP_EPOCHS
    else:
        return None
    return value // unit if isinstance(value, int) and value % unit == 0 else None


def queue_folders(runs):
    return sorted(path for path in runs.iterdir() if path.is_dir() and (path.name == "queue" or
                  (path.name.startswith("queue_") and path.name != ASIDE)))


def plan_dataset(runs, folder, now):
    """What moves out of one studies/final_<dataset> folder. Returns a dict; nothing is written."""
    plan = {"folder": folder, "files": {}, "ids": [], "kept_notes": [], "running": [], "finished": 0}
    trial_lines = read_lines(folder / "trials.jsonl")
    kept, moved, other_settings = [], [], set()
    for line in trial_lines:
        row = parse(line)
        if row is None or budget_of(row) != BUDGET:
            kept.append(line)
            continue
        length = fit_length(runs, row.get("id"))
        if length == LENGTH_OLD:
            moved.append((line, row["id"]))
        else:
            kept.append(line)
            other_settings.add(setting_of(row))
            plan["kept_notes"].append(f"{row.get('id')}: kept (length {'unknown' if length is None else length})")
    plan["files"]["trials.jsonl"] = (kept, [line for line, _ in moved])
    plan["ids"] = [identifier for _, identifier in moved]
    for name in FILES[1:]:
        kept, moved_rows = [], []
        for line in read_lines(folder / name):
            row = parse(line)
            if row is None or budget_of(row) != BUDGET:
                kept.append(line)
            elif setting_of(row) in other_settings:
                kept.append(line)
                plan["kept_notes"].append(f"{name}: kept (length 16): setting {setting_of(row)}")
            else:
                moved_rows.append(line)
        plan["files"][name] = (kept, moved_rows)
    # The ids already archived (a rerun after an interrupted run finds their queue entries here).
    archived = []
    for line in read_lines(folder / f"trials.{TAG}.jsonl"):
        row = parse(line)
        if row is not None and budget_of(row) == BUDGET and "id" in row:
            archived.append(row["id"])
    plan["ids"] = list(dict.fromkeys(plan["ids"] + archived))
    for identifier in plan["ids"]:
        if (trial_folder(runs, identifier) / "result.json").exists():
            plan["finished"] += 1
            continue
        try:
            fresh = now - (runs / "claims" / identifier).stat().st_mtime < RUNNING_SECONDS
        except FileNotFoundError:
            fresh = False
        if fresh:
            plan["running"].append(identifier)
    return plan


def archive(runs, apply, driver_check=None, now=None, log=print):
    """Plan (apply False) or do (apply True) the move. Returns a summary dict. Raises Refused when apply and a driver may run."""
    now = time.time() if now is None else now
    log(f"host {socket.gethostname()}; runs folder {runs}; {'APPLY' if apply else 'dry run'}")
    try:
        blockers = (driver_check or (lambda: driver_blockers(runs, now)))()
    except Refused as error:
        if apply:
            raise
        blockers = [f"CHECK FAILED (apply would refuse): {error}"]
    if apply and blockers:
        raise Refused("\n  ".join(["refused: stop the drivers and finish_first, and wait for the driver logs to go quiet; found:"] + blockers))
    log("driver check: " + ("no driver activity found" if not blockers else "\n  " + "\n  ".join(blockers)))
    studies = {dataset: runs / "studies" / f"final_{dataset}" for dataset in DATASETS}
    plans = {dataset: plan_dataset(runs, folder, now) for dataset, folder in studies.items() if folder.is_dir()}
    known = {identifier for plan in plans.values() for identifier in plan["ids"]}
    entries = []  # (folder, path, identifier) of every queue entry of one of those fits.
    for folder in queue_folders(runs):
        for path in sorted(folder.glob("*.json")):
            parts = path.name.split("_", 2)
            if len(parts) == 3 and parts[2][:-5] in known:
                entries.append((folder, path, parts[2][:-5]))
    summary = {"datasets": {}, "queue": {}, "running": [], "applied": apply, "drivers": blockers, "entries": 0}
    verb = "moved" if apply else "would move"
    for dataset, plan in plans.items():
        counts = {}
        for name, (kept, moved) in plan["files"].items():
            counts[name] = (len(kept), len(moved))
            if apply and moved:
                path = plan["folder"] / name
                backup = plan["folder"] / f"{Path(name).stem}.{BACKUP}.jsonl"
                if not backup.exists():
                    shutil.copy2(path, backup)
                archive_path = plan["folder"] / f"{Path(name).stem}.{TAG}.jsonl"
                existing = read_lines(archive_path)
                seen, additions = set(existing), []
                for line in moved:
                    if line not in seen:
                        seen.add(line)
                        additions.append(line)
                write_atomic(archive_path, existing + additions)
                write_atomic(path, kept)
        summary["datasets"][dataset] = {"files": counts, "fits": len(plan["ids"]), "finished": plan["finished"],
                                        "running": len(plan["running"]), "notes": plan["kept_notes"]}
        summary["running"] += [(dataset, identifier) for identifier in plan["running"]]
        files = "; ".join(f"{name} keeps {kept}, {verb} {moved}" for name, (kept, moved) in counts.items())
        log(f"{dataset}: {files} | length-8 fits {len(plan['ids'])}: {plan['finished']} finished, {len(plan['running'])} running")
        for note in plan["kept_notes"]:
            log(f"  {dataset} {note}")
    if not plans:
        log("no studies/final_<dataset> folder found")
    if apply:
        for folder, path, identifier in entries:
            (runs / ASIDE).mkdir(exist_ok=True)
            try:
                os.rename(path, runs / ASIDE / path.name)
            except FileNotFoundError:  # A worker took it or finished it meanwhile.
                continue
            summary["entries"] += 1
            summary["queue"][folder.name] = summary["queue"].get(folder.name, 0) + 1
    else:
        summary["entries"] = len(entries)
        for folder, _, _ in entries:
            summary["queue"][folder.name] = summary["queue"].get(folder.name, 0) + 1
    log(f"queue entries {verb} to {ASIDE}: {summary['entries']}" + (f" (by folder: {summary['queue']})" if summary["queue"] else ""))
    if summary["running"]:
        log("running length-8 fits (fresh claim; their queue entries move too: they finish, but no worker can start them again):")
        for dataset, identifier in summary["running"]:
            log(f"  {dataset} {identifier}")
    if not apply:
        log("DRY RUN: nothing was written. Go-live: stop the drivers and finish_first, run --apply, then run this dry run again:"
            " it must print 'would move 0' for every file and 'queue entries would move' 0.")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="do the move (default: dry run)")
    parser.add_argument("--runs-root", type=Path, default=None, help="the runs folder (default $TETCN_RUNS or the scratch folder)")
    args = parser.parse_args(argv)
    runs = args.runs_root or default_runs()
    try:
        archive(runs, args.apply)
    except Refused as error:
        print(f"REFUSED: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
