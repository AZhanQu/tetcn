"""Dec 3 (user, Dec 3 2026): read-only table of the 10M final-experiment settings: the planned set, which are active at the
current stage (T.FINAL_10M_STAGE), the start rates before and after the Dec 3 rule for hybrids, the spec and model size, the
initial queue prefix final_queue gives the first-round fits (must be 990 or 991), and the priority slurm/finish_first.py
would then assign. Contrast rows: a context-30 1M setting and its with-XGBoost arm.

Run: .venv/bin/python slurm/bench/dryrun_10m.py <folder holding tetcn.py>

Nothing is written by this process. final_queue would queue through T.ensure and T.write_json; both are replaced by recorders,
and an audit hook records every file opened for writing or renamed or removed by this process; the list must be empty.
The start rates replicate final_study's rule for a setting that is not yet started (grid_starts.jsonl, then trials.jsonl,
then final_start snapped to the 0.01 x 3^n grid); finished points come from decisions.jsonl instead of a replay. The "old"
start is final_hybrid_start, the rule before Dec 3 (the same as the new start for base models). Fits per first round: 3 points
x 15 fits. The GPU memory estimate is _fit_need_gb of parts/p8_trials.py."""
import importlib.util
import os
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOLDER = Path(sys.argv[1])
sys.path.insert(0, str(FOLDER))
import tetcn as T  # The module under test (a private build, or the live one).

spec_file = importlib.util.spec_from_file_location("finish_first", REPO / "slurm" / "finish_first.py")
F = importlib.util.module_from_spec(spec_file)
spec_file.loader.exec_module(F)  # Importing it starts no loop; it uses the tetcn module imported above.
assert F.T is T

RECORDED = []
WRITES = []


def record_ensure(specs, study, priority=50, wait=True, poll_seconds=30):
    for spec in specs:
        RECORDED.append((spec["resources"]["device"], int(priority)))
    return [T.trial_id({**spec, "pipeline_version": T.PIPELINE_VERSION}) for spec in specs]


def refuse_write(*args, **kwargs):
    raise SystemExit("dryrun_10m.py must not write")


T.ensure, T.write_json, T.append_jsonl = record_ensure, refuse_write, refuse_write


def audit(event, args):
    if event == "open":
        path, mode, flags = args[0], args[1], args[2]
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
        if writing:
            WRITES.append(f"open {path}")
    elif event in ("os.mkdir", "os.rename", "os.replace", "os.remove", "os.unlink", "os.rmdir", "os.link", "os.symlink"):
        WRITES.append(f"{event} {args}")


sys.addaudithook(audit)  # Installed after the imports above, so only this script's own calls are seen.

SHORT = {"gdn": "GDN", "igdnte+te": "iGDNTE", "causal_igdnte+te": "iGDNcTE", "tcn": "TCN", "transformer": "TE",
         "gdntetcn+te+tcn": "GDNTETCN"}
FIRST_ROUND_FITS = 3 * len(T.FINAL_SPLITS) * len(T.FINAL_SEEDS)  # 3 points x 15 fits.


def driver_start(dataset, key, finished, grid, started):
    """The start rates final_study would use for a setting not yet started, and where they come from."""
    if key in grid:
        return T.final_grid_rates(grid[key]), "grid_starts"
    if key in started:
        return started[key], "trials"
    start = T.final_start(dataset, key, finished)
    if start is None:
        return None, "waits"
    steps = {group: round(T.final_grid_steps(rate)) for group, rate in start.items()}
    return T.final_grid_rates(steps), "rule"


def old_start(dataset, key, finished, new):
    """The start before Dec 3: hybrids from their components (final_hybrid_start), base models unchanged."""
    name = key[0]
    if name in T.FINAL_BASE:
        return new
    old = T.final_hybrid_start(dataset, name, key[1], key[2], finished)
    return old if old is not None else new


def study_view(dataset):
    directory = T.RUNS_ROOT / "studies" / f"final_{dataset}"
    view = types.SimpleNamespace(directory=directory)
    finished = {tuple(d["cell"]): d for d in T._final_decisions(dataset).values()}
    return finished, T._final_grid_starts(view), T._final_started_starts(view)


def describe(dataset, name, budget, context, finished, grid, started, label=None, arm="network"):
    key = (name, budget, context)
    active = not T.final_paused(key, dataset)
    row = {"dataset": dataset, "model": SHORT.get(name, name), "budget": budget, "context": context, "arm": arm, "label": label,
           "active": active}
    start, source = driver_start(dataset, key, finished, grid, started)
    if start is None:
        row.update(start="waits (its start is not known yet)", source=source)
        return row
    zero = (0,) * len(start)
    rates = T.final_rates(start, zero)
    # The proposal (own 1M / 3, final_10m_hybrid_start) is shown next to the start in force; it is not used while
    # T.FINAL_10M_HYBRID_OWN_START is False.
    proposed = T.final_10m_hybrid_start(dataset, name, context, finished) if name not in T.FINAL_BASE and budget == 10_000_000 else None
    row["proposed"] = proposed
    if arm == "network":
        spec = T.final_spec(dataset, name, budget, context, rates, (0, 42), "network", zero)
        band = (100, 399) if name in T.FINAL_BASE else (500, 899)
        fits = FIRST_ROUND_FITS
    else:
        spec = T.final_spec(dataset, name, budget, context, rates, (0, 42), "with_xgboost", None)
        band = (900, 999) if name not in T.FINAL_BASE else (400, 499)
        fits = len(T.FINAL_SPLITS) * len(T.FINAL_SEEDS)
    RECORDED.clear()
    T.final_queue(types.SimpleNamespace(name=f"final_{dataset}"), dataset, spec, band)
    assert len(RECORDED) == 1, RECORDED  # One queue entry per fit: the class and prefix final_queue gives it.
    device, queue_priority = RECORDED[0]
    if budget >= 10_000_000:
        assert queue_priority in (990, 991), (key, queue_priority)  # Initial prefix of every 10M entry.
    minutes = T.final_cpu_minutes(name, budget) * (1 if dataset == "cc25" else 8)  # As in finish_first.sweep.
    setting = (dataset, name, budget, context, arm)
    rank = F.priority_of(device, setting, minutes * fits)
    model = spec["model"]
    row.update(start={group: rate for group, rate in rates.items()}, source=source, length=T.FINAL_LENGTH[budget],
               epochs=spec["train"]["epochs"], epoch_samples=spec["train"]["epoch_samples"], parameters=model["_parameters"],
               width=model.get("te_width") or model.get("tcn_width"), repeats=model.get("repeats", 1),
               device=device, queue_priority=queue_priority, sweep_priority=rank if active else "moved aside",
               need_gb=round(T._fit_need_gb(spec), 2),
               minutes_per_fit=minutes, fits=fits)
    return row


def fmt_rates(rates):
    return ", ".join(f"{g} {r:.4g}" for g, r in sorted(rates.items()))


def main():
    print("Stage", T.FINAL_10M_STAGE, "active 10M settings (T.FINAL_10M_SETTINGS):",
          sorted((d, SHORT.get(n, n), c) for d, n, _, c in T.FINAL_10M_SETTINGS))
    finished_all = {}
    for dataset in T.FINAL_DATASETS:
        finished, grid, started = study_view(dataset)
        finished_all[dataset] = (finished, grid, started)
        cells = [(name, 10_000_000, context) for name in T.FINAL_MODELS for context in T.FINAL_CONTEXTS]
        active = [key for key in cells if not T.final_paused(key, dataset)]
        print(f"{dataset}: {len(active)} active 10M settings: "
              + (", ".join(f"{SHORT.get(n, n)} context {c}" for n, _, c in active) if active else "none")
              + f"; {len(cells) - len(active)} of {len(cells)} 10M settings paused")
    total = sum(1 for d in T.FINAL_DATASETS for n in T.FINAL_MODELS for b in T.FINAL_BUDGETS for c in T.FINAL_CONTEXTS
                if not T.final_paused((n, b, c), d))
    print(f"active settings in total (10K/100K/1M/10M over the three datasets, FINAL_MODELS only): {total}")
    print()
    rows = []
    for dataset, name, budget, context in sorted(T.FINAL_10M_PLANNED, key=lambda k: (k[0], k[1], k[3])):
        finished, grid, started = finished_all[dataset]
        rows.append(describe(dataset, name, budget, context, finished, grid, started))
    contrast_1m = describe("tls_year22", "gdn", 1_000_000, 30, *finished_all["tls_year22"], label="1M context 30 (contrast)")
    contrast_x = describe("tls_year22", "gdn", 1_000_000, 30, *finished_all["tls_year22"], label="1M context 30 with-XGBoost",
                          arm="with_xgboost")
    rows.extend([contrast_1m, contrast_x])
    print("Planned 10M settings and contrast rows. old start = before Dec 3 (hybrids from their components); new = the start now.")
    print("initial = the file prefix final_queue gives the entry (must be 990/991); sweep = finish_first.priority_of (or moved aside).")
    header = (f"{'dataset':<11}{'model':<26}{'ctx':>4}{'arm':>13}{'active':>8}  {'in force (components)':<38}{'proposed (own 1M/3)':<38}"
              f"{'source':<12}{'params':>11}{'width':>6}{'rep':>5}{'need GB':>9}{'class':>8}{'initial':>8}{'sweep':>12}")
    print(header)
    for row in rows:
        if isinstance(row.get("start"), str):
            print(f"{row['dataset']:<11}{row['model']:<26}{row['context']:>4}{row['arm']:>13}{'-':>8}  {row['start']}")
            continue
        label = row["model"] + (f" [{row['label']}]" if row["label"] else "")
        proposed = fmt_rates(row["proposed"]) if row.get("proposed") else "n/a"
        print(f"{row['dataset']:<11}{label:<26}{row['context']:>4}{row['arm']:>13}{('yes' if row['active'] else 'no'):>8}  "
              f"{fmt_rates(row['start']):<38}{proposed:<38}{row['source']:<12}"
              f"{row['parameters']:>11,}{row['width']:>6}{row['repeats']:>5}{row['need_gb']:>9}{row['device']:>8}"
              f"{row['queue_priority']:>8}{str(row['sweep_priority']):>12}")
    print()
    print("Per-fit CPU minutes used for ranking (x8 on TLS/QUIC), fits per first round:")
    for row in sorted((r for r in rows if isinstance(r.get("start"), dict) and r["active"]), key=lambda r: r["sweep_priority"]):
        print(f"  {row['sweep_priority']}  {row['dataset']} {row['model']} {row['budget']:,} context {row['context']} {row['arm']}: "
              f"{row['minutes_per_fit']:,} CPU-min per fit x {row['fits']} fits, class {row['device']}")
    print()
    print(f"writes by this process (audit hook; must be 0): {len(WRITES)} {WRITES[:5]}")
    assert not WRITES, WRITES


if __name__ == "__main__":
    main()
