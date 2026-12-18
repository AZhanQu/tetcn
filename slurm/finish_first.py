"""Finish-first queue order (user, Nov 20, 12:10 PM PST: "Let's just prioritize finishing settings as fast as
possible"). Every 10 minutes, each queued final-experiment fit gets a priority from the work its setting (dataset,
model, budget, context, arm) still has queued or running: estimated CPU minutes per fit (final_cpu_minutes, x8 on
TLS/QUIC) summed over the setting's unfinished fits, running ones at half. Less remaining work runs first; context 15
stays ahead of context 30 (user, 10:10 AM PST): priority = 40 * log10(1 + minutes), capped at 499, plus 500 at
context 30. Entries keep their queue class; only the priority prefix of the file name changes.
Device tiers (user, Nov 22: "evaluate speed up times between GPU and CPU and optimize so we can finish all fits as soon
as possible"): within each context, GPU workers take the 1M-and-larger fits first and CPU workers the 10K and 100K
fits first; each device reaches the other's fits only when its own are gone. Measured Nov 22: a GPU is the only
device that can run the 1M GDN hybrids inside a 48-hour job, and those are 80% of the GPU work left, while the CPU
jobs can finish every 10K/100K fit on their own in about a week. Inside a tier the order is still finish-first.
priority = tier (0 or 250) + min(249, 35 * log10(1 + minutes)), plus 500 at context 30; the queue classes of the
former dedicated GPU workers (gpusec, gpusmall) keep the earlier formula.
CONTEXT 15 ONLY (user, Nov 24, 5:10 PM PST): context 30 is on hold and its queue entries are moved aside; GPUs run 1M
context 15, CPUs 10K and 100K context 15 (GPU_ORDER, PAUSED_CONTEXTS). This is the order in force; the paragraphs
around it are the history.
SMALL TO LARGE (user, Nov 22, 7:50 PM PST, with the re-grid onto 0.01x3^n: "Follow a similar philosophy as before, where
we prioritize tuning settings one at a time, small to large"). This replaces the device tiers above: on every device the
order is 10K, then 100K, then 1M (a larger model's start comes from the smaller one's tuned rate); inside a budget,
context 15 before context 30; inside that, the setting with the least work left first, so settings finish one at a time.
priority = 300 per budget step + 150 at context 30 + min(149, 21 * log10(1 + minutes)).
The sweep also moves aside (to <runs>/queue_offgrid_20261122) every queue entry of a fit that the re-grid archived, so an
archived fit is never started again (one that is running needs no entry to finish).
Dec 13 (coord): queue entries of class `remote` belong to fits running on another cluster; they count as running work and are never renamed, held or moved.
Dec 15 (rotation; user, Dec 15 2026: "Use your judgement and do what needs to be done to start the work"): the six TLS/QUIC
10M context-15 settings (GDN, iGDNTE+TE, causal iGDNTE+TE; see rotates) take turns on the GPUs. Before, all six sat at one
priority (967), and a GPU worker sorts equal priorities by file name, so every hybrid entry (967_gpuv12_...) came before
every GDN entry (967_gpuv7_...): GDN context 15 got no start from Dec 13 9:10 PM PST on, while hybrids got 171. Now each waiting
fit of such a setting gets a place: running[setting] - base + k, where k is the fit's index among its setting's waiting fits
(by id, from 0), running[setting] counts its fits with a fresh claim or a `remote` marker, and base is the smallest running
count over the rotating settings that have a waiting fit. The waiting fits of all six settings are then put in one order:
by place, then the setting with more waiting fits first (it has started fewer fits), then by setting and id. A fit ranks
961 + min(6, its position in that order), so the first six positions are 961 to 966 and the rest share 967. Consequences:
- the least-run setting's first waiting fit is at position 0 (961), and ties at equal running counts go to the setting
  with more waiting fits, so the six settings take turns even when most of them have run the same number of fits (a
  name-order tie-break would give the hybrids every tie, and GDN would get almost no starts);
- a sweep with no start or finish since the last one renames nothing; a start or a finish moves the places of its
  setting's waiting fits, so it renames at most a few entries (the test prints the counts); a start that lifts the
  smallest running count moves every rotating setting's places by one;
- a claimed, finished or `remote` entry keeps its name and is never renamed;
- positions from 6 on share 967 and use the old file-name order (hybrids, 967_gpuv12_, before GDN, 967_gpuv7_); a worker
  reaches them only after six starts in one window.
Context 30 (968) still waits behind all of context 15; CC25, 1M, with-XGBoost and CPU are unchanged.
Dec 18 (user, Dec 18 2026; the stop rule of parts/p10_studies.py, FINAL_STOP_RULE): three bands of the TLS/QUIC 10M network
fits (ROTATION_BANDS), each with its own turns and its own places (a fit ranks band + min(6, its place in its band)):
- band 0, context 15: 961-967 (as before);
- band 1, context 30: 968-974 (C5(a): context 30 takes turns like context 15; context 15 is still entirely before it);
- band 2, encoder check (C5(b), user item 4 "Don't skip but move it to the end"): a 10M hybrid fit whose encoder-part
  exponent is not 0 (lr_exponents, relative to the setting's start) ranks 975-981, after every other waiting 10M network fit
  of both contexts; context 15's come before context 30's. Nothing is held: when no other 10M fit waits, it runs.
Inside a setting's band, its waiting fits are ordered probe first (C5(c)): the seed-42 fits (one per split, the probe of the
stop rule) of all its learning-rate points come first, and the points take turns at each place, so every point's probes finish
early; then the other fits point by point, the start point (all-zero exponents) first, then the others (probe_order). Stopped points (studies/final_*/stopped_points.jsonl, T._final_stopped_points) are a backstop (C4): an
unclaimed queue entry of a stopped point's fit is moved to T.FINAL_STOP_FOLDER by a sweep, and a held entry of such a fit is
not brought back. Only the file names change; nothing running is cancelled.
Run on a login node: setsid nohup .venv/bin/python slurm/finish_first.py --loop 600 >> logs/drivers/finish_first.out 2>&1 &"""
import collections
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock, Timeout

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

_SPECS = {}


BUDGET_TIER = {10_000: 0, 100_000: 300, 1_000_000: 600}
# GPU order, (budget, context) in the order GPU workers take waiting fits.
# User, Nov 24, 1:15 AM PST, after the recalculated speedups (per fit, GPU against CPU: about 6x at 10K, 9-12x at 100K,
# 16x at 1M context 15, 32x at 1M context 30): "Let's move GPUs to 1M context 15, and then 1M context 30. Add a reminder
# to confirm after 1M context 15 is done." The GPUs go on to 1M context 30 by themselves; the reminder asks the user to
# confirm when the last 1M context-15 setting is tuned (final_experiments.md, Nov 24 1:15 AM entry).
# After the two 1M tiers comes the order of Nov 22-23 (user: GPUs to 100K; context 30 before context 15).
# User, Nov 24, 5:10 PM PST: "I think we're going to run out of time. Let's focus on context 15 only for the remainder.
# Please allocate GPUs to training 1M fits, and CPUs to training 10k/100k fits." Context 30 is paused (PAUSED_CONTEXTS
# below and FINAL_PAUSED_CONTEXTS in parts/p10_studies.py). GPUs: 1M context 15; only when no 1M fit waits for a worker
# do they take 100K and then 10K context-15 fits, so a GPU never idles (take the last two out to make it strict).
# CPUs: 10K, then 100K, context 15 (1M context 15 has no CPU queue entries, so a CPU worker cannot take one).
GPU_ORDER = [(1_000_000, 15), (100_000, 15), (10_000, 15)]
# Contexts on hold: every sweep moves their queue entries to <runs>/queue_paused_ctx<N>_20261124, where no worker looks.
# A fit that is running keeps running (it needs no entry to finish) and its result is kept; nothing is cancelled.
# To resume: empty this set and FINAL_PAUSED_CONTEXTS, move the entries back into queue/, restart drivers and this loop.
PAUSED_CONTEXTS = {30}
# Dec 3 (user, Dec 3 2026): "I want to start 10M after context 30 finishes enough to allow GPU spots." The 10M settings in
# T.FINAL_10M_SETTINGS (GDN, iGDNTE, iGDNcTE on TLS-Year22 and QUIC22, contexts 15 and 30) run on GPU workers only. Their
# network entries are not held or moved aside, and rank after every context-30 1M GPU fit (950-989) and before the with-XGBoost
# entries (999, still last and held while any network fit waits). Other 10M entries stay paused: they are moved to
# <runs>/queue_paused_10m_20261203 by every sweep (the 35 entries of Nov 13 in queue_paused_10m are never touched).
TENM_BUDGET = 10_000_000
PAUSED_10M_TAG = "20261203"
# User, Nov 28 (~12:05 PM PST): "Let's unpause 1M on GPUs but keep it behind context 15 in priority." Context-30 GPU-class
# entries at these budgets are no longer held; they rank after every context-15 GPU entry (950-989), and the context-15
# with-XGBoost arms (940) also run before them. Context-30 10K/100K GPU-class entries stay held (CPU only).
GPU_RESUMED = {30: {1_000_000}}
GPU_FIRST_DATASETS = {"tls_year22", "quic22"}


# Dec 3 (user, Dec 3 2026): the 10M settings that are active now (stage 1 of the staged start). Kept here as a literal, not
# imported from parts/p10_studies.py: slurm/bench/test_finish_first_10m.py fails if this differs from
# T.FINAL_10M_SETTINGS or from slurm/bench/page_audit.py.
# Dec 13 (user, Dec 13 2026): "Start all 12 now" = stage 3: GDN, iGDNTE and iGDNcTE on TLS-Year22 and QUIC22, contexts 15 and 30.
FINAL_10M_ACTIVE = {("tls_year22", "gdn", 10_000_000, 15), ("tls_year22", "gdn", 10_000_000, 30),
                    ("quic22", "gdn", 10_000_000, 15), ("quic22", "gdn", 10_000_000, 30),
                    ("tls_year22", "igdnte+te", 10_000_000, 15), ("tls_year22", "igdnte+te", 10_000_000, 30),
                    ("quic22", "igdnte+te", 10_000_000, 15), ("quic22", "igdnte+te", 10_000_000, 30),
                    ("tls_year22", "causal_igdnte+te", 10_000_000, 15), ("tls_year22", "causal_igdnte+te", 10_000_000, 30),
                    ("quic22", "causal_igdnte+te", 10_000_000, 15), ("quic22", "causal_igdnte+te", 10_000_000, 30)}


def resumed_10m(setting):
    """Dec 3: a 10M setting that is active (FINAL_10M_ACTIVE). Its network entries are never held or moved aside; the
    other 10M entries are (see sweep)."""
    return setting[2] == TENM_BUDGET and tuple(setting[:4]) in FINAL_10M_ACTIVE


# Dec 18 (user, Dec 18 2026): the first rank of each rotation band of the TLS/QUIC 10M network fits (see the module docstring).
# Band 0: context 15; band 1: context 30; band 2: the encoder check (a hybrid whose encoder exponent is not 0), after both.
ROTATION_BANDS = {0: 961, 1: 968, 2: 975}
# Dec 18 (user, item 4, "Don't skip but move it to the end"): a 10M hybrid fit with an encoder exponent other than 0 is ranked last
# among the 10M network fits (band 2). False puts every 10M fit in its context's band.
FINAL_10M_ENCODER_LAST = True
# Dec 18: the fit tags of each identifier read with its setting: (split, seed, lr_exponents as a tuple). Filled by setting_of.
_TAGS = {}
# Dec 18 (C4 backstop): the ids of the network fits of stopped points, re-read when one of the files it reads has changed.
_STOPPED = {"key": None, "ids": set()}
# User, Nov 25, about 10 AM PST: "please remember that we're leaving XGBoost to the very end." The lowest priority (999,
# set at 1:05 AM) was not enough: workers with nothing else they could take (CPU jobs near their time limit) ran 30
# with-XGBoost fits during the morning. Now every sweep moves with-XGBoost queue entries to <runs>/XGBOOST_HOLD, where no
# worker looks, for as long as any other final-experiment fit is queued or running. When the queue has held none for
# XGBOOST_RELEASE_SWEEPS sweeps in a row (30 minutes: longer than the pause between a search's rounds), they are moved
# back and run, at priority 999. A with-XGBoost fit that is already running finishes.
XGBOOST_HOLD = "queue_paused_xgboost_20261125"
XGBOOST_RELEASE_SWEEPS = 3
_QUIET = {}
PAUSED_TAG = "20261124"
OFFGRID_TAG = "offgrid_20261122"
_ARCHIVED = {"at": 0.0, "ids": set()}
# Dec 13 (coord): the folders whose `remote` markers and held entries are searched for remote ids (see _sweep).
HELD_FOLDERS = (XGBOOST_HOLD, f"queue_paused_ctx30_{PAUSED_TAG}", f"queue_paused_10m_{PAUSED_10M_TAG}")
# Dec 13 (coord, review): a coord journal counts as remote only while its fit is hidden, offered, claimed or being taken back.
# A "restored" journal (the fit is back on FarmShare, its entries restored) must not, or its held entry is never released.
REMOTE_JOURNAL_STATES = ("hiding", "hidden", "confirmed", "offered", "claimed", "revoke_wanted")


def remote_journal_ids(coord):
    """Ids of coord journals in a REMOTE_JOURNAL_STATES state (read from each journal file)."""
    found = set()
    folder = coord / "journal"
    if folder.exists():
        for path in folder.glob("*.json"):
            try:
                state = json.loads(path.read_text(encoding="utf-8")).get("state")
            except (OSError, ValueError, AttributeError):
                continue  # Unreadable right now: the remote marker in queue/ still counts.
            if state in REMOTE_JOURNAL_STATES:
                found.add(path.stem)
    return found


def rotates(setting):
    """Dec 15 (rotation): a TLS/QUIC 10M network setting at context 15 (the six settings of FINAL_10M_ACTIVE at context 15).
    Its waiting fits take turns (priority_of, position). Dec 18 (C5(a)): context 30 of the same six settings takes turns too,
    in its own band (ROTATION_BANDS)."""
    return setting[2] == TENM_BUDGET and setting[4] == "network" and setting[0] in GPU_FIRST_DATASETS and setting[3] in (15, 30)


def encoder_last(setting, exponents):
    """Dec 18 (C5(b), user item 4): a rotating 10M network fit whose encoder-part exponent is not 0 (relative to its setting's start
    rates). lr_exponents follows sorted(final_groups(variant)), so the encoder is at the index of "encoder" in that sorted list."""
    if not FINAL_10M_ENCODER_LAST or not rotates(setting) or not exponents:
        return False
    groups = sorted(T.final_groups(setting[1]))
    return "encoder" in groups and len(groups) == len(exponents) and exponents[groups.index("encoder")] != 0


def fit_band(setting, exponents):
    """Dec 18: the rotation band of a waiting rotating fit (ROTATION_BANDS): 2 for the encoder check, else 1 for context 30 and
    0 for context 15."""
    if encoder_last(setting, exponents):
        return 2
    return 1 if setting[3] == 30 else 0


def priority_of(cls, setting, minutes, position=None, band=None):
    """Queue priority of an entry whose setting has `minutes` of estimated work left.
    CPU classes: budget (10K, 100K, 1M), then context 15 before 30, then least work left.
    GPU classes: the position of (budget, context) in GPU_ORDER, then least work left.
    Only the order of waiting fits changes; nothing running is cancelled (user, Nov 23: "Please do not cancel any runs").
    `position` (Dec 15, rotation) is the place of a waiting fit in its rotation band (see sweep); it is used only for a setting
    that rotates(). `band` (Dec 18) is that band (fit_band); None means context 15 (band 0) or context 30 (band 1)."""
    work = min(149, int(21 * math.log10(1 + minutes)))
    if setting[2] == TENM_BUDGET and setting[4] == "network":
        # Dec 3 (user, Dec 3 2026): 10M network fits after every 1M context-30 GPU fit (950-989) and before the with-XGBoost
        # arms (999). Least work left first; context 15 before context 30 on ties. Work saturates at 149 for 10M (about
        # 10^7 estimated CPU minutes), so the ranks are 990-997 and context 30 adds one: 990-998.
        # User, Dec 13 2026: "Prioritize TLS and QUIC fits over CC25." TLS/QUIC 10M fits now rank 960-968, ahead of CC25's
        # 1M context-30 GPU fits (970-989); a CC25 10M fit (none is active) would rank 990-998 as before.
        # Dec 13 (user, Dec 13 2026: "Double it for 10M now"): 10M length 16 and FINAL_10M_CPU_FACTOR 40 double the CPU estimate of
        # one 10M fit (final_cpu_minutes: 12,600 -> 25,200 minutes; x 8 below). Without a place (a claimed, finished or remote
        # fit), the 10M rank stays 960-968 in every queue state (test_finish_first_10m); fits with a place use 961-981 (below).
        # Checked on the Dec 13 builds: a 10M setting with 3 or 4 fits waiting moves one step later
        # (e.g. TLS GDN context 15: 966 -> 967); from 5 fits on, the priority equals the length-8 one.
        if position is not None and rotates(setting):
            # Dec 15 (rotation; user, Dec 15 2026). A waiting fit ranks 961 + min(6, position): its position among all rotating
            # waiting fits, in the order sweep computes (see the module docstring). Work left is not used here. Ranks 961-981
            # (three bands of seven, ROTATION_BANDS); the 960-968 rule below applies only to fits without a place.
            # Dec 18 (C5(a), C5(b)): the band sets the first rank: 961 (context 15), 968 (context 30), 975 (encoder check).
            if band is None:
                band = 1 if setting[3] == 30 else 0
            return ROTATION_BANDS[band] + min(6, position)
        if setting[0] in GPU_FIRST_DATASETS:
            return 960 + min(7, work // 17) + (1 if setting[3] == 30 else 0)
        return 990 + min(7, work // 17) + (1 if setting[3] == 30 else 0)
    if cls.startswith("cpu") and (setting[4] == "with_xgboost" or setting[3] in PAUSED_CONTEXTS):
        # User, Nov 26 (~9:10 PM PST): "Let's start CPUs on the XGBoost arms and then the context 30 fits." On CPU, after every
        # context-15 network fit: the with-XGBoost arms (900), then context 30 (950-998). Their GPU entries stay held.
        if setting[4] == "with_xgboost":
            # User, Nov 29 (5 PM PST): "Put XGBoost at the very very end." Last on every class, and held out of the queue
            # while any network fit is queued or running (see sweep). This replaces the Nov 26 rule above for the arms.
            # User, Dec 13 2026: "Start whatever jobs can fit on the CPU cores" and "Prioritize TLS and QUIC fits over
            # CC25". CPU-class with-XGBoost entries are no longer held (see sweep) and rank TLS/QUIC 950-973, then CC25
            # 975-998, least work left first. Their GPU-class entries stay held and last (999).
            return (950 if setting[0] in GPU_FIRST_DATASETS else 975) + min(23, work // 7)
        # User, Nov 29 (5 PM PST), with context 15 complete: "let's prioritize TLS and QUIC fits for context 30."
        # On CPU: TLS/QUIC 950-973, then CC25 975-998; least work left first within each.
        return (950 if setting[0] in GPU_FIRST_DATASETS else 975) + min(23, work // 7)
    if setting[4] == "with_xgboost":
        # User, Nov 25, 1:05 AM PST: "Let's put the priority for XGBoost fits as the very lowest." The with-XGBoost arm
        # (15 fits at a tuned setting's rates) waits behind every network-arm search fit, on every queue class.
        # Nov 28: context 15's arms (940) come before the resumed context-30 1M GPU fits (950-989); context 30's last (999).
        return 999  # Nov 29: every with-XGBoost fit last (context 15's are all finished).
    if cls.startswith("gpu"):
        if setting[3] in PAUSED_CONTEXTS:  # Context-30 1M on GPUs (user, Nov 28): behind every context-15 GPU fit.
            # Nov 29: TLS/QUIC first (950-969), then CC25 (970-989), as on CPU.
            return (950 if setting[0] in GPU_FIRST_DATASETS else 970) + min(19, work // 8)
        if "igdnte" in setting[1]:
            # User, Nov 25 (~6:50 PM PST): "Tell GPU workers to prioritize other fits" (they were 900-998). Reversed Nov 27
            # (~1:10 AM PST), after the redesign beat TE in all 8 TLS/QUIC settings at 10K and 100K: "Yes, move the iGDNTE
            # versions ahead." Their GPU entries now come first on the GPUs: TLS/QUIC 0-14, CC25 15-29 (least work left
            # first), ahead of the remaining old-design 1M hybrids. CPU order is unchanged.
            return (0 if setting[0] in GPU_FIRST_DATASETS else 15) + min(14, work // 10)
        key = (setting[2], setting[3])
        if key not in GPU_ORDER:
            return min(998, 900 + work)
        tier = 150 * GPU_ORDER.index(key) + work
        # User, Nov 25, about 10 AM PST: "Let's also dedicate GPUs to TLS and QUIC fits." GPU workers take TLS-Year22 and
        # QUIC22 fits first (in the order above: 1M, then 100K, then 10K; least work left first). CC25's GPU entries come
        # after all of them (450-899), so a GPU takes a CC25 fit only when no TLS/QUIC fit waits for a GPU worker.
        # Nothing running is cancelled: CC25 fits already on a GPU finish. CC25 keeps running on the CPUs as before;
        # its GPU-only fits (the GDN-family models at 1M) wait behind TLS and QUIC.
        return tier if setting[0] in GPU_FIRST_DATASETS else 450 + tier
    late = 150 if setting[3] == 30 else 0
    return min(999, BUDGET_TIER.get(setting[2], 900) + late + work)


def archived_ids():
    """Ids of fits the re-grid archived (in trials.offgrid_*.jsonl and no longer in trials.jsonl), re-read every 10 minutes."""
    if time.time() - _ARCHIVED["at"] > 590:
        ids = set()
        for dataset in T.FINAL_DATASETS:
            study = T.RUNS_ROOT / "studies" / f"final_{dataset}"
            archive = study / f"trials.{OFFGRID_TAG}.jsonl"
            if archive.exists():
                ids |= {row["id"] for row in T.read_jsonl(archive)} - {row["id"] for row in T.read_jsonl(study / "trials.jsonl")}
        _ARCHIVED.update(at=time.time(), ids=ids)
    return _ARCHIVED["ids"]


# CPU-TIME ESTIMATES (Nov 24, 11:30 PM PST). A CPU worker skips a fit when resources.cpu_hours x 1.3 exceeds the hours left
# in its job. The rule that sets cpu_hours when a fit is queued (final_cpu_minutes, x8 on TLS/QUIC) is 1.5 to 3.7 times
# above the measured 90th percentile for TLS/QUIC at context 15 (100K GDN hybrids: 17.5 h against 5.3 h median, 15.8 h at
# most), so jobs past their first day skipped fits they had time for: on Nov 24 about 58 of 114 CPU slots sat idle with
# 471 fits queued. The other session lowered the 413 fits then waiting to 8.0 h by hand; this makes it lasting without
# touching the drivers: each sweep lowers the estimate of a waiting network fit to what was measured for its setting,
#     max(90th percentile, longest / 1.3) of the CPU hours of its finished fits (20 or more, on-grid and archived),
# so that no fit seen so far would have been cut off at the end of a job. Estimates are only lowered, never raised, and
# only when more than 30% too high; a value already lowered by hand is left alone. Changes are logged in
# logs/drivers/cpu_hours_fix_20261124.jsonl (cpu_hours_old / cpu_hours_new; write the old value back to undo).
_MEASURED = {"at": 0.0, "hours": {}}
_HOURS = {}
HOURS_LOG = Path(__file__).resolve().parents[1] / "logs" / "drivers" / "cpu_hours_fix_20261124.jsonl"


def measured_hours():
    """Setting (dataset, model, budget, context) -> safe CPU-hours estimate from finished CPU fits; refreshed every 6 hours."""
    if time.time() - _MEASURED["at"] > 6 * 3600:
        tags = {}
        for dataset in T.FINAL_DATASETS:
            study = T.RUNS_ROOT / "studies" / f"final_{dataset}"
            for name in ("trials.jsonl", f"trials.{OFFGRID_TAG}.jsonl"):
                if (study / name).exists():
                    for row in T.read_jsonl(study / name):
                        t = row["tags"]
                        if t.get("stage") == "final" and t.get("arm") == "network":
                            tags[row["id"]] = (dataset, t["variant"], t["budget"], int(t["context"]))
        hours = collections.defaultdict(list)
        with open(T.RUNS_ROOT / "registry.jsonl") as stream:
            for line in stream:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                key = tags.get(record.get("id"))
                # Dec 13 (coord): records with a "site" key are imported from another cluster; they do not change these estimates.
                if key and record.get("status") == "ok" and record.get("seconds") and "site" not in record \
                        and not str(record.get("device", "")).startswith("cuda"):
                    hours[key].append(record["seconds"] / 3600)
        table = {}
        for key, values in hours.items():
            if len(values) >= 20:
                values.sort()
                table[key] = round(max(values[int(0.9 * (len(values) - 1))], values[-1] / 1.3), 2)
        _MEASURED.update(at=time.time(), hours=table)
    return _MEASURED["hours"]


def lower_estimate(identifier, setting):
    """Lower a waiting fit's resources.cpu_hours to the measured value when it is more than 30% above it. True if changed."""
    safe = measured_hours().get(setting[:4])
    current = _HOURS.get(identifier)
    if setting[4] != "network" or not safe or not current or current <= 1.3 * safe:
        return False
    path = T.trial_dir(identifier) / "spec.json"
    spec = T.read_json(path)
    resources = dict(spec.get("resources") or {})
    if not resources.get("cpu_hours") or resources["cpu_hours"] <= 1.3 * safe:
        _HOURS[identifier] = resources.get("cpu_hours")
        return False
    old, resources["cpu_hours"] = resources["cpu_hours"], safe
    spec["resources"] = resources  # Outside the trial id (tags, resources and priority are not hashed).
    temporary = path.with_name("spec.json.tmp")
    T.write_json(temporary, spec)
    os.replace(temporary, path)
    _HOURS[identifier] = safe
    with open(HOURS_LOG, "a") as log:
        log.write(json.dumps({"id": identifier, "setting": list(setting), "cpu_hours_old": old, "cpu_hours_new": safe,
                              "at": time.strftime("%FT%T%z"), "by": "finish_first"}) + "\n")
    return True


def _claimed(identifier, now):
    """A fit some worker is running (fresh claim). Nov 28 (~5:40 PM PST): only unclaimed GPU network fits hold back a context's
    with-XGBoost arms, so once every context-15 search fit is running, idle GPUs take context 15's arms (940) before the
    context-30 1M fits (950+): context 30 stays behind all of context 15 (user, Nov 28)."""
    try:
        return now - (T.RUNS_ROOT / "claims" / identifier).stat().st_mtime < T.STALE_CLAIM_SECONDS
    except FileNotFoundError:
        return False


def setting_of(identifier):
    if identifier not in _SPECS:
        try:
            spec = T.read_json(T.trial_dir(identifier) / "spec.json")
            _HOURS[identifier] = (spec.get("resources") or {}).get("cpu_hours")
            tags = spec.get("tags") or {}
            _TAGS[identifier] = (tags.get("split"), tags.get("seed"), tuple(tags.get("lr_exponents") or ()))
            _SPECS[identifier] = ((spec["data"]["dataset"], tags["variant"], tags["budget"], int(tags["context"]), tags.get("arm", "network"))
                                  if tags.get("stage") == "final" and "variant" in tags else None)
        except Exception:
            _SPECS[identifier] = None
    return _SPECS[identifier]


def fit_tags(identifier):
    """Dec 18: (split, seed, lr_exponents) of a fit from its spec's tags; (None, None, ()) when the spec cannot be read."""
    setting_of(identifier)
    return _TAGS.get(identifier, (None, None, ()))


def probe_order(identifiers):
    """Dec 18 (C5(c), probe first): the order of one setting's waiting fits in its band. First the seed-42 fits (one per split: the probe
    of the stop rule, T.FINAL_STOP_SEED) of every learning-rate point, round-robin across the points at each place, so the five probes
    of each point come before any sixth probe. Then the other fits, point by point: the start point (all-zero exponents) first, then the
    other points in exponent order; within a point, in split order. The order is the same at every sweep (by split, id)."""
    per_point = collections.defaultdict(list)
    for identifier in identifiers:
        split, seed, exponents = fit_tags(identifier)
        per_point[exponents].append((seed != T.FINAL_STOP_SEED, -1 if split is None else split, identifier))
    ranked = []
    for exponents, fits in per_point.items():
        fits.sort()
        start = exponents == (0,) * len(exponents)
        for ordinal, (not_probe, _, identifier) in enumerate(fits):
            if not not_probe:  # A probe: round-robin across the points (ordinal among this point's probes).
                ranked.append(((0, ordinal, exponents), identifier))
            else:  # The other fits: point by point, the start point first, then the others in exponent order.
                ranked.append(((1, not start, exponents, ordinal), identifier))
    return [identifier for _, identifier in sorted(ranked)]


def stopped_fit_ids():
    """Dec 18 (C4 backstop): ids of the network fits of the points the driver stopped (studies/final_*/stopped_points.jsonl, read with
    the driver's own reader T._final_stopped_points). A point is (variant, budget, context) and its lr_exponents, as in final_study.
    Re-read only when one of the files it reads has changed. If a file cannot be read right now (a partial line, a bad row, a file
    removed meanwhile), one line is logged, the previous ids are returned and the cache key is kept, so the next sweep tries again."""
    try:
        studies = [T.RUNS_ROOT / "studies" / f"final_{dataset}" for dataset in T.FINAL_DATASETS]
        studies = [study for study in studies if (study / "stopped_points.jsonl").exists()]
        files = [path for study in studies for path in (study / "stopped_points.jsonl", study / "trials.jsonl") if path.exists()]
        key = tuple((str(path), path.stat().st_mtime_ns) for path in files)
        if key != _STOPPED["key"]:
            found = set()
            for study in studies:
                stopped = T._final_stopped_points(SimpleNamespace(directory=study))
                if not stopped or not (study / "trials.jsonl").exists():
                    continue
                for row in T.read_jsonl(study / "trials.jsonl"):
                    tags = row.get("tags") or {}
                    if tags.get("stage") == "final" and tags.get("arm") == "network" and "variant" in tags:
                        point = ((tags["variant"], tags["budget"], int(tags["context"])), tuple(tags.get("lr_exponents") or ()))
                        if point in stopped:
                            found.add(row["id"])
            _STOPPED.update(key=key, ids=found)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(time.strftime("%F %T"), "stopped points not re-read:", type(error).__name__, error, flush=True)
    return _STOPPED["ids"]


COORD_SWEEPS = {"n": 0}  # Dec 13 (coord): sweeps completed by this process, written to coord/finish_first.json.


def sweep():
    """One pass of the queue order. Dec 13 (coord): it runs under the queue lock shared with the coord broker
    (slurm/coord_broker.py), so no hide or restore moves an entry while this sweep renames them."""
    coord = T.RUNS_ROOT / "coord"
    coord.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(coord / "queue.lock"))
    try:
        lock.acquire(timeout=300)
    except Timeout:
        print(time.strftime("%F %T"), "skipped: queue lock busy", flush=True)
        return
    try:
        _sweep(coord)
    finally:
        lock.release()


def _sweep(coord):
    queue = T.RUNS_ROOT / "queue"
    # Dec 13 (coord): ids with a `remote` marker (their fit runs on another cluster) or a remote-state coord journal. Their
    # entries are never renamed, held or moved aside; the markers count as running work.
    remote_ids = {name.rsplit(".", 1)[0].split("_")[-1] for folder in (queue, *(T.RUNS_ROOT / name for name in HELD_FOLDERS))
                  if folder.exists() for name in os.listdir(folder) if name.count("_") >= 2 and name.split("_", 2)[1] == "remote"}
    remote_ids |= remote_journal_ids(coord)
    # Dec 18 (C4 backstop): fits of stopped points are never brought back from a held folder, and their unclaimed entries are moved aside
    # below. A coord journal of any state keeps its fit where it is (as in T.final_stop_set_aside).
    stopped_ids = stopped_fit_ids()
    journaled = {path.stem for path in (coord / "journal").glob("*.json")} if (coord / "journal").exists() else set()
    # Dec 3 (item 1b): entries of a setting that is active now come back from the Dec 3 held folder (queue_paused_10m_<tag>), when
    # their trial has no result. Only that folder is scanned: never the Nov 13 folder named queue_paused_10m.
    held_10m = T.RUNS_ROOT / f"queue_paused_10m_{PAUSED_10M_TAG}"
    if held_10m.exists():
        for path in held_10m.glob("*.json"):
            parts = path.name.split("_", 2)
            if len(parts) != 3:
                continue
            setting = setting_of(parts[2].rsplit(".", 1)[0])
            if setting is None or not resumed_10m(setting) or (T.trial_dir(parts[2].rsplit(".", 1)[0]) / "result.json").exists() \
                    or parts[2].rsplit(".", 1)[0] in remote_ids or parts[2].rsplit(".", 1)[0] in stopped_ids:
                continue
            try:
                os.rename(path, queue / path.name)
            except FileNotFoundError:
                pass
    entries, remote_entries = [], []
    for entry in queue.iterdir():
        parts = entry.name.split("_", 2)
        if len(parts) != 3 or not entry.name.endswith(".json"):
            continue
        identifier = parts[2].rsplit(".", 1)[0]
        setting = setting_of(identifier)
        if setting is not None:  # Dec 13 (coord): a `remote` entry is a fit running on another cluster: never renamed or held.
            (remote_entries if parts[1] == "remote" else entries).append((entry, parts[0], parts[1], parts[2], identifier, setting))
    now, remaining, counted = time.time(), collections.Counter(), set()
    archived, aside, kept, paused, lowered, stopped_aside = archived_ids(), 0, [], 0, 0, 0
    # Dec 15 (rotation): running fits per (band, rotating setting); Dec 18: waiting fits per (band, setting) (fit_band), with the band of each.
    turn_running, turn_waiting, band_of = collections.Counter(), collections.defaultdict(list), {}
    # Nov 26 (~9:10 PM PST): CPU-class with-XGBoost and context-30 entries are no longer held (user: "start CPUs on the XGBoost
    # arms and then the context 30 fits"); held copies of them go back to the queue every sweep. GPU-class ones stay held.
    live_ids = {item[4] for item in entries if item[2].startswith("gpu")}  # Fits with a GPU entry in queue/ already.
    live_ids |= remote_ids  # Dec 13 (coord): a fit running on another cluster is live.
    # Nov 29: nothing comes back from XGBOOST_HOLD here any more (CPU-class arms are held too); its release is below.
    for held_dir in tuple(T.RUNS_ROOT / f"queue_paused_ctx{c}_{PAUSED_TAG}" for c in PAUSED_CONTEXTS):
        if held_dir.exists():
            back = 0
            for path in held_dir.glob("*.json"):
                parts = path.name.split("_", 2)
                if len(parts) != 3:
                    continue
                identifier = parts[2].rsplit(".", 1)[0]
                if identifier in remote_ids or parts[1] == "remote" or identifier in stopped_ids:
                    continue
                setting = setting_of(identifier) if not parts[1].startswith("cpu") else None
                resumed = (setting is not None and held_dir.name != XGBOOST_HOLD  # Network and with-XGBoost (re-held below).
                           and (setting[2] in GPU_RESUMED.get(setting[3], ()) or resumed_10m(setting)) and identifier not in live_ids
                           and not (T.trial_dir(identifier) / "result.json").exists())
                if not (parts[1].startswith("cpu") or resumed):
                    continue
                try:
                    os.rename(path, queue / path.name)
                    back += 1
                    live_ids.add(identifier)
                except FileNotFoundError:
                    pass
            if back:
                print(time.strftime("%F %T"), f"{back} entries back from {held_dir.name}", flush=True)
    # Nov 28: the with-XGBoost GPU entries of a context are held while any GPU-class network fit of that context or an
    # earlier one is queued or running (context 15's arms no longer wait for the resumed context-30 1M fits).
    # User, Nov 29 (5 PM PST): "Put XGBoost at the very very end." Every with-XGBoost entry, CPU and GPU class alike, is
    # held while ANY network fit of the final experiments is queued or running (an entry stays in the queue while its
    # fit runs), and released after XGBOOST_RELEASE_SWEEPS sweeps without one. Before: per context, GPU class only.
    other = sum(1 for item in entries if item[5][4] != "with_xgboost" and item[4] not in archived
                and not (T.trial_dir(item[4]) / "result.json").exists())
    # Dec 13 (coord): a network fit running on another cluster counts as queued or running work.
    other += sum(1 for item in remote_entries if item[5][4] != "with_xgboost" and not (T.trial_dir(item[4]) / "result.json").exists())
    _QUIET["all"] = 0 if other else _QUIET.get("all", 0) + 1
    hold = {context: _QUIET["all"] < XGBOOST_RELEASE_SWEEPS for context in (15, 30)}
    # User, Dec 13 2026: "Start whatever jobs can fit on the CPU cores." CPU-class with-XGBoost entries are never held; the
    # GPU-class entries of the same fits stay held as before (a fit runs once: whichever entry a worker claims first).
    cpu_class = lambda name: name.split("_", 2)[1].startswith("cpu") if name.count("_") >= 2 else False
    held = 0
    if (T.RUNS_ROOT / XGBOOST_HOLD).exists():
        for path in (T.RUNS_ROOT / XGBOOST_HOLD).glob("*.json"):
            parts = path.name.split("_", 2)
            setting = setting_of(parts[2].rsplit(".", 1)[0]) if len(parts) == 3 else None
            if setting is None or parts[1] == "remote" or parts[2].rsplit(".", 1)[0] in remote_ids \
                    or (hold.get(setting[3], True) and not cpu_class(path.name)):
                continue
            os.rename(path, queue / path.name)
            held -= 1
        if held:
            print(time.strftime("%F %T"), f"{-held} with-XGBoost entries released (no network fit queued or running for {XGBOOST_RELEASE_SWEEPS} sweeps)", flush=True)
    for item in entries:  # Archived fits nobody is running leave the queue.
        entry, identifier = item[0], item[4]
        if hold.get(item[5][3], True) and item[5][4] == "with_xgboost" and not item[2].startswith("cpu"):
            target = T.RUNS_ROOT / XGBOOST_HOLD
            target.mkdir(exist_ok=True)
            try:
                os.rename(entry, target / entry.name)
                held += 1
            except FileNotFoundError:
                pass
            continue
        if item[5][2] == TENM_BUDGET and not resumed_10m(item[5]):
            # Dec 3: a 10M setting that is not resumed stays paused (its entries are kept apart, not reused).
            target = T.RUNS_ROOT / f"queue_paused_10m_{PAUSED_10M_TAG}"
            target.mkdir(exist_ok=True)
            try:
                os.rename(entry, target / entry.name)
                paused += 1
            except FileNotFoundError:
                pass
            continue
        if item[5][3] in PAUSED_CONTEXTS and not item[2].startswith("cpu") and item[5][2] not in GPU_RESUMED.get(item[5][3], ()) \
                and not resumed_10m(item[5]):
            target = T.RUNS_ROOT / f"queue_paused_ctx{item[5][3]}_{PAUSED_TAG}"
            target.mkdir(exist_ok=True)
            try:
                os.rename(entry, target / entry.name)
                paused += 1
            except FileNotFoundError:
                pass
            continue
        if identifier in stopped_ids and identifier not in journaled and identifier not in remote_ids and T._final_fit_open(identifier):
            # Dec 18 (C4 backstop): an unclaimed fit of a stopped point leaves the queue, as the driver does when it stops the point
            # (T.final_stop_set_aside). A fit with a fresh claim keeps its entry; once its claim is stale, the next sweep moves it.
            target = T.RUNS_ROOT / T.FINAL_STOP_FOLDER
            target.mkdir(exist_ok=True)
            try:
                os.rename(entry, target / entry.name)
                stopped_aside += 1
            except FileNotFoundError:
                pass
            continue
        if identifier in archived:
            # Also while it is running (Nov 22, 8:30 PM PST): a fit needs no queue entry to finish, and without one it
            # cannot be started again when its job is cancelled or dies.
            target = T.RUNS_ROOT / f"queue_{OFFGRID_TAG}"
            target.mkdir(exist_ok=True)
            try:
                os.rename(entry, target / entry.name)
                aside += 1
            except FileNotFoundError:
                pass
            continue
        kept.append(item)
    entries = kept
    for _, _, _, _, identifier, setting in entries:
        if identifier in counted or (T.trial_dir(identifier) / "result.json").exists():
            continue
        counted.add(identifier)
        claim = T.RUNS_ROOT / "claims" / identifier
        try:
            running = now - claim.stat().st_mtime < T.STALE_CLAIM_SECONDS
        except FileNotFoundError:
            running = False
        dataset, name, budget, _, _ = setting
        minutes = T.final_cpu_minutes(name, budget) * (1 if dataset == "cc25" else 8)
        remaining[setting] += minutes * (0.5 if running else 1.0)
        if rotates(setting):  # Dec 15 (rotation): a waiting fit takes a place in its setting; a running one (or one on another cluster) does not.
            band = fit_band(setting, fit_tags(identifier)[2])  # Dec 18: band 0, 1 or 2 (see the module docstring).
            if running or identifier in remote_ids:
                turn_running[(band, setting)] += 1  # Dec 18: running fits are counted per band too (an encoder-check fit is band 2).
            else:
                band_of[identifier] = band
                turn_waiting[(band, setting)].append(identifier)
        if not running:
            try:
                lowered += lower_estimate(identifier, setting)
            except Exception as error:  # Never let a spec that cannot be rewritten stop the re-ranking.
                print(time.strftime("%F %T"), "estimate not lowered:", identifier, type(error).__name__, error, flush=True)
    for _, _, _, _, identifier, setting in remote_entries:  # Dec 13 (coord): counts as running; never renamed.
        if identifier in counted or (T.trial_dir(identifier) / "result.json").exists():
            continue
        counted.add(identifier)
        dataset, name, budget, _, _ = setting
        minutes = T.final_cpu_minutes(name, budget) * (1 if dataset == "cc25" else 8)
        remaining[setting] += minutes * 0.5
        if rotates(setting):  # Dec 15 (rotation): a fit on another cluster is one of its setting's running fits (its band, Dec 18).
            turn_running[(fit_band(setting, fit_tags(identifier)[2]), setting)] += 1
    # Dec 15 (rotation): a waiting fit of a rotating setting has place = its setting's running count - the smallest running count over
    # the rotating settings with waiting fits + its index among the setting's waiting fits (by id). All waiting fits of the rotating
    # settings are then put in one order: by place, the setting with more waiting fits first (it has started fewer), then setting and
    # id. The position in that order is what priority_of ranks (961 + min(6, position)); see the module docstring.
    # Dec 18 (C5): the same rule inside each band (ROTATION_BANDS): the base is taken over the settings with a waiting fit in that band,
    # the place of a waiting fit is its index in probe_order (probes first, then point by point) plus its setting's running count in that
    # band less the base. Band 2 (the encoder check) is ordered context 15 first, then by place. Each band's places start at 0.
    place = {}
    for band in ROTATION_BANDS:
        lists = {s: waiting for (b, s), waiting in turn_waiting.items() if b == band and waiting}
        base = min((turn_running[(band, s)] for s in lists), default=0)
        ordered = sorted((s[3] if band == 2 else 0, turn_running[(band, s)] - base + number, -len(waiting), s[3], s, identifier)
                         for s, waiting in lists.items() for number, identifier in enumerate(probe_order(waiting)))
        place.update({row[-1]: position for position, row in enumerate(ordered)})
    # Dec 18: the band a setting's waiting fits start in (its smallest band with a waiting fit), for the log's "first" line.
    first_band = {}
    for (b, s), waiting in turn_waiting.items():
        if waiting:
            first_band[s] = min(b, first_band.get(s, b))
    moved = 0
    for entry, old, cls, rest, identifier, setting in entries:
        if rotates(setting) and identifier not in place:
            continue  # Dec 15 (rotation): claimed, finished or on another cluster: the entry keeps its name (never renamed mid-claim).
        new = priority_of(cls, setting, remaining[setting], place.get(identifier), band_of.get(identifier))
        if int(old) == new:
            continue
        target = queue / f"{new:03d}_{cls}_{rest}"
        try:
            os.rename(entry, target)
            moved += 1
        except FileNotFoundError:
            continue  # Claimed or finished meanwhile.
        marker = T.trial_dir(identifier) / "queued"
        try:
            if marker.read_text().strip() == entry.name:
                marker.write_text(target.name)
        except FileNotFoundError:
            pass
    first = sorted((priority_of("gpuv7", s, m, 0 if s in first_band else None, first_band.get(s)), s[:4], round(m))
                   for s, m in remaining.items())[:4]
    # Dec 15 (rotation), Dec 18 (C5(a)): (running, waiting) fits of each rotating setting, for the log only; one line per context.
    waiting_of, running_of = collections.Counter(), collections.Counter()
    for (_, s), waiting in turn_waiting.items():
        waiting_of[s] += len(waiting)
    for (_, s), count in turn_running.items():
        running_of[s] += count
    turns = {context: {f"{s[0]} {s[1]}": (running_of[s], waiting_of[s])
                       for s in sorted(set(running_of) | set(waiting_of)) if s[3] == context}
             for context in (15, 30)}
    print(time.strftime("%F %T"), f"{len(entries)} entries, {len(remaining)} settings, {moved} renamed, {aside} archived entries moved aside, {paused} paused-context entries moved aside, {stopped_aside} stopped-point entries moved aside, {lowered} CPU-time estimates lowered, {held} with-XGBoost entries held back; first: {first}; 10M context-15 turns (running, waiting): {turns[15]}; 10M context-30 turns (running, waiting): {turns[30]}", flush=True)
    # Dec 13 (coord): the broker checks that this file changes, which shows finish_first is alive and knows the markers.
    COORD_SWEEPS["n"] += 1
    T.write_json(coord / "finish_first.json", {"coord_aware": 1, "sweeps": COORD_SWEEPS["n"], "pid": os.getpid()})


if __name__ == "__main__":
    if "--loop" in sys.argv:
        seconds = int(sys.argv[sys.argv.index("--loop") + 1])
        while True:
            try:
                sweep()
            except Exception as error:
                print(time.strftime("%F %T"), "skipped:", type(error).__name__, error, flush=True)
            time.sleep(seconds)
    sweep()
