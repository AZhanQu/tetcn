"""Dec 3 (user, Dec 3 2026): checks of the 10M rules of slurm/finish_first.py, without starting its loop.
Run: .venv/bin/python slurm/bench/test_finish_first_10m.py <folder holding the tetcn.py to test>
The sweep runs in a throwaway runs folder under <folder>/../unit_scratch (never the real runs root). Non-10M priorities are
compared with slurm/finish_first.before_10m_20261203.py (the backup, same tetcn).
Dec 15 (rotation): section 6 checks the turns of the TLS/QUIC 10M context-15 settings: a waiting fit ranks 961 + min(6, position),
where position is its place in the order of all rotating waiting fits (place = running of its setting - the smallest running count
among the rotating settings with waiting fits + its index among its setting's waiting fits; then the setting with more waiting fits
first, then setting and id). It needs slurm/finish_first.before_rotation_20261215.py (the finish_first before the rotation).
Sections 6e-6g: a trickle of starts (6 settings, 16 slots, seeded finishes), a skewed start and a single waiting setting.
Dec 18 (stop rule, C4/C5): the context-30 10M fits rotate too, in band 1 (968 + min(6, place)); a 10M hybrid whose encoder exponent is
not 0 is in band 2 (975 + min(6, place)); within a band a point's seed-42 fits come first (probe_order). Section 7 checks these, the C4
backstop (stopped points' entries are moved aside and never restored) and that 10M network entries are only gpuv7 or gpuv12."""
import collections
import contextlib
import random
import hashlib
import importlib.util
import inspect
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if len(sys.argv) < 2:
    sys.exit("usage: test_finish_first_10m.py <folder holding tetcn.py>")
FOLDER = Path(sys.argv[1])
sys.path.insert(0, str(FOLDER))
import tetcn as T  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # Module-level code only defines things; the loop runs under __main__ only.
    return module


F = load("finish_first", ROOT / "slurm" / "finish_first.py")
# The backups of finish_first.py are kept on FarmShare only (not in the repository): without one, the checks that compare with it are skipped.
BACKUP_10M = ROOT / "slurm" / "finish_first.before_10m_20261203.py"
BACKUP_LEN16 = ROOT / "slurm" / "finish_first.before_len16_20261213.py"
B = load("finish_first_before", BACKUP_10M) if BACKUP_10M.exists() else None
A = load("page_audit", ROOT / "slurm" / "bench" / "page_audit.py")
assert F.T is T and (B is None or B.T is T)
checks = 0

# 1. The three lists of active 10M settings agree, and they are the stage's list of the planned settings.
from_page = {(d, m, 10_000_000, c) for d, m, c in A.RESUMED_10M_SETTINGS}
assert set(F.FINAL_10M_ACTIVE) == set(T.FINAL_10M_SETTINGS) == from_page, (sorted(F.FINAL_10M_ACTIVE), sorted(T.FINAL_10M_SETTINGS), sorted(from_page))
assert set(T.FINAL_10M_SETTINGS) <= set(T.FINAL_10M_PLANNED)
# Dec 13 (user: "Start all 12 now"): stage 3, all twelve planned settings in the three lists.
assert T.FINAL_10M_STAGE == 3 and len(F.FINAL_10M_ACTIVE) == 12 and set(T.FINAL_10M_SETTINGS) == set(T.FINAL_10M_PLANNED)
checks += 1

# 2. Active 10M network entries rank 990-998, context 15 before context 30 at the same work; with-XGBoost is 999.
for setting in sorted(F.FINAL_10M_ACTIVE):
    for cls in ("gpuv7", "gpuv12"):
        for minutes in (0.0, 1e3, 1e6, 1e9):
            priority = F.priority_of(cls, (*setting, "network"), minutes)
            # Dec 13 (user: "Prioritize TLS and QUIC fits over CC25"): TLS/QUIC 10M ranks 960-968, CC25 10M 990-998.
            low = 960 if setting[0] in F.GPU_FIRST_DATASETS else 990
            assert low <= priority <= low + 8, (setting, cls, minutes, priority)
    assert F.priority_of("gpuv7", (*setting[:3], 15, "network"), 1e6) < F.priority_of("gpuv7", (*setting[:3], 30, "network"), 1e6)
for setting in sorted(F.FINAL_10M_ACTIVE):
    assert F.priority_of("gpuv7", (*setting[:3], setting[3], "with_xgboost"), 1e6) == 999
checks += 1

# Dec 13 (length 16): for every queue state (1 to 90 fits waiting, one 10M setting each), the TLS/QUIC 10M network entries stay in 960-968.
for setting in sorted(F.FINAL_10M_ACTIVE):
    if setting[0] not in F.GPU_FIRST_DATASETS:
        continue
    for count in range(1, 91):
        minutes = count * T.final_cpu_minutes(setting[1], 10_000_000) * 8
        for cls in ("gpuv7", "gpuv12"):
            priority = F.priority_of(cls, (*setting, "network"), minutes)
            assert 960 <= priority <= 968, (setting, cls, count, priority)
            checks += 1

# 3. Context-30 1M network entries rank 950-989 and the non-10M priorities equal the backup's, over a grid of settings.
for dataset in ("tls_year22", "quic22", "cc25"):
    for name in ("tcn", "gdn", "transformer", "igdnte+te", "causal_igdnte+te", "gdntetcn+te+tcn"):
        for budget in (10_000, 100_000, 1_000_000):
            for context in (15, 30):
                for arm in ("network", "with_xgboost"):
                    for cls in ("gpuv7", "gpuv12", "gpuv10", "cpuv7"):
                        for minutes in (0.0, 5e2, 1e5):
                            new = F.priority_of(cls, (dataset, name, budget, context, arm), minutes)
                            old = B.priority_of(cls, (dataset, name, budget, context, arm), minutes) if B is not None else new
                            if cls.startswith("cpu") and arm == "with_xgboost":
                                # Dec 13 (user): CPU-class with-XGBoost entries run now: TLS/QUIC 950-973, CC25 975-998.
                                low = 950 if dataset in F.GPU_FIRST_DATASETS else 975
                                assert low <= new <= low + 23, ((dataset, name, budget, context, arm, cls, minutes), new)
                            else:
                                assert new == old, ((dataset, name, budget, context, arm, cls, minutes), new, old)
                            checks += 1
for minutes in (0.0, 5e4):
    priority = F.priority_of("gpuv7", ("tls_year22", "gdn", 1_000_000, 30, "network"), minutes)
    assert 950 <= priority <= 989, priority
# Dec 13: the length-16 change touches 10M only: the non-10M priorities equal those of the finish_first before it (the backup of
# Dec 13, slurm/finish_first.before_len16_20261213.py).
before_len16 = load("finish_first_before_len16", BACKUP_LEN16) if BACKUP_LEN16.exists() else None
if before_len16 is not None:
    for dataset in ("tls_year22", "quic22", "cc25"):
        for name in ("tcn", "gdn", "transformer", "igdnte+te", "causal_igdnte+te", "gdntetcn+te+tcn"):
            for budget in (10_000, 100_000, 1_000_000):
                for context in (15, 30):
                    for arm in ("network", "with_xgboost"):
                        for cls in ("gpuv7", "gpuv12", "cpuv7"):
                            for minutes in (0.0, 1e5):
                                assert F.priority_of(cls, (dataset, name, budget, context, arm), minutes) == \
                                    before_len16.priority_of(cls, (dataset, name, budget, context, arm), minutes), (dataset, name, budget, cls)
                                checks += 1
# A 10M setting that is not active is moved aside by the sweep (section 4), so its rank is never used.


# 4. The sweep, in a throwaway runs folder: the 10M rules and the old ones together.
scratch = FOLDER.parent / "unit_scratch" / "ff_runs"
if scratch.exists():
    shutil.rmtree(scratch)
(scratch / "queue").mkdir(parents=True)
(scratch / "claims").mkdir()
(scratch / "trials").mkdir()
(scratch / "registry.jsonl").write_text("")
real_root = T.RUNS_ROOT
T.RUNS_ROOT = scratch
try:
    cases = {  # name: (class, dataset, variant, budget, context, arm)
        "10m_gdn_tls_15": ("gpuv7", "tls_year22", "gdn", 10_000_000, 15, "network"),
        "10m_gdn_tls_30": ("gpuv7", "tls_year22", "gdn", 10_000_000, 30, "network"),
        "10m_igdnte_tls_15": ("gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, "network"),
        "10m_causal_quic_30": ("gpuv12", "quic22", "causal_igdnte+te", 10_000_000, 30, "network"),
        "10m_cc25_tcn_30": ("gpuv7", "cc25", "tcn", 10_000_000, 30, "network"),
        "10m_xgb_gdn_tls_15": ("gpuv7", "tls_year22", "gdn", 10_000_000, 15, "with_xgboost"),
        "1m_gdn_tls_30": ("gpuv7", "tls_year22", "gdn", 1_000_000, 30, "network"),
        "1m_cc25_gdntetcn_30": ("gpuv7", "cc25", "gdntetcn+te+tcn", 1_000_000, 30, "network"),
        "100k_xgb_tls_cpu": ("cpuv7", "tls_year22", "transformer", 100_000, 30, "with_xgboost"),
        "100k_xgb_tls_gpu": ("gpuv7", "tls_year22", "transformer", 100_000, 30, "with_xgboost"),
    }
    ids = {}
    for number, (name, (cls, dataset, variant, budget, context, arm)) in enumerate(cases.items()):
        identifier = f"{number:02d}" + "cd" * 11
        ids[identifier] = name
        directory = T.trial_dir(identifier)
        directory.mkdir(parents=True, exist_ok=True)
        spec = {"kind": "fit", "data": {"dataset": dataset, "context": context}, "model": {"_parameters": 1, "variant": variant},
                "train": {"learning_rates": {"all": 0.01}}, "seed": 1,
                "tags": {"stage": "final", "arm": arm, "variant": variant, "budget": budget, "context": context, "seed": 42, "split": 0},
                "resources": {"device": cls}}
        (directory / "spec.json").write_text(json.dumps(spec))
        (scratch / "queue" / f"500_{cls}_{identifier}.json").write_text(json.dumps({"id": identifier, "device": cls, "priority": 500}))
    F.sweep()
    where = {}
    for folder in scratch.iterdir():
        if folder.is_dir() and folder.name.startswith(("queue", "queue_paused")):
            for path in folder.glob("*.json"):
                identifier = path.name.split("_", 2)[2].rsplit(".", 1)[0]
                where[ids[identifier]] = (folder.name, int(path.name[:3]) if folder.name == "queue" else None)
    print("sweep results:", json.dumps(where, indent=1))
    # Dec 15 (rotation): a context-15 setting's only fit, waiting, is at position 0: 961.
    assert where["10m_gdn_tls_15"][0] == "queue" and where["10m_gdn_tls_15"][1] == 961
    # Dec 18 (C5(a)): context 30 takes turns in band 1 (968 + place): quic22 causal (quic22 sorts first) at place 0, tls gdn at place 1.
    assert where["10m_gdn_tls_30"][0] == "queue" and where["10m_gdn_tls_30"][1] == 969
    # Dec 13 (stage 3): the hybrid 10M settings are active too: queued, TLS/QUIC band. Dec 15 (rotation): both first fits are at place 0;
    # the GDN one comes first (equal waiting fits, then setting order), so the hybrid one is at position 1: 962.
    assert where["10m_igdnte_tls_15"][0] == "queue" and where["10m_igdnte_tls_15"][1] == 962
    assert where["10m_causal_quic_30"][0] == "queue" and where["10m_causal_quic_30"][1] == 968  # Dec 18: band 1, place 0.
    # Dec 13: TLS/QUIC 10M ahead of CC25 1M context 30; CPU-class with-XGBoost stays queued, its GPU-class entry is held.
    assert where["1m_cc25_gdntetcn_30"][0] == "queue" and 970 <= where["1m_cc25_gdntetcn_30"][1] <= 989
    assert where["10m_gdn_tls_30"][1] < where["1m_cc25_gdntetcn_30"][1]
    assert where["100k_xgb_tls_cpu"][0] == "queue" and 950 <= where["100k_xgb_tls_cpu"][1] <= 973
    assert where["100k_xgb_tls_gpu"][0] == "queue_paused_xgboost_20261125"
    checks += 4
    assert where["10m_cc25_tcn_30"][0] == "queue_paused_10m_20261203"  # CC25 10M stays paused (not in the 12).
    assert where["10m_xgb_gdn_tls_15"][0] == "queue_paused_xgboost_20261125"
    assert where["1m_gdn_tls_30"][0] == "queue" and 950 <= where["1m_gdn_tls_30"][1] <= 969
    checks += 7
finally:
    T.RUNS_ROOT = real_root
# 5. Dec 3 (item 1b): an entry of a setting that is active now comes back from the Dec 3 held folder with a 990-998 rank, and an
#    entry in the Nov 13 folder named exactly queue_paused_10m is never touched.
restore = FOLDER.parent / "unit_scratch" / "ff_restore"
if restore.exists():
    shutil.rmtree(restore)
for folder in ("queue", "claims", "trials", "queue_paused_10m_20261203", "queue_paused_10m"):
    (restore / folder).mkdir(parents=True)
(restore / "registry.jsonl").write_text("")


def write_fit(identifier, dataset, variant, budget, context, arm, device):
    directory = restore / "trials" / identifier[:2] / identifier
    directory.mkdir(parents=True)
    (directory / "spec.json").write_text(json.dumps({
        "kind": "fit", "data": {"dataset": dataset, "context": context}, "model": {"_parameters": 1, "variant": variant},
        "train": {"learning_rates": {"all": 0.01}}, "seed": 1, "resources": {"device": device},
        "tags": {"stage": "final", "arm": arm, "variant": variant, "budget": budget, "context": context, "seed": 42, "split": 0}}))
    return identifier


back = write_fit("ee" + "01" * 11, "tls_year22", "igdnte+te", 10_000_000, 15, "network", "gpuv12")
stays = write_fit("ef" + "02" * 11, "tls_year22", "igdnte+te", 10_000_000, 15, "network", "gpuv12")
(restore / "queue_paused_10m_20261203" / f"500_gpuv12_{back}.json").write_text(json.dumps({"id": back, "device": "gpuv12", "priority": 500}))
(restore / "queue_paused_10m" / f"500_gpuv12_{stays}.json").write_text(json.dumps({"id": stays, "device": "gpuv12", "priority": 500}))
real_root, real_active = T.RUNS_ROOT, set(F.FINAL_10M_ACTIVE)
T.RUNS_ROOT = restore
F.FINAL_10M_ACTIVE = real_active | {("tls_year22", "igdnte+te", 10_000_000, 15)}  # The setting is now active.
try:
    F.sweep()
    queued = {path.name.split("_", 2)[2].rsplit(".", 1)[0]: path.name for path in (restore / "queue").iterdir()}
    assert back in queued and int(queued[back][:3]) == 961, queued  # Dec 15 (rotation): the setting's first waiting fit, 961.
    assert not (restore / "queue_paused_10m_20261203" / f"500_gpuv12_{back}.json").exists()
    assert (restore / "queue_paused_10m" / f"500_gpuv12_{stays}.json").exists() and stays not in queued
    checks += 2
finally:
    T.RUNS_ROOT, F.FINAL_10M_ACTIVE = real_root, real_active


# 6. Dec 15 (rotation): the TLS/QUIC 10M context-15 settings take turns. A waiting fit of such a setting (no fresh claim, no result,
#    not on another cluster) ranks 961 + min(6, its position among all waiting fits of these settings; see expected_ranks). A claimed,
#    finished or remote entry keeps its file name and is never renamed.
ROTATING = [("tls_year22", "gdn", "gpuv7"), ("quic22", "gdn", "gpuv7"), ("tls_year22", "igdnte+te", "gpuv12"),
            ("quic22", "igdnte+te", "gpuv12"), ("tls_year22", "causal_igdnte+te", "gpuv12"), ("quic22", "causal_igdnte+te", "gpuv12")]
for dataset, variant, _ in ROTATING:
    assert (dataset, variant, 10_000_000, 15) in F.FINAL_10M_ACTIVE and F.rotates((dataset, variant, 10_000_000, 15, "network"))
for dataset, variant, _ in ROTATING:  # Dec 18 (C5(a)): context 30 of the same six settings rotates too.
    assert F.rotates((dataset, variant, 10_000_000, 30, "network"))
for setting in (("cc25", "gdn", 10_000_000, 15, "network"), ("tls_year22", "gdn", 1_000_000, 15, "network"),
                ("tls_year22", "gdn", 10_000_000, 15, "with_xgboost"), ("tls_year22", "gdn", 10_000_000, 60, "network")):
    assert not F.rotates(setting), setting
checks += 3

# 6a. priority_of: with a position, a rotating setting ranks 961 + min(6, position), whatever the work left and the class; without
#     one it is the rule of Dec 13. Everywhere else the position changes nothing (context 30, CC25, 1M, with-XGBoost, CPU).
#     The backup is REQUIRED: without it the comparisons below would be skipped silently.
BACKUP_ROTATION = ROOT / "slurm" / "finish_first.before_rotation_20261215.py"
assert BACKUP_ROTATION.exists(), (f"{BACKUP_ROTATION} is missing: copy the finish_first.py that runs before the rotation there "
                                  "(cp slurm/finish_first.py slurm/finish_first.before_rotation_20261215.py) and run the test again")
before_rotation = load("finish_first_before_rotation", BACKUP_ROTATION)
for dataset, variant, _ in ROTATING:
    for cls in ("gpuv7", "gpuv12"):
        for minutes in (0.0, 1e3, 1e6, 1e9):
            for position in range(60):
                assert F.priority_of(cls, (dataset, variant, 10_000_000, 15, "network"), minutes, position) == 961 + min(6, position)
                # Dec 18 (C5(a)): context 30 with a place is band 1: 968 + min(6, place); the encoder band 2 is 975 + min(6, place).
                assert F.priority_of(cls, (dataset, variant, 10_000_000, 30, "network"), minutes, position) == 968 + min(6, position)
                assert F.priority_of(cls, (dataset, variant, 10_000_000, 15, "network"), minutes, position, band=2) == 975 + min(6, position)
                assert F.priority_of(cls, (dataset, variant, 10_000_000, 30, "network"), minutes, position, band=2) == 975 + min(6, position)
                checks += 4
        # Without a place (a claimed or finished fit keeps its name) context 30 is the Dec 13 rule: 968 with three or more fits waiting.
        for count in range(3, 91):
            minutes = count * T.final_cpu_minutes(variant, 10_000_000) * 8
            assert F.priority_of(cls, (dataset, variant, 10_000_000, 30, "network"), minutes, None) == \
                F.priority_of(cls, (dataset, variant, 10_000_000, 30, "network"), minutes) == 968, (dataset, variant, count)
            checks += 1
for dataset in ("tls_year22", "quic22", "cc25"):
    for name in ("tcn", "gdn", "transformer", "igdnte+te", "causal_igdnte+te", "gdntetcn+te+tcn"):
        for budget in (10_000, 100_000, 1_000_000, 10_000_000):
            for context in (15, 30):
                for arm in ("network", "with_xgboost"):
                    for cls in ("gpuv7", "gpuv12", "gpuv10", "cpuv7"):
                        for minutes in (0.0, 5e2, 1e5, 1e7):
                            setting = (dataset, name, budget, context, arm)
                            plain = F.priority_of(cls, setting, minutes)
                            assert plain == before_rotation.priority_of(cls, setting, minutes), (setting, cls, minutes)
                            if not F.rotates(setting):
                                assert F.priority_of(cls, setting, minutes, 0) == plain == F.priority_of(cls, setting, minutes, 5), (setting, cls, minutes)
                            checks += 1
for minutes in (0.0, 1e6):  # CC25 10M (none is active) keeps 990-998 with or without a position.
    assert 990 <= F.priority_of("gpuv7", ("cc25", "gdn", 10_000_000, 15, "network"), minutes, 0) <= 998
# The worker's order, copied from tetcn.py worker_loop (kind "gpu"); the test fails if that line of tetcn.py changes.
WORKER_SORT = 'entries.sort(key=lambda p: (0 if p.name.split("_")[1] in preferred else 1, p.name.split("_")[0], p.name))'
assert WORKER_SORT in inspect.getsource(T.worker_loop)
GPU_ACCEPTED = ("gpuv13", "gpuv12", "gpuv11", "gpuv10", "gpuv9", "gpuv8", "gpuv7", "gpuv6", "gpuv5", "gpuv4", "gpu", "any", "gpuv2", "anyv2", "gpuv3", "anyv3", "gpuonly")
GPU_PREFERRED = ("gpuv13", "gpuv12", "gpuv11", "gpuv10", "gpuv9", "gpuv8", "gpuv7", "gpuv6", "gpuv5", "gpuv4", "gpuonly", "gpu", "gpuv2", "gpuv3")
checks += 1


def fit_id(label):
    return hashlib.sha256(label.encode()).hexdigest()[:24]


def new_root(name):
    root = FOLDER.parent / "unit_scratch" / name
    if root.exists():
        shutil.rmtree(root)
    for folder in ("queue", "claims", "trials"):
        (root / folder).mkdir(parents=True)
    (root / "registry.jsonl").write_text("")
    return root


def add_fit(root, label, cls, dataset, variant, budget, context, arm="network", prefix=967, state="waiting", split=0, seed=42,
            exponents=None):
    """One fit in a throwaway runs folder: its spec, the queue entry <prefix>_<cls>_<id>.json and the `queued` marker.
    state: waiting, running (a fresh claim) or finished (a result; the entry is still there).
    Dec 18: split, seed and exponents (the tag lr_exponents of a learning-rate point) are written to the spec's tags when given."""
    identifier = fit_id(label)
    directory = root / "trials" / identifier[:2] / identifier
    directory.mkdir(parents=True)
    tags = {"stage": "final", "arm": arm, "variant": variant, "budget": budget, "context": context, "seed": seed, "split": split}
    if exponents is not None:
        tags["lr_exponents"] = list(exponents)
    (directory / "spec.json").write_text(json.dumps({
        "kind": "fit", "data": {"dataset": dataset, "context": context}, "model": {"_parameters": 1, "variant": variant},
        "train": {"learning_rates": {"all": 0.01}}, "seed": 1, "resources": {"device": cls}, "tags": tags}))
    name = f"{prefix:03d}_{cls}_{identifier}.json"
    (root / "queue" / name).write_text(json.dumps({"id": identifier, "device": cls, "priority": prefix}))
    (directory / "queued").write_text(name)
    if state == "running":
        (root / "claims" / identifier).write_text("")
    if state == "finished":
        (directory / "result.json").write_text(json.dumps({"status": "ok"}))
    return identifier


def run_sweep(module, root):
    """One sweep of `module` (this finish_first or a backup) in the throwaway folder `root`; returns what it printed."""
    saved, printed = T.RUNS_ROOT, io.StringIO()
    T.RUNS_ROOT = root
    try:
        with contextlib.redirect_stdout(printed):
            module.sweep()
    finally:
        T.RUNS_ROOT = saved
    return printed.getvalue()


def listing(root):
    """{folder: sorted entry names} of every queue folder of a throwaway runs folder."""
    return {folder.name: sorted(os.listdir(folder)) for folder in sorted(root.iterdir()) if folder.is_dir() and folder.name.startswith("queue")}


def rank(root, identifier):
    names = [name for name in os.listdir(root / "queue") if name.endswith(f"_{identifier}.json")]
    assert len(names) == 1, (identifier, names)
    return int(names[0].split("_")[0])


def worker_order(root):
    """The queue as an ordinary GPU worker walks it."""
    names = [name for name in os.listdir(root / "queue") if name.endswith(".json") and name.split("_")[1] in GPU_ACCEPTED]
    names.sort(key=lambda name: (0 if name.split("_")[1] in GPU_PREFERRED else 1, name.split("_")[0], name))
    return names


def next_pick(root):
    """The entry a GPU worker with room for any fit takes next: the first one with no claim and no result."""
    for name in worker_order(root):
        identifier = name.split("_")[2][:-5]
        if not (root / "claims" / identifier).exists() and not (root / "trials" / identifier[:2] / identifier / "result.json").exists():
            return name, identifier
    return None, None


def rotating_entries(root):
    """{identifier: (setting, entry name)} of the local queue entries of rotating settings (F.setting_of reads T.RUNS_ROOT)."""
    saved, found = T.RUNS_ROOT, {}
    T.RUNS_ROOT = root
    try:
        for name in os.listdir(root / "queue"):
            if name.endswith(".json") and name.count("_") >= 2 and name.split("_")[1] != "remote":
                identifier = name.split("_", 2)[2][:-5]
                setting = F.setting_of(identifier)
                if setting is not None and F.rotates(setting):
                    found[identifier] = (setting, name)
    finally:
        T.RUNS_ROOT = saved
    return found


def remote_settings(root):
    """Settings of the `remote` markers of rotating settings (fits running on another cluster)."""
    saved, found = T.RUNS_ROOT, []
    T.RUNS_ROOT = root
    try:
        for name in os.listdir(root / "queue"):
            if name.count("_") >= 2 and name.split("_")[1] == "remote":
                setting = F.setting_of(name.split("_", 2)[2][:-5])
                if setting is not None and F.rotates(setting):
                    found.append(setting)
    finally:
        T.RUNS_ROOT = saved
    return found


def expected_ranks(root):
    """The Dec 15 rule, written out for the test: {identifier: rank} of every waiting rotating fit. Running = a fresh claim or a
    `remote` marker; a finished fit counts as nothing. place = running of its setting - the smallest running count among the rotating
    settings with a waiting fit + its index among its setting's waiting fits (by id). The fits are ordered by (place, -waiting fits of
    the setting, setting, id); rank = 961 + min(6, position in that order)."""
    running, waiting = collections.Counter(), collections.defaultdict(list)
    for setting in remote_settings(root):
        running[setting] += 1
    for identifier, (setting, _) in rotating_entries(root).items():
        claim = root / "claims" / identifier
        fresh = claim.exists() and time.time() - claim.stat().st_mtime < T.STALE_CLAIM_SECONDS
        if (root / "trials" / identifier[:2] / identifier / "result.json").exists():
            continue
        if fresh:
            running[setting] += 1
        else:
            waiting[setting].append(identifier)
    # Dec 18 (C5(a)): context 30 is its own band (968 + min(6, place)); no fit here is in the encoder band (no lr_exponents tag).
    expected = {}
    for band, first in ((0, 961), (1, 968)):
        lists = {s: identifiers for s, identifiers in waiting.items() if identifiers and (s[3] == 30) == (band == 1)}
        base = min((running[s] for s in lists), default=0)
        order = sorted((running[s] - base + place, -len(identifiers), s, identifier)
                       for s, identifiers in lists.items() for place, identifier in enumerate(sorted(identifiers)))
        expected.update({identifier: first + min(6, position) for position, (_, _, _, identifier) in enumerate(order)})
    return expected


def check_turns(root):
    """Every waiting rotating fit has the rank expected_ranks gives it. Returns the number checked."""
    expected = expected_ranks(root)
    for identifier, value in expected.items():
        assert rank(root, identifier) == value, (identifier, value, rank(root, identifier))
    return len(expected)


def renamed(printed):
    """The number of entries a sweep renamed, from its log line."""
    return int(printed.split(" renamed,")[0].split()[-1])


def snapshot(root):
    return {identifier: name for identifier, (_, name) in rotating_entries(root).items()}


def pick_round(root, count):
    """`count` starts in one window (no sweep between them): each takes the next entry a worker would take."""
    picks = []
    for _ in range(count):
        name, identifier = next_pick(root)
        (root / "claims" / identifier).write_text("")
        picks.append(identifier)
    return picks


# 6b. Six settings, ten waiting fits each, and two context-30 settings with four fits each. Nothing runs yet, so the first fit of each
#     setting is at place 0 and the six first fits take positions 0-5 (ranks 961-966); every other rotating fit shares 967.
turn = new_root("ff_rotation")
fits, owner = {}, {}
for dataset, variant, cls in ROTATING:
    fits[(dataset, variant)] = sorted(add_fit(turn, f"turn {dataset} {variant} {n}", cls, dataset, variant, 10_000_000, 15) for n in range(10))
    owner.update({identifier: (dataset, variant) for identifier in fits[(dataset, variant)]})
later = [add_fit(turn, f"turn30 {dataset} {variant} {n}", cls, dataset, variant, 10_000_000, 30, prefix=968)
         for dataset, variant, cls in (ROTATING[0], ROTATING[3]) for n in range(4)]
before = listing(turn)
printed = run_sweep(F, turn)
# The six first fits leave 967 (6 renames). Dec 18: the context-30 fits take turns too (band 1, 968 + place): of their 8 entries only the
# first of quic22 igdnte+te (quic22 sorts first) keeps 968, so 7 more are renamed: 13 in all.
assert renamed(printed) == 13, printed
firsts = {owner[identifier]: identifier for identifier in (min(ids) for ids in fits.values())}
assert len(firsts) == 6
for key, identifiers in fits.items():
    for identifier in identifiers:  # The `queued` marker follows the rename.
        assert (turn / "trials" / identifier[:2] / identifier / "queued").read_text() in os.listdir(turn / "queue")
    assert rank(turn, identifiers[0]) in range(961, 967), key
    assert all(rank(turn, identifier) == 967 for identifier in identifiers[1:]), key
checks += 1
assert sorted(rank(turn, identifier) for identifier in later) == [968, 969, 970, 971, 972, 973, 974, 974]  # Dec 18: band 1 places 0-7.
assert sorted(rank(turn, identifier) for identifier in firsts.values()) == [961, 962, 963, 964, 965, 966]
order = worker_order(turn)
assert {owner[name.split("_")[2][:-5]] for name in order[:6]} == set(fits)  # A worker's walk: one fit of each setting first.
assert {name.split("_")[0] for name in order[:6]} == {"961", "962", "963", "964", "965", "966"}
assert {name.split("_")[0] for name in order[6:60]} == {"967"} and all(968 <= int(name[:3]) <= 974 for name in order[60:]) and len(order) == 68
assert check_turns(turn) == 60 + 8  # Every waiting rotating fit of both contexts (68) has the rank of the rule.
checks += 2
printed = run_sweep(F, turn)  # (c) Nothing changed since the last sweep: nothing renamed.
assert " 0 renamed," in printed, printed
checks += 1

# Rounds: six starts in one window (a worker's walk), then a sweep. Each round starts one fit of every setting, GDN included. After a
# round, the six settings are level again: their next first fits move from 967 to 961-966 (6 renames).
all_picks = []
for number in range(3):
    picks = pick_round(turn, 6)
    all_picks += picks
    assert {owner[identifier] for identifier in picks} == set(fits), (number, picks)
    before_sweep = snapshot(turn)
    printed = run_sweep(F, turn)
    after_round = snapshot(turn)
    assert all(after_round[identifier] == before_sweep[identifier] for identifier in picks), number  # Claimed: names kept.
    assert renamed(printed) == 6, printed
    assert check_turns(turn) == 6 * (9 - number) + len(later), number  # 9, 8, 7 waiting per setting.
    checks += 3
# A fit that finishes while running: its setting's count drops from 3 to 2, so it is the least-run setting. The waiting fits move: the
# sweep renames some entries (the test checks the rule and that claimed or finished entries keep their names).
key = ("tls_year22", "gdn")
done = next(identifier for identifier in all_picks if owner[identifier] == key)
(turn / "trials" / done[:2] / done / "result.json").write_text(json.dumps({"status": "ok"}))
(turn / "claims" / done).unlink()
done_entry = next(path.name for path in (turn / "queue").iterdir() if path.name.endswith(f"_{done}.json"))
(turn / "queue" / done_entry).unlink()
printed = run_sweep(F, turn)
assert check_turns(turn) == 7 * 6 + len(later)
assert renamed(printed) <= 14, printed
checks += 2
# A fit that finishes while it waits (its entry is still queued): the entry keeps its name; the rule holds for the rest.
key = ("quic22", "igdnte+te")
waiting_one = next(identifier for identifier in fits[key] if not (turn / "claims" / identifier).exists()
                   and not (turn / "trials" / identifier[:2] / identifier / "result.json").exists())
(turn / "trials" / waiting_one[:2] / waiting_one / "result.json").write_text(json.dumps({"status": "ok"}))
kept_name = next(name for name in os.listdir(turn / "queue") if name.endswith(f"_{waiting_one}.json"))
printed = run_sweep(F, turn)
assert kept_name in os.listdir(turn / "queue")
assert check_turns(turn) == 7 * 6 - 1 + len(later)
checks += 2
# A finished fit whose entry is still queued while its claim remains (its worker's unlink missed a renamed file): not counted, not renamed.
key = ("quic22", "causal_igdnte+te")
finished_claimed = next(identifier for identifier in all_picks if owner[identifier] == key)
(turn / "trials" / finished_claimed[:2] / finished_claimed / "result.json").write_text(json.dumps({"status": "ok"}))
kept_name = next(name for name in os.listdir(turn / "queue") if name.endswith(f"_{finished_claimed}.json"))
printed = run_sweep(F, turn)
assert kept_name in os.listdir(turn / "queue"), printed
assert check_turns(turn) == 7 * 6 - 1 + len(later)
checks += 2
# A claim that went stale (its worker died): the fit waits again, and the rule counts it as waiting.
key = ("quic22", "gdn")
lost = next(identifier for identifier in all_picks if owner[identifier] == key)
stale = time.time() - T.STALE_CLAIM_SECONDS - 60
os.utime(turn / "claims" / lost, (stale, stale))
printed = run_sweep(F, turn)
assert check_turns(turn) == 7 * 6 - 1 + 1 + len(later), printed
printed = run_sweep(F, turn)
assert " 0 renamed," in printed, printed
checks += 2


# 6c. Unequal starts: the settings already run different numbers of fits. The least-run setting's first fit is at position 0 (961); a
#     setting with six more running fits than the least-run one has all its fits past position 6 (967).
def running_case(name, running, waiting):
    global checks
    root = new_root(name)
    members = {}
    for (dataset, variant, cls), count_running, count_waiting in zip(ROTATING, running, waiting):
        members[(dataset, variant)] = [add_fit(root, f"{name} run {dataset} {variant} {n}", cls, dataset, variant, 10_000_000, 15, state="running")
                                       for n in range(count_running)]
        members[(dataset, variant)] += [add_fit(root, f"{name} wait {dataset} {variant} {n}", cls, dataset, variant, 10_000_000, 15)
                                        for n in range(count_waiting)]
    owners = {identifier: key for key, identifiers in members.items() for identifier in identifiers}
    printed = run_sweep(F, root)
    assert check_turns(root) == sum(waiting), name
    assert "turns (running, waiting)" in printed, printed
    checks += 2
    return root, members, owners


root, members, owners = running_case("six_running", (6, 6, 6, 6, 6, 6), (5, 5, 5, 5, 5, 5))
firsts = {key: rank(root, min(identifier for identifier in identifiers if not (root / "claims" / identifier).exists()))
          for key, identifiers in members.items()}
assert sorted(firsts.values()) == [961, 962, 963, 964, 965, 966], firsts  # Level: the six first fits take positions 0-5.
picks = pick_round(root, 6)
assert {owners[identifier] for identifier in picks} == set(members), picks  # One start per setting.
root, members, owners = running_case("unequal_running", (0, 6, 1, 2, 3, 5), (8, 8, 8, 8, 8, 8))
firsts = {key: rank(root, min(identifier for identifier in identifiers if not (root / "claims" / identifier).exists()))
          for key, identifiers in members.items()}
assert firsts[("tls_year22", "gdn")] == 961, firsts  # Running 0: the least-run setting's first fit is at position 0.
assert firsts[("quic22", "gdn")] == 967, firsts  # Running 6, six more than the least-run setting: all its fits are past position 6.
picks = pick_round(root, 6)
assert owners[picks[0]] == ("tls_year22", "gdn")
checks += 4

# 6d. (b) A setting with only running fits does not shift the others; (e) a `remote` marker is not touched and is not waiting;
#     (d) context 30 and CC25 as before. The same folder is swept by the finish_first before the rotation: every entry outside the six
#     rotating settings must end with the same name in the same folder.
def build_mixed(name):
    root, made = new_root(name), {}
    made["only_running"] = [add_fit(root, f"mixed a {n}", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, prefix=prefix, state="running")
                            for n, prefix in enumerate((967, 967, 990))]  # 990: claimed before its first sweep.
    made["two_running"] = [add_fit(root, f"mixed b run {n}", "gpuv12", "quic22", "causal_igdnte+te", 10_000_000, 15, state="running") for n in range(2)]
    made["two_running_waiting"] = sorted(add_fit(root, f"mixed b wait {n}", "gpuv12", "quic22", "causal_igdnte+te", 10_000_000, 15) for n in range(3))
    for label, (dataset, variant, cls) in (("tls_gdn", ROTATING[0]), ("quic_gdn", ROTATING[1]), ("quic_igdnte", ROTATING[3]), ("tls_causal", ROTATING[4])):
        made[label] = sorted(add_fit(root, f"mixed {label} {n}", cls, dataset, variant, 10_000_000, 15) for n in range(5))
    # A TLS GDN context-15 fit running on another cluster: the broker's marker, no entry of its own class in queue/.
    away = add_fit(root, "mixed remote", "gpuv7", "tls_year22", "gdn", 10_000_000, 15)
    next(path for path in (root / "queue").iterdir() if path.name.endswith(f"_{away}.json")).unlink()
    (root / "queue" / f"967_remote_{away}.json").write_text(json.dumps({"id": away, "device": "remote", "priority": 967, "site": "test"}))
    made["remote"] = away
    made["ctx30"] = [add_fit(root, f"mixed 30 {dataset} {variant} {n}", cls, dataset, variant, 10_000_000, 30, prefix=500,
                             state="running" if n == 0 else "waiting") for dataset, variant, cls in ROTATING for n in range(5)]
    made["other"] = [add_fit(root, "mixed cc25 1m", "gpuv7", "cc25", "gdntetcn+te+tcn", 1_000_000, 30, prefix=500),
                     add_fit(root, "mixed cc25 1m run", "gpuv7", "cc25", "gdntetcn+te+tcn", 1_000_000, 30, prefix=500, state="running"),
                     add_fit(root, "mixed tls 1m", "gpuv7", "tls_year22", "gdn", 1_000_000, 30, prefix=500),
                     add_fit(root, "mixed tls 1m igdnte", "gpuv12", "tls_year22", "igdnte+te", 1_000_000, 15, prefix=500),
                     add_fit(root, "mixed cc25 10m", "gpuv7", "cc25", "tcn", 10_000_000, 30, prefix=500),
                     add_fit(root, "mixed xgb 10m", "gpuv7", "tls_year22", "gdn", 10_000_000, 15, arm="with_xgboost", prefix=500),
                     add_fit(root, "mixed xgb cpu", "cpuv7", "tls_year22", "transformer", 100_000, 30, arm="with_xgboost", prefix=500),
                     add_fit(root, "mixed cpu 100k", "cpuv7", "quic22", "tcn", 100_000, 15, prefix=500),
                     add_fit(root, "mixed cpu 10k ctx30", "cpuv7", "cc25", "transformer", 10_000, 30, prefix=500)]
    return root, made


mixed, made = build_mixed("ff_rotation_mixed")
start = listing(mixed)
marker = mixed / "queue" / f"967_remote_{made['remote']}.json"
marker_before = (marker.read_bytes(), marker.stat().st_mtime_ns)
printed = run_sweep(F, mixed)
names = set(os.listdir(mixed / "queue"))
for identifier in made["only_running"] + made["two_running"]:  # (b) Running fits: the same file names as before the sweep.
    assert [name for name in start["queue"] if name.endswith(f"_{identifier}.json")][0] in names, identifier
assert marker.exists() and (marker.read_bytes(), marker.stat().st_mtime_ns) == marker_before  # (e)
assert check_turns(mixed) == 3 + 5 * 4 + 6 * 4  # Every waiting rotating fit has the rank of the rule (remote marker counted as running; Dec 18: + the context-30 waiting fits).
checks += 6
ctx30 = {name.split("_")[2][:-5]: name for name in names if name.split("_")[2][:-5] in set(made["ctx30"])}
# Dec 18 (C5(a)): a claimed context-30 fit keeps its name (500_); the waiting ones take band 1 (968-974). made["ctx30"] has the
# first fit of each rotating setting running (every fifth entry).
running_ctx30 = set(made["ctx30"][::5])
assert len(ctx30) == 30 and len(running_ctx30) == 6
assert all(ctx30[i].startswith("500_") for i in running_ctx30), sorted(ctx30.values())
assert all(968 <= int(ctx30[i][:3]) <= 974 for i in ctx30 if i not in running_ctx30), sorted(ctx30.values())  # (d)
assert 970 <= rank(mixed, made["other"][0]) <= 989 and 950 <= rank(mixed, made["other"][2]) <= 969
checks += 2
after = listing(mixed)
printed = run_sweep(F, mixed)  # (c) again, with running fits, a marker and held entries in the folder.
assert " 0 renamed," in printed and listing(mixed) == after and (marker.read_bytes(), marker.stat().st_mtime_ns) == marker_before, printed
checks += 1
twin, twin_made = build_mixed("ff_rotation_mixed_before")
assert twin_made == made
run_sweep(before_rotation, twin)
run_sweep(before_rotation, twin)
rotating = set(made["only_running"] + made["two_running"] + made["two_running_waiting"] + made["tls_gdn"] + made["quic_gdn"]
               + made["quic_igdnte"] + made["tls_causal"] + made["ctx30"])  # Dec 18: context 30 rotates too (checked above).
new_names, old_names = listing(mixed), listing(twin)
assert set(new_names) == set(old_names), (sorted(new_names), sorted(old_names))
for folder in new_names:
    outside = lambda names: [name for name in names if name.split("_")[2][:-5] not in rotating]  # noqa: E731
    assert outside(new_names[folder]) == outside(old_names[folder]), (folder, outside(new_names[folder]), outside(old_names[folder]))
    checks += 1


# 6e. Trickle: six settings with 24 waiting fits each and 16 slots. Each window: a sweep, then up to `per_window` starts (the worker's walk,
#     next_pick; never more than 16 running), then each running fit finishes with probability 0.25 (seeded). Until 120 starts.
#     Checks: every setting gets 0.6x to 1.4x of an even share; both GDN settings start within the first 12 starts; a window with no start
#     and no finish renames nothing; check_turns holds after every sweep.
SLOTS, FINISH_P, STARTS = 16, 0.25, 120


def finish_fit(root, identifier):
    (root / "trials" / identifier[:2] / identifier / "result.json").write_text(json.dumps({"status": "ok"}))
    (root / "claims" / identifier).unlink()
    next(path for path in (root / "queue").iterdir() if path.name.endswith(f"_{identifier}.json")).unlink()


def trickle(per_window, seed):
    root = new_root(f"trickle_{per_window}")
    owner = {}
    for dataset, variant, cls in ROTATING:
        for n in range(24):
            owner[add_fit(root, f"trickle {per_window} {dataset} {variant} {n}", cls, dataset, variant, 10_000_000, 15)] = (dataset, variant)
    rng = random.Random(seed)
    starts, windows, renames, last_changed = [], 0, [], True
    while len(starts) < STARTS:
        printed = run_sweep(F, root)
        count = renamed(printed)
        renames.append(count)
        if not last_changed:
            assert count == 0, (per_window, windows, printed)
        check_turns(root)
        started = 0
        for _ in range(per_window):
            if len(os.listdir(root / "claims")) >= SLOTS:
                break
            _, identifier = next_pick(root)
            if identifier is None:
                break
            (root / "claims" / identifier).write_text("")
            starts.append(owner[identifier])
            started += 1
        finished = 0
        for identifier in sorted(os.listdir(root / "claims")):
            if rng.random() < FINISH_P:
                finish_fit(root, identifier)
                finished += 1
        last_changed = started > 0 or finished > 0
        windows += 1
    return starts, windows, renames


for per_window, seed in ((1, 101), (2, 102), (3, 103), (6, 104)):
    starts, windows, renames = trickle(per_window, seed)
    counts = collections.Counter(starts)
    share = len(starts) / len(ROTATING)
    for dataset, variant, _ in ROTATING:
        assert 0.6 * share <= counts[(dataset, variant)] <= 1.4 * share, (per_window, dict(counts))
    assert ("tls_year22", "gdn") in starts[:12] and ("quic22", "gdn") in starts[:12], (per_window, starts[:12])
    print(f"trickle {per_window} start(s) per window: {len(starts)} starts in {windows} windows; "
          + ", ".join(f"{d} {v} {counts[(d, v)]}" for d, v, _ in ROTATING)
          + f"; renamed per sweep: max {max(renames)}, mean {sum(renames) / len(renames):.1f}")
    checks += 3

# 6f. Skewed: the hybrids have 4 running and 2 waiting each; the two GDN settings 0 running and 40 waiting each. One start per window, no
#     finish. GDN takes the next starts until its running counts reach the hybrids' 4 each; at equal counts the setting with more waiting
#     fits goes first, so GDN takes one more start before a hybrid does.
skew = new_root("skew")
skew_owner = {}
for dataset, variant, cls in ROTATING:
    running_count, waiting_count = (0, 40) if variant == "gdn" else (4, 2)
    for n in range(running_count):
        add_fit(skew, f"skew run {dataset} {variant} {n}", cls, dataset, variant, 10_000_000, 15, state="running")
    for n in range(waiting_count):
        skew_owner[add_fit(skew, f"skew wait {dataset} {variant} {n}", cls, dataset, variant, 10_000_000, 15)] = (dataset, variant)
run_sweep(F, skew)
seq = []
for window in range(12):
    _, identifier = next_pick(skew)
    (skew / "claims" / identifier).write_text("")
    seq.append(skew_owner[identifier])
    run_sweep(F, skew)
assert collections.Counter(seq[:8]) == {("tls_year22", "gdn"): 4, ("quic22", "gdn"): 4}, seq[:8]
assert any(variant != "gdn" for _, variant in seq[8:11]), seq  # A hybrid starts once the GDN counts reach the hybrids' level.
checks += 2
print("skewed (hybrids 4 running, GDN 0 running; 1 start per window): starts", [f"{d} {v}" for d, v in seq])

# 6g. One setting with waiting fits: its waiting fits take positions 0, 1, ... whatever the other settings run, and whatever it runs itself
#     (the least-run setting among those with waiting fits is its own).
for label, own_running, others_running in (("alone", 0, {}), ("own running", 3, {}), ("others running", 3, {("quic22", "igdnte+te"): 5})):
    root = new_root(f"single_{label.replace(' ', '_')}")
    for n in range(own_running):
        add_fit(root, f"single {label} own {n}", "gpuv7", "tls_year22", "gdn", 10_000_000, 15, state="running")
    for (dataset, variant), count in others_running.items():
        for n in range(count):
            add_fit(root, f"single {label} other {n}", "gpuv12", dataset, variant, 10_000_000, 15, state="running")
    waiting = sorted(add_fit(root, f"single {label} wait {n}", "gpuv7", "tls_year22", "gdn", 10_000_000, 15) for n in range(10))
    run_sweep(F, root)
    assert [rank(root, identifier) for identifier in waiting] == [961, 962, 963, 964, 965, 966, 967, 967, 967, 967], label
    assert check_turns(root) == 10
    checks += 2

# 7. Dec 18 (C5(a), C5(b), C5(c), C4): the encoder check, probe first within a point, the stopped-point backstop, and the classes.
#    lr_exponents follow sorted(final_groups): for the hybrids the encoder comes first, then the GDN part.
assert T.final_groups("igdnte+te") == ["encoder", "gdn"] and T.final_groups("causal_igdnte+te") == ["encoder", "gdn"]
assert T.final_groups("gdn") == ["all"]
assert F.FINAL_10M_ENCODER_LAST is True and F.ROTATION_BANDS == {0: 961, 1: 968, 2: 975}
HYBRID = ("tls_year22", "igdnte+te", 10_000_000, 15, "network")
assert F.fit_band(HYBRID, (1, 0)) == 2 and F.fit_band(HYBRID, (-2, 0)) == 2  # The encoder exponent is not 0.
assert F.fit_band(HYBRID, (0, 1)) == 0 and F.fit_band(HYBRID, (0, 0)) == 0 and F.fit_band(HYBRID, ()) == 0  # GDN part only, or none.
assert F.fit_band((*HYBRID[:3], 30, "network"), (0, 0)) == 1 and F.fit_band((*HYBRID[:3], 30, "network"), (1, 0)) == 2
assert F.fit_band(("tls_year22", "gdn", 10_000_000, 15, "network"), (1,)) == 0  # One group: no encoder check.
assert F.fit_band((*HYBRID[:4], "with_xgboost"), (1, 0)) == 0 and F.fit_band(("cc25", "igdnte+te", 10_000_000, 15, "network"), (1, 0)) == 0
F.FINAL_10M_ENCODER_LAST = False
try:
    assert F.fit_band(HYBRID, (1, 0)) == 0  # Switched off: the encoder fit is in its context's band.
finally:
    F.FINAL_10M_ENCODER_LAST = True
checks += 9

# 7a. C5(b): the encoder-check fits of both contexts rank after every other waiting 10M fit of the six settings; context 15 comes first.
root = new_root("ff_encoder")
plain15 = [add_fit(root, f"enc plain15 {n}", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, split=n, exponents=(0, 0)) for n in range(3)]
enc15 = [add_fit(root, f"enc e15 {n}", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, split=n, exponents=(1, 0)) for n in range(2)]
gdn_part15 = add_fit(root, "enc gdn part", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, exponents=(0, 1))
plain30 = [add_fit(root, f"enc plain30 {n}", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 30, exponents=(0, 0)) for n in range(2)]
enc30 = add_fit(root, "enc e30", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 30, exponents=(-1, 0))
gdn_only = add_fit(root, "enc gdn only", "gpuv7", "tls_year22", "gdn", 10_000_000, 15, exponents=(1,))
run_sweep(F, root)
assert sorted(rank(root, i) for i in enc15) == [975, 976], [rank(root, i) for i in enc15]
assert rank(root, enc30) == 977, rank(root, enc30)
others = plain15 + [gdn_part15] + plain30 + [gdn_only]
assert all(rank(root, i) < 975 for i in others), sorted(rank(root, i) for i in others)
assert all(968 <= rank(root, i) <= 974 for i in plain30) and all(961 <= rank(root, i) <= 967 for i in plain15 + [gdn_part15, gdn_only])
checks += 4
# Alone, an encoder-check fit is still queued and takes the band's first place: it runs when nothing else waits (no idle GPU).
alone = new_root("ff_encoder_alone")
only = add_fit(alone, "enc alone", "gpuv12", "quic22", "igdnte+te", 10_000_000, 15, exponents=(2, 0))
printed = run_sweep(F, alone)
assert rank(alone, only) == 975, rank(alone, only)
# Dec 18 (review fix): the log's "first" line gives the setting's band (975 here, not the context-15 band 961).
assert "(975, ('quic22', 'igdnte+te', 10000000, 15)" in printed, printed
checks += 2
# 7a2. Dec 18 (review fix): running fits are counted per band. The encoder-check fit running here is band 2, so it does not move the plain
#      fits' places in band 0. The igdnte setting (3 plain waiting, 0 running in band 0) and quic22 gdn (1 waiting) share place 0; the igdnte
#      fits take places 0, 1, 2 and the gdn fit place 0: ranks 961 (igdnte), 962 (gdn at position 1), 963 and 964 (igdnte).
band_root = new_root("ff_encoder_running")
add_fit(band_root, "band running enc", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, exponents=(1, 0), state="running")
band_plain = [add_fit(band_root, f"band plain {n}", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, split=n, exponents=(0, 0))
              for n in range(3)]
band_gdn = add_fit(band_root, "band quic gdn", "gpuv7", "quic22", "gdn", 10_000_000, 15, exponents=(0,))
# An encoder-check fit running on another cluster (a `remote` marker) is band 2 as well.
band_remote = add_fit(band_root, "band remote enc", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, exponents=(1, 0))
next(p for p in (band_root / "queue").iterdir() if p.name.endswith(f"_{band_remote}.json")).unlink()
(band_root / "queue" / f"967_remote_{band_remote}.json").write_text(json.dumps({"id": band_remote, "device": "remote", "priority": 967, "site": "test"}))
run_sweep(F, band_root)
assert [rank(band_root, i) for i in band_plain] == [961, 963, 964], [rank(band_root, i) for i in band_plain]
assert rank(band_root, band_gdn) == 962, rank(band_root, band_gdn)
checks += 2

# 7b. C5(c): probe first within a point. Three points of one GDN setting: seed 42 (one per split) and seed 43 (four splits each).
root = new_root("ff_probe")
every = []
for exponent in (0, 1, 2):
    for seed, count in ((42, 5), (43, 4)):
        for split in range(count):
            every.append(add_fit(root, f"probe {exponent} {seed} {split}", "gpuv7", "tls_year22", "gdn", 10_000_000, 15,
                                 split=split, seed=seed, exponents=(exponent,)))
saved_root, T.RUNS_ROOT = T.RUNS_ROOT, root  # The spec tags are read from the throwaway folder (F.fit_tags).
try:
    order = F.probe_order(list(reversed(every)))  # The input order does not matter.
    assert order == F.probe_order(every)
    assert all(F.fit_tags(i)[1] == 42 for i in order[:15]), "the 15 probes come first"
    assert [F.fit_tags(i)[0] for i in order[:6]] == [0, 0, 0, 1, 1, 1]  # Split 0 of each point, then split 1 of each point.
    for exponent in (0, 1, 2):
        ids = [i for i in every if F.fit_tags(i)[2] == (exponent,)]
        probes = [order.index(i) for i in ids if F.fit_tags(i)[1] == 42]
        others = [order.index(i) for i in ids if F.fit_tags(i)[1] == 43]
        assert max(probes) < min(others), exponent
    # Dec 18 (review fix): after the 15 probes, the other fits come point by point: the start point (exponent 0) first, then 1, then 2.
    assert [F.fit_tags(i)[2] for i in order[15:27]] == [(0,)] * 4 + [(1,)] * 4 + [(2,)] * 4, [F.fit_tags(i)[2] for i in order[15:27]]
finally:
    T.RUNS_ROOT = saved_root
run_sweep(F, root)
assert [rank(root, i) for i in order[:8]] == [961, 962, 963, 964, 965, 966, 967, 967], [rank(root, i) for i in order[:8]]
checks += 6

# 7c. C4 backstop: an unclaimed entry of a stopped point's fit leaves the queue, a fit with a fresh claim keeps its entry until the claim is
#     stale, a finished fit keeps its entry, and a held entry of a stopped fit is never brought back. The stop record is the driver's own
#     (studies/final_tls_year22/stopped_points.jsonl); the trials of the point are listed in trials.jsonl.
root = new_root("ff_stop")
stop_point = (1, 0)
stopped_fits = [add_fit(root, f"stop {n}", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, split=n, exponents=stop_point)
                for n in range(4)]
claimed_fit = add_fit(root, "stop claimed", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, exponents=stop_point, state="running")
finished_fit = add_fit(root, "stop finished", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, exponents=stop_point, state="finished")
live_fit = add_fit(root, "stop other point", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, exponents=(0, 0))
held_fit = add_fit(root, "stop held", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, exponents=stop_point)
(root / "queue_paused_10m_20261203").mkdir()
held_name = next(p.name for p in (root / "queue").iterdir() if p.name.endswith(f"_{held_fit}.json"))
os.rename(root / "queue" / held_name, root / "queue_paused_10m_20261203" / held_name)
# Dec 18 (review fixes, exclusions): a stopped fit with a coord journal keeps its entry; a stopped fit with a `remote` marker keeps its
# entry and the marker is never moved; a stopped fit's entry held in the context-30 folder is not restored.
journal_fit = add_fit(root, "stop journal", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, split=5, exponents=stop_point)
(root / "coord" / "journal").mkdir(parents=True)
(root / "coord" / "journal" / f"{journal_fit}.json").write_text(json.dumps({"state": "restored"}))
remote_fit = add_fit(root, "stop remote", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, split=6, exponents=stop_point)
remote_marker = f"950_remote_{remote_fit}.json"
(root / "queue_paused_10m_20261203" / remote_marker).write_text(json.dumps({"id": remote_fit, "device": "remote", "priority": 950, "site": "test"}))
ctx30_fit = add_fit(root, "stop ctx30", "gpuv12", "tls_year22", "igdnte+te", 10_000_000, 15, split=7, exponents=stop_point)
ctx30_name = next(p.name for p in (root / "queue").iterdir() if p.name.endswith(f"_{ctx30_fit}.json"))
(root / "queue_paused_ctx30_20261124").mkdir()
os.rename(root / "queue" / ctx30_name, root / "queue_paused_ctx30_20261124" / ctx30_name)
study = root / "studies" / "final_tls_year22"
study.mkdir(parents=True)
(study / "stopped_points.jsonl").write_text(json.dumps({"cell": ["igdnte+te", 10_000_000, 15], "exponents": list(stop_point),
                                                       "rule": T.FINAL_STOP_RULE}) + "\n")
rows = [{"id": i, "tags": {"stage": "final", "arm": "network", "variant": "igdnte+te", "budget": 10_000_000, "context": 15,
                           "lr_exponents": list(exponents)}}
        for i, exponents in [(i, stop_point) for i in stopped_fits + [claimed_fit, finished_fit, held_fit, journal_fit, remote_fit, ctx30_fit]]
        + [(live_fit, (0, 0))]]
(study / "trials.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
printed = run_sweep(F, root)
gone = set(os.listdir(root / T.FINAL_STOP_FOLDER))
assert all(any(name.endswith(f"_{i}.json") for name in gone) for i in stopped_fits), sorted(gone)
assert " 4 stopped-point entries moved aside" in printed, printed
queued = set(os.listdir(root / "queue"))
assert any(name.endswith(f"_{claimed_fit}.json") for name in queued)  # A fresh claim keeps its entry.
assert any(name.endswith(f"_{finished_fit}.json") for name in queued)  # A finished fit keeps its entry.
assert any(name.endswith(f"_{live_fit}.json") for name in queued)  # Another point's fit is not touched.
assert held_name in os.listdir(root / "queue_paused_10m_20261203") and held_name not in queued  # Never brought back.
assert not any(name.endswith(f"_{i}.json") for name in queued for i in stopped_fits)
assert any(name.endswith(f"_{journal_fit}.json") for name in queued)  # A coord journal keeps its entry.
assert any(name.endswith(f"_{remote_fit}.json") for name in queued)  # A fit with a `remote` marker keeps its entry (C4 uses remote_ids).
assert remote_marker in os.listdir(root / "queue_paused_10m_20261203")  # The `remote` marker is never moved.
assert any(name.endswith(f"_{ctx30_fit}.json") for name in os.listdir(root / "queue_paused_ctx30_20261124"))  # Not restored.
checks += 10
stale = time.time() - T.STALE_CLAIM_SECONDS - 60
os.utime(root / "claims" / claimed_fit, (stale, stale))  # Its worker died: once the claim is stale the entry leaves the queue too.
run_sweep(F, root)
assert any(name.endswith(f"_{claimed_fit}.json") for name in os.listdir(root / T.FINAL_STOP_FOLDER))
assert held_name in os.listdir(root / "queue_paused_10m_20261203")
assert any(name.endswith(f"_{journal_fit}.json") for name in os.listdir(root / "queue"))  # Still kept after two sweeps.
assert any(name.endswith(f"_{remote_fit}.json") for name in os.listdir(root / "queue"))
assert remote_marker in os.listdir(root / "queue_paused_10m_20261203")
assert any(name.endswith(f"_{ctx30_fit}.json") for name in os.listdir(root / "queue_paused_ctx30_20261124"))
checks += 6
# 7e. Dec 18 (review fix, C4 reader): a stopped_points.jsonl or trials.jsonl that cannot be read right now (here a partial last line) is not
#     fatal. The sweep logs one line and still runs, the previous ids are returned, the cache key is kept, and once the file is whole the ids
#     are read again. File times are set by hand, so the cache key changes on each write.
def set_mtime(path, seconds):
    os.utime(path, ns=(seconds * 10**9, seconds * 10**9))


def trial_row(label):
    return json.dumps({"id": fit_id(label), "tags": {"stage": "final", "arm": "network", "variant": "igdnte+te", "budget": 10_000_000,
                                                     "context": 15, "lr_exponents": [1, 0]}}) + "\n"


read_root = new_root("ff_stop_read")
read_study = read_root / "studies" / "final_tls_year22"
read_study.mkdir(parents=True)
(read_study / "stopped_points.jsonl").write_text(json.dumps({"cell": ["igdnte+te", 10_000_000, 15], "exponents": [1, 0],
                                                            "rule": T.FINAL_STOP_RULE}) + "\n")
read_trials = read_study / "trials.jsonl"
read_trials.write_text(trial_row("read one"))
set_mtime(read_trials, 100)
saved_root, saved_stopped = T.RUNS_ROOT, dict(F._STOPPED)
T.RUNS_ROOT = read_root
try:
    F._STOPPED.update(key=None, ids=set())
    first_ids = F.stopped_fit_ids()
    assert first_ids == {fit_id("read one")}, first_ids
    good_key = F._STOPPED["key"]
    read_trials.write_text(trial_row("read one") + '{"id": "partial')  # A partial line, as when the driver is appending.
    set_mtime(read_trials, 200)
    printed = run_sweep(F, read_root)  # The sweep is not aborted.
    assert "stopped points not re-read" in printed and " entries, " in printed, printed
    assert F.stopped_fit_ids() == first_ids and F._STOPPED["key"] == good_key  # Previous ids, key kept: the next sweep retries.
    read_trials.write_text(trial_row("read one") + trial_row("read two"))
    set_mtime(read_trials, 300)
    assert F.stopped_fit_ids() == {fit_id("read one"), fit_id("read two")}
finally:
    T.RUNS_ROOT = saved_root
    F._STOPPED.update(saved_stopped)
checks += 4

# 7d. The 10M network entries are gpuv7 or gpuv12 entries only, and no CPU plan allows a 10M fit on CPU.
for dataset in ("tls_year22", "quic22"):
    for variant in ("gdn", "igdnte+te", "causal_igdnte+te"):
        assert T.final_cpu_plan(dataset, {"budget": 10_000_000, "variant": variant})[1] is False, (dataset, variant)
        checks += 1
ten_m = set(rotating) | set(made["ctx30"])
for name in os.listdir(mixed / "queue"):
    identifier = name.split("_", 2)[2][:-5]
    if identifier in ten_m:
        assert name.split("_")[1] in ("gpuv7", "gpuv12"), name
        checks += 1

print(f"ok: finish_first 10M checks pass ({checks} priority comparisons with the backup module, sweep in a throwaway folder)")
