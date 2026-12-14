"""Dec 3 (user, Dec 3 2026): checks of the 10M rules of slurm/finish_first.py, without starting its loop.
Run: .venv/bin/python slurm/bench/test_finish_first_10m.py <folder holding the tetcn.py to test>
The sweep runs in a throwaway runs folder under <folder>/../unit_scratch (never the real runs root). Non-10M priorities are
compared with slurm/finish_first.before_10m_20261203.py (the backup, same tetcn)."""
import importlib.util
import json
import shutil
import sys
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
    assert where["10m_gdn_tls_15"][0] == "queue" and 960 <= where["10m_gdn_tls_15"][1] <= 968
    assert where["10m_gdn_tls_30"][0] == "queue" and 960 <= where["10m_gdn_tls_30"][1] <= 968
    # Dec 13 (stage 3): the hybrid 10M settings are active too: queued, TLS/QUIC band.
    assert where["10m_igdnte_tls_15"][0] == "queue" and 960 <= where["10m_igdnte_tls_15"][1] <= 968
    assert where["10m_causal_quic_30"][0] == "queue" and 960 <= where["10m_causal_quic_30"][1] <= 968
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
    assert back in queued and 960 <= int(queued[back][:3]) <= 968, queued  # Dec 13: TLS/QUIC 10M ranks 960-968.
    assert not (restore / "queue_paused_10m_20261203" / f"500_gpuv12_{back}.json").exists()
    assert (restore / "queue_paused_10m" / f"500_gpuv12_{stays}.json").exists() and stays not in queued
    checks += 2
finally:
    T.RUNS_ROOT, F.FINAL_10M_ACTIVE = real_root, real_active
print(f"ok: finish_first 10M checks pass ({checks} priority comparisons with the backup module, sweep in a throwaway folder)")
