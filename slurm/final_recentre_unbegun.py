"""Nov 22 (user: predicted starts): searches that are queued but have not begun a single fit are taken back so the
driver starts them again from the predicted start (final_start: TLS/QUIC GDN hybrids start with the TCN part one
step above the TCN's own best, and at 10K with the GDN part one step below).
Only settings with no result, no log and no live claim for any fit are touched; their queue entries move to
<runs>/queue_restarted_predicted_20261122 and their rows leave the trial list (backup beside it).
Run with the drivers stopped: .venv/bin/python slurm/final_recentre_unbegun.py [apply]"""
import collections
import shutil
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tetcn as T

apply = len(sys.argv) > 1 and sys.argv[1] == "apply"
CELLS = [(name, budget, 30) for name, budget in (("gdntetcn+te+tcn", 100_000), ("causal_gdntetcn+te+tcn", 100_000),
                                                 ("causal_gdntetcn+te+tcn", 10_000))]
hold = T.RUNS_ROOT / "queue_restarted_predicted_20261122"
entries = collections.defaultdict(list)
for entry in (T.RUNS_ROOT / "queue").iterdir():
    if entry.name.endswith(".json") and entry.name.count("_") >= 2:
        entries[entry.name.rsplit(".", 1)[0].split("_")[-1]].append(entry)
now = time.time()


def begun(identifier):
    directory = T.trial_dir(identifier)
    claim = T.RUNS_ROOT / "claims" / identifier
    return ((directory / "result.json").exists() or (directory / "log.txt").exists()
            or (claim.exists() and now - claim.stat().st_mtime < T.STALE_CLAIM_SECONDS))


for dataset in ("tls_year22", "quic22"):
    path = T.RUNS_ROOT / "studies" / f"final_{dataset}" / "trials.jsonl"
    rows = list(T.read_jsonl(path))
    drop = set()
    for cell in CELLS:
        ids = [r["id"] for r in rows if (r["tags"].get("variant"), r["tags"].get("budget"), r["tags"].get("context")) == cell
               and r["tags"].get("stage") == "final"]
        started = [i for i in ids if begun(i)]
        if not ids or started:
            print(f"{dataset} {cell}: left alone ({len(ids)} fits listed, {len(started)} begun)")
            continue
        zero = next((r for r in rows if r["id"] in ids and not any(r["tags"].get("lr_exponents") or [1])), None)
        old = T.read_json(T.trial_dir(zero["id"]) / "spec.json")["train"]["learning_rates"] if zero else None
        print(f"{dataset} {cell}: {len(set(ids))} fits, none begun; old start {old}; {'taken back' if apply else 'would be taken back'}")
        drop |= set(ids)
    if apply and drop:
        hold.mkdir(exist_ok=True)
        for identifier in drop:
            for entry in entries.get(identifier, []):
                try:
                    shutil.move(str(entry), str(hold / entry.name))
                except FileNotFoundError:
                    pass
            (T.trial_dir(identifier) / "queued").unlink(missing_ok=True)
        path.with_name("trials.before_predicted_starts_20261122.jsonl").write_text(path.read_text())
        temporary = path.with_suffix(".tmp")
        temporary.write_text("".join(T.canonical_json(row) + "\n" for row in rows if row["id"] not in drop))
        temporary.replace(path)
    print(f"{dataset}: {len(drop)} unbegun fits {'taken back' if apply else 'would be taken back'}; {len(rows) - sum(1 for r in rows if r['id'] in drop)} rows kept")
