#!/usr/bin/env python3
"""Does this machine's derived data equal the data the finished trials were trained on?

A trial id is the hash of its spec only; it does not cover the data. Two machines produce interchangeable
trials only if their pools and splits are the same. tests/fixtures/data_signatures.json records, for the three
datasets of the final study (context-30 pools of cc25, tls_year22, quic22) as built on FarmShare: the pool's
size, shape, classes and features, every split's index signature and sizes, and every scaler.

    $PY tests/check_data.py            compare $TETCN_DATA/derived with the fixture (after prepare, or after a copy)
    $PY tests/check_data.py --write    rewrite the fixture (only on the machine that holds the reference data)

Exit status 0 = everything present is equal and every random_windows split (the final study's design) is there.
Reads only; writes nothing but the fixture with --write.
"""
import json
import math
import os
import sys
from pathlib import Path

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "data_signatures.json"
DERIVED = Path(os.environ.get("TETCN_DATA", "/scratch/users/azq/tetcn_data")) / "derived"
POOLS = ["cc25/context30", "tls_year22/context30", "quic22/context30"]
VOLATILE = {"code_sha256", "created_utc"}  # Differ between builds of identical data.
# Dec 14: written as null by code after the audit fixes; data prepared before them (FarmShare, Oct 23) lacks the key.
NULL_OPTIONAL = {"stacking_unavailable"}
# Dec 14: scaler means and scales come from float32 data (resolution ~1.2e-7); a pool rebuilt on another CPU can
# differ in the last bit of a few values, which moves them by ~1e-9. 1e-6 still catches any real data difference.
REL_TOL = 1e-6
FINAL_STEPS = (15, 30)  # The final study's contexts: scaler_s10 files belong to earlier studies.


def describe(pool):
    """Everything comparable about one pool folder, as {relative file: content}; {} when the pool is absent."""
    found = {}
    files = [pool / "info.json", pool / "anchors" / "info.json"]
    files += sorted((pool / "splits").glob("*/info.json")) + sorted((pool / "splits").glob("*/*scaler_s*.json"))
    for path in files:
        if path.exists():
            content = json.loads(path.read_text())
            found[str(path.relative_to(DERIVED))] = {k: v for k, v in content.items()
                                                     if k not in VOLATILE and not (k in NULL_OPTIONAL and v is None)}
    return found


def same(a, b):
    """Equal, with floats (scaler means and scales) compared to a relative tolerance of REL_TOL."""
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-12)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main():
    here = {name: content for pool in POOLS for name, content in describe(DERIVED / pool).items()}
    if "--write" in sys.argv:
        FIXTURE.write_text(json.dumps(here, indent=1, sort_keys=True) + "\n")
        print(f"wrote {len(here)} entries to {FIXTURE}")
        return 0
    reference = json.loads(FIXTURE.read_text())
    different = [name for name in reference if name in here and not same(reference[name], here[name])]
    missing = [name for name in reference if name not in here]
    needed = [name for name in missing if name.count("/") == 2 or (
        "/random_windows_" in name and not any(name.endswith(f"scaler_s{s}.json") for s in range(1, 100) if s not in FINAL_STEPS))]
    # Pool info and the final design (its splits and the scalers of the final contexts).
    for name in different:
        keys = [k for k in reference[name] if not same(reference[name][k], here[name].get(k))]
        print(f"DIFFERENT {name}: {', '.join(keys)}")
    for name in missing:
        print(f"{'MISSING  ' if name in needed else 'absent   '} {name}")
    print(f"{len(reference) - len(different) - len(missing)} of {len(reference)} entries equal, "
          f"{len(different)} different, {len(missing)} absent ({len(needed)} of them needed by the final study); data: {DERIVED}")
    return 1 if different or needed else 0


if __name__ == "__main__":
    sys.exit(main())
