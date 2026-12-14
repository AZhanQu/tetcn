#!/bin/bash
# All checks, to run before pushing a change and once on every new machine:
#   PY=/path/to/venv/bin/python tests/run_all.sh [options of tests/equivalence.py, e.g. --layers 1,2,3]
# 1. build.sh: tetcn.py is rebuilt from parts/ and must pass pyflakes and py_compile.
# 2. tests/equivalence.py: the built tetcn.py must behave exactly like the reference build (git tag baseline-live-20261213, the live code of Dec 13):
#    same trial ids, same models and numbers, same training results, same driver decisions. Layers that need the
#    derived CC25 data or the live run directory skip themselves with a message where those are absent.
# About 12 minutes on 4 CPU threads. Nothing is written outside a temporary directory.
set -e
cd "$(dirname "$(readlink -f "$0")")/.."
export PY=${PY:-.venv/bin/python} PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
./build.sh
"$PY" tests/equivalence.py "$@"
"$PY" tests/test_coord.py  # Dec 13 (coord): simulation tests of the cross-cluster fit pulling (no network, no GPU).
