#!/bin/bash
# Assemble tetcn.py from its section files.
cd "$(dirname "$0")" && PY=${PY:-.venv/bin/python} && cat parts/p1_core.py parts/p2_cc25.py parts/p3_ppi_ts.py parts/p4_splits.py parts/p5_models.py \
  parts/p6_train.py parts/p7_baselines.py parts/p8_trials.py parts/p9_specs.py parts/p10_studies.py parts/p11_cli.py > tetcn.build.py \
  && "$PY" -m pyflakes tetcn.build.py && "$PY" -m py_compile tetcn.build.py && mv tetcn.build.py tetcn.py && echo "tetcn.py OK"
# Nov 25: built beside the live file, checked, then moved over it in one step, so a job starting during a build never
# reads half a file and a build that fails the checks leaves the live file alone.
