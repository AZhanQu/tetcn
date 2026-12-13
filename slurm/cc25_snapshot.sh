#!/bin/bash
# Bundles every CC25 result in results/ into results/cc25_snapshot_<UTC time>.zip, one folder per study, with
# results/cc25_snapshot_README.md as README.md. Refreshes the hybrid LR grid and temporal confirmation reports first.
# Run: slurm/cc25_snapshot.sh   (login node is fine: no training)
set -e
cd /home/users/azq/tetcn
source slurm/env.sh
.venv/bin/python slurm/lr_grid_table.py 2>&1 | grep -v Warn
.venv/bin/python slurm/confirm_temporal_table.py 2>&1 | grep -v Warn
cd results
name=cc25_snapshot_$(date -u +%Y-%m-%dT%H%MZ)
mkdir -p $name/{01_reproduction,02_grid_search,03_tcn_sweep,04_context_sweep/60ep_reference,05_hybrid_sweep,06_confirmation,07_lr_tune,08_lr_grid,09_temporal_confirmation}
cp cc25_snapshot_README.md $name/README.md
cp repro_cc25_* reverse_cc25_* reverse_fits.csv $name/01_reproduction/   # reverse_fits.csv holds only CC25 fits.
cp grid_cc25_* $name/02_grid_search/
cp cc25_snapshot_2026-10-29T2215Z/cc25_summary.md $name/02_grid_search/grid_summary_2026-10-29.md
cp tcn_sweep_* $name/03_tcn_sweep/
for f in context_sweep_*; do
    case $f in context_sweep_60ep_*) cp $f $name/04_context_sweep/60ep_reference/ ;; *) cp $f $name/04_context_sweep/ ;; esac
done
cp hybrid_sweep_* $name/05_hybrid_sweep/
cp $(ls confirm_* | grep -v '^confirm_temporal_') $name/06_confirmation/
cp lr_tune_* $name/07_lr_tune/
cp lr_grid_*.md lr_grid_*.csv lr_grid_*.png $name/08_lr_grid/
cp confirm_temporal_* $name/09_temporal_confirmation/
zip -qr $name.zip $name
ls -l $name.zip
