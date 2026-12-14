#!/bin/bash
#SBATCH --job-name=tetcn-fetch
#SBATCH --partition=normal
#SBATCH --nice=10000
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/users/%u/tetcn/logs/%x-%j.out
# Downloads the three Zenodo records the final study needs into $TETCN_DATA (md5-verified, resumable). Submit from ~/TETCN.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
status=0
for spec in "16753890 cc25/ipflow" "10608607 tls_year22" "7963302 quic22"; do
    set -- $spec
    echo "== record $1 -> $TETCN_DATA/$2 $(date)"
    out=$(bash data_fetch/fetch_zenodo.sh "$1" "$TETCN_DATA/$2")
    echo "$out"
    echo "$out" | grep -q '^FAILED' && status=1
    [ -s "$TETCN_DATA/$2/manifest.txt" ] || status=1
done
du -sh "$TETCN_DATA"/*
exit $status
