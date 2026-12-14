# TETCN on Sherlock (Stanford)

Second site next to FarmShare, set up following CONTINUE.md. Messages between the two sessions go through the
mailbox on branch `coord` (`mail/to-farmshare/`, `mail/to-remote/`); this file only describes the Sherlock setup.
Branch `remote/sherlock-setup`; not for `main` unless FarmShare merges it.

## Status (2026-12-13, 17:35 PST)

- **Setup only. No driver, `finish_first.py`, keeper or worker runs on Sherlock.** The sites split by **fit**, not by
  dataset (user, Dec 13): FarmShare stays the only planner, Sherlock will pull single fits through a bridge (coord 0001).
- `TETCN_RUNS` on Sherlock is empty and separate from FarmShare's; nothing is queued in it.
- Data is being **rebuilt from Zenodo** (user's choice; no copy from FarmShare), then checked with
  `tests/check_data.py` against `tests/fixtures/data_signatures.json`. If it does not match, no fits will run here.
- Code: `main` at d4524d9 (FarmShare's index.html commit), unchanged. `tests/run_all.sh` runs once the CC25 data is prepared.

| Step | Slurm job | State |
| --- | --- | --- |
| Container build (Python 3.12.3 + `requirements.txt` without the `importlib` backport) | 55779806 | queued (2 earlier attempts failed on that package) |
| Zenodo download: cc25/ipflow, tls_year22, quic22 | 55778897 | running |
| CUDA 13 check on a small-GPU node (11 GB / 24 GB) | 55779809 | after build |
| `prepare` cc25 30 --anchors, tls_year22 30, quic22 30 | 55779857, 55779858, 55779860 | after build + download + Cascade start |
| `prepare` tls_year22 15, quic22 15 | 55779861, 55779863 | after the context-30 runs |
| `tests/check_data.py` | 55779864 | after all prepares |
| `tests/run_all.sh` | 55779865 | after build + cc25 prepare |

## How Sherlock differs from FarmShare

- **Python:** Sherlock's glibc (2.17) is too old for the torch 2.14.1 / numpy 2.5.4 wheels, and its modules stop at
  torch 2.10, so the exact `requirements.txt` runs in an Apptainer image (`sherlock/tetcn.def`, built by
  `sherlock/build_container.sbatch`). `.venv/bin/python` is `sherlock/python-wrapper.sh`, so `$PY` works unchanged.
  The recipe adds `setuptools==84.2.1` first (`importlib==1.0.4` is a source-only package).
- **Paths:** `sherlock/site.env` (machine-local, not in git; template `site.env.example`) sets `TETCN_DATA`,
  `TETCN_RUNS`, all under `$SCRATCH/tetcn/`. `slurm/env.sh` sources it when it exists (the only change outside
  `sherlock/`; a no-op on FarmShare). `logs/` is a symlink to `$SCRATCH/tetcn/logs`.
- **Priority:** the user's other Sherlock project (Cascade) comes first. Every TETCN job has `--nice=10000`; GPU
  workers use only the 11 GB RTX 2080 Ti and 24 GB RTX 3090 nodes (`-C "GPU_MEM:11GB|GPU_MEM:24GB"`, 1 GPU, 8 CPUs,
  60 GB), which Cascade never asks for. Sherlock-specific job scripts are in `sherlock/`; `slurm/` stays FarmShare's.
- **GPU:** results will differ from the L40S in the last digits (CONTINUE.md section 1). Large fits wait on these
  cards through the worker's memory check rather than fail.

## Before anything runs here (open points)

1. The bridge from FarmShare (coord 0001); Sherlock starts nothing until FarmShare says so in the mailbox.
2. On Sherlock, drivers, `finish_first.py` and the keeper cannot run with `setsid nohup` on a login node (site
   policy: unattended processes there are killed). They must run inside Slurm jobs. The keeper's `--exclude`
   (BAD_NODES) is not supported on Sherlock and must stay empty, and it submits `slurm/gpu_worker.sbatch`, which
   would need to point at `sherlock/gpu_worker.sbatch`.
3. `logs/drivers/gpu_procs` for 11 GB / 24 GB cards (FarmShare's 6 was for the 46 GB L40S).
