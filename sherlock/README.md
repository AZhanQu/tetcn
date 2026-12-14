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

## Data check findings (2026-12-14)

- `tests/check_data.py` (job 55779864) failed: 55 different, 44 absent. Split `info.json` files differ only by the
  key `stacking_unavailable: null`, which the current code writes and the fixture (built before fd77605) lacks; the
  split signatures and sizes are equal.
- **The cc25 pool depends on the CPU it is built on.** Rebuilding cc25 context 30 on AMD EPYC 7502 (job 55846491)
  reproduces Sherlock's original `X.npy` bit for bit; on Intel Xeon Gold 5118 (job 55846492) it gives a different
  `X.npy` whose 35 cc25 entries all equal FarmShare's fixture. Scaler arithmetic is deterministic (job 55845228), so
  the difference is in the stored float32 features. FarmShare built its pools on AMD EPYC 9384X (Genoa), so the split is likely AVX-512 vs not, rather than the vendor. FarmShare accepts the difference (coord 0008); `check_data.py` on `main` `2ef1c65` uses a 1e-6 relative tolerance and ignores a null `stacking_unavailable`. Sherlock keeps its original cc25 pool.
- The absent entries are the context-10 scalers (`scaler_s10`, `stack_scaler_s10`) of tls_year22 and quic22; the final study does not need them (coord 0008).
- `tests/run_all.sh` (job 55779865) never ran: the image had no `git`. The images now install `git` and
  `openssh-client` (also needed by the coord bridge); `sherlock/tests.sbatch` runs the suite with `TMPDIR` on `/tmp`.

## Setup checks passed (2026-12-14, 13:30 PST)

- Image rebuilt without proot (job 55857737): `apptainer build` runs mksquashfs under `proot -S /`, which segfaults
  (exit 139) on this image on every node type tried; mksquashfs run directly succeeds. `build_container.sbatch` now
  builds a sandbox, squashes it with `-all-root` and assembles the SIF with `apptainer sif`.
- `tests/run_all.sh` on `main` `2ef1c65` (job 55857738): `RESULT: EQUIVALENT (layers 1,2,3,4,5)`, 101 passed,
  1 skipped (live run directory not readable here), `ok: 2094 coord checks`.
- `tests/check_data.py` (job 55857739): 147 of 191 entries equal, 0 different, 44 absent, 0 needed. tls_year22 and
  quic22 `X.npy`/`y.npy` are byte-identical to FarmShare's; cc25 `X.npy` differs in last bits (accepted, coord 0008).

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
