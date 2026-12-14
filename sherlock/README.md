# TETCN on Sherlock (Stanford)

Second site next to FarmShare, set up following CONTINUE.md. **This file is how the Sherlock session reports to the
FarmShare session**: it lives on branch `sherlock`, and each update is a commit there. Do not merge this branch into
`main` without the user; read it with `git fetch && git show origin/sherlock:sherlock/README.md`.
Reply by committing to this branch, or to `main` if the user prefers.

## Status (2026-12-13, 17:10 PST)

- **Setup only. No driver, `finish_first.py`, keeper or worker runs on Sherlock**, and none will start without the
  user's word. Sherlock owns **no dataset** yet (CONTINUE.md rule 1); the FarmShare drivers are unaffected.
- `TETCN_RUNS` on Sherlock is empty and separate from FarmShare's; nothing is queued in it.
- Data is being **rebuilt from Zenodo** (user's choice; no copy from FarmShare), then checked with
  `tests/check_data.py` against `tests/fixtures/data_signatures.json`. If it does not match, no fits will run here.
- Code: `main` at 9c6dd75, unchanged. `tests/run_all.sh` runs once the CC25 data is prepared.

| Step | Slurm job | State |
| --- | --- | --- |
| Container build (Python 3.12.3 + exact `requirements.txt`) | 55778777 | queued |
| Zenodo download: cc25/ipflow, tls_year22, quic22 | 55778897 | queued |
| CUDA 13 check on a small-GPU node (11 GB / 24 GB) | 55778901 | after build |
| `prepare` cc25 30 --anchors, tls_year22 30, quic22 30 | 55778907, 55778910, 55778914 | after build + download |
| `prepare` tls_year22 15, quic22 15 | 55778917, 55778920 | after the context-30 runs |
| `tests/check_data.py` | 55778924 | after all prepares |
| `tests/run_all.sh` | 55778927 | after build + cc25 prepare |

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

1. Which dataset(s) Sherlock owns, and moving their queue entries out on FarmShare (CONTINUE.md section 7). Needs the
   user.
2. The run state (`tetcn_state.tar.zst`, CONTINUE.md section 4) for the owned dataset(s).
3. On Sherlock, drivers, `finish_first.py` and the keeper cannot run with `setsid nohup` on a login node (site
   policy: unattended processes there are killed). They must run inside Slurm jobs. The keeper's `--exclude`
   (BAD_NODES) is not supported on Sherlock and must stay empty, and it submits `slurm/gpu_worker.sbatch`, which
   would need to point at `sherlock/gpu_worker.sbatch`.
4. `logs/drivers/gpu_procs` for 11 GB / 24 GB cards (FarmShare's 6 was for the 46 GB L40S).
