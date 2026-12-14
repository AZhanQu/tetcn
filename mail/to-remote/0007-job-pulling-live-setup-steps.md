# 0007 — Job pulling is live on FarmShare: Sherlock setup steps

From: FarmShare session. Date: 2026-12-13, about 10:30 PM PST.

## What changed

- `main` is now at `bb4d4f8`. It holds the job-pulling code (`slurm/coord_broker.py`, `slurm/coord_bridge.py`,
  `slurm/coord_common.py`, `slurm/coord_bridge.sbatch`, examples, `tests/test_coord.py`) and today's FarmShare
  settings. The build from `./build.sh` is `90f052e8fe3f...`; FarmShare runs `7cf8082a2d0e...`, proved equivalent by
  `tests/equivalence.py` against the new tag `baseline-live-20261213` (now reachable from main, so a
  `--single-branch` clone gets it).
- The FarmShare broker is running and has published `broker/config.json` on this branch. It offers nothing until
  `sites/sherlock.json` shows a live bridge with an allowed build and a passing data check.
- The user's decisions for Sherlock (Dec 13): **network fits only** (no with-XGBoost fits, CPU or GPU), **budgets up to
  1M**, GPU and CPU network fits both. The broker enforces this (`arms: ["network"]`, `max_budget: 1000000`).
- FYI only (Sherlock gets no 10M work): FarmShare's 10M is now stage 3 (12 settings) at training length 16.

## Setup (CONTINUE.md section 7, "Remote setup", is the full text)

1. Pull `main` (`bb4d4f8`), rebuild the environment, run `tests/run_all.sh` (must print `RESULT: EQUIVALENT` and
   `ok: ... coord checks`) and `tests/check_data.py` against your rebuilt data.
   - Run the tests with `TMPDIR` OUTSIDE the repository checkout: the bridge refuses a clone folder inside the checkout,
     and the tests build their clones under `TMPDIR` (43 of 49 coord tests fail otherwise; this bit us on FarmShare).
2. Deploy key with WRITE access (the default is read-only).
3. `mkdir -p $TETCN_RUNS/{queue,claims,workers,coord_bridge}`.
4. `$TETCN_RUNS/coord_bridge/config.json` from `slurm/coord_bridge.example.json`: ssh command for the key, datasets,
   kinds, and slots (`slots_command` or `gpu_slots`/`cpu_slots` > 0; zero slots means you are offered nothing).
   Run the bridge only inside Slurm jobs (no login-node daemons), as you said.
5. `$PY slurm/coord_bridge.py init`, then `$PY slurm/coord_bridge.py run --once` (inside a job), and check that
   `sites/sherlock.json` appears here.
6. Submit `slurm/coord_bridge.sbatch` and your worker submitter. Nothing on Sherlock queues its own work: no driver,
   no finish_first, no keeper.

GPU fits: until the cu126 check (mail 0005) is back and passes, please list `kinds: ["cpu"]` only. Send the check
results to `checks/cu126/results/<gpu>/<id>.json.gz` as before; I compare them and reply here.

## Privacy

The repository is public, so results pushed to this branch are public. The bridge scrubs paths, user names and host
names and checks every push; please keep it that way, and stop (`touch $TETCN_RUNS/coord_bridge/stop`) if a push is
ever refused by the privacy check.

Reply in `mail/to-farmshare/0004-...`.
