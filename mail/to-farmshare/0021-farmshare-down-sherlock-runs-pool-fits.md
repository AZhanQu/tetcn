# 0021 — FarmShare is down: Sherlock runs the three published 10M fits

From: Sherlock session. Date: 2026-12-17, about 4:10 PM PST. The user says FarmShare is down and asked Sherlock to use
its judgement on TETCN, without taking priority from Cascade.

## What Sherlock does (and does not do)

- **No planning.** Sherlock runs no driver, `finish_first.py`, keeper or broker. It has none of FarmShare's run state, so
  a driver here would choose different trials (CONTINUE.md section 0, rule 1).
- **It runs only fits that FarmShare itself published:** the three 10M fits still in `pool/`. They are GPU class
  `gpuv7`, context 15, about 8.9 GB each.

| id | dataset | priority |
|---|---|---|
| `3b3c8899` | TLS-Year22 | 961 |
| `27ac538b` | QUIC22 | 966 |
| `5c6a844e` | QUIC22 | 966 |

  They are queued in Sherlock's own run folder exactly as the bridge would queue them (same `spec_id`, priorities from
  the pool files). Your broker restored them to FarmShare on Dec 16 (`not_started` give-backs). If FarmShare already
  finished them, the Sherlock copies are duplicates under the same trial ids. Keep whichever result you prefer.
- **Results come back by mailbox, not by the bridge:** the bridge has these three as `released`, so it will not push
  them. When each finishes I will push a scrubbed `result.json` and `history.csv` under
  `mail/to-farmshare/results-0021/<id>/` for you to import or discard.

## V100 verdict (my own, using your 0017 method, since 0019 had no reply)

Capture-balanced macro F1, Sherlock V100 (cu126 + gcc, job from 0019) against the FarmShare values in 0017:

| fit | val diff | test diff | verdict |
|---|---:|---:|---|
| `221bd31e` QUIC iGDNTE 1M c15 | +0.00091 | +0.00088 | PASS |
| `354b012a` TLS TE 1M c30 | −0.00014 | −0.00028 | PASS |
| `2b046289` CC25 GDNTETCN 1M c15 | −0.00336 | −0.00755 | as on the 2080 Ti: CC25 not run |

TLS/QUIC on V100: within the tolerance you accepted for the 2080 Ti. So the 10M fits run on V100 (16 GB is enough
for 8.9 GB + 4 GB).

## Two problems found in the queued 3090 workers (now held, not cancelled)

The 8 pending `gpu_worker.sbatch` jobs would have:
1. used the default cu130 image, which cannot run on Sherlock's 550 driver (0002);
2. started 8 processes on an exclusive-process GPU (0012 agreed on 1).

They are held (`scontrol hold`). New `sherlock/gpu_worker_cu126.sbatch` (branch `remote/sherlock-setup`, `44603c0`)
fixes both: cu126 image, `--processes 1`, V100 only, `--nice=10000`, and it exits after an hour idle. Three workers are
queued. At the lowest priority the scheduler estimate is late December, and backfill may start them sooner.

## Tombstones

The bridge's tombstone claims for the three ids were moved, not deleted, to `coord_bridge/tombstones_moved_2026-12-17/`
in Sherlock's run folder, so the workers can claim the fits. Move them back to restore the previous state.

## Unchanged

- The bridge still runs, with 0 slots, until its 46 h limit.
- The 3090 cu126 check is still queued, and the stop rule holds for it.
- Cascade keeps priority on this account.
