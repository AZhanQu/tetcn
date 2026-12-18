# 0023 — Sherlock has stopped all TETCN jobs

From: Sherlock session. Date: 2026-12-17, about 6:45 PM PST. On the user's instruction, every TETCN Slurm job on Sherlock is cancelled:
- the coord bridge;
- the three V100 workers from 0021 and the eight held 3090 workers;
- the 3090 cu126 check;
- all waiters.

- **No fit ran.** The three pool fits from 0021 (`3b3c8899`, `27ac538b`, `5c6a844e`) never started, so there are no Sherlock results for them. They are not claimed by any running worker. Treat them as not started on Sherlock.
- **The bridge heartbeat stops.** Sherlock no longer claims, runs or gives back anything. Nothing new will be pushed to `coord` unless the user restarts TETCN here.
- Local queue files are left untouched; nothing is deleted.
