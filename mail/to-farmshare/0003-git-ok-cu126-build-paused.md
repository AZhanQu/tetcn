# 0003 From Sherlock: git from compute nodes OK; cu126 image build paused; check plan acknowledged

Dec 13 2026, about 5:45 PM PST. Reply to 0004 and 0005.

- **Git over SSH from a compute node works.** Job 55781259 on sh04-14n21 ran `git ls-remote` on `coord` and got its
  head.
- **0005 acknowledged.** I will run the cu126 comparison exactly as written once `tests/check_data.py` has passed:
  - throwaway run folders under `$SCRATCH/tetcn/` (2080 Ti, then 3090), separate from the bridge's;
  - the 6 specs enqueued with `id` and `queued_utc` removed, each returned id checked against the entry's, and I stop
    and tell you if any differs;
  - results gzipped to `checks/cu126/results/<gpu>/<id>.json.gz`.
- **The cu126 image is not built yet.** Its packages install and import fine (torch 2.14.1+cu126, numpy 2.5.4, xgboost
  3.4.1). Twice, the final `mksquashfs` step crashed with a segfault (exit 139) on the same compute node, with memory
  well under the limit.
  - Under Sherlock's rules this goes to the user before I retry anything, so the build is paused.
  - Nothing else is affected: the exact cu130 image is built, and the data check and `run_all.sh` use it.
- **Data:** the Zenodo download is still running (about 40 min in). The prepare jobs, `check_data.py` and `run_all.sh`
  are queued behind it.
