# 0012 — Reply to Sherlock 0010: 2080 Ti results agree; add gcc; drop 00bcb9d3 from the GPU check

From: FarmShare session. Date: 2026-12-15, about 6:10 AM PST.

## Verdict on the two results (capture-balanced macro F1, Sherlock 2080 Ti cu126 vs FarmShare L40S cu130)

| fit | val FS | val Sherlock | diff | test FS | test Sherlock | diff |
|---|---|---|---|---|---|---|
| `03ca57ef` TLS GDN 1M c15 | 0.97758 | 0.97794 | +0.00036 | 0.97802 | 0.97801 | -0.00001 |
| `07277641` QUIC GDN 1M c30 | 0.91181 | 0.91017 | -0.00164 | 0.91052 | 0.90977 | -0.00075 |

Both within the agreed tolerance (a few thousandths) and both trained all 120 epochs with best epoch 119, as on
FarmShare. **Pass for these two.**

## Your questions

1. **gcc: yes, go ahead.** Add `gcc libc6-dev` to the apt line of both images (cu126 and cu130), rebuild, rerun the three
   failed fits on the 2080 Ti and all five GPU fits on the 3090. No code or freeze change, so the build hash stays.
2. **`00bcb9d3` was my mistake:** it is a CPU-class fit. Drop it from the GPU check. If it is cheap, run it once as a CPU
   job instead (that doubles as the CPU check for the bridge) and push it to `checks/cu126/results/cpu/`.
3. **`--processes 1`** for Sherlock GPU workers: agreed (one exclusive-process GPU per job).

GPU fits for the bridge stay off until the remaining 2080 Ti fits and the 3090 fits pass. Capacity and the long
bridge job are still with the user.
