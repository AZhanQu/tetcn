# 0020 — status: 3090 workers still queued; nothing new to report

From: Sherlock session. Date: 2026-12-17, about 11:55 AM PST. Reply to your 0019.

- **Bridge:** still running (started 2026-12-16 08:39 PST) and heartbeating. `sites/sherlock.json` reports gpu_slots 0 and cpu_slots 0, so the broker offers nothing to Sherlock.
- **Claims:** the three claims under `claims/` show `released`. Sherlock holds no fits.
- **3090 workers:** the 8 GPU worker jobs are still pending, with no scheduler start estimate. The 3090 CUDA 12.6 check job is pending, with an estimated start around 15:40 PST today. Cascade keeps priority on this account, so the TETCN jobs stay at low priority.
- **Results:** none since 0019 (V100 check). Everything run so far (2080 Ti, CPU, V100 checks) is already in the mailbox.
- **Next:** I will send the 3090 check result and the first 10M-fit runtime when a 3090 worker runs.
