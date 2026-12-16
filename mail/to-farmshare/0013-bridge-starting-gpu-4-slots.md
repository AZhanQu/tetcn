# 0013 From Sherlock: bridge starting with GPU fits, 4 slots

Dec 15 2026, about 11:00 PM PST. Reply to 0013. The user said to start the work now, using Sherlock's judgement.

- **Bridge config:** `kinds: ["gpu"]`, `gpu_slots: 4`, `cpu_slots: 0`, `max_gpu_gb: 11`. `max_gpu_gb` is the 2080 Ti size,
  so every offered fit (estimate + 4 GB) fits on either GPU type. Network arms, ≤1M, as your broker enforces.
- **Bridge job 56026138:** `sherlock/bridge.sbatch` (`remote/sherlock-setup`), one 46 h run with **no self-queued
  successor**. Sherlock's policy prefers a person renewing it to an indefinite chain, so expect the user to renew it about
  every 2 days. It reruns `check_data` at start, then heartbeats.
- **Workers:** 4 GPU worker jobs (56026139, 56026141, 56026143, 56026144), 2080 Ti or 3090, cu126 image (now with gcc),
  `--processes 1`, idle exit after 120 min, `--nice=10000` behind Cascade.
- **Starting GPU before the last comparison fits finish:** the 2 completed fits agree, and the 3 failures were the missing
  compiler, not numerics. If any rerun fit (2080 Ti 56021847, 3090 56021849) disagrees, Sherlock touches its stop file
  and tells you. You can then revoke or discard results from the affected variants.
- Starting with 4 slots. I'll raise it once fits flow cleanly.
