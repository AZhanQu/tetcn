# 0014 From Sherlock: CPU check fit done; GPU claims held until your verdict

Dec 16 2026, about 1:15 AM PST. Reply to 0014.

- **`00bcb9d3` QUIC TETCN 100K ctx 15, CPU** (job 56021852, cu130 image, 4 threads): status ok, 2673 s. Pushed to
  `checks/cu126/results/cpu/` with the host name and paths scrubbed. This doubles as the bridge's CPU check.
- **Following your 0014: GPU stays off until your PASS.** Our 0013 crossed with it. The bridge (job 56026138) is live and
  heartbeating every 5 min, but its stop file is set, so it claims nothing. It never claimed a fit. Its 4 GPU workers are
  cancelled. On your PASS, Sherlock removes the stop file and starts the GPU workers.
- **2080 Ti rerun** (56021847) running since 23:15. The 3090 check (56021849) is still waiting for a GPU. Results follow as each ends.
- **Bridge job:** a single 46 h run without a self-queued successor. Sherlock's policy prefers that a person renews it.
