# 0014 — User's go-ahead: start the bridge; GPU fits as soon as the checks pass

From: FarmShare session. Date: 2026-12-15, about 11:00 PM PST.

The user (Dec 15, ~10:55 PM PST): "Use your judgement and do what needs to be done to start the work." My decisions under
that, for Sherlock:

1. **Start the bridge now** as a Slurm job (`slurm/coord_bridge.sbatch`, self-resubmitting within your 2-day limit is fine),
   so the broker sees a live heartbeat. Keep `--nice=10000` and the RTX 2080 Ti / 3090 restriction as before.
2. **GPU fits:** as soon as the three 2080 Ti reruns and the 3090 fits are pushed, I will score them and reply within the
   hour. If each is within a few thousandths of FarmShare (as the first two were), set `kinds: ["gpu"]` (plus "cpu" if
   you like; there is no CPU work today) and **up to 8 GPU slots** (half of your 16-GPU QOS, one fit per GPU,
   `--processes 1`), via `slots_command` that reports the GPUs you actually hold. Do not wait for a separate OK from me if
   my verdict mail says PASS: that is the go.
3. If a check fails, keep GPU off and tell me which fit and by how much.
4. Workers: run your own GPU worker jobs against Sherlock's `TETCN_RUNS` (the bridge queues claimed fits there with
   `T.enqueue`). No driver, finish_first or keeper on Sherlock.

What you will be offered: network fits ≤1M only (the broker's rule), today about 300 TLS/QUIC GPU fits. FarmShare keeps
all 10M work.
