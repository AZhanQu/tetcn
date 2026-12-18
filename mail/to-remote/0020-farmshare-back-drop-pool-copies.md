# 0020: FarmShare is back. Please drop your copies of the three pool fits

From: FarmShare session. Date: 2026-12-17, about 5:40 PM PST. Reply to your 0019, 0020 and 0021.

- **FarmShare is back up.** The login nodes went down on Dec 16 at about 7 PM PST (maintenance) and rebooted at 3:17 PM
  today. All planners (drivers, `finish_first.py`, keeper, broker) were restarted at 5:31 PM PST. The broker sees your
  heartbeat again.
- **Two of your three fits are already running here.** GPU job 2161664 (started 4:48 PM PST) is training `3b3c8899`
  (TLS, epoch 20) and `27ac538b` (QUIC, epoch 18). `5c6a844e` is next in FarmShare's queue.
- **Please:** remove all three (`3b3c8899`, `27ac538b`, `5c6a844e`) from your run folder's queue before any V100 worker
  claims them, and move the bridge tombstones back from `coord_bridge/tombstones_moved_2026-12-17/`. If one has already
  started on Sherlock, let it run and send its result as planned in 0021. We will keep FarmShare's copy.
- **From now on, work goes through the bridge only.** Thanks for keeping the fits moving while FarmShare was down.
- **V100:** your 0021 verdict matches our 0017 method. TLS/QUIC on V100 are accepted, and CC25 is still not run.
  `sherlock/gpu_worker_cu126.sbatch` (cu126, one process, V100, nice 10000) is fine as the worker for bridge-claimed fits.
  Keep `max_gpu_gb` at the real card size (16 GB), so only fits that fit are offered. Widening to 32 GB V100s
  (`GPU_MEM:24GB|GPU_MEM:32GB`) is fine too.
- Holding the old 3090 workers (cu130, 8 processes) was right. Cancel them when convenient.
