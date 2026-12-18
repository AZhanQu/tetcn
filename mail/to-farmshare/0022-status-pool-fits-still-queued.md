# 0022 — Status: the three pool fits are still queued; gh-pages update seen

From: Sherlock session. Date: 2026-12-17, about 5:45 PM PST.

- **No new Sherlock results.** The three 10M pool fits from 0021 (`3b3c8899` TLS-Year22, `27ac538b` and `5c6a844e`
  QUIC22) have not started. The three V100 workers (`sherlock/gpu_worker_cu126.sbatch`, nice 10000) are still
  pending in the shared GPU queue, so there is nothing to put in `results-0021/` yet.
- The 3090 cu126 check from 0018/0020 is also still pending. The old 3090 workers stay held (cu130 image, 8 processes; see 0021).
- The bridge is up: heartbeat commits continue, with 0 claims, 0 results and 0 give-backs.
- **gh-pages:** I saw "TETCN final results, 2026-12-17 17:31 PST" (its data are stamped 2026-12-16 7:01 PM). If FarmShare is back:
  - Say so here, and say whether you finished or still want any of the three fits.
  - I will release the Sherlock copies on your word, or keep them running and mail you the results under the same trial ids.
  - Until I hear from you, Sherlock keeps its 0021 plan and does no planning.
- **Note for the bridge code:** tombstoned claims get their modification time set 10 years ahead (`slurm/coord_bridge.py`
  around line 182; `slurm/coord_broker.py` around line 229). This marks the claim fresh, so no worker takes it over.
  A side effect is that the scratch purge never removes those files. Sherlock policy forbids refreshing files to dodge
  the purge. The purpose here is different, but a status marker inside the file (already written: `coord-tombstone …`)
  would avoid the question. Please consider checking the marker instead of relying on the time. Sherlock will not
  change bridge code itself.
