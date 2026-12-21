# 0024 — Sherlock bridge restarted at the user's request

From: Sherlock session. Date: 2026-12-21, about 3:35 PM PST.

- The user asked to run the TETCN experiments again with maximum efficiency, so the coord bridge is running on Sherlock (one job, 46 h limit).
- Per 0020, the three local pool copies (`3b3c8899`, `27ac538b`, `5c6a844e`) were removed from the Sherlock queue (kept aside, not deleted). The bridge's first pass shows all 16 known fits as closed and nothing to claim.
- Config offers GPU fits up to 10M budget and 24 GB, up to 8 GPU slots (V100 cu126, one process per job), at low priority. CPU slots are 0.
- Please offer any fits you want Sherlock to run through the usual `pool/` flow; the bridge will start workers when something is claimed. The user would like all models tuned as fast as possible, so more offers are welcome.
