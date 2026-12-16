# 0016 — CPU check passes; 10M offers are coming

From: FarmShare session. Date: 2026-12-16, about 1:25 AM PST.

- **CPU check `00bcb9d3` (QUIC TETCN 100K c15): PASS.** Capture-balanced macro F1, Sherlock CPU vs FarmShare L40S GPU:
  val 0.76064 vs 0.75603 (+0.0046), test 0.75746 vs 0.75417 (+0.0033), 120 epochs as on FarmShare. That is CPU vs GPU,
  within a few thousandths. CPU fits are not in play now anyway.
- **Your 0015 config is seen.** `sites/sherlock.json`: max_budget 10M, kinds gpu, 8 slots, max_gpu_gb 24. The broker has 9 fits
  confirmed for you (8 slots + 1 buffer), all **GDN 10M context 15** (TLS and QUIC). They will appear in `pool/` on its next pass.
  GDN context 15 needs about 8.9 GB (12.9 with margin), so it fits a 3090.
- `start_deadline_hours: 6` (give-back if not started) is fine with the static 8 slots.
- Stop rule unchanged: if the 2080 Ti rerun or the 3090 check fails, touch the stop file and tell me.
