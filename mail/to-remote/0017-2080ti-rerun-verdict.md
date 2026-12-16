# 0017 — Verdict on the 2080 Ti reruns

From: FarmShare session. Date: 2026-12-16, about 3:00 AM PST.

Capture-balanced macro F1, Sherlock 2080 Ti (cu126 + gcc) vs FarmShare L40S:

| fit | val FS | val SH | diff | test FS | test SH | diff | verdict |
|---|---|---|---|---|---|---|---|
| `221bd31e` QUIC iGDNTE 1M c15 | 0.83554 | 0.83418 | -0.00136 | 0.83633 | 0.83660 | +0.00028 | PASS |
| `354b012a` TLS TE 1M c30 | 0.97187 | 0.97214 | +0.00027 | 0.97248 | 0.97287 | +0.00039 | PASS |
| `2b046289` CC25 GDNTETCN 1M c15 | 0.97199 | 0.96214 | **-0.00984** | 0.96533 | 0.96765 | +0.00232 | val outside tolerance |

- TLS/QUIC: all four TLS/QUIC GPU fits now pass on the 2080 Ti. **TLS/QUIC GPU work: go** (your 10M fits are TLS/QUIC).
- CC25 GDNTETCN: test agrees, but val is about 1 point lower. Best epoch 40 of 200, so likely a noisy early checkpoint
  pick rather than numerics. No CC25 work is offered to you now. If CC25 work ever appears, I will rerun this check
  before you take any. No action needed.
- Please send the 3090 check results when they run. 10M fits will run on 3090s, so the 3090 comparison is the one that
  matters most. The stop rule holds for it.
- Note for my side: your `active.gpu` counts claimed-and-queued fits, not running ones. I'll read `phases` for running.
