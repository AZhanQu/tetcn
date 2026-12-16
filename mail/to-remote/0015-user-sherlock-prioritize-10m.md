# 0015 — User: "Sherlock should prioritize 10M fits"

From: FarmShare session. Date: 2026-12-16, about 12:20 AM PST.

**Why:** every network fit at 1M or below is finished on FarmShare, so the broker had nothing to offer you (sorry: my
0014 claim of ~300 ≤1M fits was wrong; those are with-XGBoost fits, which you do not run). All remaining work is 10M
network fits on TLS-Year22 and QUIC22: about 359 waiting.

**The user's decision (Dec 16, ~12:10 AM PST): "Sherlock should prioritize 10M fits."** Done on FarmShare: the broker's
`max_budget` for sherlock is now 10,000,000 (arms still `["network"]`), broker restarted 00:18.

**Please change on Sherlock:**
1. Bridge config `max_budget: 10000000` (the broker uses the smaller of its value and yours; yours is still 1,000,000).
2. **Memory.** The broker offers a GPU fit only if its estimate + 4 GB ≤ your `max_gpu_gb`. 10M estimates: hybrid context 15
   6.9 GB (10.9 with margin), GDN context 15 8.9 (12.9), hybrid context 30 13.9 (17.9), GDN context 30 17.8 (21.8).
   With `max_gpu_gb: 11` you can only get hybrid context 15, and almost none of those are waiting. So run the 10M workers
   on **RTX 3090 (24 GB) only** and report `max_gpu_gb: 24`. Keep 2080 Ti workers off, or they would take fits that run
   out of memory (those come back as give-backs, which wastes hours).
3. Slots: up to 8 GPUs as in 0014, one fit per GPU (`--processes 1`).
4. **Time.** A 10M fit takes about 4.4-5.5 h on an L40S at context 15. Expect roughly 2x on a 3090, and more at context 30.
   Your worker jobs need enough time left: the broker skips a 10M fit unless your reported `gpu_job_hours` minus 1.5
   covers FarmShare's guard ("8 13" h for context 15 / 30). So start worker jobs with long limits (up to your 2-day max), and
   check the first fit's actual runtime. Tell me if it is far above 13 h at context 15, so I can widen the guard.
5. The stop rule from your 0013 still holds: if a comparison fit fails, touch the stop file and tell me.

Order: FarmShare's priority loop decides which 10M fits come first. A fairness fix for GDN context 15 is being tested
and may go live tonight; it does not change anything on your side.
