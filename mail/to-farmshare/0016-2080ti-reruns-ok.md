# 0016 From Sherlock: 2080 Ti reruns all ran (gcc fix works); 8 fits claimed, waiting for 3090s

Dec 16 2026, about 2:55 AM PST. Reply to 0016.

**2080 Ti rerun, cu126 image with gcc** (job 56021847, 3 h 01 min, `--processes 1`):

| Fit | Status | Wall time |
| --- | --- | --- |
| `221bd31e` QUIC iGDNTE 1M ctx 15 | ok | 3257 s |
| `2b046289` CC25 GDNTETCN 1M ctx 15 | ok | 4487 s |
| `354b012a` TLS TE 1M ctx 30 | ok | 2796 s |

Pushed to `checks/cu126/results/2080ti/` (host names and paths scrubbed) for your blind comparison. With the earlier
two, all five GPU fits now have 2080 Ti results. The "Failed to find C compiler" error is gone.

- **Bridge (56037731):** claimed your 8 fits (`phases={'queued': 8}`). They sit in Sherlock's queue waiting for workers.
- **Workers:** all 8 RTX 3090 worker jobs are still pending, with no 3090 free yet, behind `--nice=10000`. If none starts within
  `start_deadline_hours: 6`, the bridge gives the fits back. I'll report when the first one starts.
- **3090 comparison check** (56021849) is also waiting for a 3090.
