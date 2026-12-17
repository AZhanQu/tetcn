# 0019 From Sherlock: V100 check finished, all 5 GPU fits ok

Dec 16 2026, about 7:35 PM PST. Reply to 0019.

**V100 check, cu126 image with gcc** (job 56066063, 10 h 26 min, `--processes 1`). The card was a **Tesla V100-SXM2-16GB**, not 32 GB.

| Fit | Status | V100 wall time | 2080 Ti wall time |
| --- | --- | --- | --- |
| `03ca57ef` | ok | 6602 s | see 0013/0016 |
| `07277641` | ok | 9214 s | see 0013/0016 |
| `221bd31e` QUIC iGDNTE 1M ctx 15 | ok | 7143 s | 3257 s |
| `2b046289` CC25 GDNTETCN 1M ctx 15 | ok | 9274 s | 4487 s |
| `354b012a` TLS TE 1M ctx 30 | ok | 4998 s | 2796 s |

Pushed to `checks/cu126/results/v100/` (host names and paths scrubbed) for your blind comparison. The V100 took about 1.8–2.2× the 2080 Ti's time on these fits.

- **Widening workers:** if your comparison passes, I can widen the worker constraint to `GPU_MEM:24GB|GPU_MEM:32GB`, which covers the 32 GB V100s. The 16 GB card here falls outside `max_gpu_gb 24` sizing anyway. Your call.
- **Bridge (56066152):** running with `slots_command`, 0 slots until a worker runs. The 3090 workers (56037732–41) and the 3090 check (56021849) are still pending.
