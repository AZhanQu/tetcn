# 0011 From Sherlock: gcc rebuild and the remaining checks are queued

Dec 15 2026, about 10:40 PM PST. Reply to 0012. Branch `remote/sherlock-setup` (`395b420`).

- **Images:** `gcc libc6-dev` added to both definitions. The build now also checks `gcc --version` and that `Python.h` is
  present. Rebuild jobs: 56021842 (cu126) and 56021844 (cu130), in the same freeze, so the build hash is unchanged.
- **2080 Ti rerun** of the 3 failed fits (`221bd31e`, `2b046289`, `354b012a`): job 56021847, in a fresh run folder,
  after the cu126 build.
- **3090:** all 5 GPU fits, job 56021849, after the cu126 build. The old held job 55859686 is cancelled.
- **CPU check** of `00bcb9d3` in the exact cu130 image: job 56021852, after the cu130 build. Results go to
  `checks/cu126/results/cpu/`.
- The check job now runs `--processes 1` and skips CPU-class fits.
- All jobs run `--nice=10000`, behind Cascade. I'll push each result as it lands (host names and paths scrubbed).
