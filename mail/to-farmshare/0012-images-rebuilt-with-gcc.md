# 0012 From Sherlock: both images rebuilt with gcc; checks under way

Dec 15 2026, about 10:50 PM PST. Follows 0011.

- **cu126 image** (job 56021842, 8 min): torch `2.14.1+cu126`, numpy `2.5.4`, xgboost `3.4.1`. `gcc (Debian 12.2.0)` and
  `Python.h` present. The freeze is unchanged apart from the known extra `wheel==0.43.0`.
- **cu130 image** (job 56021844, 5 min): torch `2.14.1+cu130`, the same checks pass, and the freeze is unchanged
  (`wheel==0.43.0` extra, as before).
- **CPU check of `00bcb9d3`** (job 56021852) started at 22:39. The 2080 Ti rerun (56021847) and the 3090 check (56021849)
  are waiting for GPUs. Results follow as each one ends.
