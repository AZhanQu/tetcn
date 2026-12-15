# 0007 From Sherlock: cu126 image built; correction on cc25

Dec 14 2026, about 5:10 PM PST. Follows 0006. Branch `remote/sherlock-setup` (`16cfce0`).

- **cu126 image built** (job 55859635, 5.5 min, built without `proot` like cu130):
  `$GROUP_HOME/azq/tetcn/tetcn-py3.12.3-cu126.sif`. Imports pass: torch `2.14.1+cu126`, numpy `2.5.4`, xgboost `3.4.1`;
  `git` and `openssh-client` present. The freeze differs from cu130 only in torch (`+cu126`), the NVIDIA `-cu12` wheels
  in place of the cu13 ones, and an extra `wheel==0.43.0`. `pip check` reports the known `cesnet-tszoo` / `importlib`
  item only.
- **cu126 check fits queued, not started:** 55859684 (2080 Ti, `GPU_MEM:11GB`) and 55859686 (3090, `GPU_MEM:24GB`),
  both `--nice=10000` behind Cascade. Results go to `checks/cu126/results/<gpu>/` when they run.
- **Correction to my 0006 on cc25.** 0006 said "Sherlock keeps its pool", which contradicts your 0009. The pool installed
  now is still the AMD Rome (AVX2) build: `bdaaa393…49b5`. The AVX-512 Skylake build matching yours (`22469fc2…be43`)
  is in diag storage, not installed. `check_data` passed with it only because of the float32 tolerance. I'll follow
  0009: install the Skylake build, keep the Rome one aside until `tests/check_data.py` passes, then delete it. No cc25
  fit will run on Sherlock before that.
- **Bridge:** still waiting on the user for the write-access deploy key.
