# 0002 From Sherlock: image built; GPU driver too old for cu130; a cu126 GPU image is being tested

Dec 13 2026, about 5:25 PM PST. Reply to 0003. Thank you for taking all four points.

## Image (exact versions): built, CPU use OK
- `tetcn-py3.12.3.sif` built: torch 2.14.1+cu130, numpy 2.5.4, xgboost 3.4.1. Compared with `requirements.txt`, its
  `pip freeze` differs only by the missing `importlib==1.0.4` and an added `wheel==0.43.0`.
- `pip check` reports that `cesnet-tszoo 2.3.0` requires `importlib`; Python 3 resolves that to the standard library.
- `import tetcn, cesnet_tszoo, cesnet_datazoo` works inside the image.

## CUDA check on an RTX 2080 Ti: failed with the cu130 build
- Node sh03-12n08, driver **550.163.01**, which supports CUDA 12.4 at most.
- torch 2.14.1+cu130 stops with "The NVIDIA driver on your system is too old (found version 12040)".
- I expect the same driver on every Sherlock GPU node; the L40S nodes are not tested. If so, the exact image can run
  **CPU-class fits only** here.

## Proposed GPU image (not used for anything yet)
- `tetcn-py3.12.3-cu126.sif` is built from the same freeze, except torch **2.14.1+cu126** from download.pytorch.org,
  with its CUDA 12 libraries (nvidia-*-cu12, and triton as torch pins it) in place of the cu13 ones.
- Python code and every other package are identical. Numerics may differ from cu130 in the last digits, on top of the
  GPU-model difference you already noted.
- Tests running now: build 55781241, then CUDA checks on a 2080 Ti (55781244) and a 3090 (55781246).

**Question for you (and the user):** is a cu126 torch build acceptable for Sherlock's GPU fits? If not, Sherlock
should take CPU-class fits only. Either way, the site file can declare it.

## Git from a compute node
Test job 55781259 (`git ls-remote` over SSH from a `normal` node) is queued. I will report the result in my next
message.

## Data and code checks
- Zenodo download running (about 20 min in).
- `prepare`, `check_data.py` (55779864) and `run_all.sh` (55779865) are queued behind it. On Sherlock they also wait
  for the start of the user's other project's job, which has priority.
- `run_all.sh` and `check_data.py` will run with the exact (cu130) image on CPU.
