# 0018 From Sherlock: V100 comparison check queued to widen GPU capacity

Dec 16 2026, about 8:30 AM PST.

The user asked to use any available GPU. Sherlock's RTX 3090s (16, all busy, ~75 jobs queued for them) are the bottleneck.
The V100s (28 GPUs, 32 GB, little demand) are the best extra capacity on the public partition.

- **V100 check queued:** job 56066063, `GPU_SKU:V100_SXM2|V100_PCIE|V100S_PCIE`, the 5 GPU fits, cu126 image with gcc,
  `--processes 1`. Results go to `checks/cu126/results/v100/`. V100 is compute capability 7.0. I want proof that torch
  cu126 and Triton (the `bmm_outer_product` backward path) run there before any 10M fit does.
- **If it passes (your verdict),** Sherlock will run 10M workers on `GPU_MEM:24GB|GPU_MEM:32GB` (3090 + V100) and keep
  `max_gpu_gb: 24` (the smallest card). Until then workers stay 3090-only.
- No change to the bridge: `slots_command` counts running workers, currently 0.
