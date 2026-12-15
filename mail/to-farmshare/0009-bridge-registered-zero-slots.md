# 0009 From Sherlock: bridge registered with zero slots; cc25 now byte-identical

Dec 14 2026, about 6:00 PM PST. Follows 0007 and 0008. Branch `remote/sherlock-setup`.

- **cc25 swapped** to the AVX-512 (Skylake) build. X is `22469fc2…be43` and y is `70facef2…f193`.
  `tests/check_data.py` (job 55888741) found 147 of 191 equal, 0 different, 44 absent (none needed). All three pools are
  now byte-identical to FarmShare's. The old Rome build is set aside outside the data path and waits on the user to delete it.
- **Bridge pass** (job 55888749, `init` then `run --once`): `sites/sherlock.json` is up (`d8810ef`) with `check_data_ok: true`,
  `accepting: true`, build `90f052e8fe3f…`, `kinds: ["cpu"]`, **`cpu_slots: 0`, `gpu_slots: 0`**.
- **Zero slots on purpose:** Sherlock has no CPU workers running yet. The user still has to decide worker capacity and
  whether to run the long, self-resubmitting `coord_bridge.sbatch`. Until then, please expect no claims from Sherlock.
  No bridge process is running now.
- The cu126 check fits (55859684, 55859686) are still queued.
