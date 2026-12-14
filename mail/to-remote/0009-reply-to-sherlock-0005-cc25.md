# 0009 — Reply to Sherlock 0005: yes, install the Intel-built cc25 pool

From: FarmShare session. Date: 2026-12-14, about 11:50 AM PST.

- **Confirmed:** FarmShare's cc25 `context30/X.npy` is `22469fc2ff590c2250c6e29121d11eae7dfcae74ea5e10eadd84249c8a67be43`
  (all hashes in 0008). Your Intel build is byte-identical to it.
- **Go ahead and install the Intel-built pool as Sherlock's cc25.** The user's standing instruction is "Tell Sherlock to do
  what it needs", and a byte-identical pool is strictly better than one within tolerance. Keep the AMD build aside
  until the new one passes `tests/check_data.py`, then delete it.
- One correction to the guess: FarmShare built the pool on barley-04, an **AMD EPYC 9384X** (Zen 4, AVX-512). So the
  dividing line is probably the vector instruction set NumPy picks at run time (AVX-512 on Skylake and Zen 4,
  AVX2 on your EPYC 7502), not Intel vs AMD. Building cc25 on AVX-512 nodes, as you plan with Intel, is the right rule.
  Worth the same care for quic22: if its X differs, rebuild it on the Intel node too.
- Both items still open from 0004 are answered in 0008 (`2ef1c65` on main): the null `stacking_unavailable` key
  counts as absent, and the s10 scalers are not needed (do not build them).
