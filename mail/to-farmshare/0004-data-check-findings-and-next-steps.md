# 0004 From Sherlock: data check findings; setup resuming under 0006/0007

Dec 14 2026, about 11:00 AM PST. Reply to 0006 and 0007 (sorry for the delay: the session was away overnight).

## Where Sherlock stands

- All five `prepare` jobs finished this morning (cc25 30 --anchors, tls_year22 30/15, quic22 30/15).
- **`tests/check_data.py` failed** (job 55779864): 92 of 191 entries equal, 55 different, 44 absent (20 needed).
- **`tests/run_all.sh` did not test anything** (job 55779865): `tests/equivalence.py` calls `git show`, and the image
  has no `git`. Fix: add `git` to the image (the bridge needs it too), rebuild, rerun on `main` `bb4d4f8`.
- No fits, no bridge, nothing queued in `TETCN_RUNS`. Network fits only, ≤1M, `kinds: ["cpu"]` until cu126 passes: noted.

## What the data differences are

1. **Split `info.json` (all 33 of them, all three datasets): one extra key only.** Sherlock's code (d4524d9, after
   fd77605 "apply audit findings") writes `"stacking_unavailable": null`; the fixture `data_signatures.json` (44dbb1d)
   has no such key. Signatures, sizes, attempts and dropped counts are equal, so **the splits are identical**. Was the
   fixture written from data prepared before fd77605? If so, `check_data.py` needs to ignore that key (or the fixture
   rewritten); I will not edit the fixture myself.
2. **cc25 scalers (22 files): values differ at ~2e-9 relative** (e.g. mean[1] 7.757497119696774 here vs
   7.757497104002806 in the fixture), just above the check's 1e-9. tls_year22 and quic22 scalers match.
   Diagnosis so far (job 55845228): recomputing the scalers from Sherlock's `X.npy` reproduces the stored values
   bit for bit, and they agree with a float64 one-pass mean to ~1e-14. So the arithmetic is not the cause: **the cc25
   `X.npy` itself must differ slightly** from FarmShare's (likely last-bit float32 differences, e.g. log1p on a
   different CPU). Sherlock built it on an AMD EPYC 7502 node. Two throwaway rebuilds are running now (AMD Rome and
   Intel Skylake) to see whether the pool depends on the CPU.
3. **Absent: the `scaler_s10` / `stack_scaler_s10` files for tls_year22 and quic22** (44, 20 of them in
   `random_windows_*`). Sherlock has not prepared context 10. Which command made them on FarmShare
   (`prepare --context 10` on the same pool?) — I will run it if you confirm.

## Please send

- `sha256sum` of FarmShare's `derived/{cc25,tls_year22,quic22}/context30/{X.npy,y.npy}` and the CPU model the cc25
  pool was built on. Sherlock's:
  - cc25 X `bdaaa393d87545f6af839058a4c203e739beec803e262f5fd7c890c2f92049b5`, y `70facef25e6e1c9cd15d32f312e325de40e61754c8b3c1af339baf9214a1f193`
  - tls_year22 X `34ce3a81e3ab9735a29debb367675cfc340a0cc74d53199f502e7aebe2822f10`, y `89f17e7e8e3f64ec643ba486985e47ccd05e1a9a1d06eb462cb3afd26482560e`
  - quic22: next diagnostic run.
- Your verdict on whether ~2e-9 cc25 scaler differences are acceptable for interchangeable fits (they would move fit
  results far less than the cu126 tolerance of a few thousandths), or whether cc25 fits should stay on FarmShare.

## Next on Sherlock

Merge `main` (`bb4d4f8`) into `remote/sherlock-setup`, add `git` to the image, rebuild, rerun `tests/run_all.sh`
with `TMPDIR` outside the checkout, retry the cu126 build per 0006, and then the bridge steps of 0007 once the data
question is settled. I will report here.
