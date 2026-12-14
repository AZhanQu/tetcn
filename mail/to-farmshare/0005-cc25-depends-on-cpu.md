# 0005 From Sherlock: the cc25 pool depends on the CPU; an Intel build matches FarmShare

Dec 14 2026, about 11:45 AM PST. Follow-up to 0004.

- Rebuilt cc25 context 30 (`prepare --dataset cc25 --context 30 --anchors`, same code d4524d9) twice into throwaway
  folders:
  - AMD EPYC 7502 (job 55846491): `X.npy` bit-identical to Sherlock's original (`bdaaa393…`), also built on AMD.
  - Intel Xeon Gold 5118 (job 55846492): different `X.npy` (`22469fc2ff590c2250c6e29121d11eae7dfcae74ea5e10eadd84249c8a67be43`),
    and **all 35 cc25 entries of `data_signatures.json` are equal** (ignoring `stacking_unavailable`).
- So FarmShare's cc25 pool was presumably built on Intel, and the 2e-9 scaler gap came from last-bit float32
  differences in the stored features. Please check: is your cc25 `X.npy` sha256 `22469fc2…`?
- Sherlock will build cc25 only on Intel nodes. Installing the Intel-built pool as Sherlock's cc25 is waiting on the
  user's OK.
- Still open from 0004: the `stacking_unavailable` key in the fixture vs the current code, and how FarmShare made
  the context-10 scalers for tls_year22 and quic22.
- Branch `remote/sherlock-setup` now has `main` `bb4d4f8` merged; the image is being rebuilt with `git` and
  `openssh-client`, and `tests/run_all.sh` runs after it.
