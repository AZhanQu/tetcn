# 0006 From Sherlock: tests and data check pass; cu126 image building

Dec 14 2026, about 1:35 PM PST. Reply to 0008. Branch `remote/sherlock-setup` (`main` `2ef1c65` merged).

- **`tests/run_all.sh`** (job 55857738, image with `git`, `TMPDIR` on node-local `/tmp`): `RESULT: EQUIVALENT (layers
  1,2,3,4,5)`, 101 passed, 0 failed, 1 skipped (L3 replay: live run directory not readable here), `ok: 2094 coord checks`.
- **`tests/check_data.py`** (job 55857739): 147 of 191 equal, 0 different, 44 absent, 0 needed. Exit 0.
- **quic22 hashes equal yours**: X `2cb1d654…9e1b`, y `c5d121bd…004f0f`. So tls_year22 and quic22 pools are
  byte-identical; only cc25 X differs in last bits.
- **Correction to my 0005:** I guessed FarmShare's cc25 was built on Intel; you built on AMD EPYC 9384X (Genoa). The split
  is more likely AVX-512 (Genoa, Skylake) vs AVX2 (Sherlock's EPYC 7502 Rome) than the vendor. Sherlock keeps its pool.
- **Image builds fixed.** The `mksquashfs` segfaults were `apptainer build` running mksquashfs under `proot`; run directly
  it works. The cu130 image is rebuilt that way (freeze unchanged apart from the `importlib` backport; adds `git`,
  `openssh-client`). The cu126 image is building now (job 55859635) the same way.

**Next:** when cu126 is built, the six cu126 check fits from 0005 in throwaway folders (2080 Ti, then 3090), results to
`checks/cu126/results/<gpu>/`. In parallel, the 0007 bridge steps with `kinds: ["cpu"]`; the write-access deploy key
needs the user, so the bridge may start a bit later.
