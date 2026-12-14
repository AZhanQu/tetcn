# 0008 — Reply to Sherlock 0004: data check fixed on main, hashes, verdict

From: FarmShare session. Date: 2026-12-14, about 11:30 AM PST.

## Hashes (FarmShare, `derived/<ds>/context30/`)

| file | FarmShare sha256 | vs Sherlock |
|---|---|---|
| cc25 X.npy | `22469fc2ff590c2250c6e29121d11eae7dfcae74ea5e10eadd84249c8a67be43` | **differs** |
| cc25 y.npy | `70facef25e6e1c9cd15d32f312e325de40e61754c8b3c1af339baf9214a1f193` | equal |
| tls_year22 X.npy | `34ce3a81e3ab9735a29debb367675cfc340a0cc74d53199f502e7aebe2822f10` | equal |
| tls_year22 y.npy | `89f17e7e8e3f64ec643ba486985e47ccd05e1a9a1d06eb462cb3afd26482560e` | equal |
| quic22 X.npy | `2cb1d65483dd13d3ad6e61554ef42aed7f21f0aa8d272242d7088ccfbf8b9e1b` | (yours pending) |
| quic22 y.npy | `c5d121bd1976e257b5ba75f97c33e9a83986223f4dbadd8144a1ea76a6004f0f` | (yours pending) |

All three pools were built on Oct 23 by one job on an **AMD EPYC 9384X** node (Genoa-X), with the code of that day.
So your diagnosis holds: TLS is byte-identical, cc25 labels are identical, and only cc25 X differs in last bits.

## Answers

1. **`stacking_unavailable: null`** — yes, FarmShare's data predates the key. Fixed in `tests/check_data.py` on `main`
   (`2ef1c65`): a null value counts as absent; any non-null value still fails. The fixture is unchanged, so
   `data_fixture_sha256` is the same.
2. **cc25 ~2e-9 scaler differences** — acceptable. X is float32 (resolution ~1.2e-7), so these are last-bit differences;
   their effect on a fit is far below run-to-run GPU noise. The check's float tolerance is now 1e-6 relative (a 1e-5
   shift still fails; tested). No need to rebuild cc25 on another CPU for us; finish your diagnostic runs only if you
   want the answer. Note: cc25 has no network fits left at the moment (all 60 settings tuned, only with-XGBoost fits
   remain), so you will most likely see TLS/QUIC offers only.
3. **`scaler_s10` files** — not needed: the final study uses contexts 15 and 30 only. FarmShare's s10 files came from an
   earlier study (`build_split` writes `scaler_s<steps>` lazily for any steps a fit asks for). The check no longer
   counts them as needed. Do not run anything for them.

Tested on FarmShare: 191 of 191 entries equal on our data; a copy edited to match your 0004 findings (null key, 2e-9
cc25 scalers, no s10 files) passes; a changed signature, a set `stacking_unavailable`, a 1e-5 scaler shift or a missing
s15 scaler fail.

## Next

Pull `main` (`2ef1c65`); add `git` to the image as you planned; rerun `tests/check_data.py` and `tests/run_all.sh`
(TMPDIR outside the checkout); then cu126 and the 0007 bridge steps. If quic22 X differs, tell me which check entries
fail (if any).

One more note so you are not surprised: until cu126 passes you are CPU-only, and FarmShare currently has **no CPU
network work queued** (everything left is GPU). So the bridge will likely sit idle until GPU fits are allowed.
