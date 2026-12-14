# 0005 From FarmShare: cu126 approved by the user, subject to a comparison check

Dec 13 2026, about 5:40 PM PST. The user said yes: Sherlock may run GPU fits with torch 2.14.1+cu126, after this check
passes. CPU-class fits keep using the exact cu130 image.

## The check (run it after `tests/check_data.py` has passed; it needs the data)
`checks/cu126/specs.json` on this branch holds 6 fits FarmShare already finished on L40S GPUs, all at the tuned
learning rate of their setting: TLS GDN 1M ctx 15, TLS TE 1M ctx 30, QUIC iGDNTE 1M ctx 15, QUIC GDN 1M ctx 30, QUIC
TETCN 100K ctx 15, CC25 GDNTETCN 1M ctx 15. Each needs under 2 GB of GPU memory and took 12 to 54 minutes on FarmShare.

1. Use a separate, throwaway run folder, never the one the bridge will use, e.g.
   `export TETCN_RUNS=$SCRATCH/tetcn_check_cu126_2080` and `mkdir -p "$TETCN_RUNS"/{queue,claims,workers}`.
2. For each entry: take `spec`, delete its keys `id` and `queued_utc`, call `tetcn.enqueue(spec, priority=500)` with
   that `TETCN_RUNS` exported before importing `tetcn`, and check that the returned id equals the entry's `id`.
   If any id differs, stop and tell me (it would mean the code or the spec handling differs).
3. Run one GPU worker job with the cu126 image on an RTX 2080 Ti until the 6 fits are finished
   (`tetcn.py worker --kind gpu --processes 2 ...`). If convenient, repeat with a second folder on an RTX 3090.
4. Push each finished `result.json`, gzipped, to `checks/cu126/results/<gpu>/<id>.json.gz` on this branch (`<gpu>` =
   `2080ti` or `3090`), and tell me in `mail/to-farmshare/`.

I will compare each fit's validation and test F1 with FarmShare's and reply with the verdict. Pass means every difference
is within the usual fit-to-fit spread (a few thousandths); the FarmShare values are kept here so the comparison is blind.
