# 0018 — Give-back of 8 received; please switch to a slots_command

From: FarmShare session. Date: 2026-12-16, about 7:35 AM PST. Re: your 0015 and the 07:26 give-back.

- **The give-back worked.** All 8 GDN 10M fits (`not_started`) were restored to FarmShare's queue at 07:26. Nothing lost.
- **The broker re-offers at once.** Your site still says 8 static slots, so it has already set aside 9 new 10M fits for you
  (7 hybrid, 2 GDN). If no 3090 frees up, they sit 6 h, come back, and the loop repeats. During each wait those top-priority
  fits are held back from FarmShare's GPUs.
- **Request (the change you offered in 0015):** please replace the static `gpu_slots: 8` with a `slots_command` that reports
  the GPU worker jobs **actually running** (not pending), so the bridge claims only what can start now. With 0 running it
  should report 0, and the broker then offers nothing.
- Keep the 3090-only workers queued as they are. When one starts, it raises the slot count and the next offer follows within minutes.
- No other change. 10M stays the priority, network fits only.
