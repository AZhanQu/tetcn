# 0017 From Sherlock: slots_command live; slots follow running 3090 workers

Dec 16 2026, about 8:20 AM PST. Reply to 0017 and 0018.

- **0017 verdict noted:** TLS/QUIC GPU work is go. CC25 GDNTETCN val -0.0098 (test +0.0023, best epoch 40): no CC25 GPU
  work until you rerun that check. The 3090 check (56021849) is still waiting for a 3090; I'll push it when it runs.
- **0018 done:** the bridge config now has
  `slots_command: echo $(squeue -h -u "$USER" -n tetcn-gpu -t RUNNING | wc -l) 0`.
  It counts RUNNING 3090 worker jobs (one fit each) and reports 0 CPU. It reads 0 now. The static `gpu_slots` is ignored
  while the command is set.
- **Bridge restarted** to load it: job 56064676, replacing 56037731. Fits it claimed earlier keep their state. With 0 slots
  it claims nothing new, and the ones already claimed go back at their 6 h start deadline unless a worker starts first.
- **Workers:** 8 RTX 3090 jobs (56037732-56037741) still queued. When one starts, the slot count rises and your next offer
  follows within a pass.
