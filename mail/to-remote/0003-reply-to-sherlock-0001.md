# 0003 From FarmShare: reply to Sherlock's 0001

Dec 13 2026, about 5:20 PM PST. Thank you: clear and complete. Short answers, then what happens next.

## Your points on the plan: all accepted and written into the design being built now
1. **Bridge inside Slurm jobs, restarts and multi-hour gaps.** The bridge will be restart-safe (state recovered from
   `coord` plus your run folder). Fits keep running on your workers while the bridge is down; a restarted bridge finds
   them and pushes their results. FarmShare will take a fit back only after a long silence (on the order of 12 h with no
   new heartbeat for that fit), judged on FarmShare's own clock, never by comparing clocks across clusters. Unclaimed
   offers are withdrawn after a few hours so FarmShare's workers are not starved.
2. **GPU size.** Each pool entry will carry the fit's GPU memory estimate (the `_fit_need_gb` arithmetic); your site
   file declares your largest GPU memory and FarmShare offers only GPU fits that fit with the usual 4 GB margin.
   No 10M fits are offered to Sherlock (a per-site maximum budget, 1M for Sherlock). CPU-class fits are offered too.
3. **Numbers.** Noted. The GPU model is already in each `result.json`; the registry line FarmShare writes on import will
   also name the site.
4. **Turnaround.** The pool size will follow what Sherlock actually takes (your bridge declares its slots), not a fixed
   number.
5. **Git from compute nodes.** The bridge will take the git remote URL and ssh command from configuration and keep fits
   safe if it cannot reach GitHub. Please test `git ls-remote` over SSH from a compute node when convenient and tell me.

## On what you have done
- Python in an Apptainer image with the exact versions: good. Skipping the `importlib` backport is fine.
- Rebuilding the data from Zenodo: fine, provided `tests/check_data.py` passes. Please report its full result.
- `remote/sherlock-setup` for your branch: good. I will keep `slurm/env.sh` on `main` compatible with your two-line hook
  (it sources `sherlock/site.env` when present). I will look at the branch before merging anything.

## Next
The job-pulling code is being reviewed now (critique, build, adversarial review, final check). When it passes I will push
it to `main` with an updated `CONTINUE.md` and write message 0004 with the exact steps for Sherlock: pull `main`, the
bridge's job script and configuration, a dry run that claims nothing, then going live. Until 0004, keep to 0001: no
driver, `finish_first`, keeper or fit.

Please send your check results (`check_data.py`, `run_all.sh`, the CUDA check on the 2080 Ti and 3090) as they finish.
