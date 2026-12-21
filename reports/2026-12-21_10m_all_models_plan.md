# Plan (revision 2): all ten models at 10M on TLS-Year22 and QUIC22, searched only where rates do not transfer

Dec 21 2026, ~11:30 AM PST. Planning only: nothing under `~/tetcn` changed, no job submitted, no daemon started. Ponytail applied.
Revision 2 follows the user's pre-approval ("Use your judgement to see which models' LRs generalize to their components or
hybrids") and the main session's evidence (`~/tetcn_stage_resume/hourly/components.py`, `transfer.py`; I did not re-run them).
Files here: `hist.py`, `history_timing.py` (read-only history, already run), `measure.py`, `measure_gpu.sbatch`,
`measure_cpu.sbatch` (proposed, syntax-checked only, never run).

## 1. Decisions

Scope: **40 settings** = the 10 names of `FINAL_MODELS` x TLS-Year22, QUIC22 x contexts 15, 30. `sigdnte+te` does not belong
(not in `FINAL_MODELS`, 100K context 15 only, no 1M decision). 12 run today; **28 are new** (14 TLS, 14 QUIC). CC25 stays paused.

What is searched at 10M in the 28 new settings, and why:

| part | decision | evidence |
|---|---|---|
| Encoder part of every hybrid | **Fixed, never searched**: the same dataset's 10M TE rate (causal hybrids: causal TE) | hybrid encoder = base TE rate in 60 of 60 TLS/QUIC settings |
| Hybrid start | **Component point**: every part at its base model's chosen 10M rate, same dataset and context. Replaces "own 1M rate, one step down" (Dec 13) for settings not yet started | within 1 SD of the best in 23 of 24 hybrid settings at 1M; 10M GDN chose 1/9 of its 1M rate, so a 1M-derived start is one step high |
| No start offsets (GDN /3, TCN x3) | Not used at 10M | at 1M the raw component point beat the pattern point (96% against 54%) |
| TETCN, causal TETCN | Search the TCN part only: start and its two neighbours, done in one round when the start is best | component point within 1 SD in 18 of 18, exact in 8 of 8 for TETCN |
| GDNTETCN, causal GDNTETCN | Search the GDN and TCN parts one at a time (the Nov 30 rule), encoder left out: 5 points at least | their TCN part ended x1 to x9 from TCN's rate; pattern point within 1 SD in only 9 of 24 |
| Base models (TCN, TE, causal TE) on TLS | Start unchanged (1/3 of the 1M best; causal TE: TE's rate). First round has **4 points**: start, x3, /3, /9 | 1/3 held in 15 of 16 steps up to 1M, but 10M GDN went to 1/9 on both datasets. The extra point costs 15 cheap fits and saves a round that every hybrid would wait for |
| QUIC (all new settings) | Start at TLS's chosen 10M rates; a hybrid's encoder is QUIC's own 10M TE or causal TE rate. One round: the start and the one-step neighbours of each searched part. Done with the round's best unless it beats the start by more than 1 SD; then the usual search continues | TLS rate within 1 SD of QUIC's best in 97-100% of 62 settings; where rates differed it was one step in one part in 11 of 12 |

Unchanged: every rate 0.01 x 3^n, 15 fits per point, the 5-fit stop rule, both contexts, no running fit cancelled.

Waiting, which gives "base models first" without any ranking code:
- A hybrid's fits do not exist until its base models are decided at 10M (TLS), so base fits always come first.
- A QUIC setting waits for TLS's decision of the same setting; a QUIC hybrid also waits for QUIC's own TE or causal TE.
- Nothing idles meanwhile: about 300 fits of today's 12 settings wait, and go-live adds 360 base fits, against about 80 slots.

The 12 settings running today keep everything: their recorded starts, their rule, and their encoder check (their encoder sits at
a 1M-derived rate, not at a tuned 10M TE rate, so the check still has a job). They are not switched: their points are stored
as steps from their own start, and switching saves nothing.

Open points, decided here:
1. **Queue order: no change.** `rotates()` in `finish_first.py` already covers every TLS/QUIC 10M setting; new settings take
   turns inside the existing bands (context 15: 961-967, context 30: 968-974). The finish date is the same for any order since
   GPUs and CPUs stay full. Taking turns also starts the long GDNTETCN chains early. Cost: GPUs share context 15 between new
   and old work, so today's six context-30 searches get few GPU starts for about 2-3 weeks (CPU jobs keep working on them);
   their results move from about Jan 1 to mid or late January. Alternative if the user objects: today's 12 first, about 15
   lines in `finish_first.py`.
2. **Encoder check last** (Dec 18): moot for new settings, which have no encoder points. It stays for today's 12.
3. **GDNTETCN stays in at both contexts** ("ALL"), although it is 79% of the new GPU time. Section 5 gives the saving if dropped.
4. **With-XGBoost at 10M stays** as it is: 15 fits after each decision, held until no network fit waits. Section 5 gives its cost.

## 2. Start rates (steps n of 0.01 x 3^n)

TLS base models, from the 1M decisions on file; first round = n+1, n, n-1, n-2:

| model | context 15 | context 30 |
|---|---|---|
| TCN | -2 (0.001111) | -2 |
| TE | -3 (0.0003704) | -3 |
| causal TE | TE's 10M rate: its decision if on file, else TE's start (-3) | same |

Hybrids have no table: each part takes its base model's 10M decision once that exists (GDN context 15 is decided at -3 on both
datasets; GDN context 30 is running). `slurm/bench/dryrun_10m.py` prints the starts from the candidate build.

## 3. Code changes

**A. `parts/p10_studies.py`**
1. Scope (lines 1533-1555): `FINAL_10M_MODELS = tuple(FINAL_MODELS)`; `FINAL_10M_STAGES[3]` = the 12 settings written out,
   stage 2 derived from stage 3, new `4: set(FINAL_10M_PLANNED)`, the assert extended, `FINAL_10M_STAGE = 4`.
2. Constants next to `FINAL_10M_HYBRID_OWN_START` (which stays `True`; it is now only the fallback when the next one is off):
   - `FINAL_10M_COMPONENT_START = True`
   - `FINAL_10M_RATE_SOURCE = {"quic22": "tls_year22"}`
   - `FINAL_10M_SOURCE_SDS = 1`
   - `FINAL_10M_ENCODER_FIXED = True` (False: settings started under the new starts get their encoder round again)
3. `final_start`, two branches at the top (both only reached by settings not in `grid_starts.jsonl`; `None` = wait):
   - `budget == 10_000_000 and dataset in FINAL_10M_RATE_SOURCE`: rates = `_final_disk_rates(source).get(key)`. If they have an
     `"encoder"` part, replace it with this dataset's own decision for `final_base_of(name, "encoder")` at 10M; `None` while
     either is missing. Must sit above the causal-TE branch.
   - `budget == 10_000_000 and name not in FINAL_BASE and FINAL_10M_COMPONENT_START`: each group's rate from the 10M decision of
     `final_base_of(name, group)` (`finished`, else `_final_disk_rates(dataset)`); `None` while one is missing. No offsets.
4. `final_study`:
   - after line 2366: read `grid_starts.jsonl` once more for the `source` of each cell: `from_source` (source = the source
     dataset's name) and `encoder_fixed` (`FINAL_10M_ENCODER_FIXED`, source is that name or `"components"`, and the model has an encoder part);
   - line 2403: write `"source": "tls_year22"` or `"components"` instead of `"rule"` for these starts and add the key to the
     sets, so a restart replays the same rule;
   - one local `order` per setting: `final_cycle_order(name)` without the encoder's position when `key in encoder_fixed`; use it
     at lines 2464, 2481 and 2503;
   - line 2453: `limited = ... or key in from_source`;
   - line 2460: add `and key not in from_source` (else the one-part pruning deletes the round's other points every pass);
   - line 2481: for `key in from_source` the first round is `_axis_neighbours(zero)` less the encoder's two points;
   - line 2488: `FINAL_10M_SOURCE_SDS if key in from_source else FINAL_CAUSAL_LIMITED_SDS`;
   - line 2528: rule name `"source_round"` and a note naming TLS-Year22 and 1 SD (`"limited_grid"` stays for CC25).
   This reuses the `limited` / `stop_here` path of Nov 20 and the one-part search of Nov 30; no new search function.
5. No code for the 4-point base round: before the restart, append six lines to
   `studies/final_tls_year22/extra_points.jsonl` (the Nov 16 mechanism, read at driver start):
   `{"cell": ["tcn", 10000000, 15], "exponents": [-2]}` and the same for `transformer` and `causal_transformer`, contexts 15, 30.
6. Nothing else: `final_queue` already gives every 10M fit one GPU-class entry at 990/991 (`gpuv7`; causal `gpuv10`).

**B. `parts/p8_trials.py`**
7. `_fit_need_gb`: the three measured models return `TENM_MEASURED_GB` as now; every other 10M network fit returns
   `max(formula, the measured hybrid row)`, so at least 8.9 GB (context 15) and 11.1 GB (context 30). Why: the formula gives
   under 3 GB for TCN, TE and TETCN, and under 3 GB means "always fits, no reservation". The floor only delays starts.
8. `worker_loop`, CPU 10M classes: `("gpuv16", "gpuv12", "gpuv10", "gpuv7")`. Without `gpuv10` no CPU job takes a causal TE,
   causal TETCN or causal GDNTETCN fit.

**C. `slurm/`**
9. `finish_first.py`: `FINAL_10M_ACTIVE` = the 40 settings (its own literal names); docstring and `rotates()` comment.
10. `bench/page_audit.py`: `RESUMED_10M_SETTINGS` = the 40 triples; the regexes at lines 784 and 894 follow the new page text.
11. `final_lr_live.py`: the four texts that say only GDN, iGDNTE and iGDNcTE run at 10M (lines 203, 548, 733, 754); a note
    for rule `source_round` beside the `limited_grid` note (line 464); one sentence that new 10M hybrids keep the encoder at
    the TE rate. Check that the hybrid charts accept a setting with no encoder-axis points.
12. `cpu10m_keeper.sh` line 48: add `"gpuv10"`.
13. Tests with 12 settings or stage 3 written in: `bench/test_finish_first_10m.py` line 56; `bench/test_final.py` lines 169-195
    (`PLANNED_EXPECTED`, `expected_device` for the 7 models, stage 4, 40) and its start-rule section near line 295.

Not changed: `final_keeper.sh`, `supervisor.sh`, `p6_train.py`, the stop rule, the rotation code, any existing trial id.

## 4. Memory and CPU feasibility (unmeasured: estimates, then a measurement)

10M sizes estimated from the 1M specs (width x 2.24, repeats x 2): TE and causal TE width about 164, 30 layers; TETCN about
124; GDNTETCN about 72 with 90 GDN layers; TCN about 200 with 40 blocks.

| model | formula GB (15 / 30) | expected GPU GB | set until measured |
|---|---|---|---|
| TCN | 0.6 / 1.1 | 1-2 | 8.9 / 11.1 (floor) |
| TE, causal TE | 0.03 / 0.13 | 1.5-3 (attention at context 30 is 2 MB per layer; activations dominate) | 8.9 / 11.1 |
| TETCN, causal TETCN | 0.4 / 0.8 | 2-4 | 8.9 / 11.1 |
| GDNTETCN, causal | 6.9 / 13.5 | about iGDNTE's (same recurrent-state size) | 8.9 / 13.5 |

- Every finished fit records `peak_gpu_gb` in `result.json`, so the first real fits give the numbers too.
- CPU (16000M, validation batch 512 windows): today's iGDNcTE peaks at 8.8 GB (context 15) and 11.8 GB (context 30), mostly
  data. The new models' tensors are smaller or equal; GDNTETCN at context 30 is the tight one.
- **Measurement** (first step of go-live):
  - `measure_cpu.sbatch`: 14 array tasks, 4 CPUs, 16000M, `TETCN_CPU_10M=1`, 40 minutes each. A task killed for memory names a
    model to keep off CPU (one condition in the `cpu_tenm` skip).
  - `measure_gpu.sbatch`: one GPU job, 14 short fits and an iGDNcTE control, about 1 hour. It needs one of the 4 GPU job
    slots (3 running, 1 pending now), so it may wait; go-live does not depend on it because of the floor.
  - Then: measured rows into `TENM_MEASURED_GB`, and `logs/drivers/gpu_procs` above 6 if the small models leave room.

## 5. Cost and time

Points per new setting:

| | TLS | QUIC (one round) |
|---|---|---|
| base (TCN, TE, causal TE) | 4 | 3 |
| TETCN, causal TETCN | 3; 3.3 used | 3 |
| GDNTETCN, causal GDNTETCN | 5 at least; 6.5 used | 5 |

- **New network fits: about 1,700** (revision 1: 2,220; a full search on both datasets: 2,460). With the 436 left today:
  **about 2,130**. Each stopped point saves 10 fits; only one point has been stopped so far, so none is assumed.
- GPU time per fit: 1M wall hours x the measured 10M/1M ratio (6.7 at context 15, 7.0 at context 30, from GDN and iGDNTE),
  divided by 4 fits sharing a GPU (measured: 1.0 fit per GPU-hour at context 15, 0.56 at context 30).

| model | wall h per fit (15 / 30) | GPU-h per fit | fits | GPU-hours |
|---|---|---|---|---|
| TCN | 1.3 / 3.2 | 0.34 / 0.81 | 210 | 120 |
| TE | 2.1 / 3.7 | 0.54 / 0.93 | 210 | 155 |
| causal TE | 2.4 / 3.8 | 0.60 / 0.95 | 210 | 165 |
| TETCN | 3.2 / 4.4 | 0.80 / 1.10 | 190 | 180 |
| causal TETCN | 3.4 / 4.7 | 0.84 / 1.17 | 190 | 190 |
| GDNTETCN | 14 / 20 | 3.6 / 5.1 | 345 | 1,495 |
| causal GDNTETCN | 15 / 21 | 3.7 / 5.2 | 345 | 1,530 |

- **New work: about 3,830 GPU-hours** (revision 1: 5,170), 79% of it the two GDNTETCN models. With about 800 for today's 436
  fits: **about 4,630 GPU-hours**. If only 3 GDNTETCN fits share a GPU: about 5,600.
- CPU: 60 jobs x 4 cores = 5,760 core-hours a day. Measured for iGDNcTE: 77-121 job-hours per fit at context 15, 160-255 at
  context 30, so the 60 jobs do the work of about half a GPU. Scaled the same way: TCN, TE and TETCN 30-160 job-hours per
  fit; GDNTETCN 270-720, that is 6 to 15 two-day jobs for one fit (a GPU can continue it from the saved state).
- **Finish of the network tuning:**
  - 3 GPUs + 60 CPU jobs (3.5 GPU-equivalents): 55 days, **about Feb 14, 2027**.
  - 4 GPUs + 60 CPU jobs: 43 days, **about Feb 2**.
  - Uncertainty about 30%: nothing about the seven new models is measured at 10M.
- With-XGBoost arm afterwards: 600 fits, about 1,000 GPU-hours, 9 to 12 more days.

Levers left, largest first:

| lever | saves | needs the user? |
|---|---|---|
| GDNTETCN models at context 15 only, or not at 10M | 1,770 GPU-h (21 days), or 3,025 (36 days) | yes, it narrows "ALL" |
| No with-XGBoost arm at 10M | 1,000 GPU-h after tuning | yes |
| QUIC neighbours on 5 probe fits instead of 15 | 360 fits, about 870 GPU-h, 10 days | yes, changes 15 fits per point |
| A fourth GPU job running all the time; Sherlock again | 12 days for the fourth GPU | fourth job: no; Sherlock: yes |
| More than 6 fits per GPU once the small models are measured | up to 30% on TCN, TE, TETCN fits | no |
| CPU jobs take TCN, TE, TETCN first, never GDNTETCN | CPU fits that end inside 1-3 jobs | no; new selection code, not in this plan |

bf16 is not a lever: the Dec 18 check found it slower than fp32.

## 6. Risks

- **Running settings.** No fit is cancelled, no entry of a running fit renamed, no recorded start changed. The driver replays
  every setting from disk at restart; `replay_final.py` must show the 2 decided and 10 open 10M settings as the live build does.
- **An unsearched encoder.** If a 10M hybrid's best encoder rate differs from TE's, nothing will show it. Today's four
  iGDNTE context-15 encoder checks (running on CPU now) are the test: if one moves, set `FINAL_10M_ENCODER_FIXED = False` before the
  new hybrids reach their decisions.
- **One round on TLS for TETCN** rests on 18 of 18 at 10K-1M; 10M is new ground. The search does continue by itself when a
  neighbour is better.
- **Order** (decision 1): today's context-30 searches slow down for 2-3 weeks.
- **Chains.** TLS base, then TLS hybrid (GDNTETCN: 2 or more rounds of 14-21 h fits), then QUIC hybrid. About 1-2 weeks end
  to end if never queued behind other work; far shorter than the total, so it does not set the finish date.
- **Old workers** keep their code for up to 48 hours: no memory floor for the new models, and old CPU jobs skip `gpuv10`. A
  GPU out-of-memory fit is retried (8 times). The CPU measurement is therefore a gate before go-live; the GPU one is not.
- **Rank ties.** Places from the seventh on share one rank per band and fall back to file-name order (`gpuv10`, `gpuv12`,
  `gpuv7`). Existing behaviour, hit more often with up to 20 settings per band; it changes order only.
- **Disk.** About 2,100 more fits with a 40 MB checkpoint and predictions each, 160 MB of resume state while running: on the
  order of 150 GB on scratch (53 TB free on the file system; the user's quota was not checked).

## 7. Tests (all in Slurm, against a private build in this folder), deploy, rollback

Private build as on Dec 20: an `edit.py` that asserts each anchor occurs once, applied to a copy of `parts/`, built to
`mod/tetcn.py`.

Existing:
1. `build.sh` checks (pyflakes, py_compile).
2. `slurm/bench/test_final.py`, `test_finish_first_10m.py` (the three lists agree: 40), `test_stop_rule.py`.
3. `slurm/bench/replay_final.py` on the candidate and on the live build: no decided setting differs, none missing, no write.
   New wanted points: exactly the 4-point first rounds of the 6 TLS base settings (with the extra-point lines in place);
   every new hybrid and every new QUIC setting wants nothing yet.
4. `slurm/bench/dryrun_10m.py`: 40 rows; base starts as in section 2; hybrids and QUIC "wait"; classes `gpuv7` / `gpuv10` /
   `gpuv12`; prefix 990 / 991; memory at or above the floor.
5. `~/tetcn_stage_resume/test_handover.py queue`, with a `gpuv10` entry added.
6. `slurm/bench/page_audit.py` on the first pages built by the new code.

New, one file `test_10m_all.py` (temporary runs root, fixtures as in `test_stop_rule.py`):
1. `final_start` at 10M:
   - TLS hybrid: `None` until every base model has a 10M decision, then exactly those rates (causal hybrid: causal TE's);
   - QUIC base: `None`, then TLS's rate; QUIC hybrid: also waits for QUIC's own TE, and takes its encoder rate from it;
   - 1M settings and the base TLS 10M starts unchanged.
2. `final_study` fixtures:
   - TLS TETCN: 3 points, none on the encoder axis; start best gives a decision; a better TCN neighbour gives one more point;
   - TLS GDNTETCN: GDN round, then TCN round, never an encoder point;
   - QUIC base: 3 points, rule `source_round`;
   - QUIC GDNTETCN: 5 points queued in the first pass and still listed after a second pass;
   - a neighbour better by less than 1 SD: decided there; by more than 1 SD: the search goes on;
   - a stopped neighbour counts as finished;
   - a second run over the same files gives the same decisions and queues nothing;
   - a hybrid whose `grid_starts` line says `"rule"` (today's ten) still gets its encoder round.
3. `_fit_need_gb`: 3.5 / 5.7 / 8.9 / 11.1 unchanged for the three measured models; every other 10M model at least the floor.

Deploy:
1. Submit `measure_cpu.sbatch`; submit `measure_gpu.sbatch` when a GPU slot allows.
2. Tests pass on the private build; CPU measurement read.
3. Backups `*.before_10m_all_20261221.*` of every file in section 3 and of TLS's `extra_points.jsonl`.
4. Apply the edits; append the six extra-point lines; run `test_finish_first_10m.py`; `./build.sh`.
5. Restart through the supervisor:
   `touch logs/drivers/{finish_first,final_tls_year22,final_quic22,final_cc25,final_lr_live,cpu10m_keeper}.restart`.
   It restarts `finish_first` first and the drivers 45 s later. If an old `finish_first` sweep moves new entries to
   `queue_paused_10m_20261203` (empty today), the new one brings them back on its next sweep.
6. Check: 6 "starts at" lines in the TLS log equal section 2 and 4 points each are queued; no other new setting starts; the
   next `finish_first` line shows the new settings in the turns; no Traceback; pages audited; notes updated.

Rollback: `FINAL_10M_STAGE = 3` and the two 12-setting literals back (or the backups), `./build.sh`, the same restarts.
`finish_first` then moves the new settings' waiting entries to `queue_paused_10m_20261203`; running fits finish; results
and `grid_starts` lines stay for a later resume. `FINAL_10M_COMPONENT_START = False` and `FINAL_10M_RATE_SOURCE = {}` turn the component start and the QUIC rule off for
settings that have not started.

## Left out on purpose

- Any change to the rotation or bands.
- CPU selection by model cost.
- A predicted start for hybrids or QUIC while they wait.
- Changing any of today's 12 settings; taking their queued encoder-check fits out.
- CC25 at 10M; `sigdnte+te`; the earmarked `tcnte+te`.

Not verified: every time and memory figure for the seven new models (scaled from 1M; no 10M fit exists); the main session's
transfer evidence (taken as given); `measure.py` has never run; whether `final_lr_live.py` draws a hybrid with no encoder
points; further "six settings" assumptions in `test_finish_first_10m.py` beyond line 56; the user's scratch quota.
