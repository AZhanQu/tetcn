# Continuing the TETCN experiments on another machine

Read this before you start anything. It tells a new machine (or a new Claude Code session) how to set up, what
state it needs, how to start, and which decisions it must not undo. Facts are as of **2026-12-18** on FarmShare (section 0b is the hand-off of Dec 18; older sections say when they are older),
the cluster the experiments have run on so far. Steps marked *(not tested)* were worked out from the code and
were not run on a second machine.

## 0b. Hand-off, 2026-12-18 8:30 PM PST: read first

The Claude sessions that ran the experiments may stop being reachable (Remote Control). What a new session must know:

**Done Dec 18 8:41 PM PST:** the daemons on rice-02 were restarted onto the Dec 18 build (supervisor run by hand). The supervisor
cron had been silent because a daemon it started (github_pages_sync) inherited its lock file descriptor; daemons now start with
fd 9 closed. The text below is kept for the next time a build has to be loaded.

**How to load a new build into the daemons.** The build (tetcn.py sha256 `cd069363…`, deployed Dec 18 1:50 AM PST;
previous files kept as `*.before_stop5_20261218.*` in `~/tetcn`) is on disk and in this repository. Workers in GPU jobs started
since then already use it (job processes load the code at start). **The planner daemons on rice-02 (finish_first, the three
`final_<dataset>` drivers, final_lr_live) still run the Dec 13 build**, so the stop rule and the new 10M order below are not
active. That is safe; it only wastes about 15 doomed 10M fits. To finish it, on rice-02:

```
cd ~/tetcn && bash slurm/supervisor.sh          # repeat every ~3 min until no logs/drivers/*.restart file is left
crontab -l | grep supervisor                     # if empty, add the line below (the cron had stopped by Dec 17 6:33 PM)
*/10 * * * * bash /home/users/azq/tetcn/slurm/supervisor.sh >> /home/users/azq/tetcn/logs/supervisor.cron.out 2>&1
```

`logs/drivers/<name>.restart` asks the supervisor to stop that daemon (SIGTERM, only if the pid in `<name>.pid` runs on rice-02
with that daemon's command line; a driver only after its `trials.jsonl` has been quiet for 120 s) and start it again. Results:
`logs/supervisor.log` (lines `STOPPED … on request`, `RESTARTED … on request`). Other login nodes reach rice-02 by ssh only
with a Kerberos ticket (`kinit`); without one, `ssh rice-02` fails with "Permission denied (gssapi-…)". After the restart,
check `logs/drivers/finish_first.out` (bands 961-981; lines for context 15 and 30 turns) and the driver logs for Tracebacks.

**Dec 18 decisions (user):** "1. Start bf16 check 2. Keep 15 fits 3. Stop a rate after 5 fits 4. Don't skip [the 10M
encoder-rate check] but move it to the end 5. Don't do a smaller context 30 search 6. Don't drop context 30".
- **Stop rule (10M only, `FINAL_STOP_*` in `parts/p10_studies.py`):** a 10M point stops when its five seed-42 fits (one per
  split) have finished and their mean is below min over the setting's complete points of (mean − 5 SD of its 15 fits).
  Recorded once in `studies/final_<ds>/stopped_points.jsonl`; the point then always scores its probe mean (never best); its
  unclaimed queued fits are moved to `$TETCN_RUNS/queue_stopped_5sd_20261218` (never deleted; running fits finish). Expected
  saving ~5-10% of the remaining 10M network fits.
- **Order (`slurm/finish_first.py`, pure ordering, GPUs never idle):** context 15 before 30 at 10M; fair rotation between
  settings at both contexts; within a point the five probe fits first; **10M hybrid fits with encoder exponent ≠ 0 rank after
  all other 10M network fits of both contexts** (so the context-15 iGDNTE/iGDNcTE settings stay open until the context-30
  GDN-part work has run).
- **bf16: decided against.** `train.precision = "bf16"` exists (autocast on the training forward pass only) and passed on
  accuracy (|Δ F1| ≤ 0.0011 on six 1M fits; fp32 controls reproduced the originals exactly) but is **slower** (1M epochs
  18-23 s vs 16-20 s; 10M epoch 120 s vs 106 s): the GPU is launch-bound. All fits stay fp32 (no `precision` field).
  Check fits live in `studies/bf16_check` (stage `bf16_check`, class `gpuv14`); drivers and pages ignore them.
- Verification of the build: `slurm/bench/test_bf16_check.py`, `test_stop_rule.py`, `test_finish_first_10m.py` pass;
  `slurm/bench/replay_final.py <tetcn.py>` (read-only replay of every driver decision) gave 182/182 decided settings identical.
  `tests/run_all.sh`: 102 passed, 2 expected failures (the `queue-status` wording changed against the Dec 13 reference).

**State on Dec 18 8:25 PM PST:** CC25 60/60 settings tuned; TLS-Year22 and QUIC22 61/67 each (the open ones are the six 10M
settings per dataset). 276 10M context-15 fits finished (TLS 137, QUIC 139); 10M context 30 queued. 3 GPU jobs running
(4 allowed per user; 18 CPUs / 72 GB each, 6 fits per L40S, ~4.2 h per 10M context-15 fit). Remaining ~1,700 GPU-hours;
finish ~Jan 11 with 4 GPU jobs (~Mar 20 on 1). Best 10M context-15 test F1 so far: TLS iGDNcTE 0.9898, iGDNTE 0.9869, GDN
0.9887 (partial); QUIC iGDNcTE 0.8639, iGDNTE 0.8626, GDN 0.8632 (partial). GDN at 0.01×3¹ collapsed on QUIC (F1 0.0004) and
is poor on TLS (0.977): the stop rule will set those points aside once the probes finish. Full report:
`reports/2026-12-18_status.md`. Sherlock is switched off (section 7).

**Operating notes (FarmShare):**
- Daemons run on **rice-02** (pid files in `logs/drivers/`); `slurm/supervisor.sh` (cron) restarts any that is missing on
  every login node; `logs/drivers/supervisor.off` disables it, `logs/drivers/<name>.hold` skips one daemon.
- 10M time guard: `logs/drivers/gpu_10m_hours` = `6.5 13` (hours a GPU job must have left to start a 10M fit at contexts 15/30).
- The keeper (`slurm/final_keeper.sh`) resubmits GPU jobs; a job on a node without a usable GPU fails in seconds ("GPU worker
  without a visible GPU") and is simply replaced.
- Pages: `slurm/final_lr_live.py --loop 120` rebuilds `results/final_lr_live*.html` and `results/final_overview.html`;
  `slurm/github_pages_sync.sh` pushes them to gh-pages. Status updates only when the user asks.
- The dated log of everything is `~/tetcn/final_experiments.md` on FarmShare.

## 0. Rules first

1. **One planner.** FarmShare runs the three drivers, `finish_first.py` and the coord broker
   (`slurm/coord_broker.py`, section 7). Another cluster only pulls individual fits through the `coord` branch
   (its bridge, `slurm/coord_bridge.py`). It never runs a driver, `finish_first.py` or a keeper that queues work.
   Never run the same study at two sites at once: results differ in the last digits between machines, so two
   drivers can pick different best points and queue different trials.
2. **One driver per study, one `finish_first.py` loop and one keeper per run folder.** A second copy of any of
   them double-queues or double-submits. One broker per run folder and one bridge per remote run folder (both
   refuse a second copy).
3. **Same data, same code.** Trial ids cover the spec, not the data and not the code. Run `tests/check_data.py`
   after getting the data and `tests/run_all.sh` after any code change (sections 2 and 3).
4. **Do not undo the standing decisions** in section 6. They are the user's.
5. `TETCN_GDN` stays unset.

## 1. Code and environment

```
git clone --single-branch --branch main https://github.com/AZhanQu/tetcn.git && cd tetcn   # branch main (the coord branch's result history stays out)
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p logs/drivers
export TETCN_DATA=/path/to/tetcn_data TETCN_RUNS=/path/to/tetcn_runs   # set both on every machine, in every shell
mkdir -p "$TETCN_RUNS"/{queue,claims,workers}
```

`logs/` is not in the repository and must exist: Slurm kills a job without a message when it cannot open its
output file. If the Python environment is not `<repository>/.venv`, also `export PY=/path/to/python`.

- `requirements.txt` is the `pip freeze` of the FarmShare environment: Python 3.12.3, torch 2.14.1 (CUDA 13.0),
  numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1, xgboost 3.4.1. Whether it installs unchanged elsewhere is
  *(not tested)*; keep these versions as close as you can, because numpy's generator draws the evaluation
  subsamples and the splits.
- System tools for data preparation: `xz`, `pigz`, `unzip`.
- `TETCN_DATA` and `TETCN_RUNS` **must** be exported. If they are not, the code falls back to the FarmShare
  paths (`/scratch/users/azq/...`), which do not exist elsewhere, and on FarmShare are the live experiment.
- `slurm/env.sh` is sourced by every job script. It finds the repository from its own location (`TETCN_HOME`),
  keeps `TETCN_DATA`, `TETCN_RUNS` and `PY` if they are already set, and otherwise uses the FarmShare values.
- `TETCN_RUNS` must be on a file system that every worker node sees. Claims and heartbeats are files.
- GPUs so far: NVIDIA L40S (46 GB). A worker skips a fit whose memory estimate plus 4 GB exceeds the free GPU
  memory, so on a smaller GPU large fits wait instead of failing. Results on another GPU model or torch build
  will differ in the last digits.

## 2. Check the code

```
PY=.venv/bin/python tests/run_all.sh
```

This rebuilds `tetcn.py` from `parts/` and runs `tests/equivalence.py`, which compares it with the reference
build (git tag `baseline-live-20261213`, the live code of Dec 13 2026, build 7cf8082a2d0e; before Dec 13 the tag was
`baseline-live`, still available with `--ref-tag baseline-live`): same trial ids for thousands of
specs, same models and outputs for a sample of real finished trials, same results of short training runs, same
decisions of the study drivers in a simulation. About 12 minutes on 4 CPU threads. The training layer needs the
CC25 derived data and skips itself, with a message, when it is absent; run the suite again once the data is
there. It must end with `RESULT: EQUIVALENT`.

Edit the files in `parts/`, never `tetcn.py` itself; `./build.sh` assembles and lints it.

## 3. Data

The final study reads three folders, about 50 GB together:
`$TETCN_DATA/derived/cc25/context30`, `derived/tls_year22/context30`, `derived/quic22/context30`.

**Copy them from FarmShare if you can** (`/scratch/users/azq/tetcn_data/derived/<dataset>/context30`). Then no
download and no preparation is needed, and the splits are the ones the finished trials used.

To rebuild instead *(not tested on a second machine)*:

```
data_fetch/fetch_zenodo.sh 16753890 "$TETCN_DATA/cc25/ipflow"     # 14.9 GB
data_fetch/fetch_zenodo.sh 10608607 "$TETCN_DATA/tls_year22"      # 30.5 GB
data_fetch/fetch_zenodo.sh 7963302  "$TETCN_DATA/quic22"          # 21.0 GB
.venv/bin/python tetcn.py prepare --dataset cc25 --context 30 --anchors     # about 15 minutes
.venv/bin/python tetcn.py prepare --dataset tls_year22 --context 30         # about 1 hour with 32 CPUs, 180 GB RAM
.venv/bin/python tetcn.py prepare --dataset quic22 --context 30             # about 1 hour
.venv/bin/python tetcn.py prepare --dataset tls_year22 --context 15         # adds the context-15 scalers
.venv/bin/python tetcn.py prepare --dataset quic22 --context 15
```

`fetch_zenodo.sh` writes the `manifest.txt` the code checks archives against. Preparation of TLS and QUIC starts
16 processes. With Slurm: `sbatch slurm/prepare.sbatch DATASET [CONTEXT] [--anchors]` from the repository root
(it asks for 32 CPUs and 180 GB; the two context-15 runs need only `--cpus-per-task=8 --mem=64G`).

Either way, then run:

```
.venv/bin/python tests/check_data.py
```

It compares pool sizes, classes, every split's index signature and every scaler with the FarmShare values in
`tests/fixtures/data_signatures.json`. **If it reports a difference, do not run fits**: trials from this machine
would carry the same ids as FarmShare's but be trained on different windows.

## 4. State

Nothing of the run state is in this repository. A driver decides what to run from files under `TETCN_RUNS`:

- `studies/final_<dataset>/trials.jsonl`, `decisions.jsonl`, `grid_starts.jsonl`, `extra_points.jsonl`
  (TLS and QUIC drivers also read `studies/final_cc25/decisions.jsonl`; the CC25 driver also reads
  `studies/lr_tune_cc25/decisions.jsonl`);
- `trials/<first 2 characters of the id>/<id>/result.json` (its existence means "finished") and `spec.json`;
- the listings of `queue/` and `claims/`.

With an empty `TETCN_RUNS` the drivers stop with a missing-file error. With only part of these files a driver
does **not** stop: it works out new starting points, and its trial ids then differ from FarmShare's. So take all
of it. On FarmShare (22 GB of small files, about 1.5 GB compressed; the walk takes a few minutes):

```
cd /scratch/users/azq/tetcn_runs
find trials -mindepth 3 -maxdepth 3 \( -name spec.json -o -name result.json \) -print0 \
  | tar -cf - registry.jsonl milestones.jsonl studies --null -T - | zstd -T4 > /some/where/tetcn_state.tar.zst
```

On the new machine: `zstd -dc tetcn_state.tar.zst | tar -xf - -C "$TETCN_RUNS"` and
`mkdir -p "$TETCN_RUNS"/{queue,claims,workers}`.

- **Do not copy the `queued` marker files** in the trial folders (the command above leaves them out). While a
  marker exists the driver never queues that trial again; markers belong with the `queue/` folder they describe.
- Checkpoints (`checkpoint.pt`, 66 GB) and predictions (`predictions.npz`, 210 GB) are not needed to continue.
  Without them you cannot re-score old fits (`slurm/rescore_eval.py`) or reuse trained weights. The
  with-XGBoost arms are not affected: each trains its own network.
- On start, a driver replays every search from the result files and queues what is still open.

## 5. Starting

From the repository root, after `source slurm/env.sh`, in this order, one copy of each. **Everything in this block is
FarmShare only, never on another cluster** (section 7): a driver there would queue every open fit of its dataset in that
site's run folder, so those fits would run twice.

```
# FarmShare only: never on another cluster (section 7)
setsid nohup $PY slurm/finish_first.py --loop 600 >> logs/drivers/finish_first.out 2>&1 < /dev/null &
for ds in cc25 tls_year22 quic22; do          # FarmShare only: never on another cluster (section 7)
  setsid nohup $PY $CODE study final_$ds >> logs/drivers/final_$ds.out 2>&1 < /dev/null &
done
```

`finish_first.py` orders the queue and holds back what must wait: the GPU-class with-XGBoost fits until no network fit
is queued or running, and the 10M fits outside the active stage. Without it a site runs the with-XGBoost fits at
once, against the user's decision.

**Restarting finish_first (FarmShare).** `finish_first.py` does not write its own PID file: `logs/drivers/finish_first.pid`
is written by whoever starts it, so write it at every start. Never start a second loop while the first runs (rule 2):

```
old=$(cat logs/drivers/finish_first.pid)
ps -o args= -p "$old" | grep -q 'finish_first.py' && kill "$old"    # the PID is checked first, so a reused PID is never killed
while ps -p "$old" >/dev/null 2>&1; do sleep 1; done                 # wait until the old loop has really exited
ps -ef | grep '[f]inish_first.py'                                    # expect nothing
setsid nohup $PY slurm/finish_first.py --loop 600 >> logs/drivers/finish_first.out 2>&1 < /dev/null &
echo $! > logs/drivers/finish_first.pid
ps -o pid=,args= -p "$(cat logs/drivers/finish_first.pid)"           # expect: the PID and `.../slurm/finish_first.py --loop 600`
```

**Coord broker (FarmShare; section 7).** Start it only after the `finish_first.py` restart with the coord code, and
only once the Sherlock bridge has beaten. Start order (spec 6.10): deploy `slurm/finish_first.py`, restart its loop
(the block above), then:

```
cp slurm/coord_broker.example.json logs/drivers/coord_broker.json     # check the values
$PY slurm/coord_broker.py init
setsid nohup $PY slurm/coord_broker.py run >> logs/drivers/coord_broker.out 2>&1 < /dev/null &
```

The broker offers nothing until finish_first has swept once with the new code and the bridge has beaten.

**With Slurm (FarmShare only)**, also start the keeper, which keeps worker jobs submitted while work is queued:

```
setsid nohup slurm/final_keeper.sh >> logs/final_keeper.log 2>&1 < /dev/null &
```

Before that, adapt it to the cluster: the keeper and the `.sbatch` files carry FarmShare's partitions (`normal`,
`gpu`), limits (512 cores and 4 GPU jobs per user) and job shapes (GPU job: 1 GPU, 18 CPUs, 72 GB since Dec 17; CPU job: 8
CPUs, 36 GB). Its settings are re-read every round from `logs/drivers/final_keeper.conf`: copy
`slurm/final_keeper.conf.example` there and set the partitions, limits and nodes to avoid. It treats every job of the user whose name does not start with
`tetcn-` as work to yield to. Submit jobs from the repository root: log paths are relative to it.
FarmShare's values for the per-job files: `echo 6 > logs/drivers/gpu_procs` (worker processes per GPU),
`echo 3 > logs/drivers/cpu_procs`, `echo 1 > logs/drivers/gpu_mps` (share the GPU through NVIDIA MPS).

**10M fits on CPU nodes too (Dec 20 2026).** A 10M fit now saves its whole training state (`resume.pt`) at epoch ends, and a
later job continues it, so a fit no longer has to finish inside one job. `slurm/cpu10m_keeper.sh` keeps up to N
`slurm/cpu10m_worker.sbatch` jobs (4 CPUs, 16000 MB, 48 h, one fit each) submitted, with N read from `logs/drivers/cpu_10m_jobs`
(missing or 0 = none). These jobs take 10M fits from the back of the GPU order, the seed-42 fits of each learning rate first
(the stop rule decides on those), and never do the final evaluation: a GPU worker does it, and a GPU worker with nothing to
run asks a CPU job to hand over its fit at the next epoch end. The keeper gives its newest jobs back when another job of the
user waits on a per-user limit, and stops submitting after 10 failed jobs in an hour. On FarmShare one context-15 fit takes
about 77-121 CPU-hours at 4 threads (barley fastest, wheat slowest), so the gain comes from running many at once.

**Without Slurm**, start workers by hand *(the multi-process and GPU paths are not tested outside Slurm)*:

```
$PY $CODE worker --kind gpu --processes 6 --threads 2 --idle-exit-minutes 100000 --deadline-hours 100000 &
$PY $CODE worker --kind cpu --processes 4 --threads 2 --idle-exit-minutes 100000 --deadline-hours 100000 &
```

The defaults (`--idle-exit-minutes 30`, `--deadline-hours 46`) are for Slurm jobs: outside Slurm a worker would
stop taking trials after 46 hours. A 10M fit is taken only with enough hours left: `logs/drivers/gpu_10m_hours`
holds two numbers, `6.5 13` on FarmShare since Dec 17 (`8 13` from Dec 13) (hours a GPU job must have left for a 10M fit at context 15 and 30); without
the file the defaults are 30 and 36 hours. Copy the file to any machine that runs 10M fits. A worker uses the first
visible GPU; for several GPUs start one per GPU with `CUDA_VISIBLE_DEVICES`.

Check on it: `$PY $CODE status` (queue and registry), `slurm/final_status.sh`, the driver logs in `logs/drivers/`.

**Changing code while workers run:** rebuild, then append the old build's `environment.code_sha256` (from any
`result.json`) to `$TETCN_RUNS/drain`. Workers on that build finish their current trial and exit. The file is
never cleared, so a line `all` stops every later worker until it is removed.

## 6. Where the experiments stand (2026-12-13)

The final study measures test F1 against parameter count (10K, 100K, 1M, 10M) for each model on CC25,
TLS-Year22 and QUIC22, at contexts 15 and 30, with a learning-rate search per setting (15 fits per rate: 5
random-window splits x seeds 42-44) and a with-XGBoost arm per setting.

- **Done:** context 15 completely (all settings up to 1M and their with-XGBoost fits). Context 30 up to 1M:
  **179 of 180** settings tuned.
- **Running on FarmShare (4 GPU jobs):** the three open context-30 1M settings: QUIC GDNTETCN, CC25 GDNTETCN,
  CC25 causal GDNTETCN.
- **10M stage 3 (since Dec 13): twelve settings** (GDN, iGDNTE and causal iGDNTE on TLS-Year22 and QUIC22, contexts 15 and 30),
  GPU only, at training **length 16** (`FINAL_LENGTH[10M] = 16`; it was 8 until Dec 13). A context-15 fit takes **about 4.6
  hours on an L40S** (measured at length 16; context 30 not measured yet). The length-8 10M fits were archived
  (`slurm/final_10m_length_archive.py`, dry run unless `--apply`) and their queue entries removed; no length-8 10M fit runs.
- **10M hybrids start one step below their own tuned 1M rate** (Dec 13, `FINAL_10M_HYBRID_OWN_START = True`): each part of a
  10M hybrid starts a grid step (a third) below the same hybrid's 1M rate for that part; the Nov 20 rule applies when the 1M
  decision is missing.
- **CPU-class with-XGBoost fits run now** (since Dec 13, ranked TLS/QUIC 950-973, then CC25 975-998); only their
  GPU-class entries are held until no network fit is queued or running.
- **Order: TLS and QUIC before CC25** at every budget, 10M included (TLS/QUIC 10M ranks 960-968, ahead of CC25 1M
  context 30 at 970-989).
- **Paused:** all of CC25 at 10M (not in stage 3).

Standing decisions (the user's; do not change them without asking):

| Decision | |
|---|---|
| Learning rates | every rate is 0.01 x 3^n; the code refuses anything else |
| Fits per point | 15: random-window splits 0-4 x seeds 42-44; selection on validation only |
| With-XGBoost arms | GPU-class entries at the very end; CPU-class entries run now (Dec 13); 75% network / 25% tree nodes; none at 10K on TLS and QUIC; Sherlock gets none (Dec 13: network fits only) |
| Tuned hybrids | stay closed; do not restore the set-aside `queue_reopened_*` or `queue_diagonal_*` entries |
| Hybrids not yet decided | search one part at a time |
| 10M | only GDN, iGDNTE and causal iGDNTE, on TLS and QUIC, GPU only; stage 3 (all twelve) since Dec 13, training length 16 |
| Running fits | are not cancelled; no benchmark jobs without the user's word |
| Evaluation | TLS and QUIC on 1M windows; CC25 1M fits stop early; `TETCN_GDN` unset |
| Order at context 30 | TLS and QUIC before CC25 |
| Set aside | TCNTE with skip (earmarked, not queued); the first iGDNTE design (archived) |
| Publishing | status updates and pages only when the user asks |
| 10M stop rule (Dec 18) | a 10M rate stops after its five seed-42 fits if far below every complete rate (section 0b); 15 fits per point otherwise |
| 10M encoder check (Dec 18) | kept, but run last (after all other 10M network fits of both contexts) |
| Context 30 at 10M (Dec 18) | full search, not shortened, not dropped |
| Precision (Dec 18) | fp32 for all fits (bf16 tested: same accuracy, slower) |

What runs is steered by constants in `parts/p10_studies.py` (`FINAL_PAUSED_BUDGETS`, `FINAL_10M_STAGE`,
`FINAL_GPU_RESUMED`, `FINAL_CPU_ONLY_CONTEXTS`), with a copy of the 10M list in `slurm/finish_first.py`
(`FINAL_10M_ACTIVE`). No environment variable selects a budget, context or model.

The full dated log of the experiments (`final_experiments.md`: every decision with its date, incidents, and how
each was resolved) is kept on FarmShare at `~/tetcn/final_experiments.md` and is not in this repository.

## 7. Another cluster (pull model)

FarmShare is the only planner. Another cluster (Sherlock) runs single fits that FarmShare offers, and nothing else.
The two talk through the `coord` branch of this repository on GitHub (`remote_url` and `branch` in the configs):

- **The broker** (`slurm/coord_broker.py`, on FarmShare) takes a fit out of FarmShare's queue, so no local worker
  can start it: it moves the fit's queue entries into `coord/hidden/<id>/`, leaves a `<prio>_remote_<id>.json`
  marker in `queue/`, and gives the claim a modification time 7 days ahead. It offers the fit on GitHub only when
  the bridge is alive and finish_first has swept with the coord code. It imports the result when it arrives, or
  restores the fit to FarmShare (a give-back, a revoke, or silence for 12 hours).
- **The bridge** (`slurm/coord_bridge.py`, on the other cluster) claims the offers it can run, queues them in its
  own run folder with `T.enqueue`, lets the ordinary workers run them, and pushes the scrubbed result, log and
  history back. It pushes give-backs for fits that ran out of memory, failed, or never started.
- **Layout** of the coord branch (spec section 3): `pool/`, `claims/`, `results/`, `giveback/`, `done/`,
  `revoked/`, `broker/`, `sites/`. `mail/` is a human mailbox that the code never reads or changes.
- **Privacy**: results are rebuilt from an allowlist; logs are scrubbed; every push passes a path, identity and
  content check; commits use the noreply identity. No pushed file holds a path, user name or host name.

**Remote setup** (run on the other cluster; spec 7.10):
1. Clone the code (`--single-branch --branch main`), build the environment, and pass `tests/run_all.sh`
   (`RESULT: EQUIVALENT`) and `tests/check_data.py`.
2. Add a deploy key WITH write access (GitHub's default for a new deploy key is read-only: every push then fails, and
   the bridge logs `cannot push to GitHub`).
3. Create the run folders: `mkdir -p $TETCN_RUNS/{queue,claims,workers,coord_bridge}`.
4. Write the bridge config to `$TETCN_RUNS/coord_bridge/config.json` (the default path of `coord_bridge.py`; pass
   `--config` for another), starting from `slurm/coord_bridge.example.json`. Set the ssh command (the key from step 2),
   the datasets and kinds, and the slots: either `slots_command` (a command that prints the free GPU slots and then the
   free CPU slots, e.g. `echo 2 4`) or `gpu_slots` and `cpu_slots` above 0. The example has zero slots: a bridge with
   zero slots never claims, and the broker then offers it nothing.
5. `$PY slurm/coord_bridge.py init`, then `$PY slurm/coord_bridge.py run --once`, and check `sites/sherlock.json` on
   GitHub.
6. Submit `slurm/coord_bridge.sbatch` (`COORD_BRIDGE_SBATCH_ARGS` sets the partition), and start the site's own
   worker submitter. Each Slurm job runs the bridge for at most 2 days, so it may be absent for hours between jobs;
   its fits keep running meanwhile. No driver, finish_first or keeper that queues work runs on the remote site.

**Start and stop (FarmShare)**: the broker runs as in section 5, and it must be restarted after every reboot of the
login node (add it to the keeper). While it is down, the fits it has hidden cannot run anywhere. Commands:
`$PY slurm/coord_broker.py stop-offering` stops new offers, withdraws unclaimed offers, and returns the fits that were
hidden but never offered to FarmShare at once; `resume-offering` undoes the stop. `revoke ID [--force]` returns one fit
(`--force` also one that a bridge claimed, which may run twice). `recall [--force]` returns every unclaimed fit (with
`--force`, claimed ones too, which may run twice).

To stop the broker process for a long or permanent stop, in this order:
1. `stop-offering`; for a stop of more than 5 days, also `recall --force`.
2. Wait until `$PY slurm/coord_broker.py status` prints `fits held by this broker (...): 0`. That count is the journals in
   hiding, hidden, confirmed, offered, claimed or revoke_wanted. A claimed fit stays counted until its bridge returns it
   or it is revoked, so use `recall --force` for it and do not wait on a bridge that is down.
3. Only then kill the broker. A broker down for more than 7 days lets its claims look stale.

**Stop and resume (other cluster)**: `touch $TETCN_RUNS/coord_bridge/stop` stops new claims; the bridge keeps
pushing results and heartbeats. `rm` it to resume.

**Status**: `$PY slurm/coord_broker.py status` lists the journal states, the stop flag and the last events
(`$TETCN_RUNS/coord/events.jsonl`) and the count of fits it holds (the stop check in section 7). `$PY slurm/coord_bridge.py
status` lists the phases of its own fits. Each pass also logs a `status` line; three failed fetches or pushes in a row,
or a push that has failed for 30 minutes, log an `ERROR` line. A fit is `hiding`, `hidden` (waiting for the 120 s confirmation), `confirmed`,
`offered`, `claimed`, `imported`, `restored` (back on FarmShare) or `finished` (closed).

**What to know about the results**
- Sherlock gets **network fits only** (since Dec 13; the broker's per-site `arms` list, default `["network"]`): no
  with-XGBoost fits, CPU or GPU. The broker checks the list at startup: a name other than `network` or `with_xgboost`, or a
  value that is not a list, refuses the start (`FATAL`). Fits up to the broker's `max_budget` (1M on Dec 13; 10M since Dec 16), and GPU fits whose estimate plus 4 GB
  fits its largest GPU. CPU network fits are offered too. No CC25 fits (the Dec 16 2080 Ti check did not match).
- **Dec 17 2026: Sherlock is switched off** (user cancelled all TETCN jobs there; `coord/no_offers` set and
  `sites.sherlock.enabled` false in the broker config). It ran no fits. Do not resume offers without the user.
- Imported results carry `site` in `result.json` and in their `registry.jsonl` line.
- Remote fits have no `predictions.npz` or `checkpoint.pt` on FarmShare, so `slurm/rescore_eval.py` and stacking
  skip them.
- Results from other GPUs differ in the last digits, which can change a driver decision compared with an
  all-FarmShare run.
- Coordination can move to a separate private repository by changing `remote_url` (spec 13.3): the coord history
  keeps every result, and the deploy key has write access to every branch. Add a ruleset that blocks force-push and
  deletion on `coord`.

## 8. Known problems in the code (not changed here)

The audit that preceded this hand-off found these. Fixing them changes worker behaviour, driver decisions or
recorded numbers, so they were left as they are for the user to decide. Know them when you operate a site.

1. **Two workers can run the same trial.** On the FarmShare network file system a claim file made a few
   milliseconds ago can show a wrong, very old modification time; a second worker then takes it for a dead claim
   (`_claim` in `parts/p8_trials.py`). The registry holds 104 such double starts. The second run overwrites
   `result.json`, and in 21 cases its validation F1 differed from the first.
2. **A late second run overwrites a finished result** (`run_trial`), also hours after a driver decided on the
   first one.
3. **Machine errors become final `failed` results.** A worker on old code, a GPU or CPU memory shortage, or a
   file error is stored like a bad configuration; all 728 `failed` results so far were of this kind and were
   moved aside by hand. A half-written `checkpoint.pt` (worker killed while writing) does the same.
4. **A point that finishes after its search moved on counts only after a driver restart**, so the same results
   on disk can give two different decisions (`final_study`).
5. **The CC25 early-stop rule reads a trial's tags, which are not part of its id.** A script that queues the same
   spec first with other tags gets a different training under the same id.
6. **The queue keeps entries of finished fits** in the classes `gpusec` and `gpusmall` (4,441 of 4,678 files on
   FarmShare); no running worker removes them, and "queue not empty" tests always see work.
7. `tetcn.py status` counts registry lines, not trials (retried trials count twice). (Its count of stale claims as
   running was fixed on Dec 18: `queue-status` now counts only fresh claims.)
8. `result.json` records `receptive_field: null` for final-study models with a TCN. Nothing reads the field.
9. TLS-Year22 flow start times are whole hours, so the 10-minute gap before validation removes nothing and the
   time-block splits drop more than half the windows. The final study uses random-window splits only.
10. **Fits out on the other cluster** show as running in `tetcn.py status` and on the pages: the broker's claim
    carries a future modification time, and `queue/` holds a `<prio>_remote_<id>.json` marker.
