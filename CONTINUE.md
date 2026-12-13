# Continuing the TETCN experiments on another machine

Read this before you start anything. It tells a new machine (or a new Claude Code session) how to set up, what
state it needs, how to start, and which decisions it must not undo. Facts are as of **2026-12-13** on FarmShare,
the cluster the experiments have run on so far. Steps marked *(not tested)* were worked out from the code and
were not run on a second machine.

## 0. Rules first

1. **One owner per dataset.** The final study is three studies: `final_cc25`, `final_tls_year22`,
   `final_quic22`. Each has its own driver and its own state files. Never run the same study at two sites at
   once: both would run every open fit, and because results differ in the last digits between machines, the two
   drivers can pick different best points and then queue different trials. Agree which site owns which dataset
   before starting a driver (section 7).
2. **One driver per study, one `finish_first.py` loop and one keeper per run folder.** A second copy of any of
   them double-queues or double-submits.
3. **Same data, same code.** Trial ids cover the spec, not the data and not the code. Run `tests/check_data.py`
   after getting the data and `tests/run_all.sh` after any code change (sections 2 and 3).
4. **Do not undo the standing decisions** in section 6. They are the user's.
5. `TETCN_GDN` stays unset.

## 1. Code and environment

```
git clone https://github.com/AZhanQu/tetcn.git && cd tetcn      # branch main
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
build (git tag `baseline-live`, the code that produced the finished trials): same trial ids for thousands of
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

From the repository root, after `source slurm/env.sh`, in this order, one copy of each:

```
setsid nohup $PY slurm/finish_first.py --loop 600 >> logs/drivers/finish_first.out 2>&1 < /dev/null &
for ds in cc25 tls_year22 quic22; do          # only the datasets this site owns
  setsid nohup $PY $CODE study final_$ds >> logs/drivers/final_$ds.out 2>&1 < /dev/null &
done
```

`finish_first.py` orders the queue and holds back what must wait: the with-XGBoost fits until no network fit is
queued or running, and the 10M fits outside the active stage. Without it a site runs the with-XGBoost fits at
once, against the user's decision.

**With Slurm**, also start the keeper, which keeps worker jobs submitted while work is queued:

```
setsid nohup slurm/final_keeper.sh >> logs/final_keeper.log 2>&1 < /dev/null &
```

Before that, adapt it to the cluster: the keeper and the `.sbatch` files carry FarmShare's partitions (`normal`,
`gpu`), limits (512 cores and 4 GPU jobs per user) and job shapes (GPU job: 1 GPU, 16 CPUs, 120 GB; CPU job: 8
CPUs, 36 GB). Its settings are re-read every round from `logs/drivers/final_keeper.conf`: copy
`slurm/final_keeper.conf.example` there and set the partitions, limits and nodes to avoid. It treats every job of the user whose name does not start with
`tetcn-` as work to yield to. Submit jobs from the repository root: log paths are relative to it.
FarmShare's values for the per-job files: `echo 6 > logs/drivers/gpu_procs` (worker processes per GPU),
`echo 3 > logs/drivers/cpu_procs`, `echo 1 > logs/drivers/gpu_mps` (share the GPU through NVIDIA MPS).

**Without Slurm**, start workers by hand *(the multi-process and GPU paths are not tested outside Slurm)*:

```
$PY $CODE worker --kind gpu --processes 6 --threads 2 --idle-exit-minutes 100000 --deadline-hours 100000 &
$PY $CODE worker --kind cpu --processes 4 --threads 2 --idle-exit-minutes 100000 --deadline-hours 100000 &
```

The defaults (`--idle-exit-minutes 30`, `--deadline-hours 46`) are for Slurm jobs: outside Slurm a worker would
stop taking trials after 46 hours, and a 10M fit is only taken with 30 to 36 hours left. A worker uses the first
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
  177 of 180 settings tuned.
- **Running on FarmShare (4 GPU jobs):** the three open context-30 1M settings: QUIC GDNTETCN, CC25 GDNTETCN,
  CC25 causal GDNTETCN.
- **Queued behind them:** the first 10M stage: GDN on TLS-Year22 at contexts 15 and 30 (90 fits, estimated at
  10 to 25 hours per fit, not yet measured).
- **Held until the network fits are done:** 414 with-XGBoost fits at context 30.
- **Paused:** every other 10M setting, and all of CC25 at 10M.

Standing decisions (the user's; do not change them without asking):

| Decision | |
|---|---|
| Learning rates | every rate is 0.01 x 3^n; the code refuses anything else |
| Fits per point | 15: random-window splits 0-4 x seeds 42-44; selection on validation only |
| With-XGBoost arms | run at the very end; 75% network / 25% tree nodes; none at 10K on TLS and QUIC |
| Tuned hybrids | stay closed; do not restore the set-aside `queue_reopened_*` or `queue_diagonal_*` entries |
| Hybrids not yet decided | search one part at a time |
| 10M | only GDN, iGDNTE and causal iGDNTE, on TLS and QUIC, in stages, GPU only; ask before stage 2 |
| Running fits | are not cancelled; no benchmark jobs without the user's word |
| Evaluation | TLS and QUIC on 1M windows; CC25 1M fits stop early; `TETCN_GDN` unset |
| Order at context 30 | TLS and QUIC before CC25 |
| Set aside | TCNTE with skip (earmarked, not queued); the first iGDNTE design (archived) |
| Publishing | status updates and pages only when the user asks |

What runs is steered by constants in `parts/p10_studies.py` (`FINAL_PAUSED_BUDGETS`, `FINAL_10M_STAGE`,
`FINAL_GPU_RESUMED`, `FINAL_CPU_ONLY_CONTEXTS`), with a copy of the 10M list in `slurm/finish_first.py`
(`FINAL_10M_ACTIVE`). No environment variable selects a budget, context or model.

The full dated log of the experiments (`final_experiments.md`: every decision with its date, incidents, and how
each was resolved) is kept on FarmShare at `~/tetcn/final_experiments.md` and is not in this repository.

## 7. Two sites

The clean split is **by dataset**: stop that dataset's driver on the site that gives it up, and move its entries
out of `queue/` (and out of the paused-XGBoost queue folder) there, or its workers keep running them. Workers
serve the whole queue of their run folder whatever the study.

To hand results back to the other site, with one owner per dataset:

1. copy the new `trials/<id[:2]>/<id>/` folders, without the `queued` markers;
2. replace `studies/final_<dataset>/` with the owner's copy;
3. append the owner's new `registry.jsonl` lines (the registry feeds only `status` and time estimates).

If both sites hold a result for the same id, keep the one the owner's decisions were made from.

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
7. `tetcn.py status` counts registry lines, not trials (retried trials count twice), and counts stale claims as
   running.
8. `result.json` records `receptive_field: null` for final-study models with a TCN. Nothing reads the field.
9. TLS-Year22 flow start times are whole hours, so the 10-minute gap before validation removes nothing and the
   time-block splits drop more than half the windows. The final study uses random-window splits only.
