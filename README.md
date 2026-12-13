# TETCN experiments (`tetcn.py`)

`tetcn.py` re-implements `main_full.ipynb` and `main_full_random.ipynb` as one script and extends them to
CESNET-TLS-Year22, CESNET-QUIC22 and CESNET-TimeSeries24, to the reversed model (TCN then Transformer encoder),
GDN models and hybrids, an architecture grid, and the **final study**: test F1 against parameter count (10K to
10M) for every model on CC25, TLS-Year22 and QUIC22.

**Continuing the experiments on another machine? Read [CONTINUE.md](CONTINUE.md) first.**

Branches: `main` is this code. `gh-pages` holds only the results page, force-pushed as a single commit by
`slurm/github_pages_sync.sh`.

## Layout

| Path | Contents |
|---|---|
| `parts/` | the sections of `tetcn.py`; edit these, then `./build.sh` concatenates and lints them |
| `tetcn.py` | the built script: `prepare`, `worker`, `study`, `status`, `summarize`, `run-trial` |
| `slurm/` | `env.sh`, worker and prepare batch scripts, the keeper, `finish_first.py` (queue order), status pages, tools |
| `tests/` | `run_all.sh` (build + equivalence with the reference build), `check_data.py` (data equals FarmShare's) |
| `data_fetch/` | download scripts for the Zenodo archives |
| `results/` | page templates; tables written by `tetcn.py summarize` land here |
| `$TETCN_DATA` | Zenodo archives (md5-verified), `derived/<dataset>/context<T>/` pools and splits |
| `$TETCN_RUNS` | `queue/`, `claims/`, `trials/`, `studies/`, `registry.jsonl`, `milestones.jsonl` |

`TETCN_DATA` and `TETCN_RUNS` must be exported on every machine other than the FarmShare account the experiments
started on (the code's defaults are that account's `/scratch` folders). `slurm/env.sh` sets up the rest.

## How it runs

1. `prepare` builds a dataset's window pool (features before standardisation) and every split:
   temporal (publisher), 5 random-window and 5 random-time-block splits, each with its
   XGBoost stacking inner split and scalers fitted on that split's training windows only.
2. A **trial** is one fit, baseline or combiner, described completely by a JSON spec.
   Its id is the SHA-256 of the spec, so identical work runs once. Each trial directory keeps
   `spec.json`, `result.json` (status, all metrics, environment: host, GPU, code hash, Slurm
   job), `log.txt`, `history.csv` (every epoch), `checkpoint.pt` (best validation epoch) and
   `predictions.npz`. `registry.jsonl` has one line per finished trial.
3. **Workers** (`sbatch slurm/gpu_worker.sbatch`, `sbatch slurm/cpu_worker.sbatch`, or `tetcn.py worker` by
   hand) pull trials from the shared queue. Claims are files with a heartbeat; a crashed
   worker's trial is taken over after 20 minutes.
4. **Drivers** (`tetcn.py study <name>`) queue trials, wait, and decide what to
   run next. They are restartable; finished trials are read back. Decisions are written to
   `studies/<study>/*.json*` and `milestones.jsonl`.

Selection always uses validation; test metrics are stored for every fit but no driver reads them.

## Running the final study

From the repository root, one copy of each, in this order (details and the Slurm settings in CONTINUE.md):

```
source slurm/env.sh; mkdir -p logs/drivers
setsid nohup $PY slurm/finish_first.py --loop 600 >> logs/drivers/finish_first.out 2>&1 < /dev/null &
setsid nohup $PY slurm/final_lr_live.py --loop 120 >> logs/drivers/final_lr_live.out 2>&1 < /dev/null &   # status pages (optional)
for ds in cc25 tls_year22 quic22; do
  setsid nohup $PY $CODE study final_$ds >> logs/drivers/final_$ds.out 2>&1 < /dev/null &
done
setsid nohup slurm/final_keeper.sh >> logs/final_keeper.log 2>&1 < /dev/null &     # Slurm only: keeps workers submitted
```

## Stages

Stages 1 to 3 are finished; their drivers remain so that their results can be traced and re-read.

1. **Reproduction (CC25)** `repro_cc25`: TCN, Transformer, compact TETCN, TETCN+attention, TCN x3 and
   TETCN x3 (x3 replaces the notebooks' x4) x 5 seeds on all 11 splits (constant rate 0.001,
   early stopping); 5 XGBoost stacks of 3 compact TETCNs and soft votes per split; logistic
   window-statistics baseline; periodic-feature baselines; learning-rate study phase 1
   (TCN x3, Transformer x3, ladder with two-worse-beyond extension) and phase 2 (TETCN x3,
   5x5 encoder/TCN grid with frontier+diagonal extension), seeds 42-44, warmup + linear decay.
2. **Reversed model** `reverse*`: TCN->TE compact and x3 next to stage 1 on CC25, and its
   encoder/TCN learning-rate study (5 seeds). On the other datasets: learning-rate studies of
   all four models at the grid's start point.
3. **Grid** `grid_<dataset>_<design>_<model>`: coordinate descent over context, TE depth,
   TE width, TCN depth, TCN width (x1/3 ... x81) and parameters (x1 ... x729 of 25,767 x
   sqrt(dataset size / CC25 size)). Widths are nudged jointly by at most x/÷sqrt(3) to land
   within ±10% of the parameter target; points that cannot are dropped and logged. Every
   point gets its own learning-rate ladder (two worse rates beyond the best on each side,
   per part for hybrids). The search starts at x1 on every axis with one seed (42); the
   optimum is re-fitted with 5 seeds. Random designs search on split 0, then re-score the
   optimum (5 seeds) and its axis neighbours (1 seed) on all 5 splits.
4. **Sweeps and learning-rate studies (CC25)** `tcn_sweep`, `context_sweep`, `context_horizon`, `hybrid_sweep`,
   `confirm`, `confirm_temporal`, `lr_tune`, `lr_grid`, `lr_wide`, `lr_tune_seeds`: finished or stopped.
5. **Final study** `final_cc25`, `final_tls_year22`, `final_quic22` (running): for each model, budget (10K,
   100K, 1M, 10M parameters) and context (15, 30), a learning-rate search in factors of 3 with 15 fits per rate
   (random-window splits 0-4 x seeds 42-44), then the same setting with XGBoost on the network's representation.
   Its state and standing decisions are in CONTINUE.md.

## Datasets

| Dataset | Sample | Classes | Group (for balanced sampling/metrics) | Temporal split |
|---|---|---|---|---|
| CC25 | 30 consecutive flows of one IP pair, 5 features | 7 | botnet capture / benign IP pair | publisher train/test files |
| TLS-Year22 | one flow, first 30 packets (log IPT, direction, log size) | apps present in every partition | class | train Sept 2022, test Oct 2022 (all flows) |
| QUIC22 | same | same | class | train week 44, test week 45 (all flows) |
| TimeSeries24 | 30 hours of one IP's 1-hour statistics | institution subnets with >= 10 IPs | IP address | first 68% of the 40 weeks / last 32% |

Validation is always the final 20% of the training period after a gap.

## Changing the code

Edit `parts/`, run `PY=.venv/bin/python tests/run_all.sh` (it builds `tetcn.py` and proves that trial ids,
models, training results and driver decisions are unchanged against the reference build, tag `baseline-live`).
Unit tests of the final study's rules and of the queue ordering, each run with `TETCN_RUNS` at an empty temporary
folder: `$PY slurm/bench/test_final.py` (needs the prepared CC25 data) and `$PY slurm/bench/test_finish_first_10m.py`.

Scripts of finished stages and one-off repair tools were removed from `slurm/`; they are still in the tag
(`git show baseline-live:slurm/<name>`).

To roll out a code change to running workers without losing work, append the old code hash (from a
trial's `result.json`, `environment.code_sha256`) or `all` to `TETCN_RUNS/drain`; those workers finish
their current trial and exit, and the keeper submits replacements.
