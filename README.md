# TETCN experiments (`tetcn.py`)

`tetcn.py` re-implements `main_full.ipynb` and `main_full_random.ipynb` as one script and
extends them to CESNET-TLS-Year22, CESNET-QUIC22 and CESNET-TimeSeries24, the reversed
model (TCN then Transformer encoder) and a coordinate-descent architecture grid.
`parts/` holds the script's sections; `./build.sh` concatenates and lints them.

## Layout on FarmShare

| Path | Contents |
|---|---|
| `/scratch/users/azq/tetcn_data` (`TETCN_DATA`) | Zenodo archives (md5-verified), `derived/<dataset>/context<T>/` pools and splits |
| `/scratch/users/azq/tetcn_runs` (`TETCN_RUNS`) | `queue/`, `claims/`, `trials/`, `studies/`, `registry.jsonl`, `milestones.jsonl` |
| `~/tetcn/slurm/` | `prepare`, `cpu_worker`, `gpu_worker`, `driver` batch scripts |
| `~/tetcn/results/` | Tables written by `tetcn.py summarize` |

## How it runs

1. `prepare` builds a dataset's window pool (features before standardisation) and every split:
   temporal (publisher), 5 random-window and 5 random-time-block splits, each with its
   XGBoost stacking inner split and scalers fitted on that split's training windows only.
2. A **trial** is one fit, baseline or combiner, described completely by a JSON spec.
   Its id is the SHA-256 of the spec, so identical work runs once. Each trial directory keeps
   `spec.json`, `result.json` (status, all metrics, environment: host, GPU, code hash, Slurm
   job), `log.txt`, `history.csv` (every epoch), `checkpoint.pt` (best validation epoch) and
   `predictions.npz`. `registry.jsonl` has one line per finished trial.
3. **Workers** (`sbatch slurm/gpu_worker.sbatch`, `sbatch slurm/cpu_worker.sbatch`) pull
   trials from the shared queue. CPU workers take small CC25 fits, baselines and XGBoost;
   GPU workers take everything else first. Claims are files with a heartbeat; a crashed
   worker's trial is taken over after 20 minutes.
4. **Drivers** (`sbatch slurm/driver.sbatch all`) queue trials, wait, and decide what to
   run next. They are restartable; finished trials are read back. Decisions are written to
   `studies/<study>/*.json` and `milestones.jsonl`.

Selection always uses validation; test metrics are stored for every fit but no driver reads them.

## Stages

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

## Datasets

| Dataset | Sample | Classes | Group (for balanced sampling/metrics) | Temporal split |
|---|---|---|---|---|
| CC25 | 30 consecutive flows of one IP pair, 5 features | 7 | botnet capture / benign IP pair | publisher train/test files |
| TLS-Year22 | one flow, first 30 packets (log IPT, direction, log size) | apps present in every partition | class | train Sept 2022, test Oct 2022 (all flows) |
| QUIC22 | same | same | class | train week 44, test week 45 (all flows) |
| TimeSeries24 | 30 hours of one IP's 1-hour statistics | institution subnets with >= 10 IPs | IP address | first 68% of the 40 weeks / last 32% |

Validation is always the final 20% of the training period after a gap.

To roll out a code change to running workers without losing work, append the old code hash (from a
trial's `result.json`, `environment.code_sha256`) or `all` to `TETCN_RUNS/drain`; those workers finish
their current trial and exit, and the watchdog submits replacements.
