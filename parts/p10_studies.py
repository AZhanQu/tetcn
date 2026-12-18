

# --------------------------------------------------------------------------- searches
#
# One search routine serves the learning-rate studies and the architecture grid. Cells
# are integer tuples (log3 steps). After the initial cells are scored, the best cell
# must have `steps_beyond` tested cells beyond it in every axis direction; where it
# does not, the next cell straight out (the "frontier") is added, and with `diagonals`
# also the frontier shifted one step along each other axis. This repeats from the new
# best until nothing is added (the rule of main_full_random.ipynb, generalised to k axes).

def score_records(records, metric="capture_balanced_macro_f1", partition="val"):
    """Mean validation score; a failed or diverged fit counts as 0, as in the notebooks."""
    values = []
    for record in records:
        if record and record["status"] == "ok" and partition in record["result"]["evaluations"]:
            values.append(record["result"]["evaluations"][partition]["metrics"][metric])
        else:
            values.append(0.0)
    return float(np.mean(values)) if values else float("nan")


def extend_search(evaluate, initial, bounds, steps_beyond=2, diagonals=True, max_rounds=40, label="", log=print):
    """`evaluate(list of (cell, parent))` -> {cell: score}. Returns (scores, best, additions log)."""
    scores, journal = {}, []
    scores.update(evaluate([(tuple(c), None) for c in initial]))
    dims = len(next(iter(scores)))

    def inside(cell):
        return all(b is None or b[0] <= v <= b[1] for v, b in zip(cell, bounds))

    def best_cell():
        return sorted(scores, key=lambda c: (-scores[c] if np.isfinite(scores[c]) else float("inf"), c))[0]

    for round_index in range(1, max_rounds + 1):
        best = best_cell()
        additions = {}
        for axis in range(dims):
            for direction in (1, -1):
                beyond = 0
                while beyond < steps_beyond:
                    probe = list(best)
                    probe[axis] += direction * (beyond + 1)
                    if tuple(probe) not in scores:
                        break
                    beyond += 1
                if beyond >= steps_beyond:
                    continue
                frontier = list(best)
                frontier[axis] += direction * (beyond + 1)
                if not inside(frontier):
                    continue  # The edge of the grid closes this direction.
                cells = [tuple(frontier)]
                if diagonals:
                    for other in range(dims):
                        if other != axis:
                            for side in (1, -1):
                                shifted = list(frontier)
                                shifted[other] += side
                                cells.append(tuple(shifted))
                for cell in cells:
                    if inside(cell) and cell not in scores and cell not in additions:
                        additions[cell] = best
        if not additions:
            break
        journal.append({"round": round_index, "best_so_far": list(best), "best_score": scores[best],
                        "added": [list(c) for c in additions]})
        log(f"{label} round {round_index}: best {best} ({scores[best]:.4f}); adding {len(additions)}")
        scores.update(evaluate(list(additions.items())))
    return scores, best_cell(), journal


def step_value(step):
    return float(3.0 ** step)


def step_label(step):
    return "x1" if step == 0 else (f"x{3 ** step}" if step > 0 else f"/{3 ** -step}")


class Study:
    """Common bookkeeping: trial list, milestone log and decision files under studies/<name>/."""

    def __init__(self, name, priority):
        self.name, self.priority = name, priority
        self.directory = RUNS_ROOT / "studies" / name
        self.directory.mkdir(parents=True, exist_ok=True)

    def log(self, message):
        line = f"{utc_now()} [{self.name}] {message}"
        print(line, flush=True)
        with (self.directory / "driver.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def milestone(self, title, payload):
        append_jsonl(self.directory / "milestones.jsonl", {"time_utc": utc_now(), "title": title, **json_plain(payload)})
        append_jsonl(RUNS_ROOT / "milestones.jsonl", {"time_utc": utc_now(), "study": self.name, "title": title})
        self.log(f"MILESTONE {title}")

    def run(self, specs, priority=None):
        return ensure(specs, self.name, priority=self.priority if priority is None else priority)


def parallel(function, items, workers=32):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(items)))) as executor:
        return list(executor.map(function, items))


def ensure_prepared(study, dataset, context):
    record = study.run([prepare_spec(dataset, context)], priority=0)[0]
    return record["status"] == "ok" and record["result"].get("feasible", False), record


# ----- learning-rate ladders (1 axis: one shared rate; 2 axes: encoder and TCN rates)

class TooLargeForGPU(Exception):
    pass


def lr_search(study, label, groups, centre, make_specs, initial_steps, diagonals=True):
    """Ladder over log3 steps around `centre` ({group: rate}); `make_specs(rates)` -> specs.

    Returns {"scores", "best_steps", "best_rates", "journal", "records"} with every cell's records.
    """
    records = {}

    def rates_for(cell):
        return {g: centre[g] * step_value(s) for g, s in zip(groups, cell)}

    def evaluate(cells):
        cells = [cell for cell, _ in cells]
        specs = {cell: make_specs(rates_for(cell)) for cell in cells}
        flat = [spec for cell in cells for spec in specs[cell]]
        results = study.run(flat)
        position, scores = 0, {}
        for cell in cells:
            chunk = results[position:position + len(specs[cell])]
            position += len(specs[cell])
            records[cell] = chunk
            scores[cell] = score_records(chunk)
        tried = [r for chunk in records.values() for r in chunk]
        if tried and all(r and r["status"] == "oom" and r.get("too_large") for r in tried):
            raise TooLargeForGPU  # Every learning rate fails the same way: extending the ladder cannot help.
        return scores

    bounds = [(-8, 8)] * len(groups)
    try:
        scores, best, journal = extend_search(evaluate, initial_steps, bounds, steps_beyond=2, diagonals=diagonals,
                                              label=label, log=study.log)
    except TooLargeForGPU:
        scores = {cell: 0.0 for cell in records}
        best, journal = next(iter(records)), [{"stopped": "every fit ran out of memory on its own GPU"}]
    return {"scores": {",".join(map(str, c)): s for c, s in scores.items()}, "best_steps": list(best),
            "best_rates": rates_for(best), "best_score": scores[best], "journal": journal, "records": records,
            "groups": groups, "centre": centre}


def test_summary(records, partition="test", extra_metrics=("capture_balanced_macro_f1_without_kaiji",)):
    rows = []
    for record in records:
        if record and record["status"] == "ok" and partition in record["result"]["evaluations"]:
            m = record["result"]["evaluations"][partition]["metrics"]
            rows.append({"capture_balanced_macro_f1": m["capture_balanced_macro_f1"], "macro_f1": m["macro_f1"],
                         "accuracy": m["accuracy"], **{k: m.get(k) for k in extra_metrics}})
    frame = pd.DataFrame(rows)
    return {f"{k}_mean": float(frame[k].astype(float).mean()) for k in frame.columns} | {"fits": len(rows)} if len(frame) else {"fits": 0}


# ----- stage 1: reproduction of the notebooks on CC25 (x3 instead of x4)

REPRO_SEEDS = [42, 43, 44, 45, 46]
LR_STUDY_SEEDS = [42, 43, 44]
CC25_DESIGNS = ["temporal", "random_windows", "time_blocks"]


def cc25_models():
    models = {name: full_model_dict(COMPACT_MODELS[name]) for name in ["tcn", "transformer", "tetcn", "tetcn_attention"]}
    models.update({"tcn_x3": x3_model("tcn"), "tetcn_x3": x3_model("tetcn"), "transformer_x3": x3_model("transformer")})
    return models


def reproduction_study():
    study = Study("repro_cc25", priority=10)
    ok, record = ensure_prepared(study, "cc25", 30)
    if not ok:
        raise RuntimeError(f"CC25 preparation failed: {record.get('error') or record['result']}")
    models = cc25_models()
    write_json(study.directory / "models.json", models)
    constant = train_settings("early_stop", {"all": 1e-3})
    splits = [(d, i) for d in CC25_DESIGNS for i in design_splits(d)]

    def singles(_):
        specs = [fit_spec("cc25", 30, d, i, models[name], constant, seed,
                          tags={"stage": "singles", "variant": name, "design": d, "split": i})
                 for d, i in splits for name in ["tcn", "transformer", "tetcn", "tetcn_attention", "tcn_x3", "tetcn_x3"]
                 for seed in REPRO_SEEDS]
        study.run(specs)
        study.milestone("single models done", {"fits": len(specs)})

    def stacks(_):
        members = {}
        for d, i in splits:
            for ensemble_seed in REPRO_SEEDS:
                members[(d, i, ensemble_seed)] = [fit_spec("cc25", 30, d, i, models["tetcn"], constant, ensemble_seed * 1000 + m,
                                                           subset="stack", tags={"stage": "stack_member", "design": d, "split": i,
                                                                                 "ensemble_seed": ensemble_seed})
                                                  for m in range(3)]
        study.run([s for group in members.values() for s in group])
        combiners = []
        for (d, i, ensemble_seed), group in members.items():
            combiners.append({"kind": "stack", "data": {"dataset": "cc25", "context": 30, "design": d, "split_index": i},
                              "model": {}, "seed": ensemble_seed, "member_trials": [trial_id({**s, "pipeline_version": PIPELINE_VERSION}) for s in group],
                              "tags": {"stage": "stack", "design": d, "split": i, "ensemble_seed": ensemble_seed}})
        study.run(combiners)
        study.milestone("stacks done", {"stacks": len(combiners)})

    def baselines(_):
        specs = [{"kind": "logistic", "data": {"dataset": "cc25", "context": 30, "design": d, "split_index": i}, "model": {},
                  "seed": 42, "tags": {"stage": "logistic", "design": d, "split": i}} for d, i in splits]
        specs += [{"kind": "periodic", "data": {"dataset": "cc25", "design": "temporal" if i is None else "random_rows",
                                                "split_index": 0 if i is None else i}, "model": {}, "seed": 42,
                   "tags": {"stage": "periodic", "split": i}} for i in [None, 0, 1, 2, 3, 4]]
        study.run(specs)
        study.milestone("baselines done", {"trials": len(specs)})

    def lr_study(_):
        scheduled = lambda rates: train_settings("warmup_linear", rates)
        optimum = {}

        def phase1(job):
            design, name = job
            initial = [[s] for s in range(-3, 3)] + ([[3], [4]] if name == "tcn_x3" else [])
            make = lambda rates: [fit_spec("cc25", 30, design, i, models[name], scheduled(rates), seed,
                                           tags={"stage": "lr_phase1", "variant": name, "design": design, "split": i})
                                  for i in design_splits(design) for seed in LR_STUDY_SEEDS]
            return job, lr_search(study, f"phase1 {design} {name}", ["all"], {"all": 1e-3}, make, initial, diagonals=False)

        for (design, name), outcome in parallel(phase1, [(d, n) for d in CC25_DESIGNS for n in ["tcn_x3", "transformer_x3"]]):
            optimum.setdefault(design, {})[name] = outcome
        write_json(study.directory / "lr_phase1.json", {d: {n: {k: v for k, v in o.items() if k != "records"} for n, o in m.items()}
                                                        for d, m in optimum.items()})
        study.milestone("lr phase 1 done", {d: {n: o["best_rates"] for n, o in m.items()} for d, m in optimum.items()})

        def phase2(design):
            centre = {"encoder": optimum[design]["transformer_x3"]["best_rates"]["all"],
                      "tcn": optimum[design]["tcn_x3"]["best_rates"]["all"]}
            make = lambda rates: [fit_spec("cc25", 30, design, i, models["tetcn_x3"], scheduled(rates), seed,
                                           tags={"stage": "lr_phase2", "variant": "tetcn_x3", "design": design, "split": i})
                                  for i in design_splits(design) for seed in LR_STUDY_SEEDS]
            initial = [[e, t] for e in range(-2, 3) for t in range(-2, 3)]
            return design, lr_search(study, f"phase2 {design} tetcn_x3", ["encoder", "tcn"], centre, make, initial)

        phase2_results = dict(parallel(phase2, CC25_DESIGNS))
        write_json(study.directory / "lr_phase2.json", {d: {k: v for k, v in o.items() if k != "records"} for d, o in phase2_results.items()})
        study.milestone("lr phase 2 done", {d: o["best_rates"] for d, o in phase2_results.items()})

    parallel(lambda f: f(None), [singles, stacks, baselines, lr_study], workers=4)
    study.milestone("reproduction complete", {})


# ----- stage 2: the reversed model (TCN then TE)

GRID_SEEDS = [42, 43, 44, 45, 46]
ALL_DATASETS = [d for d in os.environ.get("TETCN_DATASETS", "cc25,timeseries24,quic22,tls_year22").split(",") if d]
DATASET_PRIORITY = {"cc25": 0, "timeseries24": 1, "quic22": 2, "tls_year22": 3}
FOUR_MODELS = ["tcn", "transformer", "tetcn", "tcnte"]


ANCHORED_DATASETS = ("cc25", "timeseries24", "tls_year22_flows", "quic22_flows")  # Context varies the history before fixed target windows.
# "<dataset>_flows" (user, Nov 12): TLS-Year22 and QUIC22 in CC25's flow-sequence format, built by slurm/flowseq.


def dataset_info(dataset, anchored=False):
    pool, _ = resolve_pool(dataset, 30)
    return pool.X.shape[-1] + (1 if anchored else 0), len(pool.class_names)


def scaled_base_models(dataset):
    """The grid's start point (x1 on every axis): base shape and parameter base, both scaled."""
    features, classes = dataset_info(dataset)
    scale = dataset_scale(dataset)
    target = BASE_PARAMETERS * scale
    models = {}
    for name in FOUR_MODELS:
        model, _ = solve_grid_model(name, {"context": 1}, target, features, classes, width_scale=math.sqrt(scale))
        if model is None:
            raise RuntimeError(f"No base-shape {name} within 10% of {target:.0f} parameters for {dataset}.")
        models[name] = model
    return models


def reverse_study():
    if "cc25" not in ALL_DATASETS:  # Other datasets only (their drivers start when their pools exist).
        parallel(reverse_other_dataset, ALL_DATASETS, workers=3)
        return
    study = Study("reverse", priority=20)
    reproduction = Study("repro_cc25", priority=10)
    # CC25: compact and x3 TCN->TE next to the reproduced models, then its two-rate study.
    models = cc25_models()
    models["tcnte"] = full_model_dict(COMPACT_MODELS["tcnte"])
    models["tcnte_x3"] = x3_model("tcnte")
    constant = train_settings("early_stop", {"all": 1e-3})
    cc25_splits = [(d, i) for d in CC25_DESIGNS for i in design_splits(d)]
    study.run([fit_spec("cc25", 30, d, i, models[name], constant, seed, tags={"stage": "singles", "variant": name, "design": d, "split": i})
               for d, i in cc25_splits for name in ["tcnte", "tcnte_x3"] for seed in REPRO_SEEDS])
    while not (reproduction.directory / "lr_phase1.json").exists():
        time.sleep(120)
    phase1 = read_json(reproduction.directory / "lr_phase1.json")
    scheduled = lambda rates: train_settings("warmup_linear", rates)

    def cc25_phase2(design):
        centre = {"encoder": phase1[design]["transformer_x3"]["best_rates"]["all"], "tcn": phase1[design]["tcn_x3"]["best_rates"]["all"]}
        make = lambda rates: [fit_spec("cc25", 30, design, i, models["tcnte_x3"], scheduled(rates), seed,
                                       tags={"stage": "lr_phase2", "variant": "tcnte_x3", "design": design, "split": i})
                              for i in design_splits(design) for seed in GRID_SEEDS]
        return design, lr_search(study, f"cc25 {design} tcnte_x3", ["encoder", "tcn"], centre, make,
                                 [[e, t] for e in range(-2, 3) for t in range(-2, 3)])

    cc25 = dict(parallel(cc25_phase2, CC25_DESIGNS))
    write_json(study.directory / "cc25_tcnte_phase2.json", {d: {k: v for k, v in o.items() if k != "records"} for d, o in cc25.items()})
    study.milestone("cc25 reversed model done", {d: {"rates": o["best_rates"], "val": o["best_score"]} for d, o in cc25.items()})
    # Other datasets: LR studies of all four models at the grid start point (x1 on every axis; temporal
    # first, then split 0 of the random designs).
    parallel(reverse_other_dataset, [d for d in ALL_DATASETS if d != "cc25"], workers=3)
    study.milestone("reverse stage complete", {})


def reverse_other_dataset(dataset):
    study = Study(f"reverse_{dataset}", priority=20 + DATASET_PRIORITY[dataset])
    ok, record = ensure_prepared(study, dataset, 30)
    if not ok:
        study.milestone("preparation failed", {"error": record.get("error"), "result": record.get("result")})
        return
    scale = dataset_scale(dataset)
    models = scaled_base_models(dataset)
    write_json(study.directory / "models.json", {"scale": scale, "models": models})
    for design in CC25_DESIGNS:
        def single(name):
            make = lambda rates: [fit_spec(dataset, 30, design, 0, models[name], train_settings("warmup_linear", rates, scale), seed,
                                           tags={"stage": "lr", "variant": name, "design": design, "split": 0})
                                  for seed in GRID_SEARCH_SEEDS]
            return name, lr_search(study, f"{dataset} {design} {name}", ["all"], {"all": 1e-3}, make,
                                   [[s] for s in range(-2, 3)], diagonals=False)
        outcomes = dict(parallel(single, ["tcn", "transformer"]))

        def hybrid(name):
            centre = {"encoder": outcomes["transformer"]["best_rates"]["all"], "tcn": outcomes["tcn"]["best_rates"]["all"]}
            make = lambda rates: [fit_spec(dataset, 30, design, 0, models[name], train_settings("warmup_linear", rates, scale), seed,
                                           tags={"stage": "lr", "variant": name, "design": design, "split": 0})
                                  for seed in GRID_SEARCH_SEEDS]
            return name, lr_search(study, f"{dataset} {design} {name}", ["encoder", "tcn"], centre, make,
                                   [[e, t] for e in range(-2, 3) for t in range(-2, 3)])
        outcomes.update(dict(parallel(hybrid, ["tetcn", "tcnte"])))
        write_json(study.directory / f"lr_{design}.json", {n: {k: v for k, v in o.items() if k != "records"} for n, o in outcomes.items()})
        study.milestone(f"{design} done", {n: {"rates": o["best_rates"], "val": o["best_score"]} for n, o in outcomes.items()})


# ----- stage 3: architecture grid by coordinate descent

GRID_AXES = {
    "tcn": ["context", "tcn_depth", "tcn_width", "params"],
    "transformer": ["context", "te_depth", "te_width", "params"],
    "tetcn": ["context", "te_depth", "te_width", "tcn_depth", "tcn_width", "params"],
    "tcnte": ["context", "te_depth", "te_width", "tcn_depth", "tcn_width", "params"],
}
SHAPE_BOUNDS = (-1, 4)   # x1/3, x1, x3, x9, x27, x81
PARAM_BOUNDS = (0, 6)    # x1, x3, x9, x27, x81, x243, x729 of the (scaled) 25,767 base
GRID_SEARCH_SEEDS = [42]  # One seed while searching; the optimum is re-fitted with GRID_SEEDS.


def lr_centre_for(dataset, design, variant):
    """Learning rates of the stage-2 (or reproduction) optimum, the start of every local ladder."""
    if dataset == "cc25":
        repro = RUNS_ROOT / "studies" / "repro_cc25"
        phase1 = read_json(repro / "lr_phase1.json")[design]
        if variant == "tcn":
            return {"all": phase1["tcn_x3"]["best_rates"]["all"]}
        if variant == "transformer":
            return {"all": phase1["transformer_x3"]["best_rates"]["all"]}
        if variant == "tetcn":
            return read_json(repro / "lr_phase2.json")[design]["best_rates"]
        return read_json(RUNS_ROOT / "studies" / "reverse" / "cc25_tcnte_phase2.json")[design]["best_rates"]
    return read_json(RUNS_ROOT / "studies" / f"reverse_{dataset}" / f"lr_{design}.json")[variant]["best_rates"]


def finished(specs):
    """Every spec already has a result (run earlier; asks nothing new of the queue)."""
    return all((trial_dir(trial_id({**spec, "pipeline_version": PIPELINE_VERSION})) / "result.json").exists() for spec in specs)


def grid_fit_spec(dataset, context, design, split_index, model, rates, scale, seed, anchored, tags):
    spec = fit_spec(dataset, context, design, split_index, model, train_settings("warmup_linear", rates, scale), seed, tags=tags)
    if anchored:
        spec["data"]["anchored"] = True
        if design != "temporal" and int(context) > BASE_SHAPE["context"]:
            # User, Oct 29: random-design contexts longer than the base windows overlapped other partitions'
            # flows; these fits use partition-isolated context (and so get new trial ids).
            spec["data"]["isolated_context"] = "strict"
    return spec


def grid_search(dataset, design, variant):
    study = Study(f"grid_{dataset}_{design}_{variant}", priority=30 + DATASET_PRIORITY[dataset])
    axes = GRID_AXES[variant]
    groups = ["all"] if variant in ("tcn", "transformer") else ["encoder", "tcn"]
    anchored = dataset in ANCHORED_DATASETS
    features, classes = dataset_info(dataset, anchored)
    scale = dataset_scale(dataset)
    centre0 = lr_centre_for(dataset, design, variant)
    points, lr_of = {}, {}

    def describe(cell):
        multipliers = {axis: step_value(step) for axis, step in zip(axes, cell)}
        target = BASE_PARAMETERS * multipliers.pop("params") * scale
        model, context = solve_grid_model(variant, multipliers, target, features, classes, width_scale=math.sqrt(scale))
        return multipliers, target, model, context

    def evaluate_point(item):
        cell, parent = item
        multipliers, target, model, context = describe(cell)
        entry = {"cell": list(cell), "labels": {a: step_label(s) for a, s in zip(axes, cell)}, "target_parameters": target,
                 "context": context, "parent": list(parent) if parent else None}
        if model is None:
            entry.update(status="infeasible", reason="no width within x/÷sqrt(3) gives ±10% of the parameter target")
            return cell, float("-inf"), entry
        entry["model"] = model
        entry["anchored"] = anchored
        if anchored:
            ok, record = study.run([prepare_spec(dataset, BASE_SHAPE_CONTEXT, anchors=True)], priority=0)[0]["status"] == "ok", None
        else:
            ok, record = ensure_prepared(study, dataset, context)
        if not ok:
            entry.update(status="infeasible", reason=json.dumps(json_plain((record or {}).get("result") or (record or {}).get("error")))[:500])
            return cell, float("-inf"), entry
        centre = lr_of.get(parent, centre0) if parent else centre0
        make = lambda rates: [grid_fit_spec(dataset, context, design, 0, model, rates, scale, seed, anchored,
                                            {"stage": "grid", "variant": variant, "cell": list(cell)}) for seed in GRID_SEARCH_SEEDS]
        if len(groups) == 1:
            initial = [[s] for s in range(-2, 3)]
        else:  # Two steps out along each axis and one along each diagonal (|e| + |t| <= 2); corners of the
            # 5x5 ladder that earlier code already ran are kept, so finished searches replay unchanged.
            initial = [[e, t] for e in range(-2, 3) for t in range(-2, 3)
                       if abs(e) + abs(t) <= 2 or finished(make({g: centre[g] * step_value(s) for g, s in zip(groups, (e, t))}))]
        outcome = lr_search(study, f"{variant} {cell}", groups, centre, make, initial, diagonals=len(groups) == 2)
        tried = [r for records in outcome["records"].values() for r in records]
        if tried and all(r and r["status"] == "oom" and r.get("too_large") for r in tried):
            # User (Oct 27): a model that does not fit an (otherwise empty) 44 GiB GPU makes the point infeasible.
            entry.update(model=model, status="infeasible", reason="out of memory: the fit alone needs more than a 44 GiB GPU")
            return cell, float("-inf"), entry
        best_records = outcome["records"][tuple(outcome["best_steps"])]
        lr_of[cell] = outcome["best_rates"]
        oom = sum(1 for r in best_records if r["status"] == "oom")
        entry.update(status="ok", val=outcome["best_score"], learning_rates=outcome["best_rates"],
                     lr_cells_tested=len(outcome["scores"]), parameters=model["_parameters"], oom_fits=oom,
                     test=test_summary(best_records), best_trials=[r["id"] for r in best_records])
        append_jsonl(study.directory / "points.jsonl", entry)
        return cell, outcome["best_score"], entry

    def evaluate(items):
        results = parallel(evaluate_point, items, workers=48)
        for cell, score, entry in results:
            points[cell] = entry
            if entry["status"] != "ok":
                append_jsonl(study.directory / "points.jsonl", entry)
        return {cell: score for cell, score, _ in results}

    start = tuple(0 for _ in axes)  # x1 on every axis.
    bounds = [PARAM_BOUNDS if axis == "params" else SHAPE_BOUNDS for axis in axes]
    scores, best, journal = extend_search(evaluate, [start], bounds, steps_beyond=2, diagonals=True,
                                          label=f"grid {dataset} {design} {variant}", log=study.log)
    optimum = points[best]
    summary = {"dataset": dataset, "design": design, "variant": variant, "axes": axes, "optimum": optimum,
               "points_evaluated": len(points), "feasible_points": sum(1 for p in points.values() if p["status"] == "ok"),
               "journal": journal, "dataset_scale": scale}
    # Re-fit the optimum with all five seeds (on all five splits for the random designs); for the random
    # designs also its feasible axis neighbours, with the search seed, on all five splits.
    neighbours = [] if design == "temporal" else [
        c for c in points if points[c]["status"] == "ok" and sum(abs(a - b) for a, b in zip(c, best)) == 1]
    rescored = {}
    for cell, seeds in [(best, GRID_SEEDS)] + [(c, GRID_SEARCH_SEEDS) for c in neighbours]:
        entry = points[cell]
        specs = [grid_fit_spec(dataset, entry["context"], design, i, entry["model"], entry["learning_rates"], scale, seed,
                               anchored, {"stage": "grid_rescore", "variant": variant, "cell": list(cell), "split": i})
                 for i in design_splits(design) for seed in seeds]
        records = study.run(specs)
        rescored[",".join(map(str, cell))] = {"seeds": seeds, "splits": design_splits(design),
                                              "val": score_records(records), "test": test_summary(records)}
    summary["rescored"] = rescored
    write_json(study.directory / "optimum.json", summary)
    study.milestone("optimum found", {"cell": optimum["labels"], "val": optimum.get("val"), "learning_rates": optimum.get("learning_rates"),
                                      "parameters": optimum.get("parameters")})
    return summary


def grid_study():
    def per_variant(dataset, variant):
        # Temporal first, then the random designs; each model moves on to the next design as soon as its
        # own search is done (user, Oct 27: focus on CC25), not when all four models are.
        def run(design):
            studies = RUNS_ROOT / "studies"
            needed = ([studies / "reverse" / "cc25_tcnte_phase2.json", studies / "repro_cc25" / "lr_phase2.json"]
                      if dataset == "cc25" else [studies / f"reverse_{dataset}" / f"lr_{design}.json"])
            while not all(path.exists() for path in needed):
                time.sleep(300)
            grid_search(dataset, design, variant)
        if dataset == "cc25":
            # User, Oct 28 (focus compute on CC25): the two random designs run side by side. Neither search
            # depends on the other (each starts from the reproduction study's learning rates).
            run("temporal")
            parallel(run, CC25_DESIGNS[1:], workers=2)
        else:
            for design in CC25_DESIGNS:
                run(design)
    parallel(lambda job: per_variant(*job), [(d, v) for d in ALL_DATASETS for v in FOUR_MODELS], workers=16)


def all_stages():
    """Everything, in priority order; stages wait on the decisions they depend on."""
    parallel(lambda f: f(), [reproduction_study, reverse_study, grid_study], workers=3)


# --------------------------------------------------------------------------- TCN context x size sweep (Oct 30)
# User request: TCN only, CC25, time blocks and random windows; contexts 15 x 2^k (k = 0..9); five parameter
# counts per context, 4096 x (context / 15) x 2^j (j = 0..4); three runs per point; AdamW at a constant 0.03
# until validation loss stops decreasing; test evaluated with the best-validation-loss checkpoint. Runs start
# from both ends: smallest first on CPU workers, largest first on GPU workers (each fit is queued twice, and
# whichever worker claims it first runs it), until the two meet.

SWEEP_CONTEXTS = [15 * 2 ** k for k in range(10)]
SWEEP_DESIGNS = ["time_blocks", "random_windows", "temporal"]
# User, Oct 31: stop where the input is mostly padding (validation/test inputs under half real flows), and add
# the temporal split (contexts are real contiguous history there, so no isolation is needed or used).
SWEEP_MAX_CONTEXT = {"time_blocks": 120, "random_windows": 60, "temporal": 240}
SWEEP_SEEDS = [42, 43, 44]
SWEEP_BLOCKS = 4
SWEEP_GPU_GB = 12.0   # Micro-batch so one fit's TCN activations stay under this (two workers per GPU).
SWEEP_CPU_GB = 6.0    # Fits estimated above this run on GPU workers only (four workers per 36 GB CPU job).


def sweep_targets(context):
    return [4096 * (context // 15) * 2 ** j for j in range(5)]


def sweep_blocks(context, kernel=3):
    """Blocks whose doubling dilations (1, 2, 4, ...) give a receptive field covering the context; at least
    SWEEP_BLOCKS (user, Oct 30: depth instead of width, so long contexts are reachable)."""
    blocks, field = 0, 1
    while field < context:
        field += 2 * (kernel - 1) * 2 ** blocks
        blocks += 1
    return max(SWEEP_BLOCKS, blocks)


def sweep_model(target, context, features, classes):
    """TCN with full receptive field and the integer width whose parameter count is closest to the target.
    Contexts above 30 pool over real flows only (strict isolation pads them); 15 and 30 never hold padding."""
    best = None
    blocks = sweep_blocks(context)
    extra = {"pool": "masked_mean"} if context > BASE_SHAPE["context"] else {}
    width = max(1, int(math.sqrt(target / (6 * blocks))))  # ~6 x blocks x width^2 parameters.
    for w in range(max(1, int(width * 0.5)), int(width * 2) + 3):
        model = full_model_dict({"variant": "tcn", "tcn_width": w, "tcn_blocks": blocks, **extra}, features, classes, context)
        if best is None or abs(math.log(model["_parameters"] / target)) < abs(math.log(best["_parameters"] / target)):
            best = model
    return best


def sweep_memory_gb(model, context, batch):
    return 10 * batch * context * model["tcn_width"] * model["tcn_blocks"] * 4 / 2 ** 30


def sweep_specs():
    features, classes = dataset_info("cc25", True)
    specs = []
    for design in SWEEP_DESIGNS:
        for context in [c for c in SWEEP_CONTEXTS if c <= SWEEP_MAX_CONTEXT[design]]:
            for target in sweep_targets(context):
                model = sweep_model(target, context, features, classes)
                micro = 128
                while micro > 1 and sweep_memory_gb(model, context, micro) > SWEEP_GPU_GB:
                    micro //= 2
                train = {**train_settings("early_stop", {"all": 0.03}), "epochs": 300, "patience": 5, "monitor": "loss",
                         "micro_batch": micro}
                for seed in SWEEP_SEEDS:
                    spec = fit_spec("cc25", context, design, 0, model, train, seed,
                                    tags={"stage": "tcn_sweep", "design": design, "context": context, "target_parameters": target,
                                          "seed": seed})
                    spec["data"]["anchored"] = True
                    if context > BASE_SHAPE["context"] and design != "temporal":
                        spec["data"]["isolated_context"] = "strict"
                    spec["_cost"] = model["_parameters"] * context
                    spec["_cpu_ok"] = sweep_memory_gb(model, context, micro) <= SWEEP_CPU_GB
                    specs.append(spec)
    return specs


def _queue_ends(study, spec, cpu_ok, cpu_priority, gpu_priority, version, **resources):
    """Queue a fit of queue class `version`: for CPU workers plus one more entry for GPU workers when cpu_ok, else for
    GPU workers only."""
    spec["resources"] = {"device": ("cpu" if cpu_ok else "gpu") + version, **resources}
    identifier = ensure([spec], study.name, priority=cpu_priority if cpu_ok else gpu_priority, wait=False)[0]
    queue = RUNS_ROOT / "queue"
    if cpu_ok and not (trial_dir(identifier) / "result.json").exists() and not list(queue.glob(f"*_gpu{version}_{identifier}.json")):
        write_json(queue / f"{gpu_priority:03d}_gpu{version}_{identifier}.json",
                   {"id": identifier, "device": "gpu" + version, "priority": gpu_priority})
    return identifier


def _wait_for(study, identifiers):
    last = 0
    while True:
        done = sum(1 for i in identifiers if (trial_dir(i) / "result.json").exists())
        if done == len(identifiers):
            break
        if time.time() - last > 1800:
            study.log(f"{done} of {len(identifiers)} fits done")
            last = time.time()
        time.sleep(60)
    study.milestone("sweep complete", {"fits": len(identifiers)})  # The name slurm/final_keeper.sh waits for.


def tcn_sweep():
    study = Study("tcn_sweep_cc25", priority=100)
    specs = sorted(sweep_specs(), key=lambda s: (s["_cost"], s["data"]["design"], s["seed"]))
    identifiers = []
    for rank, spec in enumerate(specs):
        cpu_ok = spec.pop("_cpu_ok")
        spec.pop("_cost")
        gpu_priority = 100 + len(specs) - 1 - rank  # Largest first on GPU workers...
        cpu_priority = 100 + rank                    # ...smallest first on CPU workers.
        identifiers.append(_queue_ends(study, spec, cpu_ok, cpu_priority, gpu_priority, "v4"))  # v4: only workers with this code take them.
    study.log(f"{len(identifiers)} fits queued from both ends ({sum(1 for s in specs if s['resources']['device'] == 'cpuv4')} also on CPU)")
    _wait_for(study, identifiers)


# --------------------------------------------------------------------------- context sweep: TCN, TE, GDN
# User, Oct 31: the TCN context x size grid again, now with AdamW and a linear-decay schedule trained to
# convergence, plus a Transformer encoder (LR 0.01) and a Gated DeltaNet (LR 0.01) on the same grid. One warmup
# epoch, then linear decay to zero over CONTEXT_SWEEP_EPOCHS; the checkpoint is the lowest-validation-loss
# epoch (no early stop). TE/GDN: 2 layers, 4 heads, feed-forward 4 x width, width (a multiple of 4) solved to
# the parameter target.

CONTEXT_SWEEP_VARIANTS = ["tcn", "transformer", "gdn"]
CONTEXT_SWEEP_LR = {"tcn": 0.03, "transformer": 0.01, "gdn": 0.01}
# Horizon check (Oct 31, context_horizon_cc25, 15 points at context 30): 60 -> 120 epochs lowered validation loss
# by a median 14%, 120 -> 240 by 1%; 120 is the converged horizon. The 60-epoch sweep (context_sweep_cc25) stays
# as a reference.
CONTEXT_SWEEP_EPOCHS = 120


def sequence_model(variant, target, context, features, classes):
    """TE or GDN (2 layers, 4 heads, feed-forward 4 x width) with the width closest to the target."""
    extra = {"pool": "masked_mean"} if context > BASE_SHAPE["context"] else {}
    best = None
    for width in range(4, 1025, 4):
        model = full_model_dict({"variant": variant, "te_width": width, "te_layers": 2, "num_heads": 4,
                                 "feedforward_dim": 4 * width, **extra}, features, classes, context)
        if best is None or abs(math.log(model["_parameters"] / target)) < abs(math.log(best["_parameters"] / target)):
            best = model
        if model["_parameters"] > 2 * target:
            break
    return best


def context_sweep_memory_gb(model, context, batch):
    """Rough training memory of one micro-batch: TCN activations, attention maps, or the GDN's per-step states."""
    if model["variant"] == "tcn":
        return sweep_memory_gb(model, context, batch)
    width, layers = model["te_width"], model["te_layers"]
    activations = 12 * batch * context * width * layers * 4 / 2 ** 30  # Projections and the 4 x width feed-forward.
    if model["variant"] == "transformer":
        return activations + 2.5 * layers * batch * model["num_heads"] * context ** 2 * 4 / 2 ** 30
    return activations + 4 * batch * context * (width ** 2 / 2) * layers * 4 / 2 ** 30  # H x K x V = width^2 / 2.


def context_sweep_specs():
    features, classes = dataset_info("cc25", True)
    specs = []
    for variant in CONTEXT_SWEEP_VARIANTS:
        for design in SWEEP_DESIGNS:
            for context in [c for c in SWEEP_CONTEXTS if c <= SWEEP_MAX_CONTEXT[design]]:
                for target in sweep_targets(context):
                    if variant == "tcn":
                        model = sweep_model(target, context, features, classes)
                    else:
                        model = sequence_model(variant, target, context, features, classes)
                    micro = 128
                    while micro > 1 and context_sweep_memory_gb(model, context, micro) > SWEEP_GPU_GB:
                        micro //= 2
                    train = {**train_settings("warmup_linear", {"all": CONTEXT_SWEEP_LR[variant]}),
                             "epochs": CONTEXT_SWEEP_EPOCHS, "monitor": "loss", "micro_batch": micro}
                    for seed in SWEEP_SEEDS:
                        spec = fit_spec("cc25", context, design, 0, model, train, seed,
                                        tags={"stage": "context_sweep", "variant": variant, "design": design, "context": context,
                                              "target_parameters": target, "seed": seed})
                        spec["data"]["anchored"] = True
                        if context > BASE_SHAPE["context"] and design != "temporal":
                            spec["data"]["isolated_context"] = "strict"
                        # The GDN's step-by-step recurrence is slow on CPU: its cost counts four times there.
                        spec["_cost"] = model["_parameters"] * context * (4 if variant == "gdn" else 1)
                        # GDN on CPU: about context x (0.12 + 5.4e-6 x parameters) minutes for 60 epochs (2 threads,
                        # measured Oct 31); GPUs are scarce, so it runs there unless that exceeds 12 hours.
                        cpu_minutes = context * (0.12 + 5.4e-6 * model["_parameters"]) * CONTEXT_SWEEP_EPOCHS / 60
                        spec["_cpu_ok"] = (context_sweep_memory_gb(model, context, micro) <= SWEEP_CPU_GB
                                           and (variant != "gdn" or cpu_minutes <= 720))
                        specs.append(spec)
    return specs


def context_sweep():
    study = Study("context_sweep_cc25" if CONTEXT_SWEEP_EPOCHS == 60 else f"context_sweep_{CONTEXT_SWEEP_EPOCHS}ep_cc25", priority=100)
    specs = sorted(context_sweep_specs(), key=lambda s: (s["_cost"], s["data"]["design"], s["seed"]))
    identifiers = []
    for rank, spec in enumerate(specs):
        cpu_ok = spec.pop("_cpu_ok")
        spec.pop("_cost")
        gpu_priority = 100 + len(specs) - 1 - rank  # Largest first on GPU workers, smallest first on CPU workers.
        cpu_priority = 100 + rank
        identifiers.append(_queue_ends(study, spec, cpu_ok, cpu_priority, gpu_priority, "v5"))  # v5: only workers with the TE/GDN code take them.
    study.log(f"{len(identifiers)} fits queued from both ends ({sum(1 for s in specs if s['resources']['device'] == 'cpuv5')} also on CPU)")
    _wait_for(study, identifiers)


def context_horizon():
    """Convergence check of the context sweep's 60-epoch horizon: seed 42, context 30, the smallest and largest
    size of each model and split, with the decay stretched over 120 and 240 epochs (queued ahead of the sweep)."""
    study = Study("context_horizon_cc25", priority=50)
    specs = []
    for spec in context_sweep_specs():
        steps = sweep_targets(30)
        if spec["seed"] != 42 or spec["data"]["context"] != 30 or spec["tags"]["target_parameters"] not in (steps[0], steps[-1]):
            continue
        for epochs in (120, 240):
            specs.append({**spec, "train": {**spec["train"], "epochs": epochs},
                          "tags": {**spec["tags"], "stage": "context_horizon", "epochs": epochs}})
    identifiers = []
    for spec in specs:
        spec.pop("_cost")
        identifiers.append(_queue_ends(study, spec, spec.pop("_cpu_ok"), 50, 50, "v5"))
    study.log(f"{len(identifiers)} horizon fits queued")
    while not all((trial_dir(i) / "result.json").exists() for i in identifiers):
        time.sleep(60)
    study.milestone("horizon check complete", {"fits": len(identifiers)})


# --------------------------------------------------------------------------- hybrid sweep
# User, Nov 1: the context sweep grid (3 splits, the same contexts, 5 sizes, 3 seeds, 120 epochs, AdamW with one
# warmup epoch then linear decay, lowest-validation-loss checkpoint) for the hybrids TETCN, TCNTE, GDN->TE->TCN
# and GDN->TCN->TE, each with every combination of stage-level skips around its later stages (x + stage(x)):
# 2 + 2 + 4 + 4 = 12 models. One shared width (a multiple of 4) for every stage, solved to the parameter target;
# TE and GDN parts 2 layers, 4 heads, feed-forward 4 x width; TCN depth covers the context as in the TCN sweep.
# Per-part peak learning rates: TCN 0.03, TE and GDN 0.01. GDN runs in chunked form.

HYBRID_VARIANTS = ["tetcn", "tcnte", "gdntetcn", "gdntcnte"]
HYBRID_LR = {"tcn": 0.03, "encoder": 0.01, "gdn": 0.01}
HYBRID_LR_GROUP = {"tcn": "tcn", "te": "encoder", "gdn": "gdn"}


def hybrid_models():
    """(variant, skips) for every hybrid and every subset of its later stages."""
    for variant in HYBRID_VARIANTS:
        later = STAGES[variant][1:]
        for mask in range(2 ** len(later)):
            yield variant, tuple(stage for i, stage in enumerate(later) if mask >> i & 1)


def hybrid_name(variant, skips):
    return variant + "".join(f"+{stage}" for stage in skips)


def hybrid_model(variant, skips, target, context, features, classes):
    extra = {"pool": "masked_mean"} if context > BASE_SHAPE["context"] else {}
    if skips:
        extra["skips"] = list(skips)
    best = None
    for width in range(4, 1025, 4):
        model = full_model_dict({"variant": variant, "te_width": width, "tcn_width": width, "te_layers": 2, "num_heads": 4,
                                 "feedforward_dim": 4 * width, "tcn_blocks": sweep_blocks(context), **extra},
                                features, classes, context)
        if best is None or abs(math.log(model["_parameters"] / target)) < abs(math.log(best["_parameters"] / target)):
            best = model
        if model["_parameters"] > 2 * target:
            break
    return best


def hybrid_memory_gb(model, context, batch):
    """Rough training memory of one micro-batch: TCN activations, attention maps and, for the chunked GDN,
    one state per chunk plus the chunk matrices."""
    width, layers, heads = model["te_width"], model["te_layers"], model["num_heads"]
    stages = STAGES[model["variant"]]
    total = sweep_memory_gb(model, context, batch)
    total += 12 * batch * context * width * layers * 4 / 2 ** 30 * (len(stages) - 1)
    if "te" in stages:
        total += 2.5 * layers * batch * heads * context ** 2 * 4 / 2 ** 30
    if "gdn" in stages:
        chunks = -(-context // GDN_CHUNK)
        total += (4 * batch * chunks * width ** 2 / 2 + 8 * batch * heads * chunks * GDN_CHUNK ** 2) * layers * 4 / 2 ** 30
    return total


def hybrid_cpu_minutes(model, context):
    """CPU minutes of one fit: training-step seconds fitted to the Nov 1 benchmark (slurm/bench/bench_hybrid.py,
    2 threads, batch 128; median error 6%, max 20%), x 64 steps x epochs, x 2.4 for evaluation and four fits
    sharing a node (actual / benchmark ratio of the context sweep's CPU fits)."""
    gdn = "gdn" in STAGES[model["variant"]]
    flows = model["_parameters"] * context
    step = (0.0295 + 1.9e-4 * context + 4.404e-5 * context ** 2 + 2.249e-8 * flows
            + gdn * (3.77e-3 * context + 7.19e-9 * flows))
    return 2.4 * step * 64 * CONTEXT_SWEEP_EPOCHS / 60


def hybrid_sweep_specs():
    features, classes = dataset_info("cc25", True)
    specs = []
    for variant, skips in hybrid_models():
        name = hybrid_name(variant, skips)
        rates = {HYBRID_LR_GROUP[stage]: HYBRID_LR[HYBRID_LR_GROUP[stage]] for stage in STAGES[variant]}
        for design in SWEEP_DESIGNS:
            for context in [c for c in SWEEP_CONTEXTS if c <= SWEEP_MAX_CONTEXT[design]]:
                for target in sweep_targets(context):
                    model = hybrid_model(variant, skips, target, context, features, classes)
                    micro = 128
                    while micro > 1 and hybrid_memory_gb(model, context, micro) > SWEEP_GPU_GB:
                        micro //= 2
                    train = {**train_settings("warmup_linear", rates), "epochs": CONTEXT_SWEEP_EPOCHS, "monitor": "loss",
                             "micro_batch": micro}
                    cpu_minutes = hybrid_cpu_minutes(model, context)
                    for seed in SWEEP_SEEDS:
                        spec = fit_spec("cc25", context, design, 0, model, train, seed,
                                        tags={"stage": "hybrid_sweep", "variant": name, "design": design, "context": context,
                                              "target_parameters": target, "seed": seed})
                        spec["data"]["anchored"] = True
                        if context > BASE_SHAPE["context"] and design != "temporal":
                            spec["data"]["isolated_context"] = "strict"
                        spec["_cost"] = cpu_minutes
                        spec["_cpu_ok"] = hybrid_memory_gb(model, context, micro) <= SWEEP_CPU_GB and cpu_minutes <= HYBRID_CPU_LIMIT
                        specs.append(spec)
    return specs


HYBRID_CPU_LIMIT = 1800  # Fits estimated longer than 30 hours on CPU (jobs last 48) run on GPU workers only.


def hybrid_sweep():
    study = Study("hybrid_sweep_cc25", priority=100)
    specs = sorted(hybrid_sweep_specs(), key=lambda s: (s["_cost"], s["data"]["design"], s["seed"]))
    identifiers = []
    for rank, spec in enumerate(specs):
        cpu_ok = spec.pop("_cpu_ok")
        cpu_hours = round(spec.pop("_cost") / 60, 2)
        # Largest first on GPU workers, smallest first on CPU workers; ranks squeezed into 100-999 because
        # workers sort queue file names as strings (3-digit priorities).
        cpu_priority = 100 + rank * 899 // max(1, len(specs) - 1)
        gpu_priority = 999 - (cpu_priority - 100)
        # v6: only workers with the hybrid/skip code take them; cpu_hours lets CPU workers skip fits that would
        # outlast their job.
        identifiers.append(_queue_ends(study, spec, cpu_ok, cpu_priority, gpu_priority, "v6", cpu_hours=cpu_hours))
    study.log(f"{len(identifiers)} fits queued from both ends ({sum(1 for s in specs if s['resources']['device'] == 'cpuv6')} also on CPU)")
    _wait_for(study, identifiers)


# --------------------------------------------------------------------------- confirmation
# User, Nov 3: confirm the context and hybrid sweep winners on more splits and seeds. Plain TCN, TE and GDN plus
# the two hybrids that beat them (TCNTE with the TE skip; GDN->TCN->TE without skips), each at its best size per
# split design and context, chosen by mean validation F1 of the split-0 sweep fits (seeds 42-44), so the test
# scores stay unselected. Random designs add splits 1-4 (seeds 42-44); temporal has a single split, so it adds
# seeds 45-51. Every fit records training time (total and per epoch) and test inference time per window;
# slurm/bench/bench_confirm.py times the same shapes on fixed hardware.
CONFIRM_MODELS = ["tcn", "transformer", "gdn", "tcnte+te", "gdntcnte"]
CONFIRM_TEMPORAL_SEEDS = list(range(45, 52))


# Dec 3 (user, Dec 3 2026): result statuses that mean the worker could not run the fit, so its point is not scored. Checked
# against the final-stage results on disk (read-only scan, Dec 3): only "ok" occurs. "no_valid_epoch" and "failed" keep
# their scores (-1), and a diverged fit (status ok, flagged in its result) keeps its score.
NOT_RUN_STATUSES = ("oom",)


def _trial_status(identifier):
    record = trial_result(identifier)
    return record.get("status") if record else None


def point_outcome(identifiers, budget):
    """Dec 3: what the finished fits of a learning-rate point say: (fits that did not run, score, spread). Only a 10M fit whose
    status is oom did not run, and its point is not scored. Every other point is scored as before: a failed fit counts -1."""
    unrun = [i for i in identifiers if budget == 10_000_000 and _trial_status(i) in NOT_RUN_STATUSES]
    if unrun:
        return unrun, None, None
    values = [_val_f1(i) for i in identifiers]
    return [], (-1.0 if None in values else sum(values) / len(values)), (0.0 if None in values else statistics.pstdev(values))


def report_unrun(logged, log, key, exponents, rates, unrun):
    """Dec 3: one log line per (setting, point) and driver start, naming the fits and the script that requeues them."""
    if (key, exponents) in logged:
        return
    logged.add((key, exponents))
    log(f"{key} point {rates} NOT SCORED: fits {unrun} did not run (status oom); list them with slurm/requeue_oom.py and requeue with --apply")


def _val_f1(identifier):
    record = trial_result(identifier)
    if not record or record.get("status") != "ok":
        return None
    metrics = (((record.get("result") or {}).get("evaluations") or {}).get("val") or {}).get("metrics") or {}
    return metrics.get("capture_balanced_macro_f1")


def confirm_selection(models=CONFIRM_MODELS):
    """The split-0 sweep specs (seed 42) of each model's best size per design and context, with the val F1."""
    candidates = {}
    for spec in context_sweep_specs() + hybrid_sweep_specs():
        tags = spec["tags"]
        if tags["variant"] in models:
            candidates.setdefault((tags["variant"], tags["design"], tags["context"], tags["target_parameters"]), []).append(spec)
    best = {}
    for (name, design, context, target), specs in candidates.items():
        scores = [_val_f1(trial_id({**{k: v for k, v in s.items() if not k.startswith("_")}, "pipeline_version": PIPELINE_VERSION}))
                  for s in specs]
        if None in scores:
            continue
        score = sum(scores) / len(scores)
        if score > best.get((name, design, context), (-1.0, None))[0]:
            best[(name, design, context)] = (score, next(s for s in specs if s["seed"] == 42))
    return best


def confirm_specs():
    specs = []
    for (name, design, context), (score, base) in sorted(confirm_selection().items()):
        runs = ([(i, seed) for i in design_splits(design)[1:] for seed in SWEEP_SEEDS] if design != "temporal"
                else [(0, seed) for seed in CONFIRM_TEMPORAL_SEEDS])
        model, micro = base["model"], base["train"]["micro_batch"]
        cpu_minutes = hybrid_cpu_minutes(model, context)
        for split, seed in runs:
            spec = {k: v for k, v in base.items() if not k.startswith("_")}
            spec = {**spec, "data": {**spec["data"], "split_index": split}, "seed": seed,
                    "tags": {**spec["tags"], "stage": "confirm", "split": split, "seed": seed, "selection_val_f1": round(score, 4)}}
            spec["_cost"] = cpu_minutes
            spec["_cpu_ok"] = hybrid_memory_gb(model, context, micro) <= SWEEP_CPU_GB and cpu_minutes <= HYBRID_CPU_LIMIT
            specs.append(spec)
    return specs


def confirm():
    study = Study("confirm_cc25", priority=100)
    specs = sorted(confirm_specs(), key=lambda s: (s["_cost"], s["data"]["design"], s["seed"]))
    identifiers = []
    for rank, spec in enumerate(specs):
        cpu_ok = spec.pop("_cpu_ok")
        cpu_hours = round(spec.pop("_cost") / 60, 2)
        cpu_priority = 100 + rank * 899 // max(1, len(specs) - 1)  # As in hybrid_sweep: smallest first on CPU,
        gpu_priority = 999 - (cpu_priority - 100)                   # largest first on GPU.
        identifiers.append(_queue_ends(study, spec, cpu_ok, cpu_priority, gpu_priority, "v6", cpu_hours=cpu_hours))
    study.log(f"{len(identifiers)} fits queued from both ends ({sum(1 for s in specs if s['resources']['device'] == 'cpuv6')} also on CPU)")
    _wait_for(study, identifiers)


# --------------------------------------------------------------------------- learning-rate tuning
# User, Nov 5: re-tune the learning rates of the confirmation models from where they are, in factors of 2 with
# 3 runs per point, extending until the best point has a worse neighbour in every direction. Per model, design
# and context (at the confirmation size, split 0, seeds 42-44), each LR group (one for a single model; tcn,
# encoder and gdn for the hybrids) is an axis on a log2 grid starting at the sweep LRs. A greedy pattern search:
# the best point by mean validation F1 has its x2 and /2 neighbours along every axis run; when one beats it, the
# search moves there. A cell ends when every axis neighbour of its best point is done and none is better. Cells
# advance independently. A fit without a validation F1 (diverged or failed) counts as worse.
LR_TUNE_SEEDS = SWEEP_SEEDS
LR_TUNE_CONTEXTS = (15, 30, 60)  # User, Nov 5: tune at the short contexts only.


def _lr_point_spec(base, exponents, seed, stage="lr_tune"):
    rates = base["train"]["learning_rates"]
    scaled = {group: rate if exponents[i] == 0 else rate * 2.0 ** exponents[i] for i, (group, rate) in enumerate(sorted(rates.items()))}
    spec = {k: v for k, v in base.items() if not k.startswith("_")}
    tags = {**spec["tags"], "stage": stage, "seed": seed, "lr_exponents": list(exponents)}
    return {**spec, "train": {**spec["train"], "learning_rates": scaled}, "seed": seed, "tags": tags}


def _band_share(cpu_minutes):
    """A fit's place inside a priority band, 0 to 1: cheapest first."""
    return min(1.0, math.log1p(cpu_minutes) / math.log1p(HYBRID_CPU_LIMIT))


def _queue_both(study, spec, cpu_minutes, cpu_ok, band=(100, 999), version="v6", gpu_band=None):
    """Queue for CPU (cheapest first) and GPU (dearest first) workers, as the context and hybrid sweeps do, with
    priorities inside band (lower runs first); gpu_band, when given, places the GPU entry in another band."""
    low, high = band
    share = _band_share(cpu_minutes)
    cpu_priority = low + int((high - low) * share)
    gpu_low, gpu_high = gpu_band or band
    gpu_priority = gpu_high - int((gpu_high - gpu_low) * share)
    spec["resources"] = {"device": ("cpu" if cpu_ok else "gpu") + version, "cpu_hours": round(cpu_minutes / 60, 2)}
    identifier = ensure([spec], study.name, priority=cpu_priority if cpu_ok else gpu_priority, wait=False)[0]
    queue = RUNS_ROOT / "queue"
    entry = queue / f"{gpu_priority:03d}_gpu{version}_{identifier}.json"  # Exact name: a glob over a 47k-entry queue per fit stalled lr_wide.
    if cpu_ok and not (trial_dir(identifier) / "result.json").exists() and not entry.exists():
        write_json(entry, {"id": identifier, "device": "gpu" + version, "priority": gpu_priority})
    return identifier


def _axis_neighbours(best):
    return [best[:i] + (best[i] + step,) + best[i + 1:] for i in range(len(best)) for step in (-1, 1)]


def _grid_neighbours(best):
    return [tuple(b + d for b, d in zip(best, delta)) for delta in itertools.product((-1, 0, 1), repeat=len(best)) if any(delta)]


def _lr_search(study, cells, starts, neighbours, stage, seeds=LR_TUNE_SEEDS, initial=None, unit=1, band=None):
    """Runs the start point and its neighbours (or initial(cell)), then the neighbours of each new best point, until
    every neighbour of a cell's best point is done and worse. Exponents count steps of unit log2 from the sweep LRs;
    band(cell) sets a cell's queue priority band."""
    log2 = (lambda exponents: exponents) if unit == 1 else (lambda exponents: tuple(e * unit for e in exponents))
    points = {key: {} for key in cells}   # cell -> exponents -> trial ids
    finished = {}
    last = 0
    while len(finished) < len(cells):
        for key, base in cells.items():
            if key in finished:
                continue
            scores = {}
            for exponents, identifiers in points[key].items():
                if all((trial_dir(i) / "result.json").exists() for i in identifiers):
                    values = [_val_f1(i) for i in identifiers]
                    scores[exponents] = -1.0 if None in values else sum(values) / len(values)
            if not points[key]:
                wanted = initial(key) if initial else [starts[key]] + neighbours(starts[key])
            elif len(scores) < len(points[key]):
                continue  # Expand only from complete rounds, so a late better point never leaves wasted neighbours.
            else:
                best = max(scores, key=scores.get)
                wanted = neighbours(best)
                if all(w in scores for w in wanted):
                    finished[key] = {"best": log2(best), "val_f1": scores[best], "points": len(scores), "start": log2(starts[key]),
                                     "rates": _lr_point_spec(base, log2(best), 42)["train"]["learning_rates"]}
                    study.log(f"{key} done after {len(scores)} points: best exponents {log2(best)} val F1 {scores[best]:.4f}")
                    append_jsonl(study.directory / "decisions.jsonl", {"cell": list(key), **json_plain(finished[key])})
                    continue
            model, context = base["model"], key[2]
            cpu_minutes = hybrid_cpu_minutes(model, context)
            cpu_ok = hybrid_memory_gb(model, context, base["train"]["micro_batch"]) <= SWEEP_CPU_GB and cpu_minutes <= HYBRID_CPU_LIMIT
            for exponents in wanted:
                if exponents not in points[key]:
                    points[key][exponents] = [_queue_both(study, _lr_point_spec(base, log2(exponents), seed, stage), cpu_minutes, cpu_ok,
                                                          band(key) if band else (100, 999))
                                              for seed in seeds]
        if time.time() - last > 1800:
            study.log(f"{len(finished)} of {len(cells)} cells done; {sum(len(p) for p in points.values())} points queued or run")
            last = time.time()
        time.sleep(60)
    study.milestone("sweep complete", {"cells": len(cells)})  # The name slurm/final_keeper.sh waits for.


def lr_tune():
    study = Study("lr_tune_cc25", priority=100)
    cells = {key: base for key, (score, base) in confirm_selection().items() if key[2] in LR_TUNE_CONTEXTS}
    _lr_search(study, cells, {key: (0,) * len(base["train"]["learning_rates"]) for key, base in cells.items()},
               _axis_neighbours, "lr_tune")


# User, Nov 5: tune every hybrid (all 4 stage orders with every skip set, 12 models) the same way, at its best
# hybrid-sweep size per design and context 15/30/60, but over the whole grid: each step runs every point within one
# factor of 2 on all axes at once (3**k - 1 neighbours). Each LR group starts at the rate lr_tune chose for its
# single model at the same design and context (tcn <- TCN, encoder <- TE, gdn <- GDN).
LR_GRID_MODELS = [hybrid_name(variant, skips) for variant, skips in hybrid_models()]
LR_GRID_SINGLE = {"tcn": "tcn", "encoder": "transformer", "gdn": "gdn"}


def lr_grid_cells():
    cells = {key: base for key, (score, base) in confirm_selection(LR_GRID_MODELS).items() if key[2] in LR_TUNE_CONTEXTS}
    tuned = {tuple(d["cell"]): d["best"][0] for d in map(json.loads, open(RUNS_ROOT / "studies" / "lr_tune_cc25" / "decisions.jsonl"))}
    starts = {key: tuple(tuned[(LR_GRID_SINGLE[group], key[1], key[2])] for group in sorted(base["train"]["learning_rates"]))
              for key, base in cells.items()}
    return cells, starts


def lr_grid():
    cells, starts = lr_grid_cells()
    _lr_search(Study("lr_grid_cc25", priority=100), cells, starts, _grid_neighbours, "lr_grid")


# User, Nov 7: confirm the tuned GDN hybrids on the temporal split, where the LR grid's val picks led the tuned TCN by
# +0.013 to +0.016 test F1 (without Kaiji) at contexts 15/30/60, all with 3-seed CIs including 0. At every context:
# the three per-context val picks (gdntetcn+te+tcn at 15, gdntcnte+tcn+te at 30, gdntetcn at 60), the two most
# consistent variants (gdntetcn+te, gdntcnte+te) and the confirmed TCNTE+TE, each at its lr_grid best LRs, against
# the TCN at its lr_tune best LR. Ten fresh seeds (45-54); seeds 42-44 chose every LR, so they are left out.
CONFIRM_T_HYBRIDS = ["gdntetcn+te+tcn", "gdntcnte+tcn+te", "gdntetcn", "gdntetcn+te", "gdntcnte+te", "tcnte+te"]
CONFIRM_T_SEEDS = list(range(45, 55))


def tuned_cells(models=["tcn"] + CONFIRM_T_HYBRIDS, designs=("temporal",)):
    """(model, design, context) -> (base spec, tuned log2 exponents): TCN from lr_tune_cc25, hybrids from lr_grid_cc25."""
    cells = {}
    for study, names in (("lr_tune_cc25", ["tcn"]), ("lr_grid_cc25", CONFIRM_T_HYBRIDS)):
        names = [n for n in names if n in models]
        selection = confirm_selection(names)
        for decision in map(json.loads, open(RUNS_ROOT / "studies" / study / "decisions.jsonl")):
            name, design, context = decision["cell"]
            if name in names and design in designs:
                cells[(name, design, context)] = (selection[(name, design, context)][1], tuple(decision["best"]))
    return cells


def confirm_temporal_cells():
    """(model, context) -> (base spec, tuned exponents) for each temporal confirmation model."""
    return {(name, context): cell for (name, design, context), cell in tuned_cells().items()}


def confirm_temporal():
    study = Study("confirm_temporal_cc25", priority=100)
    identifiers = []
    for (name, context), (base, exponents) in sorted(confirm_temporal_cells().items()):
        model = base["model"]
        cpu_minutes = hybrid_cpu_minutes(model, context)
        cpu_ok = hybrid_memory_gb(model, context, base["train"]["micro_batch"]) <= SWEEP_CPU_GB and cpu_minutes <= HYBRID_CPU_LIMIT
        identifiers += [_queue_both(study, _lr_point_spec(base, exponents, seed, "confirm_temporal"), cpu_minutes, cpu_ok)
                        for seed in CONFIRM_T_SEEDS]
    study.log(f"{len(identifiers)} fits queued ({sum(1 for i in identifiers if (trial_dir(i) / 'result.json').exists())} already done)")
    _wait_for(study, identifiers)


# User, Nov 7: finer and wider learning-rate tuning of the six confirmation hybrids (TCNTE+TE and the five GDN hybrids;
# not the single models) on all three designs at contexts 15/30/60: 54 settings, split 0, five seeds (42-46). First a
# wide scan, a x4 grid from /16 to x16 of the sweep rates on every part (5 points per rate, 125 for 3-part hybrids),
# plus the lr_grid best. Then the lr_grid search with sqrt(2) steps (3**k - 1 neighbours) from the best point so far
# by mean val F1; a setting ends when every sqrt(2) neighbour of its best point is done and worse. Exponents count
# half log2 steps. Temporal fits take the better half of the queue priorities, so temporal settings finish first.
LR_WIDE_SEEDS = list(range(42, 47))
LR_WIDE_SCAN = (-8, -4, 0, 4, 8)  # Half log2 steps: /16, /4, x1, x4, x16.


def lr_wide_cells():
    tuned = tuned_cells(CONFIRM_T_HYBRIDS, ("time_blocks", "random_windows", "temporal"))
    cells = {key: base for key, (base, _) in tuned.items()}
    starts = {key: tuple(2 * e for e in exponents) for key, (_, exponents) in tuned.items()}
    return cells, starts


def lr_wide():
    cells, starts = lr_wide_cells()
    scan = lambda key: [starts[key]] + [p for p in itertools.product(LR_WIDE_SCAN, repeat=len(starts[key])) if p != starts[key]]  # noqa: E731
    band = lambda key: (100, 549) if key[1] == "temporal" else (550, 999)  # noqa: E731
    _lr_search(Study("lr_wide_cc25", priority=100), cells, starts, _grid_neighbours, "lr_wide",
               seeds=LR_WIDE_SEEDS, initial=scan, unit=0.5, band=band)


# User, Nov 8: add seeds 45-46 to every point the single-model tuning (lr_tune_cc25) tried for TE and GDN, so each has
# five seeds like lr_wide, for a better estimate of the seed SD. Expand only where the five-seed means move the best
# point (user): lr_tune's axis search then continues from there with five seeds; where the best stays, its x2 and /2
# neighbours are already done and the setting ends at once. Queued ahead of lr_wide.
LR_TUNE_EXTRA_SEEDS = [45, 46]


def lr_tune_seeds():
    models = ["transformer", "gdn"]
    cells = {key: base for key, (score, base) in confirm_selection(models).items() if key[2] in LR_TUNE_CONTEXTS}
    tried = {key: set() for key in cells}
    for line in open(RUNS_ROOT / "studies" / "lr_tune_cc25" / "trials.jsonl"):
        tags = json.loads(line)["tags"]
        if tags["variant"] in models:
            tried[(tags["variant"], tags["design"], tags["context"])].add(tuple(tags["lr_exponents"]))
    starts = {tuple(d["cell"]): tuple(d["best"]) for d in map(json.loads, open(RUNS_ROOT / "studies" / "lr_tune_cc25" / "decisions.jsonl"))
              if d["cell"][0] in models}
    _lr_search(Study("lr_tune_seeds_cc25", priority=100), cells, starts, _axis_neighbours, "lr_tune",
               seeds=LR_TUNE_SEEDS + LR_TUNE_EXTRA_SEEDS, initial=lambda key: sorted(tried[key]), band=lambda key: (100, 150))


# --------------------------------------------------------------------------- final experiments (Pareto frontiers)
# User, Nov 12 (notes: final_experiments.md): test F1 against parameter count, 10K to 10M parameters by powers
# of 10, contexts 15 and 30, CC25 + TLS-Year22 + QUIC22, for the models in FINAL_MODELS. Split design: random
# windows only, all 5 splits x seeds 42-44 at every learning-rate point (user, Nov 12; first plan was temporal).
# Depth and width grow together: parameters ~ depth x width^2, so each 10x multiplies both by ~2.15; depth
# grows by repeating the whole stage chain (1, 2, 5, 10 repeats), one shared width solved to the budget.
# TE stages: 3 TE layers then an attention-residual layer. GDN hybrid: 3 GDN layers per TE layer (9 per stage). Size inputs
# (packet size; CC25: bytes and bytes per packet) also enter as Fourier features of their value (not base TCN).
# Every model is also run with XGBoost on its pooled features + raw inputs; network + tree nodes then share
# the budget (FINAL_XGB_SHARE of it for the trees).
FINAL_BUDGETS = [10_000, 100_000, 1_000_000, 10_000_000]
FINAL_REPEATS = {10_000: 1, 100_000: 2, 1_000_000: 5, 10_000_000: 10}
FINAL_CONTEXTS = (15, 30)
FINAL_DATASETS = ["cc25", "tls_year22", "quic22"]
FINAL_FOURIER = {"cc25": [1, 2], "tls_year22": [2], "quic22": [2]}  # bytes, bytes/packet; packet size.
# User, Nov 12 (later): only the base models and two hybrids, TETCN and GDN->TE->TCN with skips. "With skip" =
# skips around both later stages (TE and TCN) of GDNTETCN and none for TETCN (confirmed by the user).
FINAL_MODELS = ["tcn", "transformer", "gdn", "tetcn", "gdntetcn+te+tcn"]
# User, Nov 20: causal versions of the three Transformer models, run interleaved with the others on every dataset.
# Their TE layers attend only to earlier steps, have no sinusoidal positions (NoPE) and are trained with a loss at
# every step (the window's label); the window's answer is the last step's. Same sizes as the non-causal models
# (the mask has no parameters). "causal_" + the non-causal name; usual learning-rate rules with the causal TE as
# the encoder's base model; the base causal TE runs at the front of its queue band so its hybrids can start.
FINAL_CAUSAL = "causal_"
FINAL_MODELS += [FINAL_CAUSAL + name for name in ("transformer", "tetcn", "gdntetcn+te+tcn")]
# User, Nov 25 (4:10 AM PST): "Let's add the iGDNTE architecture and its causal variant to the project." The interleaved
# GDN hybrid without TCN (variant "igdnte", parts/p5_models.py) with the skip around each Transformer layer, and its
# causal twin with the causal models' usual settings. Treated like the other GDN hybrids: two learning-rate parts (gdn;
# encoder) that start at the same-size GDN and TE (causal: cTE) rates, the hybrids' queue bands and stop rules, GPU-only
# at 1M. Current sizes and queue class: see the second design below.
FINAL_INTERLEAVED = "igdnte+te"
# User, Nov 25 (~6:15 PM PST): "Lets switch all of them over to ((GDN x1) -> TE) x1 with an Attention Residual at the end. Try
# to keep FF at around 2x and the width similar to TE or GDN alone. If the parameters are too high or too low, please use
# your judgement on how to allocate them to fit the budget. Let's archive current results and set this as our model for
# training." SECOND DESIGN, replacing the first (3 GDN layers -> 1 Transformer layer, three times per repeat, one attention
# residual per repeat), whose results were archived (slurm/final_igdnte_archive.py): per repeat 1 GDN layer -> 1 Transformer
# layer (skip around it); ONE attention residual after the last repeat over the projected input and every layer's output
# (ModelConfig.attnres_final). Size rule (my judgement for "FF around 2x, width similar to TE or GDN"): the feed-forward
# stays between 1.5x and 2.5x the width, the width is solved to the budget (nearest 2x among candidates within 1%), and the
# parameters left over at TE's width go into more (GDN -> TE) pairs: FINAL_INTERLEAVED_REPEATS instead of FINAL_REPEATS.
# With the usual 1 / 2 / 5 repeats the width would land 25-40% above TE's (100 against 72 at 1M); 2 / 3 / 9 pairs keep it
# within about 15% of TE's and GDN's on every dataset. Its single-fit probe (TLS 10K: (GDN x1 -> TE) x1 at width 14, val F1
# 0.785 against 0.529 for the first design) is in final_experiments.md, "Nov 25 ~5:45 PM PST". Queue class v12 (new code).
FINAL_INTERLEAVED_PAIRS = 1           # GDN layer -> Transformer layer pairs per repeat (each repeat is one pair).
FINAL_INTERLEAVED_FF = (1.5, 2.5, 2.0)  # Feed-forward range and preferred multiple of the width.
FINAL_INTERLEAVED_REPEATS = {10_000: 2, 100_000: 3, 1_000_000: 9, 10_000_000: 18}  # 10M: paused unless in FINAL_10M_SETTINGS (Dec 3).
FINAL_MODELS += [FINAL_INTERLEAVED, FINAL_CAUSAL + FINAL_INTERLEAVED]
# User, Nov 25 (~1:15 PM PST): "Please earmark that we may add in TCNTE with a skip. Please build out the diagram and code
# but do not queue any experiments." TCN then Transformer with the skip around the Transformer stage (x + TE(x)), the
# order that beat TE alone in the Nov 1-4 CC25 sweeps (results/hybrid_sweep_table_tcnte.md, results/confirm_table.md).
# Same stage sizes as TETCN (3 Transformer layers + 1 attention residual and 4 TCN blocks per repeat, one shared width;
# the skip has no weights, so its parameter counts equal TETCN's), two learning-rate parts (tcn <- TCN; encoder <- TE,
# causal: cTE). NOT in FINAL_MODELS, so no driver starts or queues it. To activate: add the names below to FINAL_MODELS
# (and FINAL_EARMARKED -> remove), add display names/colours in slurm/final_lr_live.py, results/final_overview.template.html
# and slurm/bench/page_audit.py, rebuild (build.sh) and restart the drivers. Diagram: results/tcnte_earmark.html.
FINAL_EARMARKED = ["tcnte+te", FINAL_CAUSAL + "tcnte+te"]
# User, Nov 27 (~2 PM PST): "Let's build out the code, redraw this, and then run experiments on 100k TLS/QUIC only on CPU."
# iGDNTE with a minimal TCN stem in front (variant "sigdnte", STEM_VARIANTS): after the input projection one depthwise causal
# convolution (kernel 3, one filter per channel) per dilation, each followed by a per-step LayerNorm, ReLU and dropout, with a
# skip around the whole stem; dilations 1, 2 at context 15 (receptive field 7) and 1, 2, 4 at context 30 (15), as the user
# chose. Size rule (user, Nov 27: keep the width, "make the TCN even more minimalist in order to keep FF high"): iGDNTE's
# width, heads and pairs at the same budget; the feed-forward re-solved to the budget within iGDNTE's 1.5-2.5x range.
# Three learning-rate parts (tcn: input projection + stem, start TCN's; gdn; encoder), searched like every hybrid on
# 0.01 x 3^n. Not in FINAL_MODELS: the drivers add only FINAL_STEM_SETTINGS (TLS-Year22 and QUIC22, 100K, context 15),
# CPU only (queue class cpuv13, no GPU entry), and tag the fits stage "final_stem" so the pages and finish_first leave them out.
FINAL_STEM = "sigdnte+te"
FINAL_STEM_STAGE = "final_stem"
FINAL_STEM_DILATIONS = {15: (1, 2), 30: (1, 2, 4)}
FINAL_STEM_SETTINGS = {("tls_year22", 100_000, 15), ("quic22", 100_000, 15)}
FINAL_STEM_CPU_BAND = (300, 320)  # Context-15 100K network fits' CPU tier in finish_first (BUDGET_TIER): ahead of XGBoost and context 30.
# User, Nov 20: the causal models' loss scheme comes from the step-weighting study (slurm/step_weights_study.py); None
# while it runs (their tuning is paused, FINAL_PAUSED_MODELS). Once set, every causal fit trains with it, the 10K causal
# TE search starts at the study's best rate for it on each dataset and context (the study's cTE fits use the same 15
# runs, so its points are reused as search points), and causal CPU entries run right after the study (band 70-99)
# while their GPU entries keep the order of work.
# User, Nov 20 (2:05 AM PST): "use the normalized softsign as the loss weighting for causal models" (see
# step_weight_matrix). Not one of the study's schemes: the 10K causal TE then starts at the TE's tuned rate (in the
# study cTE's best equalled TE's for every scheme on TLS/QUIC). Causal fits queue as class v10 (softsign code).
FINAL_CAUSAL_SCHEME = "softsign"
# User, Nov 20 (2:30 AM PST): on CPU, CC25's remaining work (60-69), then causal tuning ahead of TLS/QUIC tuning:
# QUIC22 then TLS-Year22 at context 15, then the same at context 30.
FINAL_CAUSAL_CPU_BAND = {("quic22", 15): (70, 77), ("tls_year22", 15): (78, 85), ("quic22", 30): (86, 92),
                         ("tls_year22", 30): (93, 99), ("cc25", 15): (93, 99), ("cc25", 30): (93, 99)}
FINAL_CC25_CPU_BAND = (60, 69)
STEPWEIGHTS_STUDY = "stepweights_causal10k"


def final_causal_study_best(dataset, context, scheme):
    """The causal TE's best 10K rates in the step-weighting study for a scheme (validation F1 over complete points)."""
    path = RUNS_ROOT / "studies" / STEPWEIGHTS_STUDY / "trials.jsonl"
    points, seen = {}, set()
    for row in read_jsonl(path):
        tags = row["tags"]
        if row["id"] in seen or tags["variant"] != FINAL_CAUSAL + "transformer" or tags["step_weights"] != scheme \
                or tags["context"] != context:
            continue
        seen.add(row["id"])
        spec = read_json(trial_dir(row["id"]) / "spec.json")
        if spec["data"]["dataset"] != dataset:
            continue
        point = points.setdefault(tuple(tags["lr_exponents"]), {"rates": spec["train"]["learning_rates"], "ids": []})
        point["ids"].append(row["id"])
    scores = {}
    for key, point in points.items():
        values = [_val_f1(i) if (trial_dir(i) / "result.json").exists() else None for i in point["ids"]]
        if values and None not in values:
            scores[key] = sum(values) / len(values)
    return points[max(scores, key=scores.get)]["rates"] if scores else None
FINAL_NO_FOURIER = ("tcn",)  # User: the size encoding for every model except the base TCN.
FINAL_TE_LAYERS = 3      # User, Nov 12: each TE stage = 3 attention (TE) layers then 1 attention residual.
FINAL_GDN_PER_TE = 3     # GDN hybrid: 3 GDN layers per TE layer = 9 per stage.
FINAL_ATTNRES_EVERY = 3
FINAL_XGB_SHARE = 0.25  # Tree nodes' share of the budget in the with-XGBoost arm (user agreed, Nov 12).
# User, Nov 12: no with-XGBoost arm at 10K on TLS and QUIC. One boosting round is one tree per class (depth 3:
# 15 nodes x 180 classes = 2,700 on TLS, 1,575 on QUIC), more than or most of the 2,500-node share.
FINAL_XGB_SKIP = {("tls_year22", 10_000), ("quic22", 10_000)}


def final_arms(dataset, budget):
    """(arm name, network share of the budget) for this dataset and budget."""
    arms = [("network", 1.0)]
    if (dataset, budget) not in FINAL_XGB_SKIP:
        arms.append(("with_xgboost", 1 - FINAL_XGB_SHARE))
    return arms


def final_parts(name):
    """(variant, skips, causal) of a final-experiment model name such as "causal_gdntetcn+te+tcn"."""
    causal = name.startswith(FINAL_CAUSAL)
    variant, *skips = name.removeprefix(FINAL_CAUSAL).split("+")
    return variant, skips, causal


def final_model(name, budget, dataset, context, network_share=1.0):
    """The final-experiment model `name` ("tcn", "gdntetcn+te", ...) whose parameter count is closest to
    network_share x budget on this dataset."""
    variant, skips, causal = final_parts(name)
    if variant in STEM_VARIANTS:
        return final_stem_model(name, budget, dataset, context, network_share)
    stages = STAGES[variant]
    features, classes = dataset_info(dataset, dataset in ANCHORED_DATASETS)
    extra = {} if name in FINAL_NO_FOURIER else {"fourier_features": FINAL_FOURIER[dataset]}
    if causal:
        extra.update(causal=True, positions=False, per_step=True)
    repeats = (FINAL_INTERLEAVED_REPEATS if variant in INTERLEAVED else FINAL_REPEATS)[budget]
    if repeats > 1:
        extra["repeats"] = repeats
    if skips:
        extra["skips"] = skips
    interleaved = variant in INTERLEAVED
    if interleaved:  # Second design (Nov 25 ~6:15 PM PST): 1 GDN -> 1 TE per repeat, one attention residual at the end.
        extra.update(gdn_layers=FINAL_INTERLEAVED_PAIRS, attnres_final=True)
    elif "gdn" in stages and len(stages) > 1:
        extra["gdn_layers"] = FINAL_GDN_PER_TE * FINAL_TE_LAYERS
    if "te" in stages and not interleaved:
        extra["attnres_every"] = FINAL_ATTNRES_EVERY
    # Widths are multiples of the head count, which is coarse at 10K parameters (one width step of a GDN
    # hybrid is +-40%). So the solver may also use 2 heads at widths 6, 10, 14 and move the feed-forward
    # width between 3x and 5x the model width; among candidates within 1% of each other it keeps the
    # feed-forward width nearest 4x.
    target, best, best_key = network_share * budget, None, None
    width = 0
    while width < 4096:
        width += 1 if variant == "tcn" else (2 if width < 16 else 4)
        if variant == "tcn":
            options = [{}]
        else:
            heads = 4 if width % 4 == 0 else 2
            layers = FINAL_INTERLEAVED_PAIRS if interleaved else FINAL_TE_LAYERS if "te" in stages else 2  # Base GDN: 2 per repeat.
            low, high, _ = FINAL_INTERLEAVED_FF if interleaved else (3, 5, 4)
            options = [{"te_width": width, "te_layers": layers, "num_heads": heads, "feedforward_dim": f}
                       for f in range(math.ceil(low * width), int(high * width) + 1, 2 if not interleaved else 1)]
        smallest = None
        for option in options:
            partial = {"variant": variant, "tcn_width": width, "tcn_blocks": sweep_blocks(context), **extra, **option}
            model = full_model_dict(partial, features, classes, context)
            prefer = FINAL_INTERLEAVED_FF[2] if interleaved else 4
            key = (round(abs(math.log(model["_parameters"] / target)), 2), abs(option.get("feedforward_dim", 0) - prefer * width))
            if best is None or key < best_key:
                best, best_key = model, key
            smallest = model["_parameters"] if smallest is None else min(smallest, model["_parameters"])
        if smallest > 2 * target:
            break
    return best


def final_stem_model(name, budget, dataset, context, network_share=1.0):
    """The stem model (FINAL_STEM): iGDNTE's width, heads and pairs at this budget with the depthwise stem added; the
    feed-forward re-solved within FINAL_INTERLEAVED_FF to the budget (among candidates within 1%, nearest 2x)."""
    variant = final_parts(name)[0]
    twin = final_model(name.replace(variant, "igdnte", 1), budget, dataset, context, network_share)
    keep = {k: v for k, v in twin.items() if not k.startswith("_")}
    features, classes = dataset_info(dataset, dataset in ANCHORED_DATASETS)
    width, dilations = keep["te_width"], list(FINAL_STEM_DILATIONS[context])
    low, high, prefer = FINAL_INTERLEAVED_FF
    target, best, best_key = network_share * budget, None, None
    for f in range(math.ceil(low * width), int(high * width) + 1):
        model = full_model_dict({**keep, "variant": variant, "tcn_width": width, "tcn_blocks": len(dilations), "tcn_dilations": dilations,
                                 "feedforward_dim": f}, features, classes, context)
        key = (round(abs(math.log(model["_parameters"] / target)), 2), abs(f - prefer * width))
        if best is None or key < best_key:
            best, best_key = model, key
    return best


# Run order and learning-rate tuning (user, Nov 12). Per dataset, CC25 first, then TLS-Year22, then QUIC22:
#   1. Base models (TCN, TE, GDN) at every budget and context: one learning rate, searched in factors of 3
#      from a start rate until the points one step below and above the best are both done and worse.
#      Start: CC25 10K = the earlier tuned rate (lr_tune_cc25, random windows); a larger budget = the best rate of the
#      next smaller budget (my choice: fewer search steps where fits are dearest); TLS/QUIC = the CC25 final best
#      of the same model, budget and context.
#   2. Hybrids, once the base models of the same budget and context are done: one rate per part, each starting at
#      its base model's best (tcn <- TCN, encoder <- TE, gdn <- GDN); axis search in factors of 3 (one part
#      at a time) until every single-step neighbour of the best point is done and worse.
#   3. With XGBoost: when a setting's search ends, the smaller network (75% of the budget) is fitted at the best
#      rates on the inner training part and XGBoost on the held-out inner part.
# Every point: 5 random-window splits x seeds 42-44 = 15 fits, score = mean validation macro F1. Fits may also run on CPU
# workers where final_cpu_plan allows: CC25 up to 1M and TLS/QUIC up to 100K, except GDN-family models at 1M; 10M runs on
# GPU workers only.
FINAL_SEEDS = [42, 43, 44]
FINAL_DESIGN = "random_windows"
FINAL_SPLITS = [0, 1, 2, 3, 4]
FINAL_RUNS = [(split, seed) for split in FINAL_SPLITS for seed in FINAL_SEEDS]
# Dec 13 (user, Dec 13 2026): "Double it for 10M now": 10M training length 8 -> 16. The length-8 10M fits were archived
# (slurm/final_10m_length_archive.py); stage 1 restarts on the new length with new trial ids (epoch_samples changes, so the
# trial id changes). 10K, 100K and 1M are unchanged. Users: final_spec only. The 10M CPU estimate has its own literal
# (FINAL_10M_CPU_FACTOR), changed by hand to match.
FINAL_LENGTH = {10_000: 1, 100_000: 2, 1_000_000: 4, 10_000_000: 16}  # x 7,680 steps of batch 128.
FINAL_BASE = ["tcn", "transformer", "gdn", FINAL_CAUSAL + "transformer"]
FINAL_BASE_OF_GROUP = {"tcn": "tcn", "encoder": "transformer", "gdn": "gdn"}


def final_base_of(name, group):
    """Base model whose rates a hybrid part starts from (a causal hybrid's encoder: the causal TE)."""
    base = FINAL_BASE_OF_GROUP[group]
    return FINAL_CAUSAL + base if final_parts(name)[2] and base == "transformer" else base


# Dec 3 (user, Dec 3 2026): "I want to start 10M after context 30 finishes enough to allow GPU spots." 10M fits are GPU-only and
# were never measured on CPU. Their CPU-minute estimate only ranks the queue (slurm/finish_first.py): 10x the 1M estimate
# (about 10x the parameters) times 2 (training length 8 against 4). Unmeasured.
# Dec 13 (user, Dec 13 2026: "Double it for 10M now", FINAL_LENGTH 8 -> 16): the factor doubles with it, 20 -> 40 (about 10x
# the parameters times 4, training length 16 against 4). Still unmeasured; the 10M ranks in finish_first keep the 960-968 band.
FINAL_10M_CPU_FACTOR = 40


def final_cpu_minutes(name, budget):
    """Estimated CC25 CPU minutes per fit; a causal model as its non-causal twin. 10M (Dec 3): FINAL_10M_CPU_FACTOR x the 1M estimate."""
    if budget == 10_000_000:
        return FINAL_CPU_MINUTES[name.removeprefix(FINAL_CAUSAL)][1_000_000] * FINAL_10M_CPU_FACTOR
    return FINAL_CPU_MINUTES[name.removeprefix(FINAL_CAUSAL)].get(budget, 10 ** 6)
# User, Nov 13: when CPUs are free, larger fits may run there too (CC25 first: its queue bands come before the
# other datasets'). CC25 up to 1M; TLS/QUIC base models up to 100K (their hybrids stay GPU-only).
FINAL_CPU_BUDGET = {"cc25": 1_000_000, "tls_year22": 100_000, "quic22": 100_000}
# CPU minutes per fit on CC25 at the base training length (2 threads, 4 fits per 10-core job): measured Nov 12-13
# for 10K and 100K; 1M is taken as 10x the 100K time (unmeasured). TLS/QUIC fits measured about 8x CC25's.
FINAL_CPU_MINUTES = {"tcn": {10_000: 4, 100_000: 21, 1_000_000: 210}, "transformer": {10_000: 7, 100_000: 46, 1_000_000: 460},
                     "gdn": {10_000: 11, 100_000: 63, 1_000_000: 630}, "tetcn": {10_000: 9, 100_000: 46, 1_000_000: 460},
                     "gdntetcn+te+tcn": {10_000: 31, 100_000: 131, 1_000_000: 1310},
                     # Second design (Nov 25 ~6:15 PM PST), 1 GDN + 1 Transformer layer per repeat: taken as base GDN's (2 GDN
                     # layers per repeat). Its TLS 10K probe took 11 CPU minutes against 50 for the first design.
                     "igdnte+te": {10_000: 11, 100_000: 63, 1_000_000: 630},
                     # Earmarked (not run): same layers as TETCN in the other order, so taken as TETCN's.
                     "tcnte+te": {10_000: 9, 100_000: 46, 1_000_000: 460},
                     # Stem model (Nov 27): iGDNTE's estimate (the stem adds 0.1-2.5% of the parameters).
                     "sigdnte+te": {10_000: 11, 100_000: 63, 1_000_000: 630}}
FINAL_CPU_HYBRID_BUDGET = 100_000  # Largest hybrid allowed on CPU on TLS/QUIC (user, Nov 19: 10K, then 100K too).
FINAL_LR_STEP = 3.0
# User, Nov 22 (7:50 PM PST): "I want you to rerun the affected settings on 0.01x3^n. However, please use the data from
# these runs to inform the best point to start from. Use your judgement but do not deviate from 0.01x3^n. Additionally,
# align what hasn't started." Until then a search stepped in factors of 3 from its start, and three groups of starts
# (the earlier CC25 tuning's 0.02, 0.08 and 0.005: TE at context 30, GDN at contexts 15 and 30, and everything that
# inherits from them) were not 0.01 x 3^n. From now on every rate of the final experiments is 0.01 x 3^n:
# - slurm/final_regrid.py archived the settings with an off-grid rate (trial rows, decisions) and wrote each one's new
#   start, chosen from its own off-grid results, to <study>/grid_starts.jsonl as whole steps n per part;
# - a setting that starts later gets its start from the usual rules (final_start), snapped to the grid, and is added
#   to the same file, so a restart reproduces the same rates exactly;
# - final_queue refuses any fit whose rates are not on the grid.
FINAL_GRID_BASE = 0.01


def final_grid_steps(rate):
    """n with rate = 0.01 x 3^n (a float; whole when the rate is on the grid)."""
    return math.log(rate / FINAL_GRID_BASE) / math.log(FINAL_LR_STEP)


def final_on_grid(rate):
    """True for a rate on the 0.01 x 3^n grid (to the 4 significant digits rates are stored with)."""
    steps = final_grid_steps(rate)
    return abs(steps - round(steps)) < 0.01


def final_grid_rates(steps):
    """{part: whole steps n} -> {part: 0.01 x 3^n}, unrounded, so final_rates gives the same digits on every restart."""
    return {group: FINAL_GRID_BASE * FINAL_LR_STEP ** int(n) for group, n in steps.items()}


def _final_grid_starts(study):
    """Starts recorded since the re-grid: setting -> {part: whole steps n of 0.01 x 3^n} (the last line per setting)."""
    starts = {}
    path = study.directory / "grid_starts.jsonl"
    for line in read_jsonl(path):
        starts[tuple(line["cell"])] = {group: int(n) for group, n in line["steps"].items()}
    return starts
# User, Nov 13: "focus on 1M and below for now". Settings at these budgets are not started or continued, their
# queued fits were moved to <runs>/queue_paused_10m, and the study does not report complete while any is paused.
# To resume: empty this set, move the entries back into queue/, restart the drivers.
FINAL_PAUSED_BUDGETS = {10_000_000}
# Dec 3 (user, Dec 3 2026): "I want to start 10M after context 30 finishes enough to allow GPU spots." Scope chosen by the user:
# "Context 15/30, best performing models on TLS and QUIC". The 10M budget is resumed ONLY for these settings: the three models
# that were best on both TLS-Year22 and QUIC22 at 1M (GDN, iGDNTE, iGDNcTE), at both contexts. Every other 10M setting, and all
# of CC25 at 10M, stays paused (final_paused). 10M fits run on GPU workers only (final_queue gives them no CPU entry).
FINAL_10M_MODELS = ("gdn", FINAL_INTERLEAVED, FINAL_CAUSAL + FINAL_INTERLEAVED)
FINAL_10M_DATASETS = ("tls_year22", "quic22")
FINAL_10M_CONTEXTS = (15, 30)
FINAL_10M_PLANNED = {(dataset, name, 10_000_000, context)
                     for dataset in FINAL_10M_DATASETS for name in FINAL_10M_MODELS for context in FINAL_10M_CONTEXTS}
# Dec 3 (user, Dec 3 2026): staged. Stage 1 = the two GDN settings on TLS-Year22 (context 15 and 30), to measure the time and
# memory of real 10M fits; stage 2 = stage 1 plus the context-15 settings (7 settings); stage 3 = all twelve planned settings. Only the settings of
# FINAL_10M_STAGE are active (final_paused). slurm/finish_first.py and slurm/bench/page_audit.py keep their own copies of this
# list; slurm/bench/test_finish_first_10m.py fails if they differ.
FINAL_10M_STAGES = {
    1: {("tls_year22", "gdn", 10_000_000, 15), ("tls_year22", "gdn", 10_000_000, 30)},
    3: set(FINAL_10M_PLANNED),
}
# Stage 2 = stage 1 plus the six context-15 settings (stages are cumulative: a stage never drops a setting an earlier stage started).
FINAL_10M_STAGES[2] = FINAL_10M_STAGES[1] | {key for key in FINAL_10M_PLANNED if key[3] == 15}
assert FINAL_10M_STAGES[1] <= FINAL_10M_STAGES[2] <= FINAL_10M_STAGES[3] and FINAL_10M_STAGES[3] == set(FINAL_10M_PLANNED)
# PROCEDURE to raise the stage (Dec 3): 1) change FINAL_10M_STAGE below; 2) make the same change in the literal ACTIVE sets of
# slurm/finish_first.py (FINAL_10M_ACTIVE) and slurm/bench/page_audit.py (RESUMED_10M_SETTINGS); 3) run slurm/bench/test_finish_first_10m.py
# (it fails while the three lists differ); 4) rebuild tetcn.py with ./build.sh; 5) restart slurm/finish_first.py; 6) restart the drivers.
# Dec 13 (user, "Start all 12 now"): stage 3, the procedure above followed (FINAL_10M_ACTIVE and RESUMED_10M_SETTINGS hold the same
# twelve settings; test_finish_first_10m.py checks them).
FINAL_10M_STAGE = 3
FINAL_10M_SETTINGS = FINAL_10M_STAGES[FINAL_10M_STAGE]  # Only these 10M settings run (final_paused).
# User, Nov 20: "nail down a loss scheme before tuning": the causal models' tuning waits for the step-weighting study
# (slurm/step_weights_study.py); their settings are not started or continued and their queued fits sit in
# <runs>/queue_paused_causal. To resume (with the chosen scheme): empty this set, move the entries back, restart drivers.
# User, Nov 20 (2:30 AM PST): causal tuning resumes with softsign weighting, contexts 15 and 30.
FINAL_PAUSED_MODELS = set()


# User, Nov 20: "start with context 15, see how well F1 holds up (we may not even need context 30)": causal models at
# context 30 stay paused (study fits too: held in <runs>/queue_paused_ctx30_study).
FINAL_PAUSED_CAUSAL_CONTEXTS = set()
# User, Nov 24 (5:10 PM PST): "I think we're going to run out of time. Let's focus on context 15 only for the remainder."
# Every context-30 setting (all models, budgets and datasets) is not started or continued; its waiting fits are kept in
# <runs>/queue_paused_ctx30_20261124 (moved there by slurm/finish_first.py on every sweep) and every finished fit and
# tuned result stays. Fits that were running were left to finish. To resume: empty this set, move the entries back into
# queue/, take 30 out of PAUSED_CONTEXTS in slurm/finish_first.py, restart the drivers and finish_first.
FINAL_PAUSED_CONTEXTS = set()
# User, Nov 26 (~9:10 PM PST): "Let's start CPUs on the XGBoost arms and then the context 30 fits." Context 30 runs on CPU only:
# a context-30 setting whose fits may run on CPU (final_cpu_plan) is started or continued again; one that needs a GPU (1M on
# TLS/QUIC, the GDN family at 1M) stays paused. slurm/finish_first.py keeps every context-30 GPU-class entry in
# <runs>/queue_paused_ctx30_20261124 and ranks context-30 CPU entries after the with-XGBoost arms (CPU 900; context 30 950-998).
FINAL_CPU_ONLY_CONTEXTS = {30}
# User, Nov 28 (~12:05 PM PST): "Let's unpause 1M on GPUs but keep it behind context 15 in priority." Context-30 settings at
# these budgets run again (on GPU workers; CC25's CPU-capable ones on both devices); slurm/finish_first.py ranks their GPU
# entries after every context-15 GPU fit, the context-15 with-XGBoost arms included. 10K and 100K stay CPU-only.
FINAL_GPU_RESUMED = {30: {1_000_000}}
# Dec 3: 10M is not listed here. This table is per budget, and the 10M settings resumed on Dec 3 are chosen one by one
# (FINAL_10M_SETTINGS, checked per setting by final_10m_resumed in final_paused).
# User, Nov 20 (11:55 PM PST): "do most of the tuning on Year22 and QUIC": the causal models are tuned on TLS-Year22 and
# QUIC22 only; CC25 keeps the step-weighting study's results.
# User, Nov 20 (5:10 AM PST): "Train the causal models on CC25 as well, use TE rates for cTE and the component rates for
# hybrids" (the start rules of final_start; CC25's 1 SD plateau and 2 SD component rules apply as for its other models).
FINAL_CAUSAL_DATASETS = {"tls_year22", "quic22", "cc25"}
# User, Nov 20 (8:10 AM PST), policy (b): CC25's causal settings follow CC25's 1 SD plateau rule like its other models
# (a round's best with a tried neighbour more than 1 SD below it keeps searching); and the plateau stop also applies to
# these four non-causal TLS/QUIC searches, whatever rule their earlier decisions were made under.
FINAL_PLATEAU_CELLS = {"tls_year22": {("gdntetcn+te+tcn", 10_000, 15), ("gdntetcn+te+tcn", 10_000, 30)},
                       "quic22": {("gdntetcn+te+tcn", 10_000, 15), ("gdntetcn+te+tcn", 10_000, 30)}}
# User, Nov 20 (1:30 AM PST): "For CC25 experiments, we can stop if the best is within a SD of its neighbors." On CC25
# a search also ends after a complete round in which every tried neighbour of the best point (one factor of 3 away in
# one or more parts) is within one SD (of the best point's fits) of it: a flat plateau is not worth extending. Points
# left unfinished by such a stop (no fit queued or running) are set aside. Settings tuned under the earlier rules
# keep their decisions.
FINAL_PLATEAU_DATASETS = {"cc25"}
FINAL_PLATEAU_RULE = "plateau_1sd"
# User, Nov 23 (1:45 AM PST), after seeing that CC25 base models had stopped on the plateau with no rate tried on one
# side of the best (cTE 10K context 15, and the re-run of GDN 100K context 15): "Let's add this only for the base models
# for now", i.e. a worse point in each direction. A base model (TCN, TE, GDN, cTE) no longer stops on the 1 SD plateau:
# on CC25 too its search ends only when the best rate has a worse rate one factor of 3 away on each side. Hybrids keep
# the plateau rule. The driver re-derives every setting on restart, so the base models that had stopped at an edge
# get the missing rate as well.
FINAL_PLATEAU_BASE = False
# User, Nov 20 (1:40 AM PST): "For CC25, if the validation scores of the hybrids with the same LRs as its tuned,
# same-size components is within 2 SD of the best, please mark that as the best rates." Before a CC25 hybrid's search
# ends, its component point (every part at its base model's tuned rate, same budget and context) is run too; when
# its validation F1 is within 2 SD (of the search's best point's fits) of the search's best, it is the setting's best
# (the rates reported, used by the with-XGBoost arm and by the next budget's start).
FINAL_COMPONENT_DATASETS = {"cc25"}
FINAL_COMPONENT_SDS = 2


def final_plateau(scores, spreads):
    """The best point if every tried neighbour of it is within one SD (of the best point's fits) of it, else None."""
    best = max(scores, key=scores.get)
    tried = [n for n in _grid_neighbours(best) if n in scores]
    if tried and all(scores[best] - scores[n] <= spreads[best] for n in tried):
        return best
    return None


def final_component_point(dataset, key, start, finished):
    """Steps (from the start rates) of a CC25 hybrid's component point; "wait" while a component is untuned; else None."""
    name, budget, context = key
    if dataset not in FINAL_COMPONENT_DATASETS or name in FINAL_BASE:
        return None
    steps = []
    for group in sorted(start):
        decision = finished.get((final_base_of(name, group), budget, context))
        if decision is None:
            return "wait"
        steps.append(round(math.log(decision["rates"]["all"] / start[group]) / math.log(FINAL_LR_STEP)))
    return tuple(steps)


def _final_active_ids():
    """Trial ids with a queue entry or a live claim (heartbeat in the last 20 minutes)."""
    active = {entry.name.rsplit(".", 1)[0].split("_")[-1] for entry in (RUNS_ROOT / "queue").iterdir()}
    now = time.time()
    for claim in (RUNS_ROOT / "claims").iterdir():
        try:
            if "." not in claim.name and now - claim.stat().st_mtime < STALE_CLAIM_SECONDS:
                active.add(claim.name)
        except FileNotFoundError:
            pass
    return active


def final_10m_resumed(key, dataset=None):
    """Dec 3: True for a 10M setting the user resumed (FINAL_10M_SETTINGS). Needs the dataset; without it, False."""
    return dataset is not None and (dataset, *key) in FINAL_10M_SETTINGS


def final_paused(key, dataset=None):
    """dataset: needed for the CPU-only contexts and for the resumed 10M settings (without it such a setting counts as paused)."""
    if final_parts(key[0])[0] in STEM_VARIANTS:  # Only the settings the user asked for (FINAL_STEM_SETTINGS).
        return (dataset, *key[1:]) not in FINAL_STEM_SETTINGS
    # Dec 3: the 10M settings in FINAL_10M_SETTINGS are not paused by the budget rule or the CPU-only rule below; every other
    # 10M setting is paused by the budget rule as before.
    resumed = final_10m_resumed(key, dataset)
    if key[2] in FINAL_CPU_ONLY_CONTEXTS and key[1] not in FINAL_GPU_RESUMED.get(key[2], ()) and not resumed \
            and not (dataset and final_cpu_plan(dataset, {"budget": key[1], "variant": key[0]})[1]):
        return True
    return ((key[1] in FINAL_PAUSED_BUDGETS and not resumed) or key[0] in FINAL_PAUSED_MODELS or key[2] in FINAL_PAUSED_CONTEXTS
            or (final_parts(key[0])[2] and key[2] in FINAL_PAUSED_CAUSAL_CONTEXTS))


def final_groups(name):
    stages = STAGES[final_parts(name)[0]]
    return ["all"] if len(stages) == 1 else sorted(HYBRID_LR_GROUP[stage] for stage in stages)


def final_rates(start, exponents):
    """Start rates moved by whole factors of 3, rounded to 4 significant digits (stable trial ids)."""
    return {group: float(f"{start[group] * FINAL_LR_STEP ** e:.4g}") for group, e in zip(sorted(start), exponents)}


def final_spec(dataset, name, budget, context, rates, run, arm="network", exponents=None, length=1, stage="final",
               step_weights=None):
    """step_weights: the per-step loss scheme of a causal model (default FINAL_CAUSAL_SCHEME; "uniform" = the plain
    per-step loss, which adds nothing to the spec)."""
    split, seed = run
    if stage == "final" and final_parts(name)[0] in STEM_VARIANTS:
        stage = FINAL_STEM_STAGE  # Kept out of the pages and finish_first (FINAL_STEM).
    share = dict(final_arms(dataset, budget))[arm]
    model = final_model(name, budget, dataset, context, share)
    scale = FINAL_LENGTH[budget] * length
    train = {**train_settings("warmup_linear", rates), "epochs": CONTEXT_SWEEP_EPOCHS, "monitor": "loss", "micro_batch": 128}
    scheme = step_weights if step_weights is not None else (FINAL_CAUSAL_SCHEME if final_parts(name)[2] else None)
    if scheme not in (None, "uniform"):
        train["step_weights"] = scheme
    if dataset == "cc25":  # 18K training windows: an epoch cannot grow, so the number of epochs does.
        train.update(epochs=CONTEXT_SWEEP_EPOCHS * scale, warmup_epochs=scale)
    else:                  # Millions of windows: longer epochs, so validation still runs 120 times.
        train["epoch_samples"] = 8192 * scale
        # User, Nov 13: per-epoch checkpoint selection on 50,000 validation flows instead of 500,000 (F1 on the
        # 50K sample tracked the 4.5M sample to 0.0016 on 79 TLS fits; the reported scores still use 4.5M).
        train["epoch_val_max"] = 50_000
    tags = {"stage": stage, "arm": arm, "variant": name, "budget": budget, "context": context, "seed": seed,
            "design": FINAL_DESIGN, "split": split}
    if exponents is not None:
        tags["lr_exponents"] = list(exponents)
    if length != 1:
        tags["length"] = length
    spec = fit_spec(dataset, context, FINAL_DESIGN, split, model, train, seed, subset="stack" if arm == "with_xgboost" else "outer", tags=tags)
    if dataset in ANCHORED_DATASETS:
        spec["data"]["anchored"] = True
    if arm == "with_xgboost":
        spec["xgboost"] = {"node_cap": int(round(FINAL_XGB_SHARE * budget)), "max_depth": 3}
    return spec


def final_band(dataset, tags, band):
    """Queue band of a fit (lower runs first). User, Nov 19, the order of work: all of CC25; then on the other
    datasets 10K, 100K individual models, 100K hybrids, 1M individual models, 1M hybrids. TLS and QUIC share
    each band. `band` is the CC25 band the caller asks for; CC25 stays below 900 so it is always ahead."""
    budget, hybrid = tags["budget"], tags["variant"] not in FINAL_BASE
    if tags["variant"] == FINAL_CAUSAL + "transformer":  # User, Nov 20: the base causal TE first, within the rules.
        low = min(band[0], 850) if dataset == "cc25" else (900 if budget <= 10_000 else 920 if budget <= 100_000 else 960)
        return (low, low)
    if dataset == "cc25":
        return (min(band[0], 850), min(band[1], 899))
    if budget <= 10_000:
        return (900, 919)
    if budget <= 100_000:
        return (940, 959) if hybrid else (920, 939)
    return (980, 999) if hybrid else (960, 979)


def final_cpu_plan(dataset, tags):
    """(estimated CPU minutes, may run on CPU) of a fit."""
    budget, name = tags["budget"], tags["variant"]
    cpu_minutes = final_cpu_minutes(name, budget) * (1 if dataset == "cc25" else 8) * tags.get("length", 1)
    cpu_ok = budget <= FINAL_CPU_BUDGET[dataset] and cpu_minutes <= HYBRID_CPU_LIMIT
    if dataset != "cc25" and name not in FINAL_BASE and budget > FINAL_CPU_HYBRID_BUDGET:
        # Nov 12 smoke test: a 100K GDN hybrid needs over 2 h on CPU to score 9M TLS flows.
        # User, Nov 19: the 10K hybrids on TLS and QUIC may run on CPU (the CPUs were idle, the GPUs the bottleneck).
        cpu_ok = False
    if budget >= 1_000_000 and "gdn" in name:
        # Nov 15: a 1M GDN fit takes 11 h on CPU against 30 min on a GPU, and a round waits for its slowest fit;
        # CPU workers had claimed whole rounds before GPU workers could. GDN models at 1M are GPU-only again.
        cpu_ok = False
    if budget >= 10_000_000:
        # Dec 3 (user, Dec 3 2026): "I want to start 10M after context 30 finishes enough to allow GPU spots." A 10M fit would take
        # longer on CPU than a 48-hour job and cannot resume, so it gets GPU entries only: no CPU entry, and no extra classes
        # (gpusec, gpusmall: final_secondary_entry and final_small_entry already return for budgets above 100K).
        cpu_ok = False
    return cpu_minutes, cpu_ok


def final_queue(study, dataset, spec, band):
    budget, name = spec["tags"]["budget"], spec["tags"]["variant"]
    off = {group: rate for group, rate in spec["train"]["learning_rates"].items() if not final_on_grid(rate)}
    if off:  # User, Nov 22: "do not deviate from 0.01x3^n". Nothing off the grid is ever queued.
        raise RuntimeError(f"final_queue refused {dataset} {name} {budget} context {spec['tags']['context']}: rates {off} are off the 0.01 x 3^n grid")
    cpu_minutes, cpu_ok = final_cpu_plan(dataset, spec["tags"])
    if final_parts(name)[0] in STEM_VARIANTS:
        # Nov 27 (user): "run experiments on 100k TLS/QUIC only on CPU". Class cpuv13 (the code that knows the stem), no
        # GPU entry, no extra classes; the with-XGBoost arm after the network fits.
        low, high = FINAL_STEM_CPU_BAND if spec["tags"]["arm"] == "network" else (900, 900)
        priority = low + int((high - low) * _band_share(cpu_minutes))
        spec["resources"] = {"device": "cpuv13", "cpu_hours": round(cpu_minutes / 60, 2)}
        return ensure([spec], study.name, priority=priority, wait=False)[0]
    band = final_context_band(final_band(dataset, spec["tags"], band), spec["tags"]["context"])
    if budget >= 10_000_000:
        # Dec 3: the initial queue prefix of a 10M fit is fixed inside 990-998 (both arms), so it never sits ahead of the
        # context-30 1M fits (950-989) before finish_first's next sweep. The sweep sets the final priority.
        band = (990, 990) if spec["tags"]["context"] == 15 else (991, 991)
    causal = final_parts(name)[2]  # Causal fits need the Nov 20 code: queue class v10 (softsign), which older workers ignore.
    if final_parts(name)[0] in INTERLEAVED:
        # Nov 25: the interleaved models need the code that knows their variant: class v11, and none of the extra
        # entries (gpusec, gpusmall) that carry no code version. The hybrids' bands on both devices.
        # Nov 25 ~6:15 PM PST: the second design (attnres_final) needs class v12.
        return _queue_both(study, spec, cpu_minutes, cpu_ok, band, version="v12")
    if causal:  # User, Nov 20: causal work first on CPU (after the step-weighting study); GPU keeps the order of work.
        cpu_band = FINAL_CAUSAL_CPU_BAND[(dataset, spec["tags"]["context"])]
        if dataset == "cc25" and cpu_minutes <= 60:
            # User, Nov 20 (5:55 AM PST): "prioritize completed searches by 9 AM": CC25's quick one-round causal settings
            # (10K, and 100K except GDNcTETCN) go first on CPU.
            cpu_band = (40, 49)
        identifier = _queue_both(study, spec, cpu_minutes, cpu_ok, final_context_band(cpu_band, spec["tags"]["context"]), version="v10", gpu_band=band)
    elif dataset == "cc25":  # CC25's last settings (component points, with-XGBoost fits) first on CPU; GPU keeps its order.
        identifier = _queue_both(study, spec, cpu_minutes, cpu_ok, final_context_band(FINAL_CC25_CPU_BAND, spec["tags"]["context"]), version="v7", gpu_band=band)
    else:
        identifier = _queue_both(study, spec, cpu_minutes, cpu_ok, band, version="v7")
    final_secondary_entry(dataset, identifier, spec["tags"])  # Causal ones too (Nov 20): the gpusec worker runs the softsign code.
    if not causal:  # The gpusmall class has no code version: a GPU worker started before the softsign code would fail.
        final_small_entry(identifier, spec["tags"], cpu_minutes, band)
    return identifier


FINAL_SMALL_CLASS = "gpusmall"


def final_small_entry(identifier, tags, cpu_minutes, band):
    """User, Nov 20: one GPU worker runs through the 10K and 100K fits of every dataset, causal ones included, in the
    order of work (the fit's queue band: CC25, then TLS/QUIC 10K, 100K single models, 100K hybrids; the base causal TE
    at the front of its band), cheapest first within a band. Its queue class is taken only by the worker holding the
    gpusmall role (see worker_loop); the fit keeps its ordinary CPU and GPU entries too."""
    if tags["budget"] > 100_000 or (trial_dir(identifier) / "result.json").exists():
        return False
    low, high = band
    priority = low + int((high - low) * _band_share(cpu_minutes))
    entry = RUNS_ROOT / "queue" / f"{priority:03d}_{FINAL_SMALL_CLASS}_{identifier}.json"
    if not entry.exists():
        write_json(entry, {"id": identifier, "device": FINAL_SMALL_CLASS, "priority": priority})
    return True


FINAL_SECONDARY_CLASS = "gpusec"


def final_context_priority(priority, context):
    """User, Nov 20 (10:10 AM PST): "focus future runs on context 15": every queue keeps its order within a context, but
    all context-15 work (priorities 0-499) comes before all context-30 work (500-999)."""
    return int(priority) // 2 + (500 if int(context) == 30 else 0)


def final_context_band(band, context):
    return tuple(final_context_priority(b, context) for b in band)


def final_secondary_entry(dataset, identifier, tags):
    """User, Nov 19: one GPU worker is dedicated to the 10K and 100K fits on TLS and QUIC. Those fits get one more
    queue entry, of a class only that worker takes (10K before 100K, with-XGBoost fits after the searches)."""
    if dataset == "cc25" or tags["budget"] > 100_000 or (trial_dir(identifier) / "result.json").exists():
        return False
    if final_parts(tags["variant"])[2]:
        # User, Nov 20 (2:55 AM PST): this worker (it runs the softsign code) takes the causal models next, ahead of its
        # other entries: cTE first, then the causal hybrids; 10K before 100K, context 15 before 30, QUIC before TLS.
        priority = ((40 if tags["variant"] == FINAL_CAUSAL + "transformer" else 60) + (10 if tags["budget"] > 10_000 else 0)
                    + (4 if int(tags["context"]) == 30 else 0) + (2 if dataset == "tls_year22" else 0)
                    + (1 if "gdn" in tags["variant"] else 0) + (100 if tags.get("arm") == "with_xgboost" else 0))
    else:
        priority = ((100 if tags["budget"] <= 10_000 else 300 if tags["variant"] in FINAL_BASE else 500)
                    + (100 if tags.get("arm") == "with_xgboost" else 0) + int(tags["context"]))
    priority = final_context_priority(priority, tags["context"])
    entry = RUNS_ROOT / "queue" / f"{priority:03d}_{FINAL_SECONDARY_CLASS}_{identifier}.json"
    for old in (100, 500, 700):  # Entries written under the first numbering (Nov 19).
        (RUNS_ROOT / "queue" / f"{old + int(tags['context']):03d}_{FINAL_SECONDARY_CLASS}_{identifier}.json").unlink(missing_ok=True)
    if not entry.exists():
        write_json(entry, {"id": identifier, "device": FINAL_SECONDARY_CLASS, "priority": priority})
    return True


# User, Nov 22: "predict the optimal starting points for larger architectures and start the searches from there.
# It's ok to have a few start points if well justified." A setting no longer waits for the settings its start comes
# from: an untuned base model's rate is predicted from the trend in the tuned ones, so hybrids and causal models
# start at once, side by side with their components (their search still runs as usual around the start).
# Evidence (Nov 22, every tuned TLS/QUIC setting; steps are factors of 3):
# - Base models: the best rate fell by one step per 10x parameters in 12 of 13 size steps (TCN 0.03 -> 0.01 -> 0.0033,
#   TE 0.01 -> 0.0033 -> 0.0011, GDN 0.027 -> 0.0089), and the three 1M searches started that way ended at their start.
# - Causal TE: the TE's best in 4 of 4 settings at context 15, the same or one step higher at context 30.
# - TETCN: exactly its components' same-size bests in 6 of 6; causal TETCN in 3 of 6 and within one step otherwise.
# - GDN hybrids (causal or not): the TCN part one or two steps above the TCN's own best in 7 of 7 searches, the TE
#   part at the components' rate, the GDN part one step lower at 10K (4 of 4) and level at 100K (3 of 3).
FINAL_PREDICTED_STEPS_PER_BUDGET = -1  # Steps of the best rate per 10x parameters (base models).
FINAL_OFFSET_DATASETS = {"tls_year22", "quic22"}


def final_start_offsets(dataset, name, budget):
    """Steps (factors of 3) from the same-size components' rates to a hybrid's start, by learning-rate group."""
    # User, Nov 30: "use the pattern to inform starting points in the future." Pattern in the 51 tuned TLS/QUIC hybrid
    # settings (tuned rate of a part against its component model's own tuned rate, in steps of 3; final_experiments.md,
    # "Nov 30 ~5:30 PM PST"): the Transformer part never moved (51 of 51); the GDN part ended one step lower in 16 of 29
    # (GDNTETCN family: 10K 4 of 5, 100K 1 of 4, 1M 0 of 4; iGDNTE family: 10K 6 of 8, 100K 4 of 4, 1M 1 of 4); the TCN part
    # of the GDNTETCN family ended higher (10K +1 or +2 in 4 of 5, 100K +2 in 4 of 4, 1M +1 or +2 in 2 of 4) and TETCN's
    # stayed (19 of 22). CC25 hybrids kept their components' rates (28 of 30). Applies to settings that have not started:
    # a started setting keeps the start recorded in grid_starts.jsonl.
    if dataset in FINAL_OFFSET_DATASETS:
        variant = final_parts(name)[0]
        if variant == "gdntetcn":
            return {"gdn": -1, "tcn": 1} if budget <= 10_000 else {"tcn": 2} if budget <= 100_000 else {"tcn": 1}
        if variant == "igdnte":
            return {"gdn": -1} if budget <= 100_000 else {}
    return {}


_FINAL_DISK_RATES = {}


def _final_disk_rates(dataset):
    """Rates of the latest decision on disk for every setting of a dataset (re-read when the file grows)."""
    path = RUNS_ROOT / "studies" / f"final_{dataset}" / "decisions.jsonl"
    size = path.stat().st_size if path.exists() else 0
    cached = _FINAL_DISK_RATES.get(dataset)
    if cached is None or cached[0] != size:
        rates = {tuple(d["cell"]): d["rates"] for d in map(json.loads, open(path))} if size else {}
        _FINAL_DISK_RATES[dataset] = cached = (size, rates)
    return cached[1]


_FINAL_GRID_RECORD = {}


def _final_grid_record(dataset):
    """grid_starts.jsonl of a dataset: setting -> {part: whole steps n} (re-read when the file grows)."""
    path = RUNS_ROOT / "studies" / f"final_{dataset}" / "grid_starts.jsonl"
    size = path.stat().st_size if path.exists() else 0
    cached = _FINAL_GRID_RECORD.get(dataset)
    if cached is None or cached[0] != size:
        record = {tuple(line["cell"]): line["steps"] for line in map(json.loads, open(path))} if size else {}
        _FINAL_GRID_RECORD[dataset] = cached = (size, record)
    return cached[1]


def final_predicted_rate(dataset, base, budget, context, finished):
    """Best rate of a base model at a budget: its tuned rate when the search is finished, otherwise predicted
    (a causal TE as the TE; the others one step below the next-smaller budget's tuned or predicted rate). None when
    nothing smaller is tuned either."""
    decision = finished.get((base, budget, context))
    if decision is not None:
        return decision["rates"]["all"]
    # A driver that has just restarted rebuilds `finished` over several passes; the latest decision on disk stands in
    # until then (and for a search that was reopened), so a start never depends on how far the reload has got.
    saved = _final_disk_rates(dataset).get((base, budget, context))
    if saved is not None:
        return saved["all"]
    # Nov 22 re-grid: a part being re-tuned on the grid has a start on record, chosen from its own off-grid results
    # (slurm/final_regrid.py); that stands in for its tuned rate until the re-run is done.
    recorded = _final_grid_record(dataset).get((base, budget, context))
    if recorded is not None and "all" in recorded:
        return float(f"{FINAL_GRID_BASE * FINAL_LR_STEP ** recorded['all']:.4g}")
    if base == FINAL_CAUSAL + "transformer":
        return final_predicted_rate(dataset, "transformer", budget, context, finished)
    position = FINAL_BUDGETS.index(budget)
    if position == 0:
        return None
    before = final_predicted_rate(dataset, base, FINAL_BUDGETS[position - 1], context, finished)
    return None if before is None else float(f"{before * FINAL_LR_STEP ** FINAL_PREDICTED_STEPS_PER_BUDGET:.4g}")


def final_hybrid_start(dataset, name, budget, context, finished):
    """Start rates of a hybrid: its components' same-size rates (tuned or predicted) moved by final_start_offsets."""
    groups = final_groups(name)
    rates = [final_predicted_rate(dataset, final_base_of(name, group), budget, context, finished) for group in groups]
    if None in rates:
        return None
    offsets = final_start_offsets(dataset, name, budget)
    return {group: float(f"{rate * FINAL_LR_STEP ** offsets.get(group, 0):.4g}") for group, rate in zip(groups, rates)}


def _final_decisions(dataset):
    path = RUNS_ROOT / "studies" / f"final_{dataset}" / "decisions.jsonl"
    return {tuple(d["cell"]): d for d in map(json.loads, open(path))} if path.exists() else {}


# Dec 13 (user, Dec 13 2026: "Own 1M rate, one step down"): True makes each part of a 10M hybrid start one grid step (a third) below
# the same hybrid's tuned 1M rate for that part (final_10m_hybrid_start). False restores the Nov 20 rule for every hybrid
# (its same-size components' rates, final_hybrid_start).
FINAL_10M_HYBRID_OWN_START = True


def final_10m_hybrid_start(dataset, name, context, finished):
    """Dec 13 decision (FINAL_10M_HYBRID_OWN_START is True): each part starts one grid step (a third) below the same hybrid's
    tuned 1M rate for that part, the base models' rule ("a third of their own best rate one size down"). It replaces the Nov 20
    rule (the components' rates, final_hybrid_start) for 10M only, and only when the same hybrid, dataset and context has a 1M
    decision; None otherwise (final_start then falls back to final_hybrid_start). Every rate is 0.01 x 3^n."""
    decision = finished.get((name, 1_000_000, context)) or _final_decisions(dataset).get((name, 1_000_000, context))
    if decision is None or set(decision["rates"]) != set(final_groups(name)):
        return None
    steps = {group: round(final_grid_steps(rate)) - 1 for group, rate in decision["rates"].items()}
    return final_grid_rates(steps)


def final_start(dataset, key, finished):
    """Start rates of a cell (name, budget, context), or None while the cells it starts from are not done.
    Base models at the smallest budget: on CC25 the earlier tuned rate (lr_tune_cc25, random windows); on TLS/QUIC the
    CC25 best of the same setting (waits for it).
    User, Nov 20 (2:30 AM PST), for settings not yet started: "Base models: Start with 1/3 of the best learning rate
    of the same model 1 size smaller. cTE: Start with the best TE LR of the same size model. Hybrid models: Start
    with the learning rates of the same-size components" (a causal hybrid's Transformer part: the cTE's best).
    User, Nov 22: predicted starts. Where a rate above comes from a setting that is not tuned yet, its predicted rate
    is used (final_predicted_rate) so nothing waits, and TLS/QUIC GDN hybrids start at their components' rates moved
    by final_start_offsets. Only the smallest budget still waits (for CC25's setting).
    A setting that has already started keeps its recorded start (grid_starts.jsonl, _final_started_starts)."""
    name, budget, context = key
    position = FINAL_BUDGETS.index(budget)
    if name == FINAL_CAUSAL + "transformer" and position > 0:
        rate = final_predicted_rate(dataset, "transformer", budget, context, finished)
        return None if rate is None else {"all": rate}
    if name == FINAL_CAUSAL + "transformer":
        twin = finished.get(("transformer", budget, context))
        return twin["rates"] if twin else None
    if name not in FINAL_BASE and budget == 10_000_000 and FINAL_10M_HYBRID_OWN_START:  # Dec 13: on (see there).
        own = final_10m_hybrid_start(dataset, name, context, finished)
        if own is not None:
            return own
    if name not in FINAL_BASE:
        return final_hybrid_start(dataset, name, budget, context, finished)
    if position > 0:
        before = final_predicted_rate(dataset, name, FINAL_BUDGETS[position - 1], context, finished)
        return None if before is None else {"all": float(f"{before / FINAL_LR_STEP:.4g}")}
    if dataset != "cc25":  # Waits for the CC25 setting (the three drivers may run side by side).
        decision = _final_decisions("cc25").get(key)
        return decision["rates"] if decision else None
    tuned = {tuple(d["cell"]): d["rates"] for d in map(json.loads, open(RUNS_ROOT / "studies" / "lr_tune_cc25" / "decisions.jsonl"))}
    return tuned[(name, FINAL_DESIGN, context)]


def _final_started_starts(study):
    """Start rates of the settings already in the study's trial list: the rates of their zero-step point."""
    starts = {}
    path = study.directory / "trials.jsonl"
    for row in read_jsonl(path):
        tags = row["tags"]
        key = (tags["variant"], tags["budget"], tags["context"])
        if key in starts or tags.get("stage") not in ("final", FINAL_STEM_STAGE) or tags.get("arm") != "network" or any(tags.get("lr_exponents") or [1]):
            continue
        starts[key] = read_json(trial_dir(row["id"]) / "spec.json")["train"]["learning_rates"]
    return starts


def _final_existing_points(study):
    """Learning-rate points already in the study's trial list: setting -> {steps: [trial ids]} (network arm only)."""
    found, seen = {}, set()
    path = study.directory / "trials.jsonl"
    for row in read_jsonl(path):
        tags = row["tags"]
        if row["id"] in seen or tags.get("stage") not in ("final", FINAL_STEM_STAGE) or tags.get("arm") != "network":
            continue
        seen.add(row["id"])
        found.setdefault((tags["variant"], tags["budget"], tags["context"]), {}).setdefault(tuple(tags["lr_exponents"]), []).append(row["id"])
    return found


# Nov 22, 6 PM PST (user: "As we move into larger fits ... use your judgement ... finish all fits as soon as possible;
# factor in how many rounds are expected"). GDN hybrids (three parts) at 100K and up search one part at a time: the
# centre's six one-part neighbours, moving the centre as before, and done once all six around the centre are run and
# none beats it by more than 1 SD. The 20 diagonal neighbours (2-3 parts changed together) are not run. Evidence, the 12
# GDN hybrid searches tuned so far (10K/100K): the best of the first round was within 0.4 SD (median; at most 1.1 SD)
# of the full search's best, a validation gap of 0.0004-0.0113, while the diagonal rounds cost 20 points x 15 fits each.
FINAL_AXIS_ONLY_MIN_BUDGET = 100_000


def final_axis_only(name, budget):
    """GDN hybrids at 100K and up skip the diagonal neighbours (see FINAL_AXIS_ONLY_MIN_BUDGET)."""
    return ("gdntetcn" in name or "igdnte" in name) and budget >= FINAL_AXIS_ONLY_MIN_BUDGET


def final_hybrid_step(scores, spreads, axis_only=False):
    """Next move of a hybrid's search (user, Nov 18: if a point is within 1 SD, leave the tuning for later).
    With axis_only (GDN hybrids at 100K and up, Nov 22), done once the centre's one-part neighbours are all run.
    scores and spreads are the mean and the standard deviation of validation F1 over a point's 15 fits.
    Returns ("done", best, centre) or ("want", points to run).
    - Done when some point has all its neighbours run (3^k - 1, the diagonal ones included) and the best point
      found anywhere is not more than 1 SD (of the best point's fits) above it. The best point is still what is
      reported and used; the finer search around it is what is left for later.
    - Otherwise the search centre is found from the start point by moving, while it can, to the best point that
      beats the centre by more than that point's own SD; the centre's one-part neighbours are run first, then
      its diagonal ones."""
    best = max(scores, key=scores.get)
    explored = [c for c in scores if all(n in scores for n in _grid_neighbours(c)) and scores[best] - scores[c] <= spreads[best]]
    if explored:
        return "done", best, max(explored, key=scores.get)
    centre = (0,) * len(best)
    while True:
        better = [p for p in scores if scores[p] - scores[centre] > spreads[p]]
        if not better:
            break
        centre = max(better, key=scores.get)
    wanted = _axis_neighbours(centre)
    if all(w in scores for w in wanted):
        if axis_only:
            return "done", best, centre
        wanted = _grid_neighbours(centre)
    return "want", [w for w in wanted if w not in scores]


FINAL_CYCLE_ORDER = ("gdn", "tcn", "encoder")  # The parts that moved most often first (see final_start_offsets).


def final_cycle_order(name):
    """Positions of a hybrid's parts in its exponent tuples (sorted group names), in the order the search takes them."""
    groups = sorted(final_groups(name))
    return [groups.index(g) for g in FINAL_CYCLE_ORDER if g in groups] + [i for i, g in enumerate(groups) if g not in FINAL_CYCLE_ORDER]


def final_cycle_step(scores, order):
    """Next move of a hybrid's search, one part at a time (user, Nov 30: "Rather than looking for diagonal points for
    hybrids, lets vary LR component by component. Keep cycling through the components until we have one point on each side.")
    scores: mean validation F1 of every finished point; order: the parts' positions in the order they are taken.
    From the start point the search takes one part: it runs the points one step below and above the current point on that
    part's axis and moves to the better of them while one is better, so it ends with a worse point on each side. Then the
    next part, and so on round the parts, until a whole round moves nothing. If some point tried earlier (an old diagonal
    point, say) scores higher than where the search stands then, the search goes on from that point.
    Returns ("done", best) or ("want", [points to run])."""
    zero = (0,) * len(order)
    centre = zero if zero in scores else max(scores, key=scores.get)
    quiet, turn = 0, 0
    while True:
        axis = order[turn % len(order)]
        sides = [centre[:axis] + (centre[axis] + step,) + centre[axis + 1:] for step in (-1, 1)]
        missing = [point for point in sides if point not in scores]
        if missing:
            return "want", missing
        better = max(sides, key=scores.get)
        if scores[better] > scores[centre]:
            centre, quiet = better, 0  # Same part again, from the better point.
            continue
        quiet, turn = quiet + 1, turn + 1
        if quiet >= len(order):
            top = max(scores, key=scores.get)
            if scores[top] > scores[centre]:
                centre, quiet = top, 0
                continue
            return "done", centre


def final_cycle_need(scores, order):
    """The points a one-part-at-a-time search is waiting for or about to run, given its finished points."""
    zero = (0,) * len(order)
    if zero not in scores:
        return {zero, *(zero[:i] + (step,) + zero[i + 1:] for i in order[:1] for step in (-1, 1))}
    move = final_cycle_step(scores, order)
    return set(move[1]) if move[0] == "want" else set()


# Dec 18 (user, Dec 18 2026): at 10M a learning-rate point is stopped after 5 fits when those fits are clearly worse. The probe
# is the seed-42 fit of each split (FINAL_SPLITS), whatever order they finish in. A point is stopped when its probe mean is
# below the lowest "limit" of the complete points of its setting, the limit being a complete point's mean less 5 SD of its 15
# fits (the SD point_outcome returns). A stopped point scores its probe mean from then on, is never the best, and its queued
# fits are moved to FINAL_STOP_FOLDER (never deleted). Budgets other than those in FINAL_STOP_BUDGETS are unchanged.
FINAL_STOP_BUDGETS = {10_000_000}
FINAL_STOP_SEED = 42
FINAL_STOP_FITS = 5
FINAL_STOP_SDS = 5
FINAL_STOP_RULE = "stop_5sd_seed42"
FINAL_STOP_FOLDER = "queue_stopped_5sd_20261218"
_FINAL_FIT_CACHE = {}  # identifier -> (result.json st_mtime_ns, (status, val F1)) of a finished, readable fit. Never cached without a result.
_FINAL_RUN_CACHE = {}  # identifier -> (split, seed) from the spec's tags. A spec is written once, so it is cached once read.


def _final_fit_run(identifier):
    """(split, seed) of a fit from its spec's tags; None while its spec cannot be read."""
    if identifier not in _FINAL_RUN_CACHE:
        try:
            tags = read_json(trial_dir(identifier) / "spec.json")["tags"]
            _FINAL_RUN_CACHE[identifier] = (tags["split"], tags["seed"])
        except (OSError, ValueError, KeyError):
            return None
    return _FINAL_RUN_CACHE[identifier]


def _fit_brief(identifier):
    """(status, val F1) of a fit whose result.json is finished and readable; None otherwise. The F1 is the one _val_f1 gives:
    None unless the status is ok. Cached on the result file's st_mtime_ns, so a rewritten result (a rescore, or an oom fit
    requeued) is read again."""
    try:
        mtime = (trial_dir(identifier) / "result.json").stat().st_mtime_ns
    except OSError:
        return None
    cached = _FINAL_FIT_CACHE.get(identifier)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        record = trial_result(identifier)
    except (OSError, ValueError):
        return None
    if record is None:
        return None
    metrics = (((record.get("result") or {}).get("evaluations") or {}).get("val") or {}).get("metrics") or {}
    status = record.get("status")
    brief = (status, metrics.get("capture_balanced_macro_f1") if status == "ok" else None)
    _FINAL_FIT_CACHE[identifier] = (mtime, brief)
    return brief


def _fresh_claim(identifier):
    try:
        return time.time() - (RUNS_ROOT / "claims" / identifier).stat().st_mtime < STALE_CLAIM_SECONDS
    except FileNotFoundError:
        return False


def _final_fit_open(identifier):
    """A fit neither finished nor freshly claimed (a fit that nothing is doing and that would have to be run)."""
    return not (trial_dir(identifier) / "result.json").exists() and not _fresh_claim(identifier)


def _final_fit_claimed(identifier):
    """A fit not finished but freshly claimed by a worker: its queue entry stays until the worker finishes it."""
    return not (trial_dir(identifier) / "result.json").exists() and _fresh_claim(identifier)


def _final_spec_id(spec):
    """The trial id enqueue gives a spec (computed, nothing is written): how a fit is named without being queued."""
    return trial_id({**spec, "pipeline_version": PIPELINE_VERSION})


def _final_listed_rates(ids):
    """train.learning_rates of the first listed fit whose spec can be read (the rates the point was queued with); None if none."""
    for identifier in ids:
        try:
            return read_json(trial_dir(identifier) / "spec.json")["train"]["learning_rates"]
        except (OSError, ValueError, KeyError):
            continue
    return None


def final_stop_probe(fits):
    """The probe of a learning-rate point. fits: (split, seed, identifier) for each of the point's fits. Returns
    [(identifier, value)] for the seed-42 fit of each split in FINAL_SPLITS, in split order, where a failed fit's value is -1 (as
    point_outcome counts it). Returns None while one of those five is missing, unfinished, or did not run (status oom). The
    choice does not depend on finish order, so the same point gives the same probe at every restart."""
    by_split = {}
    for split, seed, identifier in fits:
        if seed == FINAL_STOP_SEED:
            by_split.setdefault(split, []).append(identifier)
    probe = []
    for split in FINAL_SPLITS:
        candidates = sorted(by_split.get(split, []))
        brief = _fit_brief(candidates[0]) if candidates else None
        if brief is None or brief[0] in NOT_RUN_STATUSES:
            return None
        probe.append((candidates[0], -1.0 if brief[1] is None else brief[1]))
    return probe


def final_stop_threshold(scores, spreads, stopped):
    """The limit a probe must fall below: the lowest of score - 5 x SD over the complete points that are not stopped (scores
    holds only complete points and stopped ones). Returns (limit, that point's exponents), or (None, None) if there is none."""
    bounds = [(scores[e] - FINAL_STOP_SDS * spreads[e], e) for e in scores if e not in stopped]
    if not bounds:
        return None, None
    limit, reference = min(bounds)
    return limit, reference


def final_stop_verdict(values, threshold):
    """(stop, probe mean, probe SD). Stops only when the mean is strictly below the limit; no limit (no complete point), no stop."""
    mean = sum(values) / len(values)
    return threshold is not None and mean < threshold, mean, statistics.pstdev(values)


def _final_stopped_points(study):
    """Points stopped after their probe, from studies/<study>/stopped_points.jsonl: {(cell, exponents): record}. Read at every
    start, so a driver restart scores each stopped point as it did when it was stopped. study: anything with a .directory."""
    return {(tuple(r["cell"]), tuple(r["exponents"])): r for r in read_jsonl(study.directory / "stopped_points.jsonl")}


def _final_move_aside(identifiers):
    """The move of final_stop_set_aside. Raises filelock.Timeout when the queue lock is busy for 5 minutes."""
    from filelock import FileLock
    (RUNS_ROOT / "coord").mkdir(parents=True, exist_ok=True)
    moved = []
    with FileLock(str(RUNS_ROOT / "coord" / "queue.lock"), timeout=300):
        queue = RUNS_ROOT / "queue"
        if not queue.exists():
            return moved
        # Dec 13 (coord): a fit that runs on another cluster (class remote, or a coord journal of its own) is never moved here.
        # A journal of any state keeps the fit where it is, which is the safe side: the fit then runs as it did before.
        journaled = {p.stem for p in (RUNS_ROOT / "coord" / "journal").glob("*.json")} if (RUNS_ROOT / "coord" / "journal").exists() else set()
        wanted = {i for i in identifiers if _final_fit_open(i) and i not in journaled}
        for entry in sorted(queue.iterdir()):
            if entry.name.rsplit(".", 1)[0].split("_")[-1] not in wanted or entry.name.split("_", 2)[1:2] == ["remote"]:
                continue
            (RUNS_ROOT / FINAL_STOP_FOLDER).mkdir(parents=True, exist_ok=True)
            try:
                os.rename(entry, RUNS_ROOT / FINAL_STOP_FOLDER / entry.name)
            except FileNotFoundError:
                continue  # A worker took the entry a moment ago.
            moved.append(entry.name)
    return moved


def final_stop_set_aside(identifiers, log=print):
    """Moves the queue entries of these fits to FINAL_STOP_FOLDER (never deleted) when a fit has no result and no fresh claim.
    Runs under the queue lock that slurm/finish_first.py and the coord broker share. Idempotent. Returns the names moved; a busy
    queue lock (5 minutes) is logged and returns [] (the caller then does not treat the point as settled, see _final_settle)."""
    from filelock import Timeout
    try:
        return _final_move_aside(identifiers)
    except Timeout:
        log(f"queue lock busy for 5 minutes: {len(identifiers)} fits of a stopped point not moved aside; the next pass tries again")
        return []


def _final_settle(log, identifiers):
    """(moved, settled) for a stopped point's fits. Settled (done for this driver process) only when the queue lock was free and
    no fit of the point is still claimed by a worker: a claimed fit keeps its entry until its worker finishes it, so a later pass
    moves it if the claim goes stale (a dead job)."""
    from filelock import Timeout
    try:
        moved = _final_move_aside(identifiers)
    except Timeout:
        log("queue lock busy for 5 minutes: fits of a stopped point not moved aside; the next pass tries again")
        return [], False
    return moved, not any(_final_fit_claimed(i) for i in identifiers)


def final_stop_pass(study, key, start, points, scores, spreads, stopped, set_aside_done):
    """Dec 18 (user): stops the 10M points of one setting that the probe rule names (see the block comment above
    FINAL_STOP_BUDGETS). Judged after the pruning in final_study, so only points the search still holds are looked at. Each stop
    is written to stopped_points.jsonl before anything is moved aside. Updates scores, spreads, stopped and set_aside_done in
    place. points: exponents -> trial ids of the setting; start: the setting's start rates."""
    limit, reference = final_stop_threshold(scores, spreads, {e for e in points if (key, e) in stopped})
    if limit is None:
        return  # No complete point yet: nothing to compare with.
    for exponents, identifiers in list(points.items()):
        if exponents in scores or (key, exponents) in stopped or not any(_final_fit_open(i) for i in identifiers):
            continue  # Complete, already stopped, or every fit is finished or running (then let it complete).
        probe = final_stop_probe([(*(_final_fit_run(i) or (None, None)), i) for i in identifiers])
        if probe is None:
            continue  # The probe is not complete yet (or a probe fit did not run): no decision.
        stop, mean, sd = final_stop_verdict([value for _, value in probe], limit)
        if not stop:
            continue
        rates = final_rates(start, exponents)
        record = {"cell": list(key), "exponents": list(exponents), "rates": rates, "rule": FINAL_STOP_RULE,
                  "probe_ids": [i for i, _ in probe], "probe_mean": mean, "probe_sd": sd, "limit": limit,
                  "reference": list(reference), "reference_mean": scores[reference], "reference_sd": spreads[reference],
                  "finished_at_stop": sum(1 for i in identifiers if (trial_dir(i) / "result.json").exists()),
                  "time_utc": utc_now()}
        append_jsonl(study.directory / "stopped_points.jsonl", record)  # The record first: replays read it.
        stopped[(key, exponents)] = record
        moved, settled = _final_settle(study.log, identifiers)
        if settled:
            set_aside_done.add((key, exponents))  # Else the next pass in final_study moves the entries left (a claim).
        study.log(f"{key} point {rates} STOPPED after {FINAL_STOP_FITS} fits: probe mean {mean:.4f} (SD {sd:.4f}) is below "
                  f"the limit {limit:.4f} (reference {list(reference)}: {scores[reference]:.4f} +- {spreads[reference]:.4f}, "
                  f"limit = mean - {FINAL_STOP_SDS} SD); {len(moved)} queued fits set aside in {FINAL_STOP_FOLDER}")
        scores[exponents], spreads[exponents] = mean, sd


def final_study(dataset):
    study = Study(f"final_{dataset}", priority=100)
    for context in FINAL_CONTEXTS:  # Fails here, before anything is queued, if a split or scaler is missing.
        for split in FINAL_SPLITS:
            SplitData(dataset, context, FINAL_DESIGN, split, anchored=dataset in ANCHORED_DATASETS)
    cells = [(name, budget, context) for name in FINAL_MODELS for budget in FINAL_BUDGETS for context in FINAL_CONTEXTS]
    cells += [(FINAL_STEM, budget, context) for d, budget, context in sorted(FINAL_STEM_SETTINGS) if d == dataset]
    started = _final_started_starts(study)
    existing = _final_existing_points(study)
    stopped = _final_stopped_points(study)  # Dec 18: points stopped after their probe (see final_stop_probe).
    set_aside_done = set()  # Stopped points whose queue entries this driver has already moved aside (idempotent).
    grid, off_grid = _final_grid_starts(study), set()
    extra_points = {}
    if (study.directory / "extra_points.jsonl").exists():
        for line in map(json.loads, open(study.directory / "extra_points.jsonl")):
            extra_points.setdefault(tuple(line["cell"]), []).append(tuple(line["exponents"]))
    starts, points, finished, extras = {}, {key: {} for key in cells}, {}, {}
    unrun_logged = set()  # Dec 3: (setting, point) already named in this driver's log.
    legacy = set()  # Settings whose latest decision came before the 1 SD plateau rule: they keep their rules.
    # Nov 30: hybrids decided before the one-part-at-a-time rule keep the rule that decided them (the search is replayed
    # from the fits on disk at every start, so a new rule would reopen them: 36 of 83 were, for ~25 minutes on Nov 30).
    before_cycle = set()
    decided = set()  # Every setting with a decision on file (the short-point requeue below leaves them alone).
    if (study.directory / "decisions.jsonl").exists():
        for line in map(json.loads, open(study.directory / "decisions.jsonl")):
            decided.add(tuple(line["cell"]))
            if line.get("rule") == "one_part_cycle":
                continue  # Says nothing about the older rules (and ~40 such lines were written for older decisions on Nov 30).
            # "limited_grid": a one-round rule for CC25's causal settings (Nov 20, replaced the same morning); two old decisions carry it.
            (legacy.discard if line.get("rule") in (FINAL_PLATEAU_RULE, "limited_grid") else legacy.add)(tuple(line["cell"]))
            before_cycle.add(tuple(line["cell"]))
    last = 0
    while True:
        active = None
        for key in cells:
            name, budget, context = key
            base = name in FINAL_BASE
            if key in finished or final_paused(key, dataset) or (final_parts(name)[2] and dataset not in FINAL_CAUSAL_DATASETS):
                continue
            if key not in starts:
                if key in grid:       # Given a start by the re-grid, or started since: whole steps of 0.01 x 3^n.
                    start = final_grid_rates(grid[key])
                elif key in started:  # Begun before the re-grid and on the grid already: keeps the start it had.
                    start = started[key]
                else:
                    start = final_start(dataset, key, finished)
                    if start is None:
                        continue
                    grid[key] = {group: round(final_grid_steps(rate)) for group, rate in start.items()}  # Snapped to the grid.
                    append_jsonl(study.directory / "grid_starts.jsonl", {"cell": list(key), "steps": grid[key], "source": "rule", "rule_rates": start})
                    start = final_grid_rates(grid[key])
                if not all(final_on_grid(rate) for rate in start.values()):
                    if key not in off_grid:
                        study.log(f"{key} NOT STARTED: its start {start} is off the 0.01 x 3^n grid (see slurm/final_regrid.py)")
                        off_grid.add(key)
                    continue
                starts[key] = start
                study.log(f"{key} starts at {final_rates(start, (0,) * len(start))}")
                if not base and key in started:
                    # Hybrids pick up every point they already have, not only those on the new rule's path.
                    points[key] = {exponents: list(ids) for exponents, ids in existing.get(key, {}).items()}
                    for exponents, ids in list(points[key].items()):
                        if len(ids) < len(FINAL_RUNS) and key not in decided and key not in before_cycle and (key, exponents) not in stopped:
                            # Dec 18: a driver killed while queueing a point leaves fewer than its 15 fits listed, and the point
                            # would be scored on that short list. Its missing fits are queued again as final_queue queues them
                            # (the same ids), and the point is listed in FINAL_RUNS order. Only for a setting with no decision on
                            # file: a decided setting keeps the list it has.
                            study.log(f"{key} point {final_rates(starts[key], exponents)} HAS {len(ids)} OF {len(FINAL_RUNS)} FITS LISTED: queueing the missing fits again")
                            have = {_final_fit_run(i): i for i in ids}
                            rates = _final_listed_rates(ids)  # The rates the listed fits were queued with (their spec.json).
                            expected = final_rates(starts[key], exponents)
                            assert rates is None or rates == expected, (key, exponents, rates, expected)
                            rates = rates or expected
                            points[key][exponents] = [have.get(run) or final_queue(study, dataset, final_spec(
                                dataset, name, budget, context, rates, run, "network", exponents), (500, 899))
                                                      for run in FINAL_RUNS]
            scores, spreads = {}, {}
            for exponents, identifiers in points[key].items():
                record = stopped.get((key, exponents))
                if record is not None:
                    # Dec 18: a stopped point scores its probe mean and SD, even if its other fits finish later. Its queued fits
                    # are moved aside once per driver run (idempotent).
                    scores[exponents], spreads[exponents] = record["probe_mean"], record["probe_sd"]
                    if (key, exponents) not in set_aside_done:
                        moved, settled = _final_settle(study.log, identifiers)
                        if settled:
                            set_aside_done.add((key, exponents))
                        if moved:
                            study.log(f"{key} stopped point {record['rates']}: {len(moved)} queued fits moved to {FINAL_STOP_FOLDER}")
                    continue
                if all((trial_dir(i) / "result.json").exists() for i in identifiers):
                    # Dec 3: a 10M fit with status oom did not run: its point is not scored (see point_outcome).
                    unrun, score, spread = point_outcome(identifiers, budget)
                    if unrun:
                        report_unrun(unrun_logged, study.log, key, exponents, final_rates(starts[key], exponents), unrun)
                        continue
                    scores[exponents] = score
                    spreads[exponents] = spread
            zero = (0,) * len(starts[key])
            top = None
            if key in before_cycle and not base:
                # Decided already, so every point its rule needed is finished. Unfinished points are leftovers (352 fits were
                # queued for 24 such settings under the new rule on Nov 30 and taken out again: queue_reopened_20261130).
                for exponents in [e for e in points[key] if e not in scores]:
                    del points[key][exponents]
            if not base and key not in before_cycle and points[key]:
                # User, Nov 30 ("rather than looking for diagonal points"): unfinished points the one-part rule does not need
                # (diagonal points queued under the older rule) do not hold the search up; slurm/drop_diagonal_points.py takes
                # their queued fits out. A point that finishes anyway counts like any other.
                need = final_cycle_need(scores, final_cycle_order(name))
                for exponents in [e for e in points[key] if e not in scores and e not in need]:
                    del points[key][exponents]
            if points[key] and (FINAL_PLATEAU_BASE or not base) and ((dataset in FINAL_PLATEAU_DATASETS and key not in legacy)
                                                                     or key in FINAL_PLATEAU_CELLS.get(dataset, ())):
                if active is None:
                    active = _final_active_ids()
                for exponents in [e for e, ids in points[key].items() if e not in scores and not any(i in active for i in ids)]:
                    del points[key][exponents]  # Left unfinished by a plateau stop; queued again if wanted.
                if scores and len(scores) == len(points[key]):
                    top = final_plateau(scores, spreads)
            if budget in FINAL_STOP_BUDGETS:
                final_stop_pass(study, key, starts[key], points[key], scores, spreads, stopped, set_aside_done)
            if top is None and not points[key]:
                # extra_points.jsonl (user, Nov 16): points added by slurm/final_review_stops.py to searches whose
                # stop may have been noise; they join the search like any other point.
                # Nov 30: a hybrid's first round is the start and its two neighbours on the first part's axis (before: on every axis).
                first = _axis_neighbours(zero) if base or key in before_cycle else [zero[:i] + (step,) + zero[i + 1:] for i in final_cycle_order(name)[:1] for step in (-1, 1)]
                wanted = [zero] + first + [e for e in extra_points.get(key, []) if len(e) == len(zero)]
            elif top is None and len(scores) < len(points[key]):
                continue  # Expand only from complete rounds.
            else:
                best = max(scores, key=scores.get)
                wanted = [] if top is not None else _axis_neighbours(best)
                centre, cycled = None, False
                if top is None and not base and key in before_cycle:
                    move = final_hybrid_step(scores, spreads, axis_only=final_axis_only(name, budget))
                    if move[0] == "done":
                        best, centre, wanted = move[1], move[2], []
                    else:
                        wanted = move[1]
                elif top is None and not base:
                    # User, Nov 30: one part at a time, round the parts, until every part has a worse point on each side
                    # (final_cycle_step). Replaces final_hybrid_step (1 SD rule, diagonal neighbours, axis-only from 100K).
                    move, cycled = final_cycle_step(scores, final_cycle_order(name)), True
                    if move[0] == "done":
                        best, wanted = move[1], []
                    else:
                        wanted = move[1]
                component = final_component_point(dataset, key, starts[key], finished) if all(w in scores for w in wanted) else None
                if component == "wait":
                    continue  # A base model of the same size is not tuned yet.
                if component is not None and component not in scores:
                    if component in points[key]:
                        continue  # The component point is still running.
                    wanted = [component]
                elif all(w in scores for w in wanted):
                    search_best = best
                    if component is not None and scores[best] - scores[component] <= FINAL_COMPONENT_SDS * spreads[best]:
                        best = component
                    rates = final_rates(starts[key], best)
                    finished[key] = {"best": list(best), "rates": rates, "start": starts[key], "val_f1": scores[best], "points": len(scores)}
                    note = ""
                    if top is not None:
                        finished[key].update(rule=FINAL_PLATEAU_RULE)
                        note += f" (1 SD plateau: every tried neighbour within {spreads[search_best]:.4f})"
                    if component is not None:
                        finished[key].update(component=list(component), search_best=list(search_best), search_val_f1=scores[search_best],
                                             component_gap_sd=(scores[search_best] - scores[component]) / spreads[search_best] if spreads[search_best] else 0.0)
                        note += (f" (component point {component}: {finished[key]['component_gap_sd']:.2f} SD below the search's best "
                                 f"{search_best}; " + ("chosen" if best == component else "not chosen") + ")")
                    if cycled and top is None:
                        finished[key].update(rule="one_part_cycle")
                        note += " (one part at a time: a worse point one step either side of the best on every part's axis)"
                    if centre is not None:
                        deferred = not all(n in scores for n in _grid_neighbours(search_best))
                        # Searches that also finished under the full rule keep its label.
                        axis = final_axis_only(name, budget) and not all(n in scores for n in _grid_neighbours(centre))
                        finished[key].update(centre=list(centre), rule="axis_1sd" if axis else "within_1sd", deferred=deferred)
                        if axis:
                            note += f" (one part at a time: no one-part neighbour of centre {centre} beats it by more than 1 SD)"
                        else:
                            note += f" (explored centre {centre}; finer search around the best left for later)" if deferred else ""
                    stopped_used = sorted(list(e) for e in scores if (key, e) in stopped)
                    if stopped_used:
                        # Dec 18: a decision that scored a stopped point says so (its 5-fit probe mean stands for the point).
                        finished[key].update(stopped_points=stopped_used)
                        note += f" (stopped after {FINAL_STOP_FITS} fits: {stopped_used})"
                    study.log(f"{key} done after {len(scores)} points: rates {rates} val F1 {scores[best]:.4f}{note}")
                    append_jsonl(study.directory / "decisions.jsonl", {"cell": list(key), **json_plain(finished[key])})
                    followups = []
                    if "with_xgboost" in dict(final_arms(dataset, budget)):
                        followups += [final_queue(study, dataset, final_spec(dataset, name, budget, context, rates, run, "with_xgboost", best),
                                                  (400, 499) if base else (900, 999)) for run in FINAL_RUNS]
                    if dataset == "cc25" and base and budget >= 1_000_000 and context == 30:
                        # Horizon check: the best point once more at twice the training length (reported, not acted on).
                        followups.append(final_queue(study, dataset, final_spec(dataset, name, budget, context, rates, (0, 42), "network", best,
                                                                                length=2, stage="final_horizon"), (400, 499)))
                    extras[key] = followups
                    continue
            for exponents in wanted:
                if exponents not in points[key] and (key, exponents) in stopped:
                    # Dec 18: a recorded stop is never queued again (its score is the record's). Its fits are named, not queued,
                    # so that the entries they have left are set aside (the enqueue id is the trial id of the spec).
                    points[key][exponents] = [_final_spec_id(final_spec(dataset, name, budget, context, final_rates(starts[key], exponents),
                                                                        run, "network", exponents)) for run in FINAL_RUNS]
                elif exponents not in points[key]:
                    points[key][exponents] = [final_queue(study, dataset, final_spec(dataset, name, budget, context,
                                                                                    final_rates(starts[key], exponents), run, "network", exponents),
                                                          (100, 399) if base else (500, 899)) for run in FINAL_RUNS]
        pending = sum(1 for ids in extras.values() for i in ids if not (trial_dir(i) / "result.json").exists())
        if len(finished) == len(cells) and not pending:
            break
        if time.time() - last > 1800:
            paused = sum(1 for key in cells if final_paused(key, dataset) or (final_parts(key[0])[2] and dataset not in FINAL_CAUSAL_DATASETS))
            study.log(f"{len(finished)} of {len(cells) - paused} active settings tuned ({paused} paused); {sum(len(p) for p in points.values())} learning-rate points "
                      f"queued or run; {pending} with-XGBoost / horizon fits pending")
            last = time.time()
        time.sleep(60)
    study.milestone("sweep complete", {"cells": len(cells)})  # The name slurm/final_keeper.sh waits for.
