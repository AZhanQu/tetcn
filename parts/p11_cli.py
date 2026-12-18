

# --------------------------------------------------------------------------- summaries

def fits_table(study_name):
    """One row per (trial, tags) of a study: settings, validation and test metrics."""
    rows = []
    for item in read_jsonl(RUNS_ROOT / "studies" / study_name / "trials.jsonl"):
        record = trial_result(item["id"])
        row = {"trial": item["id"], **{f"tag_{k}": (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in item["tags"].items()}}
        if record is None:
            rows.append({**row, "status": "pending"})
            continue
        spec = record["spec"]
        row.update(status=record["status"], kind=spec["kind"], seed=spec.get("seed"), wall_seconds=record.get("wall_seconds"),
                   host=record["environment"]["host"], device=record.get("device"))
        if spec["kind"] == "fit":
            row.update({f"data_{k}": v for k, v in spec["data"].items()})
            row.update({f"model_{k}": v for k, v in spec["model"].items() if k != "tcn_dilations"})
            row.update({f"lr_{k}": v for k, v in spec["train"]["learning_rates"].items()}, schedule=spec["train"]["schedule"])
        result = record.get("result") or {}
        row.update(best_epoch=result.get("best_epoch"), epochs_run=result.get("epochs_run"), fit_seconds=result.get("fit_seconds"),
                   parameters=result.get("parameter_count"))
        for name, evaluation in (result.get("evaluations") or {}).items():
            if not isinstance(evaluation, dict) or "metrics" not in evaluation:
                continue
            for key, value in evaluation["metrics"].items():
                row[f"{name}_{key}"] = value
            for key in ["balanced_recall", "balanced_false_positive_rate", "balanced_roc_auc",
                        "benign_unseen_dependency_false_positive_rate"]:
                if "detection" in evaluation:
                    row[f"{name}_detection_{key}"] = evaluation["detection"].get(key)
            if "Kaiji" in evaluation.get("per_class", {}):
                row[f"{name}_kaiji_recall"] = evaluation["per_class"]["Kaiji"]["recall"]
        rows.append(row)
    return pd.DataFrame(rows)


def mean_sd(values):
    values = pd.Series(values).dropna().astype(float)
    return f"{values.mean():.3f} ± {values.std():.3f}" if len(values) > 1 else (f"{values.mean():.3f}" if len(values) else "")


def summarize_reproduction(out):
    frame = fits_table("repro_cc25")
    frame.to_csv(out / "repro_cc25_fits.csv", index=False)
    rows = []
    singles = frame[frame.get("tag_stage").eq("singles")] if "tag_stage" in frame else frame.iloc[0:0]
    for (design, variant), group in singles.groupby(["tag_design", "tag_variant"]):
        per_split = group.groupby("tag_split")[["test_capture_balanced_macro_f1", "test_capture_balanced_macro_f1_without_kaiji"]].mean()
        spread = per_split if len(per_split) > 1 else group[per_split.columns]
        rows.append({"design": design, "model": variant, "parameters": group["parameters"].iloc[0], "fits": len(group),
                     "val": round(group["val_capture_balanced_macro_f1"].mean(), 4),
                     "test": mean_sd(spread["test_capture_balanced_macro_f1"]),
                     "test without Kaiji": mean_sd(spread["test_capture_balanced_macro_f1_without_kaiji"]),
                     "Kaiji recall": round(group["test_kaiji_recall"].mean(), 2),
                     "benign FPR": round(group["test_detection_balanced_false_positive_rate"].mean(), 4)})
    for stage, prefix in [("stack", "stack_"), ("stack", "softvote_"), ("logistic", "")]:
        group = frame[frame.get("tag_stage").eq(stage)] if "tag_stage" in frame else frame.iloc[0:0]
        for design, sub in group.groupby("tag_design"):
            rows.append({"design": design, "model": f"tetcn_{prefix.rstrip('_') or 'logistic'}" if prefix else "logistic_baseline",
                         "fits": len(sub), "val": round(sub[f"{prefix}val_capture_balanced_macro_f1"].mean(), 4),
                         "test": mean_sd(sub[f"{prefix}test_capture_balanced_macro_f1"]),
                         "test without Kaiji": mean_sd(sub[f"{prefix}test_capture_balanced_macro_f1_without_kaiji"]),
                         "Kaiji recall": round(sub[f"{prefix}test_kaiji_recall"].mean(), 2)})
    pd.DataFrame(rows).to_csv(out / "repro_cc25_summary.csv", index=False)
    for name in ["lr_phase1", "lr_phase2"]:
        path = RUNS_ROOT / "studies" / "repro_cc25" / f"{name}.json"
        if path.exists():
            write_json(out / f"repro_cc25_{name}.json", read_json(path))


def summarize_all(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    studies = sorted(p.name for p in (RUNS_ROOT / "studies").iterdir() if p.is_dir()) if (RUNS_ROOT / "studies").exists() else []
    if "repro_cc25" in studies:
        summarize_reproduction(out)
    for name in studies:
        if name == "repro_cc25":
            continue
        fits_table(name).to_csv(out / f"{name}_fits.csv", index=False)
        directory = RUNS_ROOT / "studies" / name
        for path in directory.glob("*.json"):
            write_json(out / f"{name}_{path.name}", read_json(path))
        if (directory / "points.jsonl").exists():
            # A restarted driver replays its search and records each point again: keep the latest row per cell.
            rows = {tuple(row["cell"]): row for row in read_jsonl(directory / "points.jsonl")}
            points = pd.json_normalize(list(rows.values()))
            points.to_csv(out / f"{name}_points.csv", index=False)
    if (RUNS_ROOT / "milestones.jsonl").exists():
        pd.DataFrame(read_jsonl(RUNS_ROOT / "milestones.jsonl")).to_csv(out / "milestones.csv", index=False)
    print("Summaries written to", out)


def queue_status():
    queue = RUNS_ROOT / "queue"
    entries = [p.name for p in os.scandir(queue)] if queue.exists() else []
    counts = pd.Series([name.split("_")[0] + "_" + name.split("_")[1] for name in entries]).value_counts().sort_index()
    claims = list((RUNS_ROOT / "claims").glob("*")) if (RUNS_ROOT / "claims").exists() else []
    # Dec 18 (review item): a claim counts as running only if it is fresh, as the pages count them. Claims renamed
    # to <id>.stale.<hex> are dead and were counted before, so the status showed 298 running when 5 were.
    now, fresh = time.time(), 0
    for claim in claims:
        try:
            fresh += "." not in claim.name and now - claim.stat().st_mtime < STALE_CLAIM_SECONDS
        except FileNotFoundError:  # Taken over or renamed while listing.
            pass
    print(f"queued: {len(entries)}  running (fresh claims): {fresh}  old claim files: {len(claims) - fresh}")
    print(counts.to_string() if len(counts) else "(queue empty)")
    registry = read_jsonl(RUNS_ROOT / "registry.jsonl")
    if registry:
        frame = pd.DataFrame(registry)
        print(f"finished trials: {len(frame)}; by status:", frame["status"].value_counts().to_dict())
        print("median seconds by device:", frame.groupby("device")["seconds"].median().round(1).to_dict())


# --------------------------------------------------------------------------- command line

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Build a dataset pool and all its splits.")
    prepare.add_argument("--dataset", required=True, choices=["cc25", "tls_year22", "quic22", "timeseries24"])
    prepare.add_argument("--context", type=int, default=30)
    prepare.add_argument("--anchors", action="store_true", help="Build the fixed-anchor series store (CC25, TimeSeries24).")
    worker = commands.add_parser("worker", help="Serve the trial queue.")
    worker.add_argument("--kind", choices=["cpu", "gpu"], required=True)
    worker.add_argument("--processes", type=int, default=1)
    worker.add_argument("--threads", type=int, default=2)
    worker.add_argument("--idle-exit-minutes", type=float, default=30)
    worker.add_argument("--deadline-hours", type=float, default=46)
    studies = {"repro": reproduction_study, "reverse": reverse_study, "grid": grid_study, "all": all_stages,
               "tcn_sweep": tcn_sweep, "context_sweep": context_sweep, "context_horizon": context_horizon, "hybrid_sweep": hybrid_sweep, "confirm": confirm, "lr_tune": lr_tune, "lr_grid": lr_grid, "confirm_temporal": confirm_temporal, "lr_wide": lr_wide, "lr_tune_seeds": lr_tune_seeds,
               "final_cc25": lambda: final_study("cc25"), "final_tls_year22": lambda: final_study("tls_year22"),
               "final_quic22": lambda: final_study("quic22")}
    study = commands.add_parser("study", help="Run a study driver (restartable).")
    study.add_argument("name", choices=list(studies))
    commands.add_parser("status", help="Queue and registry summary.")
    summarize = commands.add_parser("summarize", help="Write CSV/JSON tables of every study.")
    summarize.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    run_one = commands.add_parser("run-trial", help="Run one queued trial in this process (debugging).")
    run_one.add_argument("trial")
    run_one.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        record = run_prepare(prepare_spec(args.dataset, args.context, anchors=args.anchors), None, 1, print)
        print(json.dumps(json_plain({k: v for k, v in record.items() if k != "pool_info"}), indent=1))
    elif args.command == "worker":
        if args.processes == 1:
            worker_loop(args.kind, args.threads, args.idle_exit_minutes, args.deadline_hours)
        else:
            import subprocess
            sharing = start_gpu_sharing() if args.kind == "gpu" else {}
            environment = {**os.environ, **sharing, **{v: str(args.threads) for v in
                                                       ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]}}
            children = [subprocess.Popen([sys.executable, str(CODE_PATH), "worker", "--kind", args.kind, "--processes", "1",
                                          "--threads", str(args.threads), "--idle-exit-minutes", str(args.idle_exit_minutes),
                                          "--deadline-hours", str(args.deadline_hours)], env=environment)
                        for _ in range(args.processes)]
            sys.exit(wait_for_workers(children, sharing) if sharing else max(child.wait() for child in children))
    elif args.command == "study":
        studies[args.name]()
    elif args.command == "status":
        queue_status()
    elif args.command == "summarize":
        summarize_all(args.out)
    elif args.command == "run-trial":
        print(json.dumps(json_plain(run_trial(args.trial, args.device, 2)), indent=1)[:5000])


if __name__ == "__main__":
    main()
