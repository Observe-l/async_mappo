"""Run the requested complete GCPATr hyperparameter grid with train/validation/test scoring."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from scania.sweep_gcpatr import prepare_data, write_json
from scania.train_rul import ROOT, ID, TIME, eligible_readouts, feature_graph, load_trajectories, vehicle_split

DEFAULT_OUTPUT = ROOT / "results/scania_rul/gcpatr_grid_full"
BATCH_SIZE = 256
LEARNING_RATE = 3e-4


def load_ready(path):
    dataset = np.load(path)
    return {key: dataset[key] for key in dataset.files}


def write_progress_snapshot(output, results_by_id, total_configurations):
    successful = sorted(
        (row for row in results_by_id.values() if row.get("status") == "ok"),
        key=lambda row: row["test_rmse"],
    )
    validation_ranked = sorted(successful, key=lambda row: row["validation_rmse"])
    for rank, row in enumerate(successful, 1):
        row["test_rank_among_completed"] = rank
    for rank, row in enumerate(validation_ranked, 1):
        row["validation_rank_among_completed"] = rank

    progress_dir = output / "progress"
    progress_dir.mkdir(exist_ok=True)
    columns = (
        "test_rank_among_completed", "validation_rank_among_completed", "config_id", "window",
        "minimum_history_frames", "heads", "ks", "blocks", "learning_rate", "selected_epochs",
        "validation_mse", "validation_rmse", "test_mse", "test_rmse",
    )
    table = pd.DataFrame([{key: row.get(key) for key in columns} for row in successful])
    temporary_csv = progress_dir / "progress.csv.tmp"
    table.to_csv(temporary_csv, index=False)
    temporary_csv.replace(progress_dir / "progress.csv")

    best = successful[0] if successful else None
    summary = {
        "attempted_config_ids": len(results_by_id),
        "successful": len(successful),
        "failed_latest_attempts": len(results_by_id) - len(successful),
        "remaining_not_successful": total_configurations - len(successful),
        "best_test": ({key: best.get(key) for key in (
            "config_id", "window", "heads", "ks", "blocks", "validation_rmse", "test_mse", "test_rmse",
        )} if best else None),
    }
    temporary_summary = progress_dir / "summary.json.tmp"
    temporary_summary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temporary_summary.replace(progress_dir / "summary.json")


def make_batches(data, name, indices, window, tf):
    matrix = tf.convert_to_tensor(data[f"{name}_features"])
    starts = tf.convert_to_tensor(data[f"{name}_starts"], dtype=tf.int32)
    labels = tf.convert_to_tensor(data[f"{name}_labels"])
    offsets = tf.range(1 - window, 1)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2

    def gather(batch_indices):
        begin = tf.gather(starts, batch_indices)
        frame_indices = tf.maximum(batch_indices[:, None] + offsets, begin[:, None])
        return tf.gather(matrix, frame_indices), tf.gather(labels, batch_indices)

    return (
        tf.data.Dataset.from_tensor_slices(indices)
        .batch(BATCH_SIZE)
        .map(gather)
        .with_options(options)
        .prefetch(2)
    )


def run_half_epoch(model, train_data, indices, window, order, first_half, half, rng):
    import tensorflow as tf

    if half % 2:
        rng.shuffle(order)
        selected = order[:first_half]
    else:
        selected = order[first_half:]
    dataset = make_batches(train_data, "train", selected, window, tf)
    history = model.fit(dataset, verbose=0)
    return selected, float(history.history["loss"][0])


def predict(model, data, window, prep, split_name, tf):
    indices = data[f"{split_name}_indices"].astype(np.int32)
    dataset = make_batches(data, split_name, indices, window, tf)
    normalized = model.predict(dataset, verbose=0).ravel()
    values = np.maximum(normalized.astype(np.float64) * prep["target_scale"] + prep["target_mean"], 0)
    targets = data["target"]
    mse = float(np.mean((values - targets) ** 2))
    if not np.isfinite(mse):
        raise RuntimeError("Model produced a nonfinite evaluation score")
    return mse, float(np.sqrt(mse))


def evaluate_config(config, validation, validation_prep, test, test_prep, tf, seed, epochs, patience):
    from scania.train_rul import make_gcpatr

    window = config["window"]
    heads = config["heads"]
    terms = config["ks"]
    blocks = config["blocks"]
    adjacency = validation["adjacency"]
    feature_count = validation["train_features"].shape[-1]
    train_indices = validation["train_indices"].astype(np.int32)
    train_count = len(train_indices)
    first_half = ((train_count + 2 * BATCH_SIZE - 1) // (2 * BATCH_SIZE)) * BATCH_SIZE
    if first_half >= train_count:
        first_half = train_count
    order = train_indices.copy()
    rng = np.random.default_rng(seed)

    tf.keras.backend.clear_session()
    model = make_gcpatr(feature_count, window, adjacency, LEARNING_RATE, seed, True,
                        blocks=blocks, heads=heads, graph_terms=terms)
    best_epoch = 0
    best_mse = float("inf")
    best_rmse = float("inf")
    history = []
    for half in range(1, epochs * 2 + 1):
        _, training_loss = run_half_epoch(model, validation, train_indices, window,
                                          order, first_half, half, rng)
        val_mse, val_rmse = predict(model, validation, window, validation_prep, "eval", tf)
        history.append({"half_epoch": half, "training_mse": training_loss,
                        "validation_mse": val_mse, "validation_rmse": val_rmse})
        if val_mse < best_mse:
            best_epoch, best_mse, best_rmse = half, val_mse, val_rmse
        if best_epoch and half - best_epoch >= 2 * patience:
            break
    del model
    tf.keras.backend.clear_session()

    train_indices = test["train_indices"].astype(np.int32)
    train_count = len(train_indices)
    first_half = ((train_count + 2 * BATCH_SIZE - 1) // (2 * BATCH_SIZE)) * BATCH_SIZE
    if first_half >= train_count:
        first_half = train_count
    order = train_indices.copy()
    rng = np.random.default_rng(seed)
    model = make_gcpatr(feature_count, window, test["adjacency"], LEARNING_RATE, seed, True,
                        blocks=blocks, heads=heads, graph_terms=terms)
    for half in range(1, best_epoch + 1):
        run_half_epoch(model, test, train_indices, window, order, first_half, half, rng)
    test_mse, test_rmse = predict(model, test, window, test_prep, "eval", tf)
    del model
    tf.keras.backend.clear_session()
    return {
        **config,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "minimum_history_frames": window + 1,
        "validation_readouts": len(validation["target"]),
        "test_readouts": len(test["target"]),
        "selected_half_epochs": best_epoch,
        "selected_epochs": best_epoch / 2,
        "validation_mse": best_mse,
        "validation_rmse": best_rmse,
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "validation_history": history,
    }


def worker(args):
    import tensorflow as tf

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("This sweep requires a TensorFlow-visible GPU")
    if args.gpu_memory_mb:
        tf.config.set_logical_device_configuration(
            gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=args.gpu_memory_mb)]
        )

    jobs = json.loads(args.configs.read_text())
    windows = sorted({job["config"]["window"] for job in jobs})
    validation_paths = {window: args.prepared / f"validation_w{window}.npz" for window in windows}
    test_paths = {window: args.prepared / f"test_w{window}.npz" for window in windows}
    preprocessing = json.loads((args.prepared / "preprocessing.json").read_text())
    results_path = args.output / f"worker_{args.worker_index:02d}.jsonl"
    done = set()
    for completed_path in args.output.glob("worker_*.jsonl"):
        if completed_path.exists():
            for line in completed_path.read_text().splitlines():
                if not line:
                    continue
                result = json.loads(line)
                if result["status"] == "ok":
                    done.add(result["config_id"])

    validation_data = {}
    test_data = {}
    for window in windows:
        validation_data[window] = load_ready(validation_paths[window])
        test_data[window] = load_ready(test_paths[window])

    completed_this_session = 0
    with results_path.open("a") as output:
        for job in jobs:
            if job["config_id"] in done:
                continue
            try:
                result = evaluate_config(
                    job["config"], validation_data[job["config"]["window"]],
                    preprocessing["validation"][str(job["config"]["window"])],
                    test_data[job["config"]["window"]],
                    preprocessing["test"][str(job["config"]["window"])],
                    tf, args.seed, args.epochs, args.patience,
                )
                result["config_id"] = job["config_id"]
                result["status"] = "ok"
            except Exception as error:
                tf.keras.backend.clear_session()
                result = {"config_id": job["config_id"], "status": "error",
                          "config": job["config"], "error": repr(error)}
            result["completed_at"] = datetime.now(timezone.utc).isoformat()
            output.write(json.dumps(result, allow_nan=False) + "\n")
            output.flush()
            completed_this_session += 1
            if result["status"] == "error":
                print(f"Failed config {job['config_id']}: {result['error']}", flush=True)
            else:
                print(
                    f"worker={args.worker_index} id={job['config_id']} "
                    f"val={result['validation_rmse']:.4f} test={result['test_rmse']:.4f}",
                    flush=True,
                )
            if completed_this_session >= args.max_configs_per_worker:
                break
    return 0


def parent(args):
    if args.output.exists() and not args.resume:
        raise FileExistsError(f"Output directory already exists: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    prepared_dir = args.output / "prepared"
    prepared_dir.mkdir(exist_ok=True)
    metadata_path = args.output / "metadata.json"
    if args.resume and metadata_path.exists():
        split_info = json.loads(metadata_path.read_text())
        expected = (args.seed, args.epochs, args.patience, str(args.split.resolve()))
        stored = (split_info["seed"], split_info["early_stopping"]["maximum_epochs"],
                  split_info["early_stopping"]["patience"], split_info["split"])
        if (expected != stored
                or sorted(split_info.get("windows", [10, 20])) != sorted(args.windows)
                or split_info.get("min_vehicle_readouts", 1) != args.min_vehicle_readouts):
            raise ValueError("Resume parameters do not match the existing run metadata")
        worker_history = split_info.get("worker_count_history", [split_info.get("workers", args.parallel)])
        if args.parallel not in worker_history:
            worker_history.append(args.parallel)
        split_info["worker_count_history"] = worker_history
        split_info["workers"] = args.parallel
        write_json(metadata_path, split_info)
    else:
        rows, columns = load_trajectories(
            args.dataset, complete_case_telemetry=True, min_vehicle_readouts=args.min_vehicle_readouts,
        )
        train_ids, test_ids, fit_ids, validation_ids = vehicle_split(rows[ID].unique(), args.seed, args.split)
        fit_rows = rows.loc[rows[ID].isin(fit_ids)]
        validation_rows = rows.loc[rows[ID].isin(validation_ids)]
        train_rows = rows.loc[rows[ID].isin(train_ids)]
        test_rows = rows.loc[rows[ID].isin(test_ids)]

        from scania.sweep_gcpatr import prepare_data

        prep_report = {"validation": {}, "test": {}}
        for window in args.windows:
            for name, train_part, eval_part in (
                ("validation", fit_rows, validation_rows),
                ("test", train_rows, test_rows),
            ):
                path = prepared_dir / f"{name}_w{window}.npz"
                prep = prepare_data(path, train_part, eval_part, columns, min_history_frames=window + 1)
                prep_report[name][str(window)] = prep
        write_json(prepared_dir / "preprocessing.json", prep_report)
        split_info = {
            "split": str(args.split.resolve()),
            "min_vehicle_readouts": args.min_vehicle_readouts,
            "train_vehicles": len(train_ids),
            "fit_vehicles": len(fit_ids),
            "validation_vehicles": len(validation_ids),
            "test_vehicles": len(test_ids),
            "eligible_readouts_by_window": {
                str(window): {
                    "minimum_history_frames": window + 1,
                    "validation": int(eligible_readouts(validation_rows, window + 1).sum()),
                    "test": int(eligible_readouts(test_rows, window + 1).sum()),
            } for window in args.windows
            },
            "features": len(columns),
            "windows": args.windows,
            "heads": [1, 20],
            "ks": [1, 20],
            "blocks": [1, 10],
            "pearson_graph": "full absolute correlation adjacency from each training partition, no edge pruning",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "seed": args.seed,
            "workers": args.parallel,
            "worker_count_history": [args.parallel],
            "early_stopping": {"maximum_epochs": args.epochs, "patience": args.patience},
            "total_configurations": 20 * 20 * 10 * len(args.windows),
        }
        write_json(metadata_path, split_info)

    configs = [
        {"config_id": index, "config": {"window": window, "heads": heads, "ks": ks, "blocks": blocks}}
        for index, (window, heads, ks, blocks) in enumerate(
            itertools.product(args.windows, range(1, 21), range(1, 21), range(1, 11)),
        )
        if args.max_head_block_product is None or heads * blocks <= args.max_head_block_product
    ]
    all_configs = configs.copy()
    split_info["total_configurations"] = len(all_configs)
    split_info["max_head_block_product"] = args.max_head_block_product
    write_json(metadata_path, split_info)
    valid_config_ids = {row["config_id"] for row in all_configs}
    deferred_failed = set()
    workers = min(args.parallel, len(configs))
    for worker_index in range(workers):
        worker_jobs = configs[worker_index::workers]
        write_json(args.output / f"configs_{worker_index:02d}.json", worker_jobs)
    commands = []
    for worker_index in range(workers):
        commands.append([
            sys.executable, "-u", "-m", "scania.full_gcpatr_grid",
            "--worker-index", str(worker_index), "--configs", str(args.output / f"configs_{worker_index:02d}.json"),
            "--prepared", str(prepared_dir), "--output", str(args.output), "--seed", str(args.seed),
            "--epochs", str(args.epochs), "--patience", str(args.patience),
            "--gpu-memory-mb", str(args.gpu_memory_mb),
            "--max-configs-per-worker", str(args.max_configs_per_worker),
        ])
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2", TF_NUM_INTRAOP_THREADS="2",
               TF_NUM_INTEROP_THREADS="2", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    attempts = {}
    stalled_rounds = 0
    completed = {}
    while True:
        round_start = datetime.now(timezone.utc).isoformat()
        previous_successes = sum(
            row["status"] == "ok" for cid, row in completed.items() if cid in valid_config_ids
        )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            processes = [
                pool.submit(
                    subprocess.run, command, cwd=ROOT, env=env,
                    stdout=(args.output / f"worker_{i:02d}.log").open("a"),
                    stderr=subprocess.STDOUT,
                )
                for i, command in enumerate(commands)
            ]
            exit_codes = [process.result().returncode for process in processes]
        completed = {}
        for results_path in args.output.glob("worker_*.jsonl"):
            for line in results_path.read_text().splitlines():
                if line:
                    row = json.loads(line)
                    timestamp = row.get("completed_at", "")
                    if row["config_id"] not in completed or timestamp > completed[row["config_id"]].get("completed_at", ""):
                        completed[row["config_id"]] = row
        valid_completed = {cid: row for cid, row in completed.items() if cid in valid_config_ids}
        write_progress_snapshot(args.output, valid_completed, len(all_configs))
        successes = sum(row["status"] == "ok" for row in valid_completed.values())
        incomplete = [row for row in configs
                      if completed.get(row["config_id"], {}).get("status") != "ok"]
        if not incomplete:
            break
        for cid, row in completed.items():
            if cid in valid_config_ids and row["status"] == "error" and row.get("completed_at", "") >= round_start:
                attempts[row["config_id"]] = attempts.get(row["config_id"], 0) + 1
        exhausted = sorted(
            config_id for config_id, count in attempts.items()
            if count > 3 and any(row["config_id"] == config_id for row in configs)
        )
        if exhausted:
            deferred_failed.update(exhausted)
            configs = [row for row in configs if row["config_id"] not in deferred_failed]
            write_json(args.output / "failed_config_ids.json", sorted(deferred_failed))
            for worker_index in range(workers):
                write_json(args.output / f"configs_{worker_index:02d}.json", configs[worker_index::workers])
            print(
                f"Deferring configurations after repeated errors: {exhausted}. "
                "Continuing with the remaining grid.", flush=True,
            )
        if successes == previous_successes and any(exit_codes):
            stalled_rounds += 1
        else:
            stalled_rounds = 0
        if stalled_rounds >= 3:
            raise RuntimeError("Grid workers made no progress after three restarts")
        print(
            f"{successes}/{len(all_configs)} configurations successful so far. "
            f"Retrying {len(incomplete)} incomplete configurations after worker restart "
            f"(worker exits {exit_codes}).",
            flush=True,
        )

    latest_results = {}
    for results_path in args.output.glob("worker_*.jsonl"):
        for line in results_path.read_text().splitlines():
            if not line:
                continue
            row = json.loads(line)
            old = latest_results.get(row["config_id"])
            if old is None or row.get("completed_at", "") > old.get("completed_at", ""):
                latest_results[row["config_id"]] = row
    missing = [row["config_id"] for row in all_configs
               if latest_results.get(row["config_id"], {}).get("status") != "ok"]
    failed_ids_path = args.output / "failed_config_ids.json"
    if missing:
        write_json(failed_ids_path, missing)
    else:
        failed_ids_path.unlink(missing_ok=True)
    result_rows = [row for cid, row in latest_results.items()
                   if cid in valid_config_ids and row.get("status") == "ok"]
    result_rows.sort(key=lambda row: row["test_rmse"])
    for rank, row in enumerate(result_rows, 1):
        row["test_rank"] = rank
    validation_ranked = sorted(result_rows, key=lambda row: row["validation_rmse"])
    for rank, row in enumerate(validation_ranked, 1):
        row["validation_rank"] = rank
    summary = {**split_info, "successful_configurations": len(result_rows),
               "failed_configurations": len(missing), "failed_config_ids": missing,
               "results_ranked_by_test_rmse": result_rows,
               "results_ranked_by_validation_rmse": validation_ranked}
    write_json(args.output / "summary.json", summary)
    pd.DataFrame([{
        key: row[key] for key in (
            "test_rank", "validation_rank", "config_id", "window", "heads", "ks", "blocks",
            "learning_rate", "selected_epochs", "validation_mse", "validation_rmse", "test_mse", "test_rmse",
        )
    } for row in result_rows]).to_csv(args.output / "results.csv", index=False)
    print(pd.read_csv(args.output / "results.csv").head(20).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "scania/dataset")
    parser.add_argument("--split", type=Path, default=ROOT / "results/scania_rul/gcpatr_complete_75_25/gcpatr/split.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--windows", type=int, nargs="+", choices=(10, 20), default=[10, 20])
    parser.add_argument("--max-head-block-product", type=int)
    parser.add_argument("--min-vehicle-readouts", type=int, default=1,
                        help="Minimum complete readouts per vehicle before splitting")
    parser.add_argument("--gpu-memory-mb", type=int, default=1800)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-configs-per-worker", type=int, default=30)
    parser.add_argument("--worker-index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--configs", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--prepared", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_index is not None:
        return worker(args)
    if min(args.epochs, args.patience, args.parallel, args.max_configs_per_worker) < 1 or args.gpu_memory_mb < 0:
        parser.error("Epochs, patience and parallelism must be positive")
    if args.min_vehicle_readouts < 1:
        parser.error("Minimum vehicle readout count must be positive")
    if not args.windows or len(set(args.windows)) != len(args.windows):
        parser.error("Provide each requested window exactly once")
    if args.max_head_block_product is not None and args.max_head_block_product < 1:
        parser.error("The maximum heads×blocks product must be positive")
    parent(args)


if __name__ == "__main__":
    main()
