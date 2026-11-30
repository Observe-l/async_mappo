"""Train GCPATr on the actual CoPAL Table 2 vehicle cohorts."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from scania.reproduce_copal import load_data, upstream_functions
from scania.sweep_gcpatr import prepare_data, write_json
from scania.train_rul import ID, ROOT, TIME, window_data


def graph_label(k):
    return f"top-{k}" if k else "dense"


def run_trial(args, env, seed, k, destination, prep_file, prepared, test_file, reference, test):
    scratch = test_file.parent / graph_label(k)
    scratch.mkdir()
    worker_test = scratch / "test.npz"
    worker_test.symlink_to(test_file.resolve())
    command = [
        sys.executable, "-u", "-m", "scania.sweep_gcpatr",
        "--worker", str(args.learning_rate), str(args.window),
        "--worker-blocks", str(args.blocks), "--worker-heads", str(args.heads),
        "--worker-graph-terms", str(args.graph_terms), "--worker-graph-top-k", str(k),
        "--seed", str(args.seed), "--validation-only", "--test-prepared", str(worker_test),
        "--prepared", str(prepared), "--output", str(destination), "--preprocessing", str(prep_file),
        "--gpu-memory-mb", str(args.gpu_memory_mb),
    ]
    log_path = destination / "training.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    sys.stdout.write(f"Started {graph_label(k)} / CoPAL seed {seed} (PID {process.pid})\n")
    sys.stdout.flush()
    if process.wait():
        raise RuntimeError(f"Training failed. Check {log_path}")

    metrics = json.loads((destination / "metrics.json").read_text())
    predictions = np.load(scratch / "test_predictions.npy")
    mse = float(np.mean((predictions - test["rul"].to_numpy()) ** 2))
    np.testing.assert_allclose([mse, mse ** 0.5], [metrics["test_mse"], metrics["test_rmse"]])
    test.assign(predicted_rul=predictions).to_csv(destination / "test_predictions.csv", index=False)
    return {
        "seed": seed, "graph_top_k": k, "graph_edges": metrics["graph_edges"],
        "test_vehicles": reference["test_vehicles"], "test_readouts": len(test),
        "best_epoch": metrics["best"]["half_epoch"] / 2,
        "validation_rmse": metrics["best"]["validation_rmse"],
        "test_mse": mse, "test_rmse": mse ** 0.5,
        "copal_test_rmse": reference["history"][4]["rmse"],
    }


def aggregate(results):
    rmse = [result["test_rmse"] for result in results]
    return {
        "mean_validation_rmse": float(np.mean([r["validation_rmse"] for r in results])),
        "mean_test_mse": float(np.mean([r["test_mse"] for r in results])),
        "mean_test_rmse": float(np.mean(rmse)),
        "sample_std_test_rmse": float(np.std(rmse, ddof=1)),
        "splits": results,
    }


def run(args):
    upstream = upstream_functions(args.source)
    cohort = load_data(args.dataset, upstream)
    columns = upstream["X_y_split"](cohort)[0].columns.tolist()
    reference = json.loads((args.reference / "summary.json").read_text())
    if (len(cohort), cohort[ID].nunique()) != (reference["readouts"], reference["vehicles"]):
        raise ValueError("CoPAL reproduction and current data have different cohort sizes")
    cohort = cohort.rename(columns={"RUL": "rul"}).sort_values([ID, TIME])

    # CoPAL shuffles readout rows before extracting vehicle IDs. Keep that order for its split.
    split_rows = cohort.sort_index()
    args.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2", TF_NUM_INTRAOP_THREADS="2",
               TF_NUM_INTEROP_THREADS="2", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
    results = []
    with TemporaryDirectory(dir=args.output) as work:
        trials = []
        for seed in range(1, 6):
            run = json.loads((args.reference / f"seed-{seed}.json").read_text())
            upstream["random_state"] = seed
            pool, proper_train, test, cal = upstream["split_df"](split_rows)
            train_ids = set(proper_train[ID])
            pool_ids = set(pool[ID])
            for step in run["history"][:4]:
                selected = set(step["selected_vehicle_ids"])
                if len(selected) != 226 or not selected <= pool_ids:
                    raise ValueError(f"Seed {seed} does not reproduce the CoPAL selection")
                train_ids |= selected
                pool_ids -= selected
            test_ids, cal_ids = set(test[ID]), set(cal[ID])
            if (
                len(train_ids) != 926 or train_ids & (test_ids | cal_ids) or test_ids & cal_ids
                or len(test_ids) != run["test_vehicles"] or len(test) != run["test_readouts"]
            ):
                raise ValueError(f"Seed {seed} does not reproduce the CoPAL partitions")

            train = cohort.loc[cohort[ID].isin(train_ids)]
            validation = cohort.loc[cohort[ID].isin(cal_ids)]
            test = cohort.loc[cohort[ID].isin(test_ids)]
            if len(train) != run["history"][4]["train_readouts"]:
                raise ValueError(f"Seed {seed} has a mismatched training readout count")
            destination = args.output / f"seed-{seed}"
            destination.mkdir()
            scratch = Path(work) / f"seed-{seed}"
            scratch.mkdir()
            prepared = scratch / "validation.npz"
            prep_file = destination / "preprocessing.json"
            prep = prepare_data(prepared, train, validation, columns)
            write_json(prep_file, prep)
            test_file = scratch / "test.npz"
            matrix, starts, labels = window_data(test, prep)
            np.savez(test_file, eval_features=matrix, eval_starts=starts, eval_labels=labels,
                     target=test["rul"].to_numpy())
            write_json(destination / "split.json", {
                "train": sorted(train_ids), "validation": sorted(cal_ids), "test": sorted(test_ids),
            })
            for k in args.graph_top_k:
                case = destination
                if len(args.graph_top_k) > 1 or k:
                    case = destination / graph_label(k)
                    case.mkdir()
                trials.append((seed, k, case, prep_file, prepared, test_file, run, test[[ID, TIME, "rul"]]))

        parallelism = min(args.parallel, len(trials))
        failures = []
        with ThreadPoolExecutor(max_workers=parallelism) as executor:
            for future in as_completed([executor.submit(run_trial, args, env, *trial) for trial in trials]):
                try:
                    result = future.result()
                except RuntimeError as error:
                    failures.append(str(error))
                    continue
                results.append(result)
                print(json.dumps(result), flush=True)
        if failures:
            raise RuntimeError("\n".join(failures))
    results.sort(key=lambda result: (result["graph_top_k"], result["seed"]))
    by_graph = [
        {"graph_top_k": k, **aggregate([r for r in results if r["graph_top_k"] == k])}
        for k in args.graph_top_k
    ]
    summary = {
        "window": args.window, "blocks": args.blocks, "heads": args.heads, "graph_terms": args.graph_terms,
        "learning_rate": args.learning_rate, "model_seed": args.seed, "parallelism": parallelism,
        "features": len(columns), "train_vehicles_per_split": 926, "calibration_vehicles_per_split": 320,
        "copal_mean_test_rmse": reference["iterations"][4]["mean_rmse"],
        "graphs": by_graph,
    }
    if len(by_graph) == 1:
        summary.update(by_graph[0])
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Path to CoPAL_Share.py")
    parser.add_argument("--dataset", type=Path, default=ROOT / "scania" / "dataset")
    parser.add_argument("--reference", type=Path, default=ROOT / "results" / "scania_rul" / "copal_reproduction")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "scania_rul" / "gcpatr_copal")
    parser.add_argument("--gpu-memory-mb", type=int, default=2300, help="Per-worker GPU memory cap")
    parser.add_argument("--window", type=int, default=50)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--heads", type=int, default=3)
    parser.add_argument("--graph-terms", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--parallel", type=int, default=5)
    parser.add_argument("--graph-top-k", type=int, nargs="+", default=(0,),
                        help="Pearson graph neighbor counts. Use 0 for the full graph.")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if min(args.window, args.blocks, args.heads, args.graph_terms, args.parallel) < 1:
        parser.error("Window, blocks, heads, graph terms, and parallelism must be positive")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0 or args.gpu_memory_mb < 0:
        parser.error("Use a positive learning rate and a nonnegative GPU memory cap")
    if any(k < 0 for k in args.graph_top_k) or len(set(args.graph_top_k)) != len(args.graph_top_k):
        parser.error("--graph-top-k values must be nonnegative and distinct")
    run(args)


if __name__ == "__main__":
    main()
