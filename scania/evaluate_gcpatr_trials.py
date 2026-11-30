"""Refit saved GCPATr sweep trials and score them on the common Scania test split."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scania.sweep_gcpatr import prepare_data, write_json
from scania.train_rul import ID, ROOT, TIME, load_fd001_style_adjacency, load_trajectories, vehicle_split

RESULTS = ROOT / "results/scania_rul"
SWEEPS = {
    "ks_heads": RESULTS / "gcpatr_ks_heads_fd001",
    "blocks": RESULTS / "gcpatr_blocks_ks3_heads2_fd001",
    "pearson_graphs": RESULTS / "gcpatr_pearson_topk_blocks25",
}


def refit(args, source, trial, prepared, preprocessing, destination, test_labels, seed):
    name = f"b{trial['blocks']}_h{trial['heads']}_ks{trial['graph_terms']}_k{trial.get('graph_top_k', 0)}"
    directory = destination / name
    selected_half = trial["best"]["half_epoch"]
    metrics_path = directory / "metrics.json"
    predictions_path = directory / "test_predictions.csv"
    if source is not None:
        metrics_path = source / "metrics.json"
        predictions_path = source / "test_predictions.csv"
    elif not (metrics_path.exists() and predictions_path.exists()):
        directory.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2", TF_NUM_INTRAOP_THREADS="2",
                   TF_NUM_INTEROP_THREADS="2", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
        with TemporaryDirectory(dir=directory) as temp:
            worker_input = Path(temp) / "test.npz"
            os.link(prepared, worker_input)
            command = [
                sys.executable, "-u", "-m", "scania.sweep_gcpatr", "--worker",
                str(trial["learning_rate"]), str(trial["window"]), "--output", str(directory),
                "--worker-blocks", str(trial["blocks"]), "--worker-heads", str(trial["heads"]),
                "--worker-graph-terms", str(trial["graph_terms"]),
                "--worker-graph-top-k", str(trial.get("graph_top_k", 0)),
                "--prepared", str(worker_input), "--preprocessing", str(preprocessing),
                "--seed", str(seed), "--gpu-memory-mb", str(args.gpu_memory_mb),
                "--refit-half-epochs", str(selected_half),
            ]
            log_path = directory / "training.log"
            with log_path.open("w") as log:
                print(f"Refitting {destination.name}/{name} for {selected_half / 2:g} epochs", flush=True)
                completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(f"Refit failed. See {log_path}")
            test_labels.assign(predicted_rul=np.load(worker_input.with_name("predictions.npy"))).to_csv(
                predictions_path, index=False,
            )

    metrics = json.loads(metrics_path.read_text())
    for key in ("learning_rate", "window", "blocks", "heads", "graph_terms"):
        if trial[key] != metrics[key]:
            raise ValueError(f"{key} does not match the saved trial in {metrics_path}")
    if metrics.get("graph_top_k", 0) != trial.get("graph_top_k", 0) or len(metrics["history"]) != selected_half:
        raise ValueError(f"Graph or refit epoch mismatch in {metrics_path}")
    frame = pd.read_csv(predictions_path, float_precision="round_trip")
    pd.testing.assert_frame_equal(frame[list(test_labels.columns)], test_labels, check_exact=True)
    mse = float(np.mean((frame["predicted_rul"] - frame["rul"]) ** 2))
    if not np.isclose(mse, metrics["test_mse"], rtol=1e-12, atol=0):
        raise ValueError(f"Test MSE does not match predictions in {predictions_path}")
    result = {
        "sweep": destination.name,
        "graph": "pearson" if destination.name == "pearson_graphs" else "fd001_style",
        **{key: trial[key] for key in ("learning_rate", "window", "blocks", "heads", "graph_terms")},
        "graph_top_k": trial.get("graph_top_k", 0),
        "graph_edges": metrics.get("graph_edges"),
        "refit_epochs": selected_half / 2,
        "validation_rmse": trial["best"]["validation_rmse"],
        "test_mse": mse,
        "test_rmse": mse ** 0.5,
        "test_predictions": str(predictions_path),
        "metrics": str(metrics_path),
    }
    print(f"{destination.name}/{name}: test RMSE {result['test_rmse']:.4f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "gcpatr_tuned_test_all")
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--gpu-memory-mb", type=int, default=1800)
    args = parser.parse_args()
    if args.parallel < 1 or args.gpu_memory_mb < 0:
        parser.error("Expected positive parallelism and a nonnegative GPU memory limit")
    args.output = args.output.resolve()
    rows, columns = load_trajectories(ROOT / "scania/dataset", complete_case_telemetry=True)
    split_path = SWEEPS["blocks"] / "split.json"
    split = json.loads(split_path.read_text())
    train_ids, test_ids, fit_ids, validation_ids = vehicle_split(rows[ID].unique(), 42, split_path)
    train = rows.loc[rows[ID].isin(train_ids)]
    test = rows.loc[rows[ID].isin(test_ids)]
    test_labels = test[[ID, TIME, "rul"]].reset_index(drop=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "split.json", split)

    with TemporaryDirectory(dir=args.output) as temp, ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = []
        inputs = {}
        for name, sweep in SWEEPS.items():
            if json.loads((sweep / "split.json").read_text()) != split:
                raise ValueError(f"Split mismatch for {sweep}")
            summary = json.loads((sweep / "summary.json").read_text())
            graph = summary["adjacency"]
            if graph not in inputs:
                prepared = Path(temp) / f"{name}.npz"
                preprocessing = args.output / f"{name}_preprocessing.json"
                adjacency = None if graph == "pearson" else load_fd001_style_adjacency(
                    Path(graph), columns, summary["trials"][0]["window"], train_ids,
                )
                write_json(preprocessing, prepare_data(prepared, train, test, columns, adjacency=adjacency))
                inputs[graph] = prepared, preprocessing
            prepared, preprocessing = inputs[graph]
            for trial in summary["trials"]:
                source = sweep / "winner" if trial == summary["winner"] else None
                futures.append(executor.submit(refit, args, source, trial, prepared, preprocessing,
                                               args.output / name, test_labels, summary["seed"]))
        scores = []
        failures = []
        for future in as_completed(futures):
            try:
                scores.append(future.result())
            except Exception as error:
                failures.append(str(error))
                print(error, file=sys.stderr, flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} trials could not be scored")

    scores.sort(key=lambda row: (row["sweep"], row["blocks"], row["heads"], row["graph_terms"], row["graph_top_k"]))
    write_json(args.output / "summary.json", {
        "split": str(args.output / "split.json"),
        "validation_sources": {name: str(path / "summary.json") for name, path in SWEEPS.items()},
        "train_vehicles": len(train_ids),
        "fit_vehicles_before_refit": len(fit_ids),
        "validation_vehicles": len(validation_ids),
        "test_vehicles": len(test_ids),
        "test_readouts": len(test),
        "features": len(columns),
        "trials": scores,
    })
    pd.DataFrame(scores).to_csv(args.output / "summary.csv", index=False)


if __name__ == "__main__":
    main()
