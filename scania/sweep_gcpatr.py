"""Run Scania GCPATr trials on one GPU and optionally refit the validation winner."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from scania.train_rul import (
    ROOT,
    ID,
    TIME,
    eligible_readouts,
    fd001_style_graph,
    feature_graph,
    fit_window_preprocessing,
    load_fd001_style_adjacency,
    load_trajectories,
    make_gcpatr,
    top_k_feature_graph,
    window_data,
    windows,
)


LEARNING_RATES = (1e-4, 3e-4)
WINDOWS = (10, 20, 30)
BATCH_SIZE = 256


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepare_data(path, train, evaluate, columns, *, adjacency=None, fd001_window=None,
                 min_history_frames=1):
    prep = fit_window_preprocessing(train, columns, min_history_frames)
    if adjacency is None:
        if fd001_window is None:
            adjacency = feature_graph(train, prep)
        else:
            sequences, _ = windows(train, prep, fd001_window)
            _, adjacency = fd001_style_graph(sequences)
    evaluate_mask = eligible_readouts(evaluate, min_history_frames)
    arrays = {"adjacency": adjacency, "target": evaluate.loc[evaluate_mask, "rul"].to_numpy()}
    for name, rows in (("train", train), ("eval", evaluate)):
        arrays[f"{name}_indices"] = np.flatnonzero(eligible_readouts(rows, min_history_frames)).astype(np.int32)
        if not len(arrays[f"{name}_indices"]):
            raise ValueError(f"No {name} readouts satisfy the minimum history")
        for field, array in zip(("features", "starts", "labels"), window_data(rows, prep)):
            arrays[f"{name}_{field}"] = array
    np.savez(path, **arrays)
    return prep


def worker(args):
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("This sweep requires a TensorFlow-visible GPU")
    if args.gpu_memory_mb:
        tf.config.set_logical_device_configuration(
            gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=args.gpu_memory_mb)]
        )
    learning_rate, window = float(args.worker[0]), int(args.worker[1])
    data = np.load(args.prepared)
    prep = json.loads(args.preprocessing.read_text())
    mean, scale = prep["target_mean"], prep["target_scale"]
    truth = data["target"]
    adjacency = data["adjacency"]
    if args.worker_graph_top_k:
        adjacency = top_k_feature_graph(adjacency, args.worker_graph_top_k)
    model = make_gcpatr(
        data["train_features"].shape[1], window, adjacency, learning_rate, args.seed, True,
        blocks=args.worker_blocks, heads=args.worker_heads, graph_terms=args.worker_graph_terms,
    )

    def batch_dataset(arrays, name):
        matrix = tf.convert_to_tensor(arrays[f"{name}_features"])
        starts = tf.convert_to_tensor(arrays[f"{name}_starts"], dtype=tf.int32)
        labels = tf.convert_to_tensor(arrays[f"{name}_labels"])
        offsets = tf.range(1 - window, 1)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 2

        def gather(indices):
            begin = tf.gather(starts, indices)
            frame_indices = tf.maximum(indices[:, None] + offsets, begin[:, None])
            return tf.gather(matrix, frame_indices), tf.gather(labels, indices)

        def dataset(indices):
            return (
                tf.data.Dataset.from_tensor_slices(indices)
                .batch(BATCH_SIZE)
                .map(gather)
                .with_options(options)
                .prefetch(2)
            )

        return dataset

    train_batches = batch_dataset(data, "train")
    eval_batches = batch_dataset(data, "eval")(data.get("eval_indices", np.arange(len(truth), dtype=np.int32)))
    order = data.get("train_indices")
    if order is None:
        order = np.arange(len(data["train_starts"]), dtype=np.int32)
    train_size = len(order)
    rng = np.random.default_rng(args.seed)
    # Keep full mini-batches on the first half, and retain all rows on the second half.
    first_half = ((train_size + 2 * BATCH_SIZE - 1) // (2 * BATCH_SIZE)) * BATCH_SIZE
    history = []
    best = None
    updates = 0
    half_epochs = args.refit_half_epochs or 2 * args.epochs

    def evaluate(batches, targets):
        normalized = model.predict(batches, verbose=0).ravel()
        prediction = np.maximum(normalized.astype(np.float64) * scale + mean, 0)
        mse = float(np.mean((prediction - targets) ** 2))
        if not np.isfinite(mse):
            raise RuntimeError("Non-finite evaluation loss")
        return prediction, mse

    for half in range(1, half_epochs + 1):
        if half % 2:
            rng.shuffle(order)
            indices = order[:first_half]
        else:
            indices = order[first_half:]
        fit = model.fit(train_batches(indices), verbose=0)
        updates += (len(indices) + BATCH_SIZE - 1) // BATCH_SIZE
        record = {
            "half_epoch": half,
            "optimizer_updates": updates,
            "train_mse_standardized": float(fit.history["loss"][0]),
        }
        if not args.refit_half_epochs:
            _, mse = evaluate(eval_batches, truth)
            record.update(validation_mse=mse, validation_rmse=mse ** 0.5)
            if best is None or record["validation_mse"] < best["validation_mse"]:
                best = record
                if args.validation_only:
                    model.save(args.output / "model.keras")
        history.append(record)
        print(json.dumps(record), flush=True)
        if best is not None and half - best["half_epoch"] >= 2 * args.patience:
            break

    result = {
        "learning_rate": learning_rate, "window": window, "blocks": args.worker_blocks,
        "heads": args.worker_heads, "graph_terms": args.worker_graph_terms,
        "graph_top_k": args.worker_graph_top_k,
        "graph_edges": int(np.count_nonzero(np.triu(adjacency, k=1))),
        "history": history,
    }
    if args.refit_half_epochs:
        model.save(args.output / "model.keras")
        prediction, mse = evaluate(eval_batches, truth)
        np.save(args.prepared.parent / "predictions.npy", prediction)
        result.update(test_mse=mse, test_rmse=mse ** 0.5)
    else:
        result["best"] = best
    if args.test_prepared is not None:
        model = tf.keras.models.load_model(args.output / "model.keras", compile=False)
        with np.load(args.test_prepared) as test:
            targets = test["target"]
            test_indices = test.get("eval_indices", np.arange(len(targets), dtype=np.int32))
            test_batches = batch_dataset(test, "eval")(test_indices)
            prediction, mse = evaluate(test_batches, targets)
        np.save(args.test_prepared.parent / "test_predictions.npy", prediction)
        result.update(test_mse=mse, test_rmse=mse ** 0.5, test_windows=len(targets))
    write_json(args.output / "metrics.json", result)


def run(args):
    readouts, columns = load_trajectories(args.dataset, args.complete_case_telemetry)
    split = json.loads(args.split.read_text())
    fit_ids = set(split["epoch_selection_train"])
    validation_ids = set(split["epoch_selection_validation"])
    test_ids = set(split["test"])
    if (
        fit_ids | validation_ids != set(split["train"])
        or fit_ids & validation_ids
        or (fit_ids | validation_ids) & test_ids
        or fit_ids | validation_ids | test_ids != set(readouts[ID])
    ):
        raise ValueError("Saved vehicle split does not match the eligible repair cohort")
    refit_adjacency = None
    fd001_window = None
    if args.fd001_style_adjacency is not None:
        fd001_window = args.windows[0]
        refit_adjacency = load_fd001_style_adjacency(
            args.fd001_style_adjacency, columns, fd001_window, fit_ids | validation_ids
        )

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "split.json", split)
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2", TF_NUM_INTRAOP_THREADS="2",
               TF_NUM_INTEROP_THREADS="2", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")

    def start(config, directory, prepared, preprocessing, refit_half_epochs=0):
        directory.mkdir()
        command = [
            sys.executable, "-u", "-m", "scania.sweep_gcpatr",
            "--worker", str(config["learning_rate"]), str(config["window"]), "--output", str(directory),
            "--worker-blocks", str(config["blocks"]), "--worker-heads", str(config["heads"]),
            "--worker-graph-terms", str(config["graph_terms"]),
            "--worker-graph-top-k", str(config["graph_top_k"]),
            "--prepared", str(prepared), "--preprocessing", str(preprocessing),
            "--epochs", str(args.epochs), "--patience", str(args.patience), "--seed", str(args.seed),
            "--gpu-memory-mb", str(args.gpu_memory_mb), "--refit-half-epochs", str(refit_half_epochs),
        ]
        if args.validation_only:
            command.append("--validation-only")
        with (directory / "training.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"Started {directory.name} (PID {process.pid})", flush=True)
        return process, directory

    with TemporaryDirectory(dir=args.output) as temporary:
        work = Path(temporary).resolve()
        fit = readouts.loc[readouts[ID].isin(fit_ids)]
        validation = readouts.loc[readouts[ID].isin(validation_ids)]
        prepared = work / "validation.npz"
        preprocessing = args.output / "validation_preprocessing.json"
        write_json(preprocessing, prepare_data(
            prepared, fit, validation, columns, fd001_window=fd001_window,
            min_history_frames=args.min_history_frames,
        ))
        del fit, validation

        config_keys = ("learning_rate", "window", "blocks", "heads", "graph_terms", "graph_top_k")
        grid = list(itertools.product(
            args.learning_rates, args.windows, args.blocks, args.heads, args.graph_terms, args.graph_top_k
        ))

        def run_trial(values):
            rate, window, blocks, heads, terms, top_k = values
            name = f"lr-{rate:g}_window-{window}_blocks-{blocks}"
            if list(args.heads) != [3] or list(args.graph_terms) != [3]:
                name += f"_heads-{heads}_ks-{terms}"
            if list(args.graph_top_k) != [0]:
                name += f"_top-{top_k}" if top_k else "_dense"
            directory = args.output / name
            process, _ = start(dict(zip(config_keys, values)), directory, prepared, preprocessing)
            return process.wait(), directory

        results = []
        failed = []
        parallelism = min(args.parallel or len(grid), len(grid))
        with ThreadPoolExecutor(max_workers=parallelism) as executor:
            for future in as_completed([executor.submit(run_trial, values) for values in grid]):
                exit_code, directory = future.result()
                if exit_code:
                    failed.append(str(directory / "training.log"))
                    continue
                result = json.loads((directory / "metrics.json").read_text())
                results.append({key: result[key] for key in (*config_keys, "graph_edges", "best")})
                print(f"{directory.name} best validation RMSE {result['best']['validation_rmse']:.4f}", flush=True)
        if failed:
            raise RuntimeError(f"{len(failed)} trials failed. Check {', '.join(failed)}")

        results.sort(key=lambda trial: trial["best"]["validation_rmse"])
        winner = results[0]
        summary = {
            "seed": args.seed, "batch_size": BATCH_SIZE,
            "fit_vehicles": len(fit_ids), "validation_vehicles": len(validation_ids), "test_vehicles": len(test_ids),
            "validation_windows": int(eligible_readouts(
                readouts.loc[readouts[ID].isin(validation_ids)], args.min_history_frames,
            ).sum()),
            "min_history_frames": args.min_history_frames,
            "complete_case_telemetry": args.complete_case_telemetry,
            "adjacency": str(args.fd001_style_adjacency.resolve()) if refit_adjacency is not None else "pearson",
            "parallelism": parallelism,
            "validation_only": args.validation_only,
            "trials": results, "winner": winner,
        }
        write_json(args.output / "summary.json", summary)
        if args.validation_only:
            print(json.dumps(summary, indent=2), flush=True)
            return

        train = readouts.loc[readouts[ID].isin(fit_ids | validation_ids)]
        test = readouts.loc[readouts[ID].isin(test_ids)]
        prepared = work / "test.npz"
        preprocessing = args.output / "preprocessing.json"
        write_json(preprocessing, prepare_data(
            prepared, train, test, columns, adjacency=refit_adjacency,
            min_history_frames=args.min_history_frames,
        ))
        process, directory = start(
            winner, args.output / "winner", prepared, preprocessing, winner["best"]["half_epoch"],
        )
        if process.wait():
            raise RuntimeError(f"Winner refit failed. Check {directory / 'training.log'}")
        result = json.loads((directory / "metrics.json").read_text())
        test = test.loc[eligible_readouts(test, args.min_history_frames)]
        test[[ID, TIME, "rul"]].assign(predicted_rul=np.load(work / "predictions.npy")).to_csv(
            directory / "test_predictions.csv", index=False
        )
        summary["winner_test"] = {key: result[key] for key in ("test_mse", "test_rmse", "graph_edges")}
        summary["winner_test"]["test_windows"] = len(test)
        summary["winner_test"]["test_vehicles_with_predictions"] = int(test[ID].nunique())
        write_json(args.output / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "scania" / "dataset")
    parser.add_argument("--split", type=Path, default=ROOT / "results/scania_rul/gcpatr/split.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/scania_rul/gcpatr_sweep")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--min-history-frames", type=int, default=1)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=LEARNING_RATES)
    parser.add_argument("--windows", type=int, nargs="+", default=WINDOWS)
    parser.add_argument("--blocks", type=int, nargs="+", default=(3,))
    parser.add_argument("--heads", type=int, nargs="+", default=(3,))
    parser.add_argument("--graph-terms", type=int, nargs="+", default=(3,), help="Chebyshev term counts (Ks)")
    parser.add_argument("--graph-top-k", type=int, nargs="+", default=(0,),
                        help="Symmetrized top-k Pearson neighbors. Use 0 for the full graph.")
    parser.add_argument("--parallel", type=int, help="Maximum number of concurrent GPU workers")
    parser.add_argument("--complete-case-telemetry", action="store_true")
    parser.add_argument("--fd001-style-adjacency", type=Path)
    parser.add_argument("--validation-only", action="store_true", help="Save best validation checkpoints without refitting")
    parser.add_argument("--gpu-memory-mb", type=int, default=1800)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--worker-blocks", type=int, default=3, help=argparse.SUPPRESS)
    parser.add_argument("--worker-heads", type=int, default=3, help=argparse.SUPPRESS)
    parser.add_argument("--worker-graph-terms", type=int, default=3, help=argparse.SUPPRESS)
    parser.add_argument("--worker-graph-top-k", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--prepared", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--preprocessing", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--test-prepared", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--refit-half-epochs", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if min(args.epochs, args.patience, args.min_history_frames) < 1 or args.gpu_memory_mb < 0:
        parser.error("Use positive epochs, patience, and minimum history, and a nonnegative GPU memory limit")
    if args.parallel is not None and args.parallel < 1:
        parser.error("--parallel must be positive")
    if args.fd001_style_adjacency is not None and len(args.windows) != 1:
        parser.error("The saved FD001-style graph must be used with its single construction window")
    if any(k < 0 for k in args.graph_top_k) or len(set(args.graph_top_k)) != len(args.graph_top_k):
        parser.error("--graph-top-k values must be nonnegative and distinct")
    if args.fd001_style_adjacency is not None and any(args.graph_top_k):
        parser.error("--graph-top-k selects Pearson edges and cannot be combined with an FD001-style matrix")
    for values in (args.learning_rates, args.windows, args.blocks, args.heads, args.graph_terms):
        if any(not np.isfinite(value) or value <= 0 for value in values) or len(set(values)) != len(values):
            parser.error("Sweep parameter values must be positive and distinct")
    if args.worker:
        if args.test_prepared is not None and (not args.validation_only or args.refit_half_epochs):
            parser.error("A separate worker test requires validation checkpoint selection")
        worker(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
