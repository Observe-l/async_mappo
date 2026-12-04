"""Train matched Scania regressors. Run from the repository with python -m scania.train_rul."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ID = "vehicle_id"
TIME = "time_step"
EVENT_TIME = "length_of_study_time_step"
FD001_COVARIANCE_DIVISOR = 10_000.0
FD001_SIGMA_SQUARED = 0.1
FD001_EDGE_THRESHOLD = 0.5


def load_trajectories(dataset_dir, complete_case_telemetry=False, *, min_vehicle_readouts=1):
    tte = pd.read_csv(dataset_dir / "train_tte.csv")
    events = tte.loc[tte["in_study_repair"].eq(1), [ID, EVENT_TIME]]
    event_ids = pd.Index(events[ID])
    if not event_ids.is_unique:
        raise ValueError("Vehicle IDs in the repair table must be unique")

    with pd.read_csv(dataset_dir / "train_operational_readouts.csv", chunksize=50_000) as chunks:
        readouts = pd.concat([chunk.loc[chunk[ID].isin(event_ids)] for chunk in chunks], ignore_index=True)
    readouts = readouts.merge(events, on=ID, validate="many_to_one").sort_values([ID, TIME])
    if not event_ids.sort_values().equals(pd.Index(readouts[ID].unique())):
        raise ValueError("At least one repaired vehicle has no operational readouts")
    if complete_case_telemetry:
        readouts = readouts.dropna()
    if readouts[[TIME, EVENT_TIME]].isna().any().any() or readouts.duplicated([ID, TIME]).any():
        raise ValueError("Readout times must be present and unique per vehicle")

    sensor_columns = [column for column in readouts if column not in (ID, TIME, EVENT_TIME)]
    readouts["rul"] = readouts[EVENT_TIME] - readouts[TIME]
    if not np.isfinite(readouts["rul"]).all() or (readouts["rul"] < 0).any():
        raise ValueError("Every readout must have a finite, nonnegative time to repair")

    if min_vehicle_readouts > 1:
        vehicle_sizes = readouts.groupby(ID)[TIME].transform("size")
        readouts = readouts.loc[vehicle_sizes.ge(min_vehicle_readouts)]

    if complete_case_telemetry:
        return readouts, sensor_columns

    readouts["readout_gap"] = readouts.groupby(ID)[TIME].diff().fillna(0)
    # Forward fill within each vehicle using only readings available at that time.
    readouts[sensor_columns] = readouts.groupby(ID)[sensor_columns].ffill()
    return readouts, sensor_columns + [TIME, "readout_gap"]


def fit_preprocessing(rows, columns):
    values = rows[columns].to_numpy(dtype=np.float32)
    medians = np.nanmedian(values, axis=0)
    if not np.isfinite(medians).all():
        raise ValueError("Training features must have at least one finite observation per column")
    values = np.where(np.isfinite(values), values, medians)
    scales = values.std(axis=0, dtype=np.float64)
    return {
        "feature_columns": columns,
        "median": medians.tolist(),
        "mean": values.mean(axis=0, dtype=np.float64).tolist(),
        "scale": np.where(scales > 0, scales, 1).tolist(),
        "target_mean": float(rows["rul"].mean()),
        "target_scale": float(rows["rul"].std(ddof=0)),
    }


def features(rows, prep):
    values = rows[prep["feature_columns"]].to_numpy(dtype=np.float32)
    filled = np.where(np.isfinite(values), values, prep["median"])
    return ((filled - prep["mean"]) / prep["scale"]).astype(np.float32)


def eligible_readouts(rows, min_history_frames):
    return rows.groupby(ID, sort=False).cumcount().ge(min_history_frames - 1)


def fit_window_preprocessing(rows, columns, min_history_frames):
    prep = fit_preprocessing(rows, columns)
    if min_history_frames > 1:
        targets = rows.loc[eligible_readouts(rows, min_history_frames), "rul"]
        if targets.empty or targets.std(ddof=0) <= 0:
            raise ValueError("Eligible training RUL must have positive variance")
        prep.update(target_mean=float(targets.mean()), target_scale=float(targets.std(ddof=0)))
    return prep


def window_data(rows, prep):
    matrix = features(rows, prep)
    index = np.arange(len(rows))
    starts = index - rows.groupby(ID).cumcount().to_numpy()
    targets = ((rows["rul"].to_numpy() - prep["target_mean"]) / prep["target_scale"]).astype(np.float32)
    return matrix, starts, targets[:, None]


def windows(rows, prep, length):
    matrix, starts, targets = window_data(rows, prep)
    # Repeat the first available frame on the left for short histories.
    indices = np.maximum(np.arange(len(matrix))[:, None] + np.arange(1 - length, 1), starts[:, None])
    return matrix[indices], targets


def feature_graph(rows, prep):
    matrix = features(rows, prep).astype(np.float64)
    centered = matrix - matrix.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    normalized = centered / np.where(norms > 0, norms, 1)
    correlation = np.abs(normalized.T @ normalized).clip(0, 1)
    np.fill_diagonal(correlation, 0)
    return correlation


def top_k_feature_graph(adjacency, k):
    if not 1 <= k < len(adjacency):
        raise ValueError("Top-k must be between 1 and one fewer than the number of features")
    scores = adjacency.copy()
    np.fill_diagonal(scores, -np.inf)
    neighbors = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    selected = np.zeros(adjacency.shape, dtype=bool)
    np.put_along_axis(selected, neighbors, True, axis=1)
    return np.where(selected | selected.T, adjacency, 0.0)


def fd001_style_graph(sequences):
    frames = sequences.reshape(-1, sequences.shape[-1])
    covariance = np.cov(frames, rowvar=False)
    weights = np.exp(-np.square(covariance / FD001_COVARIANCE_DIVISOR) / FD001_SIGMA_SQUARED)
    weights[weights < FD001_EDGE_THRESHOLD] = 0
    np.fill_diagonal(weights, 0)
    return covariance, weights


def load_fd001_style_adjacency(path, columns, window, train_ids):
    meta = json.loads(path.with_name("metadata.json").read_text())
    graph_split = json.loads(Path(meta["split"]).read_text())
    if meta["feature_columns"] != columns or meta["window"] != window:
        raise ValueError("Graph feature order and window must match the training configuration")
    if set(graph_split["train"]) != set(train_ids):
        raise ValueError("Graph training vehicles must match the current training split")
    adjacency = np.load(path)
    if (adjacency.shape != (len(columns), len(columns)) or not np.isfinite(adjacency).all()
            or not np.array_equal(adjacency, adjacency.T)
            or np.any(adjacency < 0) or np.any(np.diag(adjacency))):
        raise ValueError("Expected a finite, symmetric, nonnegative adjacency with a zero diagonal")
    return adjacency


def train_transformer(train, validation, args, epochs, output_dir=None, test=None):
    import torch
    from onpolicy.envs.transformer_schedule.cmapss_transformer_model import (
        CmapssTransformerConfig,
        CmapssTransformerRegressor,
    )

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    config = CmapssTransformerConfig(input_dim=train[0].shape[-1], seq_len=args.window)
    model = CmapssTransformerRegressor(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    dataset = tuple(torch.from_numpy(array).to(device) for array in train)
    history = []
    best_epoch = 0
    best_val = float("inf")

    @torch.inference_mode()
    def predict(inputs):
        model.eval()
        return np.concatenate([
            model(torch.from_numpy(chunk).to(device)).cpu().numpy()
            for chunk in np.array_split(inputs, range(args.batch_size, len(inputs), args.batch_size))
        ])

    for epoch in range(1, epochs + 1):
        model.train()
        squared_error = torch.zeros((), device=device)
        for indices in torch.randperm(len(dataset[0]), device=device).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(dataset[0][indices])
            loss = torch.nn.functional.mse_loss(prediction, dataset[1][indices])
            loss.backward()
            optimizer.step()
            squared_error += loss.detach() * len(indices)
        train_mse = squared_error.item() / len(dataset[0])
        val_mse = None if validation is None else float(np.mean((predict(validation[0]) - validation[1]) ** 2))
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse})
        print(f"transformer {epoch}/{epochs} train={train_mse:.6f} val={val_mse}", flush=True)
        if val_mse is not None and val_mse < best_val:
            best_epoch, best_val = epoch, val_mse
        if validation is not None and epoch - best_epoch >= args.patience:
            break

    if output_dir is not None:
        torch.save({"config": asdict(config), "state_dict": model.state_dict()}, output_dir / "model.pt")
        return predict(test), history
    return best_epoch, history


def make_gcpatr(num_features, window, adjacency, learning_rate, seed, keras_jit,
                 blocks=3, heads=3, graph_terms=3):
    import tensorflow as tf
    from onpolicy.envs.rul_schedule.rul_gen import GCPATr

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = GCPATr(
        num_features=num_features, seq_len=window, num_attn_heads=heads,
        hidden_layer_dim=32, num_transformer_blocks=blocks, adjacency=adjacency, graph_terms=graph_terms,
    )
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=0.01),
        loss="mse", jit_compile=keras_jit,
    )
    return model


def train_gcpatr(train, validation, args, epochs, adjacency, output_dir=None, test=None):
    import tensorflow as tf

    model = make_gcpatr(
        train[0].shape[-1], args.window, adjacency, args.learning_rate, args.seed, args.keras_jit
    )

    def batches(arrays, shuffle=False):
        dataset = tf.data.Dataset.from_tensor_slices(arrays)
        if shuffle:
            dataset = dataset.shuffle(len(arrays[0]), seed=args.seed)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 4
        return dataset.batch(args.batch_size).with_options(options).prefetch(2)

    callbacks = []
    if validation is not None:
        callbacks.append(tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience))
    history = model.fit(
        batches(train, shuffle=True),
        validation_data=None if validation is None else batches(validation),
        epochs=epochs, verbose=2, callbacks=callbacks,
    ).history
    if output_dir is not None:
        model.save(output_dir / "model.keras")
        return model.predict(batches(test), verbose=0), history
    return int(np.argmin(history["val_loss"])) + 1, history


def vehicle_split(vehicle_ids, seed, split_file):
    if split_file is not None:
        split = json.loads(split_file.read_text())
        present = set(vehicle_ids)
        train, test, fit, val = (
            np.array([vehicle for vehicle in split[key] if vehicle in present], dtype=np.int64)
            for key in ("train", "test", "epoch_selection_train", "epoch_selection_validation")
        )
        if not all(len(part) and len(part) == len(set(part)) for part in (train, test, fit, val)):
            raise ValueError("Every saved split partition must contain unique vehicles")
        if set(train) & set(test) or set(train) | set(test) != present:
            raise ValueError("Saved train and test partitions must cover all retained vehicles without overlap")
        if set(fit) & set(val) or set(fit) | set(val) != set(train):
            raise ValueError("Saved fit and validation partitions must cover all retained training vehicles")
        return train, test, fit, val

    vehicle_ids = np.random.default_rng(seed).permutation(vehicle_ids)
    train_count = len(vehicle_ids) * 3 // 4
    train_ids, test_ids = vehicle_ids[:train_count], vehicle_ids[train_count:]
    val_count = max(1, round(train_count * 0.1))
    return train_ids, test_ids, train_ids[val_count:], train_ids[:val_count]


def run(args):
    readouts, columns = load_trajectories(args.dataset, args.complete_case_telemetry)
    train_ids, test_ids, fit_ids, val_ids = vehicle_split(readouts[ID].unique(), args.seed, args.split)
    new_adjacency = None
    if args.fd001_style_adjacency is not None:
        new_adjacency = load_fd001_style_adjacency(
            args.fd001_style_adjacency, columns, args.window, train_ids
        )
    fit_rows = readouts.loc[readouts[ID].isin(fit_ids)]
    val_rows = readouts.loc[readouts[ID].isin(val_ids)]
    train_rows = readouts.loc[readouts[ID].isin(train_ids)]
    test_rows = readouts.loc[readouts[ID].isin(test_ids)]
    print(f"{len(train_ids)} train vehicles, {len(test_ids)} test vehicles, {len(columns)} features", flush=True)

    out = args.output / args.model
    out.mkdir(parents=True, exist_ok=True)
    prep = fit_preprocessing(fit_rows, columns)
    fit = windows(fit_rows, prep, args.window)
    val = windows(val_rows, prep, args.window)
    if args.model == "transformer":
        best_epoch, selection = train_transformer(fit, val, args, args.epochs)
    else:
        if new_adjacency is None:
            fit_graph = feature_graph(fit_rows, prep)
        else:
            _, fit_graph = fd001_style_graph(fit[0])
        best_epoch, selection = train_gcpatr(fit, val, args, args.epochs, fit_graph)
    if best_epoch < 1:
        raise RuntimeError("Validation produced no finite checkpoint")
    del fit, val

    # Refit from initialization using all training vehicles with the selected epoch count.
    print(f"Refitting {args.model} for {best_epoch} epochs on all training vehicles", flush=True)
    prep = fit_preprocessing(train_rows, columns)
    train = windows(train_rows, prep, args.window)
    test, _ = windows(test_rows, prep, args.window)
    if args.model == "transformer":
        predicted, refit = train_transformer(train, None, args, best_epoch, out, test)
    else:
        refit_graph = feature_graph(train_rows, prep) if new_adjacency is None else new_adjacency
        predicted, refit = train_gcpatr(
            train, None, args, best_epoch, refit_graph, out, test
        )

    predictions = predicted.flatten().astype(np.float64) * prep["target_scale"] + prep["target_mean"]
    predictions = predictions.clip(min=0)
    residuals = predictions - test_rows["rul"].to_numpy()
    if not np.isfinite(residuals).all():
        raise RuntimeError("Test predictions must be finite")
    mse = float(np.mean(residuals ** 2))
    metrics = {
        "model": args.model,
        "seed": args.seed,
        "window": args.window,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "selected_epoch": best_epoch,
        "features": len(columns),
        "complete_case_telemetry": args.complete_case_telemetry,
        "train_vehicles": len(train_ids),
        "test_vehicles": len(test_ids),
        "train_windows": len(train_rows),
        "test_windows": len(test_rows),
        "test_mse": mse,
        "test_rmse": mse ** 0.5,
        "mse_unit": "Scania time_step squared",
        "rmse_unit": "Scania time_step",
    }
    if args.fd001_style_adjacency is not None:
        metrics["adjacency"] = str(args.fd001_style_adjacency.resolve())
    payloads = {
        "metrics.json": metrics,
        "preprocessing.json": prep,
        "split.json": {
            "train": train_ids.tolist(), "test": test_ids.tolist(),
            "epoch_selection_train": fit_ids.tolist(), "epoch_selection_validation": val_ids.tolist(),
        },
        "history.json": {"epoch_selection": selection, "refit": refit},
    }
    for name, payload in payloads.items():
        (out / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    test_rows[[ID, TIME, "rul"]].assign(predicted_rul=predictions).to_csv(
        out / "test_predictions.csv", index=False
    )
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("transformer", "gcpatr"))
    parser.add_argument("--dataset", type=Path, default=ROOT / "scania" / "dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "scania_rul")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", type=Path, help="Reuse a saved vehicle split for the retained cohort")
    parser.add_argument("--complete-case-telemetry", action="store_true",
                        help="Drop incomplete readouts and use only raw telemetry as input features")
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--keras-jit", action="store_true", help="Enable TensorFlow XLA compilation")
    parser.add_argument("--fd001-style-adjacency", type=Path,
                        help="Use a saved FD001-style graph for GCPATr refit and rebuild it on fit vehicles for validation")
    args = parser.parse_args()
    if args.fd001_style_adjacency is not None and args.model != "gcpatr":
        parser.error("--fd001-style-adjacency requires --model gcpatr")
    for name in ("window", "epochs", "patience", "batch_size", "learning_rate"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    run(args)


if __name__ == "__main__":
    main()
