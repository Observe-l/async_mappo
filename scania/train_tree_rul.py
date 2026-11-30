"""Train a CoPAL tree regressor on the fixed Scania 75/25 vehicle split."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np

from scania.train_rul import ID, ROOT, TIME, eligible_readouts, load_trajectories, vehicle_split


def run(args):
    if args.model == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(random_state=args.seed, n_jobs=args.jobs)
    else:
        from xgboost import XGBRegressor
        model = XGBRegressor(random_state=args.seed, n_jobs=args.jobs)

    rows, columns = load_trajectories(args.dataset, complete_case_telemetry=True)
    train_ids, test_ids, _, _ = vehicle_split(rows[ID].unique(), args.seed, args.split)
    train = rows.loc[rows[ID].isin(train_ids)]
    test = rows.loc[rows[ID].isin(test_ids)]
    train = train.loc[eligible_readouts(train, args.min_history_frames)]
    test = test.loc[eligible_readouts(test, args.min_history_frames)]
    if train.empty or test.empty:
        raise ValueError("Minimum history must leave eligible readouts in both partitions")
    output = args.output / args.model
    output.mkdir(parents=True, exist_ok=False)
    print(
        f"{args.model}: {train[ID].nunique()} train vehicles ({len(train)} readouts), "
        f"{test[ID].nunique()} test vehicles ({len(test)} readouts), {len(columns)} telemetry features",
        flush=True,
    )

    started = time.monotonic()
    model.fit(train[columns].to_numpy(), train["rul"].to_numpy())
    fit_seconds = time.monotonic() - started
    prediction = model.predict(test[columns].to_numpy()).astype(np.float64)
    squared_errors = (prediction - test["rul"].to_numpy()) ** 2
    if not np.isfinite(squared_errors).all():
        raise RuntimeError("Test predictions must be finite")
    mse = float(np.mean(squared_errors))
    metrics = {
        "model": args.model, "model_seed": args.seed, "n_jobs": args.jobs,
        "package_version": version("scikit-learn" if args.model == "random_forest" else "xgboost"),
        "train_vehicles": train[ID].nunique(), "test_vehicles": test[ID].nunique(),
        "min_history_frames": args.min_history_frames,
        "train_readouts": len(train), "test_readouts": len(test),
        "features": len(columns), "feature_columns": columns, "split": str(args.split.resolve()),
        "fit_seconds": fit_seconds, "test_mse": mse, "test_rmse": mse ** 0.5,
        "mse_unit": "Scania time_step squared", "rmse_unit": "Scania time_step",
    }
    test[[ID, TIME, "rul"]].assign(predicted_rul=prediction).to_csv(output / "test_predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(f"{args.model}: fit={fit_seconds:.1f}s, test MSE={mse:.6f}, RMSE={mse ** 0.5:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("random_forest", "xgboost"))
    parser.add_argument("--dataset", type=Path, default=ROOT / "scania" / "dataset")
    parser.add_argument("--split", type=Path, default=ROOT / "results/scania_rul/gcpatr_complete_75_25/gcpatr/split.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "scania_rul" / "trees_75_25")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-history-frames", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.jobs < 1 or args.min_history_frames < 1:
        parser.error("Jobs and minimum history frames must be positive")
    run(args)


if __name__ == "__main__":
    main()
