"""Reproduce the Random Forest result in CoPAL Table 2 for Scania Component X."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import pandas as pd
from crepes import ConformalPredictiveSystem, WrapRegressor
from crepes.extras import DifficultyEstimator, binning
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from scania.train_rul import ROOT


def upstream_functions(source):
    names = {
        "join_op_tte_prep2", "X_y_split", "conformal_prediction",
        "sample_selection", "split_df",
    }
    parsed = ast.parse(source.read_text(), filename=str(source))
    functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != names:
        raise ValueError("CoPAL source is missing a required function")
    namespace = {
        "pd": pd, "np": np, "WrapRegressor": WrapRegressor, "DifficultyEstimator": DifficultyEstimator,
        "ConformalPredictiveSystem": ConformalPredictiveSystem, "binning": binning,
        "num_vehicle_selection": 226, "data_fraction": 1,
        "pool_percentage": 0.60, "train_percentage": 0.01, "test_percentage": 0.25, "cal_percentage": 0.14,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


def load_data(directory, namespace):
    tte = pd.read_csv(directory / "train_tte.csv")
    repaired = tte.loc[tte["in_study_repair"].eq(1), "vehicle_id"]
    with pd.read_csv(directory / "train_operational_readouts.csv", chunksize=50_000) as chunks:
        readouts = pd.concat([chunk.loc[chunk["vehicle_id"].isin(repaired)] for chunk in chunks], ignore_index=True)
    np.random.seed(1)
    return namespace["join_op_tte_prep2"](readouts, tte)


def initialize(source, data, output, jobs):
    global copal, dataset, result_dir, forest_jobs
    copal = upstream_functions(source)
    dataset, result_dir, forest_jobs = data, output, jobs


def run_seed(seed):
    # Restart the tie-breaking stream for each independently reproduced fold.
    np.random.seed(seed)
    copal["random_state"] = seed
    pool, train, test, cal = copal["split_df"](dataset)
    test_x, test_y = copal["X_y_split"](test)
    cal_x, cal_y = copal["X_y_split"](cal)
    copal.update(
        X_test=test_x, y_test=test_y, X_cal=cal_x.to_numpy(dtype=float), y_cal=cal_y.to_numpy().ravel()
    )
    subset_ids = [set(frame.vehicle_id) for frame in (pool, train, test, cal)]
    if sum(map(len, subset_ids)) != len(set.union(*subset_ids)):
        raise ValueError("Vehicle IDs overlap across CoPAL partitions")

    history = []
    for iteration in range(5):
        started = time.monotonic()
        forest = RandomForestRegressor(random_state=seed, n_jobs=forest_jobs)
        if iteration < 4:
            intervals, _ = copal["conformal_prediction"](forest, train, pool, regressor="norm_Mondrian_CPS")
        else:
            # Conformal intervals do not change the point predictions being scored.
            x, y = copal["X_y_split"](train)
            forest.fit(x.to_numpy(dtype=float), y.to_numpy().ravel())
        rmse = float(mean_squared_error(test_y, forest.predict(test_x.to_numpy(dtype=float)), squared=False))
        entry = {
            "iteration": iteration, "train_vehicles": int(train.vehicle_id.nunique()),
            "train_readouts": len(train), "rmse": rmse, "seconds": round(time.monotonic() - started, 1),
        }
        if iteration < 4:
            old_ids = set(train.vehicle_id)
            train, pool = copal["sample_selection"](intervals, pool, train, policy="most_uncertain")
            selected = sorted(set(train.vehicle_id) - old_ids)
            if len(selected) != 226:
                raise ValueError(f"Expected 226 selected vehicles, got {len(selected)}")
            entry["selected_vehicle_ids"] = selected
        history.append(entry)
        result = {"seed": seed, "test_vehicles": len(subset_ids[2]), "test_readouts": len(test), "history": history}
        (result_dir / f"seed-{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"seed={seed} iteration={iteration} train={entry['train_vehicles']} RMSE={rmse:.6f} "
              f"seconds={entry['seconds']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Path to the upstream CoPAL_Share.py")
    parser.add_argument("--dataset", type=Path, default=ROOT / "scania" / "dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "scania_rul" / "copal_reproduction")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--forest-jobs", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.workers <= 5 or args.forest_jobs <= 0:
        parser.error("Use 1–5 workers and positive forest jobs")
    data = load_data(args.dataset, upstream_functions(args.source))
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    print(f"CoPAL cohort: {data.vehicle_id.nunique()} vehicles, {len(data)} readouts", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=get_context("fork"), initializer=initialize,
        initargs=(args.source, data, args.output, args.forest_jobs),
    ) as executor:
        for future in as_completed([executor.submit(run_seed, seed) for seed in range(1, 6)]):
            results.append(future.result())
    results.sort(key=lambda entry: entry["seed"])
    aggregated = []
    for iteration in range(5):
        values = np.array([entry["history"][iteration]["rmse"] for entry in results])
        aggregated.append({
            "iteration": iteration, "train_vehicles": results[0]["history"][iteration]["train_vehicles"],
            "mean_rmse": float(np.mean(values)), "sample_std_rmse": float(np.std(values, ddof=1)),
            "rmse_by_seed": values.tolist(),
        })
    summary = {
        "versions": {name: version(name) for name in ("crepes", "scikit-learn", "scipy", "pandas", "numpy")},
        "vehicles": int(data.vehicle_id.nunique()), "readouts": len(data),
        "published_iteration_4_rmse": 59.93, "iterations": aggregated,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
