"""Build a Scania telemetry graph using the legacy FD001 edge transform."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scania.train_rul import (
    FD001_COVARIANCE_DIVISOR,
    FD001_EDGE_THRESHOLD,
    FD001_SIGMA_SQUARED,
    ID,
    ROOT,
    fd001_style_graph,
    fit_preprocessing,
    load_trajectories,
    vehicle_split,
    windows,
)


def build_graph(train_rows, columns, window):
    preprocessing = fit_preprocessing(train_rows, columns)
    sequences, _ = windows(train_rows, preprocessing, window)
    covariance, weights = fd001_style_graph(sequences)
    return covariance, weights, len(sequences) * window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "scania" / "dataset")
    parser.add_argument("--split", type=Path, default=ROOT / "results/scania_rul/gcpatr_complete_75_25/gcpatr/split.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/scania_rul/scania_fd001_style_graph")
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()
    if args.window <= 0:
        parser.error("--window must be positive")

    rows, columns = load_trajectories(args.dataset, complete_case_telemetry=True)
    if len(columns) != 105:
        raise ValueError(f"Expected 105 telemetry features, got {len(columns)}")
    train_ids, test_ids, _, _ = vehicle_split(rows[ID].unique(), seed=42, split_file=args.split)
    train = rows.loc[rows[ID].isin(train_ids)]
    covariance, adjacency, frame_count = build_graph(train, columns, args.window)
    off_diagonal = adjacency[np.triu_indices(len(columns), k=1)]
    metadata = {
        "shape": list(adjacency.shape),
        "feature_columns": columns,
        "dataset": str(args.dataset.resolve()),
        "split": str(args.split.resolve()),
        "train_vehicles": len(train_ids),
        "test_vehicles_excluded": len(test_ids),
        "window": args.window,
        "train_windows": len(train),
        "covariance_frames_including_repeated_frames": frame_count,
        "preprocessing": "Drop incomplete rows. Standardize telemetry on training rows. "
                         "Repeat the first available frame on the left of short windows.",
        "covariance": "Sample covariance over all flattened training windows (ddof=1).",
        "covariance_divisor": FD001_COVARIANCE_DIVISOR,
        "sigma_squared": FD001_SIGMA_SQUARED,
        "minimum_retained_weight": FD001_EDGE_THRESHOLD,
        "retained_undirected_edges": int(np.count_nonzero(off_diagonal)),
        "possible_undirected_edges": len(off_diagonal),
        "minimum_off_diagonal_weight": float(off_diagonal.min()),
        "maximum_off_diagonal_weight": float(off_diagonal.max()),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    np.save(args.output / "adjacency.npy", adjacency)
    np.save(args.output / "covariance.npy", covariance)
    pd.DataFrame(adjacency, index=columns, columns=columns).to_csv(args.output / "adjacency.csv",
                                                                  index_label="feature")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(f"Saved {adjacency.shape} adjacency with {metadata['retained_undirected_edges']} edges to {args.output}")


if __name__ == "__main__":
    main()
