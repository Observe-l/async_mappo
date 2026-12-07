"""Export numbered Scania test trajectories for the scheduling environment."""

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "models/scania_gcpatr"
DATA_DIR = ROOT / "models/scania_vehicle_data"
RUL_DIR = ROOT / "models/scania_rul_playback"
TICKS_PER_TIME_STEP = 600


def export(dataset, model_dir, output):
    from scania.train_rul import EVENT_TIME, ID, TIME, load_trajectories, vehicle_split

    prep = json.loads((model_dir / "preprocessing.json").read_text())
    metrics = json.loads((model_dir / "metrics.json").read_text())
    rows, _ = load_trajectories(
        dataset, complete_case_telemetry=True, min_vehicle_readouts=metrics["minimum_vehicle_readouts"],
    )
    _, test_ids, _, _ = vehicle_split(rows[ID].unique(), metrics["seed"], model_dir / "split.json")
    test = rows.loc[rows[ID].isin(test_ids)]
    output.mkdir(parents=True, exist_ok=True)
    columns = prep["feature_columns"]
    for number, (vehicle_id, trajectory) in enumerate(test.groupby(ID, sort=True), 1):
        time = trajectory[TIME].to_numpy()
        repair_time = trajectory[EVENT_TIME].iloc[0]
        np.savez_compressed(
            output / f"vehicle_{number}.npz", vehicle_id=vehicle_id,
            telemetry=trajectory[columns].to_numpy(dtype=np.float32), time_step=time,
            repair_time=repair_time,
        )
    manifest = {
        "partition": "test", "vehicle_count": len(test_ids), "feature_columns": columns,
        "ticks_per_time_step": TICKS_PER_TIME_STEP,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {len(test_ids)} Scania test vehicles to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "scania/dataset")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    export(args.dataset, args.model_dir, args.output)


if __name__ == "__main__":
    main()
