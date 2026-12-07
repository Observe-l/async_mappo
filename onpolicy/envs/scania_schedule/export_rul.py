"""Batch GCPATr inference into numbered scalar Scania RUL trajectories."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .trajectories import DATA_DIR, MODEL_DIR, RUL_DIR, TICKS_PER_TIME_STEP


def export(telemetry_dir, model_dir, output):
    from .rul import Predictor

    source = json.loads((telemetry_dir / "manifest.json").read_text())
    predictor = Predictor(model_dir)
    if (source["feature_columns"] != predictor.feature_columns
            or source["ticks_per_time_step"] != TICKS_PER_TIME_STEP):
        raise ValueError("Scania telemetry does not match the model feature order or simulation clock")
    expected_ids = set(json.loads((model_dir / "split.json").read_text())["test"])
    if source["vehicle_count"] != len(expected_ids):
        raise ValueError("Scania telemetry does not match the test split")

    vehicles, windows = [], []
    for number in range(1, source["vehicle_count"] + 1):
        with np.load(telemetry_dir / f"vehicle_{number}.npz") as data:
            vehicle_id = int(data["vehicle_id"])
            time = data["time_step"]
            repair = data["repair_time"].item()
            readings = data["telemetry"]
        if (vehicle_id not in expected_ids or len(time) < predictor.window
                or readings.shape != (len(time), len(predictor.feature_columns))
                or not np.isfinite(time).all() or not np.isfinite(readings).all()
                or not np.isfinite(repair) or np.any(np.diff(time) <= 0) or repair < time[-1]):
            raise ValueError(f"Invalid or duplicate Scania test trajectory {vehicle_id}")
        expected_ids.remove(vehicle_id)
        vehicles.append((vehicle_id, time, repair))
        windows.extend(readings[end - predictor.window:end] for end in range(predictor.window, len(time) + 1))
    raw = np.asarray(windows)
    predictions = np.concatenate([
        predictor.predict_windows(raw[start:start + 256]) for start in range(0, len(raw), 256)
    ])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "playback"
        staged.mkdir()
        offset = 0
        for number, (vehicle_id, time, repair) in enumerate(vehicles, 1):
            rul = np.full(len(time), np.nan)
            start = predictor.window - 1
            count = len(time) - start
            rul[start:] = predictions[offset:offset + count]
            offset += count
            np.savez_compressed(staged / f"vehicle_{number}.npz", vehicle_id=vehicle_id,
                                time_step=time, repair_time=repair, predicted_rul=rul)
        manifest = {
            "partition": "test", "vehicle_count": len(vehicles), "window": predictor.window,
            "prediction_count": len(predictions), "ticks_per_time_step": TICKS_PER_TIME_STEP,
            "model_sha256": hashlib.sha256((model_dir / "model.keras").read_bytes()).hexdigest(),
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(output)
    print(f"Exported {len(predictions)} RUL predictions for {len(vehicles)} vehicles to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output", type=Path, default=RUL_DIR)
    args = parser.parse_args()
    export(args.telemetry_dir, args.model_dir, args.output)


if __name__ == "__main__":
    main()
