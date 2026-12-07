"""Batch GCPATr inference for the 100 FD001 simulator engines."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .rul_playback import ENGINE_COUNT, MODELS_DIR, PLAYBACK, WARMUP_RUL, WINDOW


def export():
    from .rul_gen import predictor

    readings = []
    windows = []
    for engine in range(1, ENGINE_COUNT + 1):
        with np.load(MODELS_DIR / "cisco_engine_data" / f"engine_{engine}.npz") as data:
            telemetry = data["arr_0"]
        if telemetry.ndim != 2 or not len(telemetry) or not np.isfinite(telemetry).all():
            raise ValueError(f"Invalid FD001 telemetry for engine {engine}")
        readings.append(telemetry)
        windows.extend(telemetry[end - WINDOW:end] for end in range(WINDOW, len(telemetry) + 1))
    inputs = np.asarray(windows)
    estimator = predictor(lookback_window=WINDOW)
    lengths = np.array([len(engine) for engine in readings])
    playback = {}

    for variant in ("current", "historical"):
        estimator.model.historical_attention = variant == "historical"
        predictions = np.concatenate([
            estimator.model(inputs[i:i + 256], training=False).numpy()[:, 0]
            for i in range(0, len(inputs), 256)
        ])
        if not np.isfinite(predictions).all():
            raise ValueError(f"Non-finite RUL predictions in {variant} mode")
        trajectories = []
        offset = 0
        for telemetry in readings:
            trajectory = np.full(len(telemetry), WARMUP_RUL, dtype=np.float32)
            count = max(0, len(telemetry) - WINDOW + 1)
            trajectory[WINDOW - 1:] = predictions[offset:offset + count]
            for end in {WINDOW, len(telemetry)}:
                if end >= WINDOW:
                    online = estimator.predict([row[None, :] for row in telemetry[end - WINDOW:end]])
                    np.testing.assert_allclose(trajectory[end - 1], online, atol=2e-4, rtol=1e-5)
            trajectories.append(trajectory)
            offset += count
        playback[variant] = np.concatenate(trajectories)

    PLAYBACK.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PLAYBACK.parent) as temporary:
        staged = Path(temporary) / PLAYBACK.name
        np.savez_compressed(staged, lengths=lengths, window=WINDOW, **playback)
        staged.replace(PLAYBACK)
    print(f"Exported {len(inputs)} predictions per mode for {ENGINE_COUNT} engines to {PLAYBACK}")


if __name__ == "__main__":
    export()
