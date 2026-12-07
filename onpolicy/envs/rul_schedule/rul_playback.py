"""Load cached FD001 predictions for the async C-MAPSS simulator."""

from functools import lru_cache
from pathlib import Path

import numpy as np

MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
ENGINE_COUNT = 100
WINDOW = 40
WARMUP_RUL = 125.0
PLAYBACK = MODELS_DIR / "cmapss_rul_playback" / "fd001.npz"


@lru_cache(maxsize=2)
def load_trajectories(historical=False):
    if not PLAYBACK.is_file():
        raise FileNotFoundError(
            f"{PLAYBACK} is missing. Generate it with "
            "python -m onpolicy.envs.rul_schedule.export_rul"
        )
    variant = "historical" if historical else "current"
    with np.load(PLAYBACK) as data:
        lengths = data["lengths"]
        predictions = data[variant]
        if (data["window"].item() != WINDOW
                or lengths.shape != (ENGINE_COUNT,)
                or np.any(lengths < 1)
                or int(lengths.sum()) != predictions.size
                or not np.isfinite(predictions).all()):
            raise ValueError(f"Invalid C-MAPSS playback data in {PLAYBACK}")
    predictions.setflags(write=False)
    return tuple(np.split(predictions, np.cumsum(lengths)[:-1]))
