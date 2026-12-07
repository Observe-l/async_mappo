"""Apply the saved Scania preprocessing and GCPATr model."""

import json

import numpy as np
from tensorflow import keras

from onpolicy.envs.rul_schedule.rul_gen import GCPATr


class Predictor:
    def __init__(self, directory, initial_rul=200.0):
        prep = json.loads((directory / "preprocessing.json").read_text())
        metrics = json.loads((directory / "metrics.json").read_text())
        self.feature_columns = prep["feature_columns"]
        self.feature_mean = np.asarray(prep["mean"])
        self.feature_scale = np.asarray(prep["scale"])
        self.target_mean = prep["target_mean"]
        self.target_scale = prep["target_scale"]
        self.window = metrics["window"]
        self.initial_rul = initial_rul
        self.model = keras.models.load_model(
            directory / "model.keras", custom_objects={"GCPATr": GCPATr}, compile=False,
        )
        if (self.model.seq_len, self.model.num_features) != (self.window, len(self.feature_columns)):
            raise ValueError("Scania checkpoint and preprocessing dimensions disagree")

    def predict(self, obs):
        if len(obs) < self.window:
            return self.initial_rul
        raw = np.concatenate(obs[-self.window:], axis=0)
        return float(self.predict_windows(raw[None, ...])[0])

    def predict_windows(self, windows):
        standardized = ((windows - self.feature_mean) / self.feature_scale).astype(np.float32)
        normalized = self.model(standardized, training=False).numpy().reshape(-1).astype(np.float64)
        predictions = np.maximum(0.0, normalized * self.target_scale + self.target_mean)
        if not np.isfinite(predictions).all():
            raise ValueError("Scania model returned a nonfinite RUL prediction")
        return predictions
