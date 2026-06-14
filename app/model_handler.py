import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path("models/model_v1.joblib")
DEFAULT_COLUMNS_PATH = Path("models/feature_columns.json")


class ModelHandler:
    """Loads a saved sklearn pipeline and prepares JSON input for inference."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, columns_path: str | Path = DEFAULT_COLUMNS_PATH):
        self.model_path = Path(model_path)
        self.columns_path = Path(columns_path)
        self.model = self._load_model()
        self.feature_columns = self._load_feature_columns()

    def _load_model(self) -> Any:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}. Run `python src/train_model.py` first."
            )
        LOGGER.info("Loading model from %s", self.model_path)
        return joblib.load(self.model_path)

    def _load_feature_columns(self) -> List[str]:
        if not self.columns_path.exists():
            raise FileNotFoundError(
                f"Feature columns file not found: {self.columns_path}. Run training first."
            )
        return json.loads(self.columns_path.read_text(encoding="utf-8"))

    def preprocess(self, data: Dict[str, Any]) -> pd.DataFrame:
        """Convert request JSON to a one-row DataFrame in the training column order."""
        missing = [col for col in self.feature_columns if col not in data]
        if missing:
            raise ValueError(f"Missing required features: {missing}")

        extra = [key for key in data.keys() if key not in self.feature_columns]
        if extra:
            LOGGER.warning("Extra fields ignored: %s", extra)

        row = {col: data[col] for col in self.feature_columns}
        return pd.DataFrame([row], columns=self.feature_columns)

    def predict(self, data: Dict[str, Any]) -> Tuple[int, float]:
        features = self.preprocess(data)
        prediction = int(self.model.predict(features)[0])

        if hasattr(self.model, "predict_proba"):
            probability = float(self.model.predict_proba(features)[0][1])
        else:
            # Fallback. В нормальном проекте лучше использовать модель с predict_proba.
            probability = float(prediction)

        return prediction, probability
