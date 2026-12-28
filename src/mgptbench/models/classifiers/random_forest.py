"""[purbancz] Random Forest baseline - ADR 0015."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from mgptbench.models.classifiers.base import Classifier

MODEL_FILENAME = "model.joblib"


class RandomForest(Classifier):
    library = "scikit-learn"

    def __init__(self, layout: dict[str, dict], **params: Any) -> None:
        """[purbancz] params: arguments of scikit-learn's RandomForestClassifier."""
        super().__init__(layout)
        self.model = RandomForestClassifier(**params)

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def _predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X))

    def _save(self, directory: Path) -> None:
        joblib.dump(self.model, directory / MODEL_FILENAME)

    def _load(self, directory: Path) -> None:
        self.model = joblib.load(directory / MODEL_FILENAME)
