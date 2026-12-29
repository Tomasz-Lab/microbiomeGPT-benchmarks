from pathlib import Path
from typing import Any

import numpy as np
from catboost import CatBoostClassifier

from mgptbench.models.classifiers.base import Classifier

MODEL_FILENAME = "model.cbm"


class CatBoost(Classifier):
    library = "catboost"

    def __init__(self, layout: dict[str, dict], **params: Any) -> None:
        super().__init__(layout)
        self.model = CatBoostClassifier(**params)

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def _predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X))

    def _save(self, directory: Path) -> None:
        self.model.save_model(directory / MODEL_FILENAME)

    def _load(self, directory: Path) -> None:
        self.model.load_model(directory / MODEL_FILENAME)
