from pathlib import Path
from typing import Any

import numpy as np
from tabicl import TabICLClassifier

from mgptbench.models.classifiers.base import Classifier

MODEL_FILENAME = "model.pkl"


class TabICL(Classifier):
    library = "tabicl"

    def __init__(self, layout: dict[str, dict], **params: Any) -> None:
        super().__init__(layout)
        self.model = TabICLClassifier(**params)

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def _predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X))

    def _save(self, directory: Path) -> None:
        self.model.save(directory / MODEL_FILENAME)

    def _load(self, directory: Path) -> None:
        self.model = TabICLClassifier.load(directory / MODEL_FILENAME)
