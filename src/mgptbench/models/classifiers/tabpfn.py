from pathlib import Path
from typing import Any

import numpy as np
from tabpfn import TabPFNClassifier

from mgptbench.models.classifiers.base import Classifier

MODEL_FILENAME = "model.tabpfn_fit"


class TabPFN(Classifier):
    library = "tabpfn"

    def __init__(self, layout: dict[str, dict], **params: Any) -> None:
        super().__init__(layout)
        self.model = TabPFNClassifier(**params)

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def _predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X))

    def _save(self, directory: Path) -> None:
        self.model.save_fit_state(directory / MODEL_FILENAME)

    def _load(self, directory: Path) -> None:
        self.model = TabPFNClassifier.load_from_fit_state(directory / MODEL_FILENAME)
