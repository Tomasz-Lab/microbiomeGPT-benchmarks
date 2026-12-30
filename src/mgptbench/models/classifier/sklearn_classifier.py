"""Classifiers that follow the scikit-learn convention, used through one adapter."""

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor

from data.modalities.kinds import CompositionalTable
from mgptbench.models.classifier.base import Classifier
from mgptbench.models.contract import ModelContract


class SklearnCompatible(Protocol):
    """A ready classifier from a library: scikit-learn, XGBoost, CatBoost, TabPFN, TabICL."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> Any: ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


class SklearnClassifier(Classifier):
    """Adapter: passes our data to a ready classifier (`estimator`) and calls its methods."""

    contract = ModelContract(accepts=(CompositionalTable,))

    def __init__(
        self, layout: dict[str, dict], estimator: SklearnCompatible, classes: Sequence[str]
    ):
        self.layout = layout
        self.estimator = estimator
        self.classes = tuple(classes)

    def fit(self, inputs: dict[str, Tensor], labels: Tensor) -> None:
        self.estimator.fit(self._to_matrix(inputs), labels.cpu().numpy())

    def predict_proba(self, inputs: dict[str, Tensor]) -> Tensor:
        return torch.tensor(self.estimator.predict_proba(self._to_matrix(inputs))).float()

    def _to_matrix(self, inputs: dict[str, Tensor]) -> np.ndarray:
        """Modalities side by side, always in the order of the layout."""
        matrix: np.ndarray = torch.cat([inputs[m] for m in self.modalities], dim=1).cpu().numpy()
        return matrix
