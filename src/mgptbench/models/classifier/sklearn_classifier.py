"""Classifiers that follow the scikit-learn convention, used through one wrapper."""

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import torch
from torch import Tensor

from data.modalities.kinds import CompositionalTable
from mgptbench.models.classifier.base import Classifier
from mgptbench.models.contract import ModelContract


class SklearnCompatible(Protocol):
    """What we need from the wrapped object; e.g. XGBoost, CatBoost, TabPFN and TabICL also have it."""

    classes_: np.ndarray

    def fit(self, X: np.ndarray, y: np.ndarray) -> Any: ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


class SklearnClassifier(Classifier):
    """Adapter: lets our pipeline use a ready scikit-learn compatible classifier (`estimator`).

    It learns and predicts nothing itself. The pipeline gives a dict of tensors, the estimator wants
    one matrix, so `fit` and `predict_proba` convert the data and call the same method of the
    estimator. A new model is a new config, not a new class.
    """

    # Holds for every estimator: `_to_matrix` puts tables side by side into one matrix
    contract = ModelContract(accepts=(CompositionalTable,))

    def __init__(
        self, layout: dict[str, dict], estimator: SklearnCompatible, classes: Sequence[str]
    ):
        self.layout = layout
        self.estimator = estimator
        self.classes = tuple(classes)

    def fit(self, inputs: dict[str, Tensor], labels: Tensor) -> None:
        """Fit the estimator; called once, by `FittedClassifierSystem`."""
        self.estimator.fit(self._to_matrix(inputs), labels.cpu().numpy())
        # Columns of predict_proba follow classes_, so a class absent from training would shift them
        fitted = [self.classes[label] for label in self.estimator.classes_]
        if fitted != list(self.classes):
            raise ValueError(
                f"The training set must have every class of {list(self.classes)}, got {fitted}."
            )

    def predict_proba(self, inputs: dict[str, Tensor]) -> Tensor:
        probabilities = self.estimator.predict_proba(self._to_matrix(inputs))
        device = next(iter(inputs.values())).device
        return torch.as_tensor(probabilities, dtype=torch.float32, device=device)

    def _to_matrix(self, inputs: dict[str, Tensor]) -> np.ndarray:
        """Modalities side by side, always in the order of the layout: (n_samples, n_features)."""
        if set(inputs) != set(self.modalities):
            raise ValueError(
                f"Expected inputs for modalities {sorted(self.modalities)}, got {sorted(inputs)}."
            )
        joined: np.ndarray = torch.cat([inputs[m] for m in self.modalities], dim=1).cpu().numpy()
        return joined
