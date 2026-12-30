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
    """Any scikit-learn compatible classifier on the modalities joined into one table.

    A new model is a new config, not a new class.
    """

    # Holds for every estimator: `_join` puts tables side by side into one matrix
    contract = ModelContract(accepts=(CompositionalTable,))

    def __init__(
        self, layout: dict[str, dict], estimator: SklearnCompatible, classes: Sequence[str]
    ):
        self.layout = layout
        self.estimator = estimator
        self.classes = tuple(classes)

    def fit(self, inputs: dict[str, Tensor], labels: Tensor) -> None:
        """Called by `FittedClassifierSystem`, as `forward` is by `GradientClassifierSystem`."""
        self.estimator.fit(self._join(inputs), labels.cpu().numpy())
        # Columns of predict_proba follow classes_, so a class absent from training would shift them
        fitted = [self.classes[label] for label in self.estimator.classes_]
        if fitted != list(self.classes):
            raise ValueError(
                f"The training set must have every class of {list(self.classes)}, got {fitted}."
            )

    def predict_proba(self, inputs: dict[str, Tensor]) -> Tensor:
        probabilities = self.estimator.predict_proba(self._join(inputs))
        device = next(iter(inputs.values())).device
        return torch.as_tensor(probabilities, dtype=torch.float32, device=device)

    def _join(self, inputs: dict[str, Tensor]) -> np.ndarray:
        if set(inputs) != set(self.modalities):
            raise ValueError(
                f"Expected inputs for modalities {sorted(self.modalities)}, got {sorted(inputs)}."
            )
        joined: np.ndarray = torch.cat([inputs[m] for m in self.modalities], dim=1).cpu().numpy()
        return joined
