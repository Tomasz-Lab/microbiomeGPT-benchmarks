"""[purbancz] Interface of models that predict a label directly from the profile - ADR 0015."""

import json
from abc import ABC, abstractmethod
from importlib.metadata import version
from pathlib import Path
from typing import ClassVar, Self

import numpy as np
from sklearn.exceptions import NotFittedError

from data.modalities.kinds import CompositionalTable
from mgptbench.models.contract import ModelContract

METADATA_FILENAME = "classifier.json"


class Classifier(ABC):
    """[purbancz] Base for wrappers around one library, which implement the abstract methods.

    `load` calls the constructor with `layout` only, so its other arguments need defaults.
    """

    contract: ClassVar[ModelContract] = ModelContract(accepts=(CompositionalTable,))

    library: ClassVar[str]
    classes_: np.ndarray

    def __init__(self, layout: dict[str, dict]) -> None:
        self.layout = layout

    @property
    def feature_names(self) -> list[str]:
        return [
            f"{modality}:{column}"
            for modality, entry in self.layout.items()
            for column in entry["layout"]["columns"]
        ]

    def fit(self, inputs: dict[str, np.ndarray], y: np.ndarray) -> Self:
        """[purbancz] inputs: modality -> (n_samples, n_features); y: one label per sample."""
        X = self._join(inputs)
        if len(y) != len(X):
            raise ValueError(f"Got {len(y)} labels for {len(X)} samples.")
        classes, encoded = np.unique(np.asarray(y), return_inverse=True)
        if len(classes) < 2:
            raise ValueError(f"Need at least 2 classes to fit, got {classes.tolist()}.")
        self._fit(X, encoded)
        self.classes_ = classes
        return self

    def predict_proba(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """[purbancz] Returns (n_samples, n_classes), columns in the order of `classes_`."""
        self._check_fitted()
        return self._predict_proba(self._join(inputs))

    def save(self, path: str | Path) -> None:
        self._check_fitted()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        metadata = {
            "layout": self.layout,
            "classes": self.classes_.tolist(),
            "library": {"name": self.library, "version": version(self.library)},
        }
        (path / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))
        self._save(path)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        path = Path(path)
        metadata = json.loads((path / METADATA_FILENAME).read_text())
        model = cls(layout=metadata["layout"])
        model._load(path)
        model.classes_ = np.array(metadata["classes"])
        return model

    def _join(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        if set(inputs) != set(self.layout):
            raise ValueError(
                f"Expected inputs for modalities {sorted(self.layout)}, got {sorted(inputs)}."
            )
        for modality, entry in self.layout.items():
            expected, actual = len(entry["layout"]["columns"]), inputs[modality].shape[1]
            if actual != expected:
                raise ValueError(f"{modality}: expected {expected} features, got {actual}.")
        return np.concatenate([inputs[modality] for modality in self.layout], axis=1)

    def _check_fitted(self) -> None:
        if not hasattr(self, "classes_"):
            raise NotFittedError(f"{type(self).__name__} is not fitted yet; call fit first.")

    @abstractmethod
    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """[purbancz] y: labels encoded as positions in `classes_`."""

    @abstractmethod
    def _predict_proba(self, X: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def _save(self, directory: Path) -> None: ...

    @abstractmethod
    def _load(self, directory: Path) -> None: ...
