"""What a classifier is, whatever it is built from."""

from abc import abstractmethod
from dataclasses import dataclass

from torch import Tensor

from mgptbench.models.base import MicrobiomeModel


@dataclass
class ClassifierOutput:
    """probabilities: (batch_size, num_classes), also for two classes"""

    probabilities: Tensor


class Classifier(MicrobiomeModel):
    """Assigns each sample a probability of every class."""

    classes: tuple[str, ...]
    """Class names; label i and column i of `predict_proba` mean classes[i]."""

    @abstractmethod
    def predict_proba(self, inputs: dict[str, Tensor]) -> Tensor:
        """inputs: modality -> (batch_size, num_features).

        Returns (batch_size, num_classes), also for two classes.
        """
