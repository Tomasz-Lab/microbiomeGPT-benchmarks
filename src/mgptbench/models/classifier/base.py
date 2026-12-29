"""Interface of neural classifiers: networks that predict the class of a sample."""

from abc import abstractmethod
from dataclasses import dataclass

from torch import Tensor

from mgptbench.models.base import MicrobiomeModel, RepresentationOutput


@dataclass
class ClassifierOutput(RepresentationOutput):
    """logits: before the sigmoid or softmax, (batch_size,) for two classes,
    (batch_size, num_classes) for more."""

    logits: Tensor


class ClassifierModel(MicrobiomeModel):
    num_classes: int

    @abstractmethod
    def forward(self, inputs: dict[str, Tensor]) -> ClassifierOutput:
        """inputs: modality -> (batch_size, num_features)."""
