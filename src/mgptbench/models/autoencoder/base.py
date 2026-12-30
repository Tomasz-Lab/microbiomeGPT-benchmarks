"""[purbancz] Autoencoder interface: the models AutoEncoderSystem trains - ADR 0006."""

from abc import abstractmethod
from dataclasses import dataclass

from torch import Tensor, nn

from mgptbench.models.base import MicrobiomeModel, RepresentationOutput


@dataclass
class AutoEncoderOutput(RepresentationOutput):
    """[purbancz] reconstructions: modality -> (batch_size, num_features)"""

    reconstructions: dict[str, Tensor]


class AutoEncoderModel(MicrobiomeModel, nn.Module):
    @abstractmethod
    def forward(self, inputs: dict[str, Tensor]) -> AutoEncoderOutput:
        """[purbancz] inputs: modality -> (batch_size, num_features)."""
