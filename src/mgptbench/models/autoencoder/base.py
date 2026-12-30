"""[purbancz] Autoencoder interface: the models AutoEncoderSystem trains - ADR 0006."""

from abc import abstractmethod
from dataclasses import dataclass

from torch import Tensor, nn

from mgptbench.models.base import MicrobiomeModel, RepresentationOutput


@dataclass
class AutoEncoderOutput(RepresentationOutput):
    """[purbancz] reconstructions: modality -> (batch_size, num_features)"""

    reconstructions: dict[str, Tensor]


class AutoEncoder(MicrobiomeModel):
    """Encodes a sample to a latent and decodes it back; not necessarily a network (PCA, NMF)."""

    @abstractmethod
    def encode(self, inputs: dict[str, Tensor]) -> Tensor:
        """modality -> (batch_size, num_features) to latent (batch_size, latent_size)."""

    @abstractmethod
    def decode(self, latent: Tensor) -> dict[str, Tensor]:
        """latent (batch_size, latent_size) to modality -> (batch_size, num_features)."""


class AutoEncoderModel(AutoEncoder, nn.Module):
    """An autoencoder trained with gradients, by `AutoEncoderSystem`."""

    def forward(self, inputs: dict[str, Tensor]) -> AutoEncoderOutput:
        latent = self.encode(inputs)
        return AutoEncoderOutput(latent=latent, reconstructions=self.decode(latent))
