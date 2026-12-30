"""What an autoencoder is, whatever it is built from - ADR 0016."""

from abc import abstractmethod
from dataclasses import dataclass

from torch import Tensor

from mgptbench.models.base import MicrobiomeModel


@dataclass
class AutoEncoderOutput:
    """latent: (batch_size, latent_size), the deterministic sample representation used downstream
    reconstructions: modality -> (batch_size, num_features)"""

    latent: Tensor
    reconstructions: dict[str, Tensor]


class AutoEncoder(MicrobiomeModel):
    """Encodes a sample to a latent and reconstructs the sample from that latent.

    How it does it (a transformer, a sparse latent, ...) is up to the implementation.
    """

    @abstractmethod
    def encode(self, inputs: dict[str, Tensor]) -> Tensor:
        """modality -> (batch_size, num_features) to latent (batch_size, latent_size)."""

    @abstractmethod
    def decode(self, latent: Tensor) -> dict[str, Tensor]:
        """latent (batch_size, latent_size) to modality -> (batch_size, num_features)."""
