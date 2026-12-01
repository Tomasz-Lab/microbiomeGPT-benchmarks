"""[purbancz] Model-level interface - ADR 0006."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from torch import Tensor, nn

from mgptbench.models.contract import ModelContract


@dataclass
class RepresentationOutput:
    """[purbancz] What every model returns; learning methods extend it with what their loss needs.

    latent: (batch_size, latent_size), the deterministic sample representation used downstream
    (e.g. the mean for a VAE, the pooled embedding for a masked encoder)
    """

    latent: Tensor


class MicrobiomeModel(nn.Module, ABC):
    contract: ClassVar[ModelContract]
    """Modality kinds and number of modalities the model accepts - ADR 0013."""

    layout: dict[str, dict]
    """Layout of the data the model was built from - ADR 0014."""

    @abstractmethod
    def forward(self, inputs: dict[str, Tensor]) -> RepresentationOutput:
        """[purbancz] inputs: modality -> (batch_size, num_features, 1)."""
