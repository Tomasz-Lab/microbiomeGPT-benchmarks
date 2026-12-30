"""What every model in the repository has in common - ADR 0016."""

from abc import ABC
from dataclasses import dataclass
from typing import ClassVar

from torch import Tensor

from mgptbench.models.contract import ModelContract


class MicrobiomeModel(ABC):
    """Any model we can benchmark: a network, a random forest, a pretrained library model.

    Says nothing about what the model returns (that is the task, e.g. `Classifier`) or how it
    learns (that is the system, `mgptbench.system`).
    """

    contract: ClassVar[ModelContract]
    """Modality kinds and number of modalities the model accepts - ADR 0013."""

    layout: dict[str, dict]
    """Layout of the data the model was built from - ADR 0014."""

    @property
    def modalities(self) -> tuple[str, ...]:
        """Names of the modalities the model takes as input, in the order of the layout."""
        return tuple(self.layout)


@dataclass
class RepresentationOutput:
    """[purbancz] Output of models that learn a representation; learning methods extend it with
    what their loss needs.

    latent: (batch_size, latent_size), the deterministic sample representation used downstream
    (e.g. the mean for a VAE, the pooled embedding for a masked encoder)
    """

    latent: Tensor
