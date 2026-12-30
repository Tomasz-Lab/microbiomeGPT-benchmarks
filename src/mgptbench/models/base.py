"""What every model in the repository has in common - ADR 0016."""

from abc import ABC
from typing import ClassVar

from mgptbench.models.contract import ModelContract


class MicrobiomeModel(ABC):
    """Any model we can benchmark: a network, a random forest, a pretrained library model.

    What the model returns is defined by its task, e.g. `Classifier` or `AutoEncoder`: each has its
    own methods and output. How it learns is defined by the system (`mgptbench.system`).
    """

    contract: ClassVar[ModelContract]
    """Modality kinds and number of modalities the model accepts - ADR 0013."""

    layout: dict[str, dict]
    """Layout of the data the model was built from - ADR 0014."""

    @property
    def modalities(self) -> tuple[str, ...]:
        """Names of the modalities the model takes as input, in the order of the layout."""
        return tuple(self.layout)
