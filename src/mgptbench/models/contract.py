"""What modalities a model accepts - ADR 0013."""

from collections.abc import Sequence
from dataclasses import dataclass

from data.modalities.base import ModalityKind, ModalitySpec


class ContractError(ValueError):
    """Raised when the modalities selected for a run do not satisfy a model's contract."""


@dataclass(frozen=True)
class ModelContract:
    """Modality kinds and number of modalities a model accepts.

    Attributes:
        accepts: Modality kinds the model can process, e.g. (CompositionalTable,).
        min_modalities: Fewest modalities a run may select.
        max_modalities: Most modalities a run may select; None means no upper limit.
    """

    accepts: tuple[type[ModalityKind], ...]
    min_modalities: int = 1
    max_modalities: int | None = None

    def __post_init__(self) -> None:
        if self.min_modalities < 1:
            raise ValueError(f"min_modalities must be at least 1, got {self.min_modalities}")
        if self.max_modalities is not None and self.max_modalities < self.min_modalities:
            raise ValueError(
                f"max_modalities ({self.max_modalities}) must not be below "
                f"min_modalities ({self.min_modalities})"
            )


def check_contract(contract: ModelContract, specs: Sequence[ModalitySpec]) -> None:
    """Fail if the modalities selected for a run do not satisfy the model's contract."""
    count = len(specs)
    if count < contract.min_modalities:
        raise ContractError(
            f"model needs at least {contract.min_modalities} modalities, got {count}"
        )
    if contract.max_modalities is not None and count > contract.max_modalities:
        raise ContractError(
            f"model accepts at most {contract.max_modalities} modalities, got {count}"
        )

    accepted = ", ".join(kind.__name__ for kind in contract.accepts)
    for spec in specs:
        if not isinstance(spec.kind, contract.accepts):
            raise ContractError(
                f"'{spec.name}' is {type(spec.kind).__name__}, the model accepts: {accepted}"
            )
