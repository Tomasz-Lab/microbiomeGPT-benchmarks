"""What modalities a model accepts - ADR 0013."""

from dataclasses import dataclass

from data.modalities.base import ModalityKind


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
