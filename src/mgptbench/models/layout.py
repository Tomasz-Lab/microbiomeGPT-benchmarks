"""Whether loaded data matches the data a trained model was built from - ADR 0014."""


class LayoutMismatchError(ValueError):
    """Raised when the loaded data does not match the layout a trained model was built from.

    Attributes:
        problems: One line per difference, each naming the modality, e.g.
            "taxonomy_species: missing features s__A, s__B".
    """

    def __init__(self, problems: list[str]) -> None:
        pass


def check_layout(expected: dict[str, dict], actual: dict[str, dict]) -> None:
    """Fail if `actual` differs from `expected`, reporting every difference at once.

    Args:
        expected: Layout the model was trained on (`model.layout`).
        actual: Layout of the loaded data (`MultiOmicsDataset.layout()`).

    Reports missing or extra modalities, changed kinds and, per modality,
    missing features, extra features or a different order.
    """
    pass
