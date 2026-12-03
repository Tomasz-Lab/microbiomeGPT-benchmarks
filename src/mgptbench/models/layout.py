"""Whether loaded data matches the data a trained model was built from - ADR 0014."""

from collections.abc import Sequence


class LayoutMismatchError(ValueError):
    """Raised when the loaded data does not match the layout a trained model was built from.

    Attributes:
        problems: One line per difference, each naming the modality, e.g.
            "taxonomy_species: missing features s__A, s__B".
    """

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        lines = "\n".join(f"  {problem}" for problem in problems)
        super().__init__(f"The data does not match the layout the model was trained on:\n{lines}")


def check_layout(expected: dict[str, dict], actual: dict[str, dict]) -> None:
    """Fail if `actual` differs from `expected`, reporting every difference at once.

    Args:
        expected: Layout the model was trained on (`model.layout`).
        actual: Layout of the loaded data (`MultiOmicsDataset.layout()`).

    Reports missing or extra modalities, changed kinds and, per modality,
    missing features, extra features or a different order.
    """
    problems = []
    for name in sorted(expected.keys() - actual.keys()):
        problems.append(f"{name}: missing modality, the model was trained on it")
    for name in sorted(actual.keys() - expected.keys()):
        problems.append(f"{name}: extra modality, the model was not trained on it")
    for name in sorted(expected.keys() & actual.keys()):
        if expected[name]["kind"] != actual[name]["kind"]:
            problems.append(
                f"{name}: kind is {actual[name]['kind']}, "
                f"the model was trained on {expected[name]['kind']}"
            )
            continue
        problems += [
            f"{name}: {problem}"
            for problem in _layout_diff(expected[name]["layout"], actual[name]["layout"])
        ]
    if problems:
        raise LayoutMismatchError(problems)


def _layout_diff(expected: dict, actual: dict) -> list[str]:
    # Generic over kinds: list entries are compared item by item, anything else by equality
    problems = []
    for key in sorted(expected.keys() | actual.keys()):
        want, got = expected.get(key), actual.get(key)
        if want == got:
            continue
        if isinstance(want, list) and isinstance(got, list):
            problems += _list_diff(key, want, got)
        else:
            problems.append(f"{key} is {got!r}, the model was trained on {want!r}")
    return problems


def _list_diff(key: str, expected: list, actual: list) -> list[str]:
    expected_set, actual_set = set(expected), set(actual)
    missing = [item for item in expected if item not in actual_set]
    extra = [item for item in actual if item not in expected_set]
    problems = []
    if missing:
        problems.append(f"missing {key}: {_preview(missing)}")
    if extra:
        problems.append(f"extra {key}: {_preview(extra)}")
    if not missing and not extra:
        # Same items: either another order or repeated items
        position = next(
            (i for i, (a, b) in enumerate(zip(expected, actual, strict=False)) if a != b),
            min(len(expected), len(actual)),
        )
        got = repr(actual[position]) if position < len(actual) else "nothing"
        want = repr(expected[position]) if position < len(expected) else "nothing"
        problems.append(
            f"{key} differ in order or repeats, first at position {position}: "
            f"expected {want}, got {got}"
        )
    return problems


def _preview(items: Sequence) -> str:
    shown = ", ".join(str(item) for item in items[:5])
    more = f" (+{len(items) - 5} more)" if len(items) > 5 else ""
    return f"{shown}{more}"
