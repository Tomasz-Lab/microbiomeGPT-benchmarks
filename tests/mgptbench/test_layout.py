import pytest

from mgptbench.models.layout import LayoutMismatchError, check_layout


@pytest.fixture
def trained() -> dict[str, dict]:
    return {
        "taxonomy": {"kind": "CompositionalTable", "layout": {"columns": ["s__A", "s__B", "s__C"]}},
        "pathways": {"kind": "CompositionalTable", "layout": {"columns": ["PWY-1", "PWY-2"]}},
    }


def test_same_layout_passes(trained):
    # When / Then
    check_layout(trained, {name: dict(entry) for name, entry in trained.items()})


@pytest.mark.parametrize(
    ("columns", "expected_problem"),
    [
        (["s__A", "s__B"], "taxonomy: missing columns: s__C"),
        (["s__A", "s__B", "s__C", "s__D"], "taxonomy: extra columns: s__D"),
        (["s__A", "s__B", "s__X"], "taxonomy: missing columns: s__C"),
        (
            ["s__B", "s__A", "s__C"],
            "taxonomy: columns differ in order or repeats, first at position 0: "
            "expected 's__A', got 's__B'",
        ),
    ],
    ids=["missing", "extra", "swapped", "reordered"],
)
def test_differing_features_fail_naming_modality_and_features(trained, columns, expected_problem):
    # Given
    actual = {**trained, "taxonomy": {"kind": "CompositionalTable", "layout": {"columns": columns}}}

    # When / Then
    with pytest.raises(LayoutMismatchError) as error:
        check_layout(trained, actual)
    assert expected_problem in error.value.problems


def test_missing_and_extra_modalities_and_changed_kind_are_all_reported(trained):
    # Given
    actual = {
        "taxonomy": {"kind": "Graph", "layout": {}},
        "metabolites": {"kind": "CompositionalTable", "layout": {"columns": ["M1"]}},
    }

    # When / Then
    with pytest.raises(LayoutMismatchError) as error:
        check_layout(trained, actual)
    assert error.value.problems == [
        "pathways: missing modality, the model was trained on it",
        "metabolites: extra modality, the model was not trained on it",
        "taxonomy: kind is Graph, the model was trained on CompositionalTable",
    ]
