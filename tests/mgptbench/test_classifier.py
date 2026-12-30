"""[purbancz] What the Classifier base class guarantees to every wrapped model - ADR 0015."""

import json
from importlib.metadata import version

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from data.modalities.specs import PATHWAYS_HUMANN, TAXONOMY_METAPHLAN
from mgptbench.models.classifiers import Classifier
from mgptbench.models.contract import check_contract

LAYOUT = {
    "taxonomy": {"kind": "CompositionalTable", "layout": {"columns": ["s__A", "s__B"]}},
    "pathways": {"kind": "CompositionalTable", "layout": {"columns": ["PWY-1"]}},
}


class PriorClassifier(Classifier):
    library = "numpy"

    def _fit(self, X, y):
        self.X, self.y = X, y
        self.prior = np.bincount(y) / len(y)

    def _predict_proba(self, X):
        self.X = X
        return np.tile(self.prior, (len(X), 1))

    def _save(self, directory):
        np.save(directory / "prior.npy", self.prior)

    def _load(self, directory):
        self.prior = np.load(directory / "prior.npy")


@pytest.fixture
def inputs() -> dict[str, np.ndarray]:
    return {
        "taxonomy": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]),
        "pathways": np.array([[10.0], [20.0], [30.0], [40.0]]),
    }


@pytest.fixture
def labels() -> np.ndarray:
    return np.array(["healthy", "RA", "healthy", "healthy"], dtype=object)


def test_modalities_are_joined_in_layout_order(inputs, labels):
    # Given
    model = PriorClassifier(LAYOUT)
    reordered = {"pathways": inputs["pathways"], "taxonomy": inputs["taxonomy"]}
    expected = [[1, 2, 10], [3, 4, 20], [5, 6, 30], [7, 8, 40]]

    # When / Then
    model.fit(reordered, labels)
    np.testing.assert_array_equal(model.X, expected)
    model.predict_proba(reordered)
    np.testing.assert_array_equal(model.X, expected)
    assert model.feature_names == ["taxonomy:s__A", "taxonomy:s__B", "pathways:PWY-1"]


def test_labels_are_encoded_as_positions_in_classes(inputs, labels):
    # When
    model = PriorClassifier(LAYOUT).fit(inputs, labels)

    # Then
    assert model.classes_.tolist() == ["RA", "healthy"]
    assert model.y.tolist() == [1, 0, 1, 1]
    np.testing.assert_allclose(model.predict_proba(inputs), [[0.25, 0.75]] * 4)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"taxonomy": np.ones((4, 2))}, "Expected inputs for modalities"),
        (
            {"taxonomy": np.ones((4, 3)), "pathways": np.ones((4, 1))},
            "taxonomy: expected 2 features, got 3",
        ),
    ],
    ids=["missing modality", "wrong number of features"],
)
def test_inputs_that_do_not_match_the_layout_fail(inputs, labels, changed, message):
    # Given
    model = PriorClassifier(LAYOUT).fit(inputs, labels)

    # When / Then
    with pytest.raises(ValueError, match=message):
        model.fit(changed, labels)
    with pytest.raises(ValueError, match=message):
        model.predict_proba(changed)


@pytest.mark.parametrize(
    ("y", "message"),
    [
        (["RA", "healthy"], "Got 2 labels for 4 samples"),
        (["RA"] * 4, "Need at least 2 classes"),
    ],
    ids=["wrong number of labels", "single class"],
)
def test_unusable_labels_fail(inputs, y, message):
    with pytest.raises(ValueError, match=message):
        PriorClassifier(LAYOUT).fit(inputs, np.array(y))


@pytest.mark.parametrize("y", [["b", "a", "b", "b"], [2, 1, 2, 2]], ids=["strings", "integers"])
def test_saved_model_is_restored(inputs, tmp_path, y):
    # Given
    model = PriorClassifier(LAYOUT).fit(inputs, np.array(y))

    # When
    model.save(tmp_path / "model")
    restored = PriorClassifier.load(tmp_path / "model")

    # Then
    assert restored.layout == LAYOUT
    assert restored.classes_.tolist() == model.classes_.tolist()
    np.testing.assert_array_equal(restored.predict_proba(inputs), model.predict_proba(inputs))
    metadata = json.loads((tmp_path / "model" / "classifier.json").read_text())
    assert metadata["library"] == {"name": "numpy", "version": version("numpy")}


def test_unfitted_model_cannot_predict_or_be_saved(inputs, tmp_path):
    # Given
    model = PriorClassifier(LAYOUT)

    # When / Then
    with pytest.raises(NotFittedError):
        model.predict_proba(inputs)
    with pytest.raises(NotFittedError):
        model.save(tmp_path)


def test_default_contract_accepts_several_tables():
    check_contract(Classifier.contract, [TAXONOMY_METAPHLAN, PATHWAYS_HUMANN])
