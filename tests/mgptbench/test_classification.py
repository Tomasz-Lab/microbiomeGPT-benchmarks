"""[purbancz] The classification task, run from its real config on a tiny dataset."""

import json

import numpy as np
import pandas as pd
import pytest

from mgptbench.models.classifiers import RandomForest
from mgptbench.run_classification import run_classification
from mgptbench.utils.metrics import auprc, auroc, f1


def test_run_writes_model_predictions_metrics_and_split(cfg_classify, tmp_path):
    # When
    run_classification(cfg_classify)

    # Then
    split = json.loads((tmp_path / "split.json").read_text())
    assert {part: len(ids) for part, ids in split.items()} == {"train": 8, "val": 4, "test": 4}
    used = {sample for ids in split.values() for sample in ids}
    assert used == {f"sample_{i}" for i in range(16)}

    predictions = pd.read_csv(tmp_path / "predictions.csv")
    assert predictions.columns.tolist() == [
        "sample_id",
        "split",
        "label",
        "prob_RA",
        "prob_healthy",
    ]
    for part in ("val", "test"):
        assert set(predictions.loc[predictions["split"] == part, "sample_id"]) == set(split[part])
    metadata = pd.read_csv(tmp_path / "metadata.csv", index_col=0)
    assert (
        predictions["label"].tolist() == metadata.loc[predictions["sample_id"], "disease"].tolist()
    )

    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert {part: set(values) for part, values in metrics.items()} == {
        "val": {"auroc", "auprc", "f1"},
        "test": {"auroc", "auprc", "f1"},
    }
    run_info = json.loads((tmp_path / "run.json").read_text())
    assert set(run_info) == {"config", "code", "dataset_stats"}
    assert RandomForest.load(tmp_path / "model").classes_.tolist() == ["RA", "healthy"]


def test_model_is_fitted_on_train_samples_with_their_own_labels(
    cfg_classify, tmp_path, monkeypatch
):
    # Given
    seen = {}
    original = RandomForest.fit

    def spy(self, inputs, y):
        seen.update(inputs=inputs, y=y)
        return original(self, inputs, y)

    monkeypatch.setattr(RandomForest, "fit", spy)

    # When
    run_classification(cfg_classify)

    # Then
    disease = pd.read_csv(tmp_path / "metadata.csv", index_col=0)["disease"]
    train = json.loads((tmp_path / "split.json").read_text())["train"]
    for modality, rows in seen["inputs"].items():
        table = pd.read_csv(cfg_classify.modataset.modalities[modality].path, index_col=0)
        distances = np.abs(rows[:, None, :] - table.to_numpy()[None]).max(axis=2)
        fitted = table.index[distances.argmin(axis=1)]
        assert distances.min(axis=1).max() < 1e-4
        assert sorted(fitted) == train
        assert list(seen["y"]) == disease.loc[fitted].tolist()


def test_split_part_without_a_class_fails(cfg_classify):
    # Given
    cfg_classify.task.classes = ["healthy", "RA", "CRC"]
    cfg_classify.datamodule.splitter.stratify_by = None

    # When / Then
    with pytest.raises(ValueError, match="has no samples of"):
        run_classification(cfg_classify)


def test_class_absent_from_the_data_fails(cfg_classify):
    cfg_classify.task.classes = ["healthy", "IBD"]

    with pytest.raises(ValueError, match="No samples with 'disease' equal to"):
        run_classification(cfg_classify)


def test_model_that_is_not_a_classifier_fails(cfg_classify):
    cfg_classify.model._target_ = "mgptbench.models.autoencoder.GutFormer"

    with pytest.raises(TypeError, match="GutFormer is not a Classifier"):
        run_classification(cfg_classify)


# "b" outranks two of the three "a" samples; the most probable classes are a, a, b, b
@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        (auroc, 2 / 3),
        (auprc, (11 / 12 + 1 / 2) / 2),
        (f1, (4 / 5 + 2 / 3) / 2),
    ],
)
def test_metric_is_a_macro_average_in_any_class_order(metric, expected):
    # Given
    y = np.array(["a", "a", "a", "b"])
    prob_a = np.array([0.9, 0.8, 0.3, 0.4])
    prob_b = 1 - prob_a

    # When / Then
    assert metric(y, np.column_stack([prob_a, prob_b]), np.array(["a", "b"])) == pytest.approx(
        expected
    )
    assert metric(y, np.column_stack([prob_b, prob_a]), np.array(["b", "a"])) == pytest.approx(
        expected
    )
