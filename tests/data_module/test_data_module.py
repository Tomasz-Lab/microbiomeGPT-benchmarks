from dataclasses import replace

import pytest
from pandas.testing import assert_frame_equal

from data.load import load_dataset
from data.modalities.registry import MODALITIES
from data.modataset.base import DatasetValidationError, MultiOmicsDataset


def test_load_dataset_builds_dataset_from_recipe(recipe, tables):
    dataset = load_dataset(recipe)

    assert isinstance(dataset, MultiOmicsDataset)
    assert dataset.name == "dummy"
    assert set(dataset.modalities) == {"taxonomy", "pathways"}

    for name in recipe.modalities:
        modality = dataset[name]
        # Data stays bound to its spec from the registry
        assert modality.spec is MODALITIES.get(name)
        # Sample id moved from the first column to the index; values are unchanged
        assert_frame_equal(modality.data, tables[name])

    assert_frame_equal(dataset.metadata, tables["metadata"])


def test_select_samples_cuts_all_modalities_and_metadata_together(dataset, tables):
    ids = ["s1", "s3"]

    selected = dataset.select_samples(ids)

    assert isinstance(selected, MultiOmicsDataset)
    assert selected.name == dataset.name
    assert set(selected.modalities) == set(dataset.modalities)
    for name, modality in selected.modalities.items():
        # Still bound to its definition, holding only the selected rows
        assert modality.spec is dataset[name].spec
        assert_frame_equal(modality.data, tables[name].loc[ids])
    # Metadata stays aligned with the modalities
    assert_frame_equal(selected.metadata, tables["metadata"].loc[ids])

    # The original dataset is unchanged
    for name, modality in dataset.modalities.items():
        assert_frame_equal(modality.data, tables[name])
    assert_frame_equal(dataset.metadata, tables["metadata"])


def test_select_modalities_keeps_only_named_modalities(dataset, tables):
    selected = dataset.select_modalities(["pathways"])

    assert isinstance(selected, MultiOmicsDataset)
    assert selected.name == dataset.name
    assert set(selected.modalities) == {"pathways"}
    assert selected["pathways"] is dataset["pathways"]
    # Samples and metadata are untouched
    assert_frame_equal(selected.metadata, tables["metadata"])

    # The original dataset still has every modality
    assert set(dataset.modalities) == {"taxonomy", "pathways"}


def test_labels_follow_the_sample_order_and_survive_selection(recipe):
    dataset = load_dataset(replace(recipe, label_column="condition"))

    assert dataset.labels.to_dict() == {"s1": "control", "s2": "IBD", "s3": "control"}
    selected = dataset.select_samples(["s3", "s2"]).select_modalities(["taxonomy"])
    assert tuple(selected.labels.index) == selected.sample_ids == ("s2", "s3")
    assert selected.labels.tolist() == ["IBD", "control"]


def test_dataset_without_labels_loads_but_has_no_labels_to_give(recipe):
    dataset = load_dataset(recipe)

    with pytest.raises(ValueError, match="has no labels"):
        _ = dataset.labels


def test_unknown_label_column_is_reported_on_load(recipe):
    with pytest.raises(DatasetValidationError, match="'disease' not found.*condition"):
        load_dataset(replace(recipe, label_column="disease"))


def test_missing_labels_are_reported(dataset):
    metadata = dataset.metadata.assign(condition=["control", None, "IBD"])
    dataset = replace(dataset, metadata=metadata, label_column="condition")

    with pytest.raises(DatasetValidationError, match="1 sample.*s2"):
        _ = dataset.labels
