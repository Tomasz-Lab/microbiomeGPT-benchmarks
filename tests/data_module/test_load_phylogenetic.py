"""A phylogenetic modality is loaded as a table together with the tree given in the dataset recipe."""

import biom
import numpy as np
import pytest

from data.load import load_dataset
from data.modataset.base import MultiOmicsDatasetSpec
from data.sources.files import BiomSource, CsvSource, PhylogeneticTableSource, TreeSource

NAME = "taxonomy_phylogenetic"


@pytest.fixture
def make_recipe(tmp_path):
    """Recipe of a dataset with samples s1, s2 and taxa "11", "22", for a given Newick tree."""
    table = biom.Table(np.array([[0.4, 1.0], [0.6, 0.0]]), ["11", "22"], ["s1", "s2"])
    (tmp_path / "table.biom").write_text(table.to_json("test"))
    (tmp_path / "metadata.csv").write_text("sample_id,condition\ns1,CRC\ns2,control\n")

    def make(newick: str) -> MultiOmicsDatasetSpec:
        (tmp_path / "tree.nwk").write_text(newick)
        return MultiOmicsDatasetSpec(
            name="dummy",
            modalities={
                NAME: PhylogeneticTableSource(
                    table=BiomSource(tmp_path / "table.biom"),
                    tree=TreeSource(tmp_path / "tree.nwk"),
                )
            },
            metadata=CsvSource(tmp_path / "metadata.csv"),
        )

    return make


def test_load_dataset_loads_table_and_tree(make_recipe):
    dataset = load_dataset(make_recipe("(22:1,11:2)root;"))
    modality = dataset[NAME]

    assert dataset.sample_ids == ("s1", "s2")
    assert modality.layout() == {
        "columns": ["root", "22", "11"],
        "tree": "(22:1.0,11:2.0)root;",
    }
    assert modality.data.tree.find("11").length == 2
    array = modality.spec.kind.to_array(modality.data, ["s2", "s1"])
    # One column per tree node, in the order of layout["columns"]
    np.testing.assert_allclose(array, [[1.0, 0.0, 1.0], [1.0, 0.6, 0.4]])


def test_datasets_with_the_same_modality_can_have_different_trees(make_recipe):
    first = load_dataset(make_recipe("(11:1,22:1)root;"))
    second = load_dataset(make_recipe("(11:5,22:5)root;"))

    assert first[NAME].data.tree.find("11").length == 1
    assert second[NAME].data.tree.find("11").length == 5


def test_select_samples_keeps_the_tree(make_recipe):
    dataset = load_dataset(make_recipe("(11:1,22:1)root;"))

    selected = dataset.select_samples(["s2"])

    assert selected.sample_ids == ("s2",)
    assert selected[NAME].data.tree is dataset[NAME].data.tree


def test_load_dataset_rejects_table_without_tree(make_recipe):
    recipe = make_recipe("(11:1,22:1)root;")
    without_tree = MultiOmicsDatasetSpec(
        name="dummy", modalities={NAME: recipe.modalities[NAME].table}, metadata=recipe.metadata
    )

    with pytest.raises(TypeError, match="PhylogeneticTableSource"):
        load_dataset(without_tree)
