"""File sources read raw files into in-memory objects."""

from pathlib import Path

import pandas as pd
import pytest
from skbio import TreeNode

from data.sources.files import BiomSource, TreeSource

BIOM_PATH = Path(__file__).parents[1] / "data" / "test_table.biom"
TREE_PATH = Path(__file__).parents[1] / "data" / "test_phylogeny.nwk"


def test_biom_source_reads_dataframe_with_expected_shape():
    table = BiomSource(BIOM_PATH).read()

    assert isinstance(table, pd.DataFrame)
    assert table.shape == (412, 1496)  # sample_id + 1495 taxa
    assert table.columns[0] == "sample_id"
    assert not table.isna().any().any()


def test_tree_source_reads_newick_with_tips_topology_and_branch_lengths():
    tree = TreeSource(TREE_PATH).read()

    assert isinstance(tree, TreeNode)
    assert {tip.name for tip in tree.tips()} == {"335701", "198423", "3647536", "4388174", "190908"}
    assert tree.find("4388174").parent.name == "node9"
    assert tree.find("335701").length == pytest.approx(0.02127646342)


def test_tree_source_keeps_underscores_in_names(tmp_path):
    path = tmp_path / "tree.nwk"
    path.write_text("(s__Prevotella_copri:1,s__Bacteroides_fragilis:2)root;")

    tree = TreeSource(path).read()

    assert {tip.name for tip in tree.tips()} == {"s__Prevotella_copri", "s__Bacteroides_fragilis"}
