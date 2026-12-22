"""File sources read raw files into DataFrames."""

from pathlib import Path

import pandas as pd

from data.sources.files import BiomSource

BIOM_PATH = Path(__file__).parents[1] / "data" / "test_table.biom"


def test_biom_source_reads_dataframe_with_expected_shape():
    table = BiomSource(BIOM_PATH).read()

    assert isinstance(table, pd.DataFrame)
    assert table.shape == (412, 1495)
    assert not table.isna().any().any()
