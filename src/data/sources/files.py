from dataclasses import dataclass
from pathlib import Path

import biom
import pandas as pd
from skbio import TreeNode

from data.modalities.kinds import PhylogeneticTable
from data.sources.base import Source, SourceInfo


@dataclass(frozen=True)
class CsvSource(Source[pd.DataFrame]):
    """Reads a CSV file into a raw DataFrame."""

    path: str | Path

    def read(self) -> pd.DataFrame:
        return pd.read_csv(self.path)

    def describe(self) -> SourceInfo:
        return SourceInfo(location=str(Path(self.path).resolve()))


@dataclass(frozen=True)
class TsvSource(Source[pd.DataFrame]):
    """Reads a TSV file into a raw DataFrame."""

    path: str | Path

    def read(self) -> pd.DataFrame:
        return pd.read_csv(self.path, delimiter="\t")

    def describe(self) -> SourceInfo:
        return SourceInfo(location=str(Path(self.path).resolve()))


@dataclass(frozen=True)
class ParquetSource(Source[pd.DataFrame]):
    """Reads a Parquet file into a raw DataFrame."""

    path: str | Path

    def read(self) -> pd.DataFrame:
        return pd.read_parquet(self.path)

    def describe(self) -> SourceInfo:
        return SourceInfo(location=str(Path(self.path).resolve()))


@dataclass(frozen=True)
class BiomSource(Source[pd.DataFrame]):
    """Reads a BIOM file into a raw DataFrame: one row per sample, `sample_id` as the first column."""

    path: str | Path

    def read(self) -> pd.DataFrame:
        table = biom.load_table(self.path)
        # dense=True: the sparse default turns zeros into NaN ~Fasamik39
        table = table.to_dataframe(dense=True).T
        # Like the other sources: the sample id is the first column, not the index.
        return table.rename_axis(index="sample_id", columns=None).reset_index()

    def describe(self) -> SourceInfo:
        return SourceInfo(location=str(Path(self.path).resolve()))


@dataclass(frozen=True)
class TreeSource(Source[TreeNode]):
    """Reads a Newick file into a raw TreeNode."""

    path: str | Path
    format: str = "newick"

    def read(self) -> TreeNode:
        # convert_underscores=False: by default skbio reads "s__Prevotella_copri" as "s  Prevotella copri",
        # which would no longer match the table columns.
        return TreeNode.read(self.path, format=self.format, convert_underscores=False)

    def describe(self) -> SourceInfo:
        return SourceInfo(location=str(Path(self.path).resolve()))


@dataclass(frozen=True)
class PhylogeneticTableSource(Source[PhylogeneticTable]):
    """Reads a table and its phylogenetic tree, each from its own source."""

    table: Source[pd.DataFrame]
    tree: Source[TreeNode]

    def read(self) -> PhylogeneticTable:
        return PhylogeneticTable(table=self.table.read(), tree=self.tree.read())

    def describe(self) -> SourceInfo:
        # Only the table: `location` is one path, and run_training hashes the file under it.
        return self.table.describe()
