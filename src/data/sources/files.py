from dataclasses import dataclass
from pathlib import Path

import biom
import pandas as pd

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
class ParquetSource(Source[pd.DataFrame]):
    """Reads a Parquet file into a raw DataFrame."""

    path: str | Path

    def read(self) -> pd.DataFrame:
        return pd.read_parquet(self.path)

    def describe(self) -> SourceInfo:
        return SourceInfo(location=str(Path(self.path).resolve()))


@dataclass(frozen=True)
class BiomSource(Source[pd.DataFrame]):
    """Reads a BIOM file into a raw DataFrame."""

    path: str | Path

    def read(self) -> pd.DataFrame:
        table = biom.load_table(self.path)
        # dense=True: the sparse default turns zeros into NaN ~Fasamik39
        table = table.to_dataframe(dense=True).T
        return table

    def describe(self) -> SourceInfo:
        return SourceInfo(location=str(Path(self.path).resolve()))
