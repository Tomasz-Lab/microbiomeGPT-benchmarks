import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from skbio import TreeNode

from data.modalities.base import ModalityKind


class ModalityValidationError(ValueError):
    """Base for CompositionalTable validation errors.

    Attributes:
        modality: Name of the modality that failed validation.
        offenders: Offending samples (or columns) with the value that explains why.
    """

    def __init__(self, modality: str, offenders: pd.Series, problem: str, fmt: str = "") -> None:
        self.modality = modality
        self.offenders = offenders
        preview = ", ".join(f"{i}={v:{fmt}}" for i, v in offenders.head(5).items())
        more = f" (+{len(offenders) - 5} more)" if len(offenders) > 5 else ""
        super().__init__(f"Modality '{modality}': {len(offenders)} {problem}: {preview}{more}")


class RowsNotSumToTotalError(ModalityValidationError):
    """Raised when some rows do not sum to `total`; offenders are the row sums, by sample id."""

    def __init__(
        self, modality: str, row_sums: pd.Series, total: float, rtol: float, atol: float
    ) -> None:
        self.total = total
        self.rtol = rtol
        self.atol = atol
        allowed = atol + rtol * total
        super().__init__(
            modality,
            row_sums,
            f"sample(s) do not sum to {total} ± {allowed:.3g} (rtol={rtol}, atol={atol})",
            ".6g",
        )


class NegativeValuesError(ModalityValidationError):
    """Raised when some rows contain negative values; offenders are the row minima, by sample id."""

    def __init__(self, modality: str, row_mins: pd.Series) -> None:
        super().__init__(
            modality, row_mins, "sample(s) contain negative values, min per sample", ".6g"
        )


class NonNumericColumnsError(ModalityValidationError, TypeError):
    """Raised when some columns are not int or float; offenders are their dtypes, by column."""

    def __init__(self, modality: str, column_dtypes: pd.Series) -> None:
        super().__init__(modality, column_dtypes, "column(s) are not int or float")


class MissingValuesError(ModalityValidationError):
    """Raised when some rows contain NaN; offenders are the NaN counts, by sample id."""

    def __init__(self, modality: str, missing_counts: pd.Series) -> None:
        super().__init__(modality, missing_counts, "sample(s) contain missing values")


class InvalidColumnNamesError(ModalityValidationError):
    """Raised when some column names do not match `column_pattern`; offenders are their positions, by name."""

    def __init__(self, modality: str, positions: pd.Series, pattern: str) -> None:
        self.pattern = pattern
        super().__init__(
            modality, positions, f"column name(s) do not match pattern {pattern!r}, position"
        )


class DuplicateSampleIdsError(ModalityValidationError):
    """Raised when some sample ids occur more than once; offenders are their counts, by sample id."""

    def __init__(self, modality: str, id_counts: pd.Series) -> None:
        super().__init__(modality, id_counts, "sample id(s) are not unique, occurrences")


class DuplicateColumnsError(ModalityValidationError):
    """Raised when some columns occur more than once; offenders are their counts, by column."""

    def __init__(self, modality: str, column_counts: pd.Series) -> None:
        super().__init__(modality, column_counts, "column(s) are not unique, occurrences")


class TreeTipsMismatchError(ModalityValidationError):
    """Raised when some table columns are not tips of the tree; offenders are their positions, by column."""

    def __init__(self, modality: str, positions: pd.Series) -> None:
        super().__init__(modality, positions, "column(s) are not tips of the tree, position")


class DuplicateTipsError(ModalityValidationError):
    """Raised when some tree tips share a name; offenders are their counts, by tip name."""

    def __init__(self, modality: str, tip_counts: pd.Series) -> None:
        super().__init__(modality, tip_counts, "tree tip name(s) are not unique, occurrences")


class MissingEdgeLengthsError(ModalityValidationError):
    """Raised when some tree edges have no finite length; offenders are the lengths, by name of the node below the edge."""

    def __init__(self, modality: str, edge_lengths: pd.Series) -> None:
        super().__init__(modality, edge_lengths, "tree edge(s) have missing or non-finite length")


class NegativeEdgeLengthsError(ModalityValidationError):
    """Raised when some tree edges have negative length; offenders are the lengths, by name of the node below the edge."""

    def __init__(self, modality: str, edge_lengths: pd.Series) -> None:
        super().__init__(modality, edge_lengths, "tree edge(s) have negative length", ".6g")


@dataclass(frozen=True)
class CompositionalTable(ModalityKind):
    """Table with one row per sample whose non-negative values sum to the same total.

    Attributes:
        total: Value every row sums to (e.g. 1.0 for relative abundance, 100 for percent).
        rtol: Allowed deviation of a row sum from `total`, relative to `total`.
            Scales with the unit, so the same value fits fractions (total=1) and percent (total=100).
        atol: Allowed absolute deviation of a row sum from `total`, added to `rtol * total`.
            A row passes when `np.isclose(row_sum, total, rtol=rtol, atol=atol)`.
        column_pattern: Regex every column name must fully match (e.g. MetaPhlAn 'k__...|s__...').
            Catches tables from another tool, mixed naming conventions and empty or unnamed columns.
            None skips the check.
    """

    total: float
    rtol: float = 1e-4
    atol: float = 1e-8
    column_pattern: str | None = None

    def __post_init__(self) -> None:
        if self.total <= 0:
            raise ValueError(f"total must be positive, got {self.total}")
        if self.rtol < 0:
            raise ValueError(f"rtol must be non-negative, got {self.rtol}")
        if self.atol < 0:
            raise ValueError(f"atol must be non-negative, got {self.atol}")
        if self.column_pattern is not None:
            re.compile(self.column_pattern)

    def set_sample_index(self, raw: pd.DataFrame) -> pd.DataFrame:
        # The first column is the sample id.
        return raw.set_index(raw.columns[0])

    def validate(self, data: pd.DataFrame, name: str) -> pd.DataFrame:
        self._check_unique_sample_ids(data, name)
        self._check_unique_columns(data, name)
        if self.column_pattern is not None:
            self._check_column_names(data, name, self.column_pattern)
        self._check_is_numeric(data, name)
        self._check_no_missing(data, name)
        self._check_non_negative(data, name)
        self._check_rows_sum_to_total(data, name)

        return data

    def _check_unique_sample_ids(self, data: pd.DataFrame, name: str) -> None:
        id_counts = data.index.value_counts(sort=False)
        bad = id_counts > 1
        if bad.any():
            raise DuplicateSampleIdsError(name, id_counts[bad])

    def _check_unique_columns(self, data: pd.DataFrame, name: str) -> None:
        column_counts = data.columns.value_counts(sort=False)
        bad = column_counts > 1
        if bad.any():
            raise DuplicateColumnsError(name, column_counts[bad])

    def _check_column_names(self, data: pd.DataFrame, name: str, column_pattern: str) -> None:
        pattern = re.compile(column_pattern)
        bad = [
            (column, position)
            for position, column in enumerate(data.columns)
            if not isinstance(column, str) or pattern.fullmatch(column) is None
        ]
        if bad:
            positions = pd.Series([pos for _, pos in bad], index=[repr(col) for col, _ in bad])
            raise InvalidColumnNamesError(name, positions, column_pattern)

    def _check_is_numeric(self, data: pd.DataFrame, name: str) -> None:
        # Only int or float columns are allowed; bool, complex, strings etc. are rejected.
        is_int_or_float = data.dtypes.map(
            lambda d: pd.api.types.is_integer_dtype(d) or pd.api.types.is_float_dtype(d)
        )
        bad = ~is_int_or_float.astype(bool)
        if bad.any():
            raise NonNumericColumnsError(name, data.dtypes[bad])

    def _check_no_missing(self, data: pd.DataFrame, name: str) -> None:
        missing_counts = data.isna().sum(axis=1)
        bad = missing_counts > 0
        if bad.any():
            raise MissingValuesError(name, missing_counts[bad])

    def _check_non_negative(self, data: pd.DataFrame, name: str) -> None:
        bad = data.lt(0).any(axis=1)
        if bad.any():
            raise NegativeValuesError(name, data[bad].min(axis=1))

    def _check_rows_sum_to_total(self, data: pd.DataFrame, name: str) -> None:
        row_sums = data.sum(axis=1)
        bad = ~np.isclose(row_sums, self.total, rtol=self.rtol, atol=self.atol)
        if bad.any():
            raise RowsNotSumToTotalError(name, row_sums[bad], self.total, self.rtol, self.atol)

    def sample_ids(self, data: pd.DataFrame) -> frozenset[str]:
        return frozenset(data.index)

    def select_samples(self, data: pd.DataFrame, ids: Sequence[str]) -> pd.DataFrame:
        return data.loc[data.index.intersection(ids)]

    def to_array(self, data: pd.DataFrame, ids: Sequence[str]) -> np.ndarray:
        array: np.ndarray = data.loc[list(ids)].to_numpy(dtype=np.float32)
        return array

    def layout(self, data: pd.DataFrame) -> dict:
        """Ordered column names: {"columns": [...]}."""
        return {"columns": [str(column) for column in data.columns]}


@dataclass(frozen=True)
class Graph(ModalityKind):
    directed: bool

    def set_sample_index(self, raw: Any) -> Any:
        raise NotImplementedError("Graph modalities are not supported yet.")

    def validate(self, data: Any, name: str) -> Any:
        raise NotImplementedError("Graph modalities are not supported yet.")

    def sample_ids(self, data: Any) -> frozenset[str]:
        raise NotImplementedError("Graph modalities are not supported yet.")

    def select_samples(self, data: Any, ids: Sequence[str]) -> Any:
        pass

    def to_array(self, data: Any, ids: Sequence[str]) -> np.ndarray:
        raise NotImplementedError("Graph modalities are not supported yet.")

    def layout(self, data: Any) -> dict:
        raise NotImplementedError("Graph modalities are not supported yet.")


@dataclass(frozen=True)
class PhylogeneticTable:
    """Data of a `PhylogeneticCompositionalTable`: a table and the tree of its columns.

    Attributes:
        table: One row per sample, one column per taxon.
        tree: Phylogenetic tree whose tips include every column of the table. It may have more tips
            than the table has columns, and their order does not have to match.
    """

    table: pd.DataFrame
    tree: TreeNode


@dataclass(frozen=True)
class PhylogeneticCompositionalTable(CompositionalTable):
    """Compositional table with a phylogenetic tree; its data is a `PhylogeneticTable`.

    The tree comes with the data, so each dataset can use its own.
    """

    def set_sample_index(self, raw: PhylogeneticTable) -> PhylogeneticTable:
        if not isinstance(raw, PhylogeneticTable):
            raise TypeError(
                f"Expected a table with a tree (PhylogeneticTableSource), got {type(raw).__name__}"
            )
        return replace(raw, table=super().set_sample_index(raw.table))

    def validate(self, data: PhylogeneticTable, name: str) -> PhylogeneticTable:
        super().validate(data.table, name)
        self.check_if_not_duplicate_tips(data.tree, name)
        self.check_if_tips_match_compositional_table(data, name)
        self.check_if_edges_have_lengths(data.tree, name)
        self.check_if_edges_are_not_negative(data.tree, name)
        return data

    def sample_ids(self, data: PhylogeneticTable) -> frozenset[str]:
        return super().sample_ids(data.table)

    def select_samples(self, data: PhylogeneticTable, ids: Sequence[str]) -> PhylogeneticTable:
        return replace(data, table=super().select_samples(data.table, ids))

    def to_array(self, data: PhylogeneticTable, ids: Sequence[str]) -> np.ndarray:
        tree_connection_map = self._build_tree_connection_map(data.table, data.tree)
        species_abundance = super().to_array(data.table, ids)
        tree_abundance: np.ndarray = species_abundance @ tree_connection_map.T
        return tree_abundance.astype(np.float32)

    def layout(self, data: PhylogeneticTable) -> dict:
        return {
            "columns": [node.name for node in data.tree.preorder()],
            "tree": str(data.tree).strip(),
        }

    def check_if_not_duplicate_tips(self, tree: TreeNode, name: str) -> None:
        # dropna=False: unnamed tips (None) count as duplicates of each other.
        tip_counts = pd.Series([tip.name for tip in tree.tips()]).value_counts(
            sort=False, dropna=False
        )
        bad = tip_counts > 1
        if bad.any():
            raise DuplicateTipsError(name, tip_counts[bad])

    def check_if_tips_match_compositional_table(self, data: PhylogeneticTable, name: str) -> None:
        tip_names = {tip.name for tip in data.tree.tips()}
        columns = data.table.columns
        positions = pd.Series(range(len(columns)), index=columns)
        bad = [column not in tip_names for column in columns]
        if any(bad):
            raise TreeTipsMismatchError(name, positions[bad])

    def check_if_edges_have_lengths(self, tree: TreeNode, name: str) -> None:
        # skbio counts a missing length as 0, which silently gives wrong tip-to-tip distances.
        bad = [
            edge
            for edge in tree.traverse(include_self=False)
            if edge.length is None or not np.isfinite(edge.length)
        ]
        if bad:
            raise MissingEdgeLengthsError(name, self._edge_lengths(bad))

    def check_if_edges_are_not_negative(self, tree: TreeNode, name: str) -> None:
        bad = [
            edge
            for edge in tree.traverse(include_self=False)
            if edge.length is not None and edge.length < 0
        ]
        if bad:
            raise NegativeEdgeLengthsError(name, self._edge_lengths(bad))

    @staticmethod
    def _build_tree_connection_map(table: pd.DataFrame, tree: TreeNode) -> np.ndarray:
        node_to_idx = {node.name: i for i, node in enumerate(tree.preorder())}
        result = np.zeros((len(node_to_idx), table.shape[1]))
        for species_idx, species_name in enumerate(table.columns):
            node = tree.find(species_name)
            while node is not None:
                result[node_to_idx[node.name], species_idx] = 1
                node = node.parent
        return result

    @staticmethod
    def _edge_lengths(edges: Sequence[TreeNode]) -> pd.Series:
        return pd.Series([edge.length for edge in edges], index=[edge.name for edge in edges])
