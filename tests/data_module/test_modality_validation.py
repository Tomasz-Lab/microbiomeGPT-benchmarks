from pathlib import Path

import pandas as pd
import pytest
from skbio import TreeNode

from data.modalities.kinds import (
    CompositionalTable,
    DuplicateColumnsError,
    DuplicateSampleIdsError,
    DuplicateTipsError,
    InvalidColumnNamesError,
    MissingEdgeLengthsError,
    MissingValuesError,
    NegativeEdgeLengthsError,
    NegativeValuesError,
    NonNumericColumnsError,
    PhylogeneticCompositionalTable,
    PhylogeneticTable,
    RowsNotSumToTotalError,
    TreeTipsMismatchError,
)
from data.modalities.registry import MODALITIES

KIND = CompositionalTable(total=1.0)


PHYLOGENETIC_KIND = PhylogeneticCompositionalTable(total=1.0)


def with_tree(table: pd.DataFrame, newick: str) -> PhylogeneticTable:
    # convert_underscores=False: by default skbio reads "species_a" as "species a".
    tree = TreeNode.read([newick], format="newick", convert_underscores=False)
    return PhylogeneticTable(table=table, tree=tree)


def test_check_rows_sum_to_total_accepts_valid_data(compositional_table):
    KIND._check_rows_sum_to_total(compositional_table, "taxonomy")


def test_check_rows_sum_to_total_accepts_row_sums_within_tolerance(
    compositional_table_within_tolerance,
):
    kind = CompositionalTable(total=1.0, rtol=1e-2)

    kind._check_rows_sum_to_total(compositional_table_within_tolerance, "taxonomy")


def test_check_rows_sum_to_total_rejects_rows_not_summing_to_total(compositional_table_wrong_sum):
    with pytest.raises(RowsNotSumToTotalError) as exc_info:
        KIND._check_rows_sum_to_total(compositional_table_wrong_sum, "taxonomy")

    assert list(exc_info.value.offenders.index) == ["s2", "s3"]


def test_check_non_negative_accepts_non_negative_data(compositional_table):
    KIND._check_non_negative(compositional_table, "taxonomy")


def test_check_non_negative_rejects_negative_values(compositional_table_negative):
    with pytest.raises(NegativeValuesError) as exc_info:
        KIND._check_non_negative(compositional_table_negative, "taxonomy")

    assert list(exc_info.value.offenders.index) == ["s2", "s3"]


def test_check_is_numeric_accepts_numeric_data(compositional_table):
    KIND._check_is_numeric(compositional_table, "taxonomy")


def test_check_is_numeric_rejects_strings_mixed_with_ints(compositional_table_mixed_types):
    with pytest.raises(NonNumericColumnsError) as exc_info:
        KIND._check_is_numeric(compositional_table_mixed_types, "taxonomy")

    assert list(exc_info.value.offenders.index) == ["species_b"]


def test_check_is_numeric_rejects_bool(compositional_table_bool):
    with pytest.raises(NonNumericColumnsError) as exc_info:
        KIND._check_is_numeric(compositional_table_bool, "taxonomy")

    assert list(exc_info.value.offenders.index) == ["species_b"]


def test_check_no_missing_accepts_data_without_nan(compositional_table):
    KIND._check_no_missing(compositional_table, "taxonomy")


def test_check_no_missing_rejects_nan(compositional_table_missing):
    with pytest.raises(MissingValuesError) as exc_info:
        KIND._check_no_missing(compositional_table_missing, "taxonomy")

    assert list(exc_info.value.offenders.index) == ["s2", "s3"]


def test_check_column_names_accepts_matching_names(compositional_table):
    kind = CompositionalTable(total=1.0, column_pattern=r"species_\w+")

    kind._check_column_names(compositional_table, "taxonomy", r"species_\w+")


def test_check_column_names_rejects_names_not_matching_pattern(
    compositional_table_bad_column_names,
):
    kind = CompositionalTable(total=1.0, column_pattern=r"species_\w+")

    with pytest.raises(InvalidColumnNamesError) as exc_info:
        kind._check_column_names(compositional_table_bad_column_names, "taxonomy", r"species_\w+")

    assert list(exc_info.value.offenders.index) == ["'k__Bacteria|s__Prevotella_copri'", "''"]


def test_check_unique_sample_ids_accepts_unique_ids(compositional_table):
    KIND._check_unique_sample_ids(compositional_table, "taxonomy")


def test_check_unique_sample_ids_rejects_duplicates(compositional_table_duplicate_ids):
    with pytest.raises(DuplicateSampleIdsError) as exc_info:
        KIND._check_unique_sample_ids(compositional_table_duplicate_ids, "taxonomy")

    assert list(exc_info.value.offenders.index) == ["s1", "s2"]
    assert list(exc_info.value.offenders) == [2, 2]


def test_validate_rejects_duplicate_columns(compositional_table):
    table = compositional_table.set_axis(["species_a", "species_a"], axis=1)

    with pytest.raises(DuplicateColumnsError) as exc_info:
        KIND.validate(table, "taxonomy")

    assert exc_info.value.offenders.to_dict() == {"species_a": 2}


def test_validate_accepts_valid_data_and_returns_it(compositional_table):
    kind = CompositionalTable(total=1.0, column_pattern=r"species_\w+")

    result = kind.validate(compositional_table, "taxonomy")

    assert result is compositional_table


def test_validate_rejects_rows_not_summing_to_total(compositional_table_wrong_sum):
    kind = CompositionalTable(total=1.0, column_pattern=r"species_\w+")

    with pytest.raises(RowsNotSumToTotalError) as exc_info:
        kind.validate(compositional_table_wrong_sum, "taxonomy")

    assert list(exc_info.value.offenders.index) == ["s2", "s3"]


@pytest.mark.parametrize(
    ("modality", "sample_file"),
    [("taxonomy", "taxonomy_sample.csv"), ("pathways", "pathways_sample.csv")],
)
def test_registry_spec_accepts_sample_data(modality, sample_file):
    data = pd.read_csv(Path(__file__).parents[1] / "data" / sample_file, index_col=0)

    MODALITIES.get(modality).validate(data)


@pytest.mark.parametrize(
    "newick",
    [
        "(species_a:1,species_b:2)root;",
        "(species_b:2,species_a:1)root;",
        "((species_a:1,species_c:0)x:1,species_b:2)root;",
    ],
    ids=["same_order", "other_order", "extra_tip"],
)
def test_phylogenetic_validate_accepts_tree_covering_all_columns(compositional_table, newick):
    data = with_tree(compositional_table, newick)

    assert PHYLOGENETIC_KIND.validate(data, "taxonomy") is data


def test_phylogenetic_validate_runs_compositional_checks(compositional_table_wrong_sum):
    data = with_tree(compositional_table_wrong_sum, "(species_a:1,species_b:2)root;")

    with pytest.raises(RowsNotSumToTotalError):
        PHYLOGENETIC_KIND.validate(data, "taxonomy")


@pytest.mark.parametrize(
    ("newick", "error", "offenders"),
    [
        # species_b is an internal node here, not a tip.
        ("((species_a:1,x:1)species_b:1,y:1)root;", TreeTipsMismatchError, ["species_b"]),
        (
            "((species_a:1,species_a:1)x:1,species_b:1)root;",
            DuplicateTipsError,
            ["species_a"],
        ),
        ("((species_a:-1,y:1)x:-2,species_b:1)root;", NegativeEdgeLengthsError, ["species_a", "x"]),
        ("((species_a,y:nan)x:1,species_b:1)root;", MissingEdgeLengthsError, ["species_a", "y"]),
    ],
    ids=["column_not_a_tip", "duplicate_tips", "negative_lengths", "missing_lengths"],
)
def test_phylogenetic_validate_rejects_invalid_tree(compositional_table, newick, error, offenders):
    data = with_tree(compositional_table, newick)

    with pytest.raises(error) as exc_info:
        PHYLOGENETIC_KIND.validate(data, "taxonomy")

    assert sorted(exc_info.value.offenders.index) == offenders
