import pandas as pd
import pytest

from data.sources.files import CsvSource, TsvSource
from data.splits import HoldoutCohortSplitter, PredefinedSplitter, RandomSplitter, Split

# (val_size, test_size, expected sizes of train/val/test) for 40 samples
SIZE_CASES = [
    pytest.param(0.25, 0.0, (30, 10, 0), id="val-only"),
    pytest.param(0.25, 0.25, (20, 10, 10), id="val-and-test"),
]


@pytest.mark.parametrize(("val_size", "test_size", "_"), SIZE_CASES)
def test_random_split_partitions_all_samples(metadata, val_size, test_size, _):
    split = RandomSplitter(val_size=val_size, test_size=test_size).split(metadata)

    train, val, test = set(split.train), set(split.val), set(split.test)
    # Every sample lands in exactly one part
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    assert train | val | test == set(metadata.index)


@pytest.mark.parametrize(("val_size", "test_size", "expected"), SIZE_CASES)
def test_random_split_sizes_match_requested_fractions(metadata, val_size, test_size, expected):
    split = RandomSplitter(val_size=val_size, test_size=test_size).split(metadata)

    assert (len(split.train), len(split.val), len(split.test)) == expected


@pytest.mark.parametrize(("val_size", "test_size", "_"), SIZE_CASES)
def test_stratified_split_keeps_class_proportions(metadata, val_size, test_size, _):
    split = RandomSplitter(val_size=val_size, test_size=test_size, stratify_by="condition").split(
        metadata
    )

    expected = metadata["condition"].value_counts(normalize=True)
    for ids in (split.train, split.val, split.test):
        if not ids:
            continue
        proportions = metadata.loc[list(ids), "condition"].value_counts(normalize=True)
        assert proportions.to_dict() == pytest.approx(expected.to_dict())


@pytest.fixture
def cohort_metadata(metadata):
    """`metadata` with a "cohort" column: 4 cohorts of 10 samples each."""
    return metadata.assign(cohort=[f"c{i // 10}" for i in range(40)])


def test_holdout_cohort_split_puts_exactly_test_cohorts_in_test(cohort_metadata):
    split = HoldoutCohortSplitter(group_by="cohort", test_groups=["c3"]).split(cohort_metadata)

    test_cohorts = set(cohort_metadata.loc[list(split.test), "cohort"])
    train_val_cohorts = set(cohort_metadata.loc[list(split.train + split.val), "cohort"])
    assert test_cohorts == {"c3"}
    assert "c3" not in train_val_cohorts


def test_holdout_cohort_split_partitions_all_samples(cohort_metadata):
    split = HoldoutCohortSplitter(group_by="cohort", test_groups=["c3"], val_size=0.25).split(
        cohort_metadata
    )

    train, val, test = set(split.train), set(split.val), set(split.test)
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    assert train | val | test == set(cohort_metadata.index)
    assert (len(train), len(val), len(test)) == (22, 8, 10)


@pytest.mark.parametrize(
    "test_groups",
    [
        pytest.param(["C3"], id="all-missing"),
        pytest.param(["c3", "C3"], id="some-missing"),
    ],
)
def test_holdout_cohort_split_rejects_unknown_test_groups(cohort_metadata, test_groups):
    splitter = HoldoutCohortSplitter(group_by="cohort", test_groups=test_groups)

    with pytest.raises(ValueError, match="C3"):
        splitter.split(cohort_metadata)


@pytest.mark.parametrize(
    ("train", "val", "test"),
    [
        pytest.param(("s1", "s2"), ("s2",), (), id="train-val-overlap"),
        pytest.param(("s1",), ("s2",), ("s1",), id="train-test-overlap"),
        pytest.param(("s1",), ("s2",), ("s2",), id="val-test-overlap"),
        pytest.param(("s1", "s1"), ("s2",), (), id="duplicate-within-part"),
    ],
)
def test_split_rejects_sample_in_more_than_one_place(train, val, test):
    with pytest.raises(ValueError):
        Split(train=train, val=val, test=test)


def test_split_rejects_duplicated_sample_ids_in_metadata(metadata):
    duplicated = pd.concat([metadata, metadata.iloc[:4]])

    with pytest.raises(ValueError):
        RandomSplitter(val_size=0.25).split(duplicated)


@pytest.fixture
def ids_source(tmp_path):
    """Write sample ids to a CSV file, next to a column the splitter should ignore."""

    def make(name: str, ids: list[str]) -> CsvSource:
        path = tmp_path / f"{name}.csv"
        pd.DataFrame({"sample_id": ids, "value": 0.5}).to_csv(path, index=False)
        return CsvSource(path)

    return make


def test_predefined_split_reads_all_parts(metadata, ids_source):
    ids = list(metadata.index)

    split = PredefinedSplitter(
        train=ids_source("train", ids[:20]),
        val=ids_source("val", ids[20:30]),
        test=ids_source("test", ids[30:]),
        id_column="sample_id",
    ).split(metadata)

    assert split == Split(train=tuple(ids[:20]), val=tuple(ids[20:30]), test=tuple(ids[30:]))


def test_predefined_split_leaves_part_without_source_empty(metadata, ids_source):
    ids = list(metadata.index)

    split = PredefinedSplitter(
        train=ids_source("train", ids[:30]),
        test=ids_source("test", ids[30:]),
        id_column="sample_id",
    ).split(metadata)

    assert split == Split(train=tuple(ids[:30]), val=(), test=tuple(ids[30:]))


def test_predefined_split_reads_ids_from_given_column_of_another_format(metadata, tmp_path):
    path = tmp_path / "train.tsv"
    pd.DataFrame({"value": 0.5, "SampleID": metadata.index}).to_csv(path, sep="\t", index=False)

    split = PredefinedSplitter(train=TsvSource(path), id_column="SampleID").split(metadata)

    assert split.train == tuple(metadata.index)


def test_predefined_split_rejects_ids_not_in_dataset(metadata, ids_source):
    splitter = PredefinedSplitter(
        train=ids_source("train", [*metadata.index, "unknown"]), id_column="sample_id"
    )

    with pytest.raises(ValueError, match="not in the dataset.*unknown"):
        splitter.split(metadata)


def test_predefined_split_rejects_dataset_samples_not_in_any_part(metadata, ids_source):
    splitter = PredefinedSplitter(
        train=ids_source("train", list(metadata.index[:-1])), id_column="sample_id"
    )

    with pytest.raises(ValueError, match="not in any part of the split.*s39"):
        splitter.split(metadata)


def test_predefined_split_rejects_sample_in_two_parts(metadata, ids_source):
    ids = list(metadata.index)
    splitter = PredefinedSplitter(
        train=ids_source("train", ids), test=ids_source("test", ids[:1]), id_column="sample_id"
    )

    with pytest.raises(ValueError, match="overlap"):
        splitter.split(metadata)


def test_predefined_split_rejects_source_without_id_column(metadata, ids_source):
    splitter = PredefinedSplitter(
        train=ids_source("train", list(metadata.index)), id_column="SampleID"
    )

    with pytest.raises(ValueError, match="'SampleID'.*train.csv.*sample_id"):
        splitter.split(metadata)
