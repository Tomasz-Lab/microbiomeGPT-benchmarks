import pandas as pd
from sklearn.model_selection import train_test_split

from data.sources.base import Source
from data.splits.base import SampleId, Split, Splitter


class RandomSplitter(Splitter):
    """Baseline: samples assigned at random, optionally stratified by a label column."""

    def __init__(
        self,
        val_size: float = 0.1,
        test_size: float = 0.0,
        seed: int = 0,
        stratify_by: str | None = None,
    ):
        self.val_size = val_size
        self.test_size = test_size
        self.seed = seed
        self.stratify_by = stratify_by

    def split(self, metadata: pd.DataFrame) -> Split:
        # Pass int number of samples to train_test_split
        # insted of proportion to avoid float precision errors ~ Fasamik39
        n = len(metadata)
        n_val = round(n * self.val_size)
        n_test = round(n * self.test_size)

        train, holdout = train_test_split(
            metadata,
            test_size=n_val + n_test,
            random_state=self.seed,
            stratify=metadata[self.stratify_by] if self.stratify_by else None,
        )
        if n_test == 0:
            return Split(train=tuple(train.index), val=tuple(holdout.index))

        val, test = train_test_split(
            holdout,
            test_size=n_test,
            random_state=self.seed,
            stratify=holdout[self.stratify_by] if self.stratify_by else None,
        )
        return Split(train=tuple(train.index), val=tuple(val.index), test=tuple(test.index))


class HoldoutCohortSplitter(Splitter):
    """
    Named cohorts held out as test; remaining cohorts split into train/val.

    Measures generalisation to unseen studies.

    Note: val_size here is a fraction of the non-test samples, unlike
    RandomSplitter where it is a fraction of all samples.
    """

    def __init__(
        self,
        group_by: str,
        test_groups: list[str],
        val_size: float = 0.1,
        seed: int = 0,
    ):
        self.group_by = group_by
        self.test_groups = test_groups
        self.val_size = val_size
        self.seed = seed

    def split(self, metadata: pd.DataFrame) -> Split:
        missing = set(self.test_groups) - set(metadata[self.group_by])
        if missing:
            raise ValueError(f"test_groups {sorted(missing)} not found in column '{self.group_by}'")

        is_test = metadata[self.group_by].isin(self.test_groups)
        train, val = train_test_split(
            metadata[~is_test], test_size=self.val_size, random_state=self.seed
        )
        return Split(
            train=tuple(train.index),
            val=tuple(val.index),
            test=tuple(metadata.index[is_test]),
        )


class PredefinedSplitter(Splitter):
    """
    Split prepared earlier, e.g. published with a paper: sample ids of each part come from a source.

    Only the ids are used; other columns of the source are ignored. A part without a source is empty.
    Together the parts must cover exactly the samples of the dataset.

    Args:
        train, val, test: Source of each part.
        id_column: Column with the sample ids, the same in every source.
    """

    def __init__(
        self,
        train: Source[pd.DataFrame],
        id_column: str,
        val: Source[pd.DataFrame] | None = None,
        test: Source[pd.DataFrame] | None = None,
    ):
        self.train = train
        self.val = val
        self.test = test
        self.id_column = id_column

    def split(self, metadata: pd.DataFrame) -> Split:
        split = Split(
            train=self._read_ids(self.train),
            val=self._read_ids(self.val),
            test=self._read_ids(self.test),
        )

        split_ids = {*split.train, *split.val, *split.test}
        dataset_ids = set(metadata.index)
        self._check_split_ids_in_dataset(split_ids, dataset_ids)
        self._check_all_samples_assigned(split_ids, dataset_ids)
        return split

    def _check_split_ids_in_dataset(
        self, split_ids: set[SampleId], dataset_ids: set[SampleId]
    ) -> None:
        unknown = split_ids - dataset_ids
        if unknown:
            raise ValueError(
                f"{len(unknown)} sample(s) of the split are not in the dataset, "
                f"e.g. {sorted(unknown, key=str)[:5]}"
            )

    def _check_all_samples_assigned(
        self, split_ids: set[SampleId], dataset_ids: set[SampleId]
    ) -> None:
        unassigned = dataset_ids - split_ids
        if unassigned:
            raise ValueError(
                f"{len(unassigned)} sample(s) of the dataset are not in any part of the split, "
                f"e.g. {sorted(unassigned, key=str)[:5]}"
            )

    def _read_ids(self, source: Source[pd.DataFrame] | None) -> tuple[SampleId, ...]:
        if source is None:
            return ()
        table = source.read()
        if self.id_column not in table.columns:
            raise ValueError(
                f"Column '{self.id_column}' with sample ids not found in {source.describe().location}, "
                f"its first columns: {list(table.columns[:5])}"
            )
        return tuple(table[self.id_column])
