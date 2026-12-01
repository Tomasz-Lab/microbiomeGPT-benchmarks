import pandas as pd
from sklearn.model_selection import train_test_split

from data.splits.base import Split, Splitter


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
