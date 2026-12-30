import logging
from collections.abc import Sequence
from functools import cached_property

import lightning.pytorch as L
import pandas as pd
from torch.utils.data import DataLoader

from data.modalities.registry import ModalityName
from data.modataset.base import MultiOmicsDataset
from data.splits import SampleId, Split, Splitter
from mgptbench.datamodules.tensor_dataset import ModalityTensorDataset

log = logging.getLogger(__name__)


class MultiOmicsDataModule(L.LightningDataModule):
    """Splits a loaded `MultiOmicsDataset` into DataLoaders of the selected modalities.

    Args:
        dataset: The loaded dataset.
        modalities: Names of the dataset modalities passed to the model; `batch["inputs"]` is keyed
            by them.
        splitter: Assigns samples to train/val/test, from `dataset.metadata`.
        target: Metadata column with the classes to predict; None for a model without labels.
        classes: Classes to keep, required with `target`; classes[i] becomes label i in
            `batch["labels"]`. Samples of other classes or without a label are removed.
    """

    def __init__(
        self,
        dataset: MultiOmicsDataset,
        modalities: Sequence[ModalityName],
        splitter: Splitter,
        batch_size: int = 16,
        target: str | None = None,
        classes: Sequence[str] | None = None,
    ):
        super().__init__()
        self.dataset = dataset.select_modalities(modalities)
        self.splitter = splitter
        self.batch_size = batch_size
        self.labels: pd.Series | None = None
        if target is not None:
            if not classes:
                raise ValueError(f"Target '{target}' needs the list of classes to predict.")
            self.labels = self._encode_labels(target, classes)
            self.dataset = self.dataset.select_samples(self.labels.index)

    def _encode_labels(self, target: str, classes: Sequence[str]) -> pd.Series:
        values = self.dataset.metadata.loc[list(self.dataset.sample_ids), target]
        absent = set(classes) - set(values)
        if absent:
            raise ValueError(f"No samples with '{target}' equal to {sorted(absent)}.")
        kept = values[values.isin(list(classes))]
        log.info("Target '%s': kept %d of %d samples", target, len(kept), len(values))
        return kept.map({name: label for label, name in enumerate(classes)}).astype(int)

    @cached_property
    def split(self) -> Split:
        # Only the modality samples: metadata may contain extra rows (ADR 0008).
        return self.splitter.split(self.dataset.metadata.loc[list(self.dataset.sample_ids)])

    def setup(self, stage: str | None = None):
        if stage in ("fit", "validate", None):
            self._check_train_has_every_class()
            self.train_dataset = self._tensors(self.split.train)
            self.val_dataset = self._tensors(self.split.val)
            if self.split.test:
                # Currently we are doing nothing with the test set, but we want to keep it around for future ~Fasamik39
                self.test_dataset = self._tensors(self.split.test)

        if stage in ("predict", None):
            self.predict_dataset = ModalityTensorDataset(self.dataset)

    def _check_train_has_every_class(self) -> None:
        if self.labels is not None:
            absent = set(self.labels) - set(self.labels.loc[list(self.split.train)])
            if absent:
                raise ValueError(
                    f"No training samples with label {sorted(absent)} (position in classes)."
                )

    def _tensors(self, ids: Sequence[SampleId]) -> ModalityTensorDataset:
        return ModalityTensorDataset(self.dataset.select_samples(ids), self.labels)

    @property
    def predict_index(self) -> pd.Index:
        """Sample IDs in the order of predict_dataloader."""
        return pd.Index(self.dataset.sample_ids)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False)

    def predict_dataloader(self):
        return DataLoader(self.predict_dataset, batch_size=self.batch_size, shuffle=False)
