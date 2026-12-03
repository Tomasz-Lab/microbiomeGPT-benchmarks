from collections.abc import Sequence
from functools import cached_property

import lightning.pytorch as L
import pandas as pd
from torch.utils.data import DataLoader

from data.modalities.registry import ModalityName
from data.modataset.base import MultiOmicsDataset
from data.splits import Split, Splitter
from mgptbench.datamodules.tensor_dataset import ModalityTensorDataset
from mgptbench.schema import DataSchema


class MultiOmicsDataModule(L.LightningDataModule):
    """Splits a loaded `MultiOmicsDataset` into DataLoaders of the selected modalities.

    Args:
        dataset: The loaded dataset.
        modalities: Names of the dataset modalities passed to the model; batches are keyed by them.
        splitter: Assigns samples to train/val/test, from `dataset.metadata`.
    """

    def __init__(
        self,
        dataset: MultiOmicsDataset,
        modalities: Sequence[ModalityName],
        splitter: Splitter,
        batch_size: int = 16,
    ):
        super().__init__()
        self.dataset = dataset.select_modalities(modalities)
        self.splitter = splitter
        self.batch_size = batch_size

    @cached_property
    def split(self) -> Split:
        # Only the modality samples: metadata may contain extra rows (ADR 0008).
        return self.splitter.split(self.dataset.metadata.loc[list(self.dataset.sample_ids)])

    def setup(self, stage: str | None = None):
        if stage in ("fit", "validate", None):
            self.train_dataset = ModalityTensorDataset(
                self.dataset.select_samples(self.split.train)
            )
            self.val_dataset = ModalityTensorDataset(self.dataset.select_samples(self.split.val))
            if self.split.test:
                # Currently we are doing nothing with the test set, but we want to keep it around for future ~Fasamik39
                self.test_dataset = ModalityTensorDataset(
                    self.dataset.select_samples(self.split.test)
                )

        if stage in ("predict", None):
            self.predict_dataset = ModalityTensorDataset(self.dataset)

    @property
    def predict_index(self) -> pd.Index:
        """Sample IDs in the order of predict_dataloader."""
        return pd.Index(self.dataset.sample_ids)

    def data_schema(self) -> DataSchema:
        return DataSchema(
            {
                name: tuple(modality.data.columns)
                for name, modality in self.dataset.modalities.items()
            }
        )

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False)

    def predict_dataloader(self):
        return DataLoader(self.predict_dataset, batch_size=self.batch_size, shuffle=False)
