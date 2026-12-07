"""Lightning side of the data: turns a loaded `MultiOmicsDataset` (`src/data`) into batches."""

from mgptbench.datamodules.multiomics import MultiOmicsDataModule
from mgptbench.datamodules.tensor_dataset import ModalityTensorDataset

__all__ = ["ModalityTensorDataset", "MultiOmicsDataModule"]
