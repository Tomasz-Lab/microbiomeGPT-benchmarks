from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from data.modalities.registry import ModalityName
from data.modataset.base import MultiOmicsDataset


class ModalityTensorDataset(Dataset):
    """Yields one sample as a dict:

    inputs: {modality name: Tensor[n_features]} for every modality of `dataset`
    labels: class number of the sample; only if `labels` are given
    """

    def __init__(self, dataset: MultiOmicsDataset, labels: pd.Series | None = None) -> None:
        not_per_sample = [
            name
            for name, modality in dataset.modalities.items()
            if modality.spec.scope != "per_sample"
        ]
        if not_per_sample:
            raise ValueError(
                f"Only per-sample modalities can be batched, got non-per-sample: {not_per_sample}"
            )

        ids = dataset.sample_ids
        self.tensors: dict[ModalityName, torch.Tensor] = {
            name: torch.from_numpy(modality.spec.kind.to_array(modality.data, ids))
            for name, modality in dataset.modalities.items()
        }
        self.labels = None
        if labels is not None:
            # By sample ID, so labels follow the row order of the tensors
            self.labels = torch.tensor(labels.loc[list(ids)].to_numpy(), dtype=torch.long)
        self.n_samples = len(ids)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample: dict[str, Any] = {
            "inputs": {name: tensor[idx] for name, tensor in self.tensors.items()}
        }
        if self.labels is not None:
            sample["labels"] = self.labels[idx]
        return sample
