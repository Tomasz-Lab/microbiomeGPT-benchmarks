"""Classifiers trained with gradients."""

from abc import abstractmethod
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from data.modalities.kinds import CompositionalTable
from mgptbench.models.classifier.base import Classifier
from mgptbench.models.contract import ModelContract


class NeuralClassifier(Classifier, nn.Module):
    """The same classifier as any other; `forward` is added, because the loss needs logits."""

    @abstractmethod
    def forward(self, inputs: dict[str, Tensor]) -> Tensor:
        """inputs: modality -> (batch_size, num_features).

        Returns logits (batch_size, num_classes), before the softmax.
        """

    def predict_proba(self, inputs: dict[str, Tensor]) -> Tensor:
        logits: Tensor = self(inputs)
        return logits.softmax(dim=-1)


class MLPClassifier(NeuralClassifier):
    """The smallest network that shows the gradient path: the joined tables and one hidden layer."""

    contract = ModelContract(accepts=(CompositionalTable,))

    def __init__(self, layout: dict[str, dict], classes: Sequence[str], hidden_dim: int):
        super().__init__()
        self.layout = layout
        self.classes = tuple(classes)
        num_features = sum(len(entry["layout"]["columns"]) for entry in layout.values())
        self.hidden = nn.Sequential(
            nn.LayerNorm(num_features), nn.Linear(num_features, hidden_dim), nn.ReLU()
        )
        self.head = nn.Linear(hidden_dim, len(self.classes))

    def forward(self, inputs: dict[str, Tensor]) -> Tensor:
        hidden = self.hidden(torch.cat([inputs[m] for m in self.layout], dim=1))
        logits: Tensor = self.head(hidden)
        return logits
