from abc import ABC, abstractmethod
from collections.abc import Sequence

from torch import Tensor, nn

from mgptbench.models.components._initialization import xavier_init_


class Head(nn.Module, ABC):
    """[purbancz] Projects hidden states to one reconstructed value per feature."""

    @abstractmethod
    def forward(self, hidden_states: Tensor) -> Tensor:
        """[purbancz] (batch_size, num_features, embedding_dim) to (batch_size, num_features, 1)."""


class LinearHead(Head):
    """[purbancz] One linear projection to a single value, shared by all features."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.projection = nn.Linear(embedding_dim, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        xavier_init_(self.projection)

    def forward(self, hidden_states: Tensor) -> Tensor:
        reconstruction: Tensor = self.projection(hidden_states)
        return reconstruction


class ClassificationHead(nn.Module, ABC):
    """Turns the vector of a sample into the logits of its class."""

    num_classes: int

    @abstractmethod
    def forward(self, latent: Tensor) -> Tensor:
        """(batch_size, embedding_dim) to logits, before the sigmoid or softmax:
        (batch_size,) for two classes, (batch_size, num_classes) for more."""


class MLPClassificationHead(ClassificationHead):
    """Hidden layers of any number and size, then one linear layer to the logits.

    Args:
        hidden_dims: Size of each hidden layer; empty means a single linear layer.
        num_classes: Two classes need only one logit, more classes get one logit each.
    """

    def __init__(
        self, embedding_dim: int, hidden_dims: Sequence[int], num_classes: int, dropout: float
    ):
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be at least 2, got {num_classes}.")
        self.num_classes = num_classes

        layers: list[nn.Module] = []
        in_dim = embedding_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)])
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1 if num_classes == 2 else num_classes))
        self.seq = nn.Sequential(*layers)

    def forward(self, latent: Tensor) -> Tensor:
        logits: Tensor = self.seq(latent)
        return logits.squeeze(-1) if self.num_classes == 2 else logits
