import torch
import torch.nn as nn
from torch.nn.functional import mse_loss


class CompositeLoss(nn.Module):
    """Reconstruction + distance + variance loss, computed per modality and summed."""

    def __init__(self, distance_weight: float = 0.1, variance_weight: float = 0.1) -> None:
        super().__init__()
        self.distance_weight = distance_weight
        self.variance_weight = variance_weight

    def forward(
        self, targets: dict[str, torch.Tensor], predictions: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """targets, predictions: modality -> (batch_size, num_features)."""
        losses = [self.per_modality(targets[m], predictions[m]) for m in targets]
        return torch.stack(losses).sum()

    def per_modality(self, x: torch.Tensor, x_pred: torch.Tensor) -> torch.Tensor:
        recon = mse_loss(x_pred, x)
        dist = mse_loss(torch.cdist(x_pred, x_pred), torch.cdist(x, x))
        var = torch.abs(x.var() - x_pred.var())
        return recon + self.distance_weight * dist + self.variance_weight * var
