"""Small functions used by several systems."""

from typing import Any

from torch import Tensor, nn
from torchmetrics import MeanMetric, MetricCollection
from torchmetrics.classification import (
    MulticlassAUROC,
    MulticlassAveragePrecision,
    MulticlassF1Score,
)

from mgptbench.models.base import MicrobiomeModel
from mgptbench.utils.hydra_utils import instantiate


def build_model(model_schema: dict, expected: type[MicrobiomeModel]) -> Any:
    """Build the model from its config and check that the system can train it."""
    if "layout" not in model_schema:
        raise ValueError(
            "model_schema has no data layout; checkpoints saved before ADR 0014 cannot be "
            "resumed or used for inference."
        )
    # Plain Python arguments, so the model keeps its layout as a dict, not a DictConfig
    model = instantiate({**model_schema, "_convert_": "all"})
    if not isinstance(model, expected):
        raise TypeError(
            f"This system trains {expected.__name__} subclasses, got {type(model).__name__}."
        )
    return model


def classification_metrics(num_classes: int) -> MetricCollection:
    """Loss, AUROC, AUPRC and F1; the last three are means over classes."""
    # Each metric gets its own inputs, so no shared compute groups
    return MetricCollection(
        {
            "loss": MeanMetric(),
            "auroc": MulticlassAUROC(num_classes, average="macro"),
            "auprc": MulticlassAveragePrecision(num_classes, average="macro"),
            "f1": MulticlassF1Score(num_classes, average="macro"),
        },
        compute_groups=False,
    )


def update_classification_metrics(
    metrics: MetricCollection, probabilities: Tensor, labels: Tensor
) -> None:
    # Log loss; clamped, because a forest can give a class exactly zero
    loss = nn.functional.nll_loss(probabilities.clamp_min(1e-7).log(), labels)
    metrics["loss"].update(loss, weight=len(labels))
    for name in ("auroc", "auprc", "f1"):
        metrics[name].update(probabilities, labels)
