import logging
from collections.abc import Iterable
from typing import ClassVar, Literal

import lightning.pytorch as L
import torch
from torch import Tensor
from torchmetrics import AUROC, Accuracy, MeanMetric, MeanSquaredError, MetricCollection, MinMetric

from mgptbench.models.autoencoder import AutoEncoderModel, AutoEncoderOutput
from mgptbench.models.base import MicrobiomeModel
from mgptbench.models.classifier import ClassifierModel, ClassifierOutput
from mgptbench.utils.hydra_utils import instantiate

log = logging.getLogger(__name__)


def _batch_size(inputs: dict[str, Tensor]) -> int:
    # Every modality has one row per sample
    return len(next(iter(inputs.values())))


def _reconstruction_metrics(modalities: Iterable[str]) -> MetricCollection:
    # Each metric gets its own inputs, so no shared compute groups
    return MetricCollection(
        {"loss": MeanMetric(), **{f"{m}_mse": MeanSquaredError() for m in modalities}},
        compute_groups=False,
    )


def _classification_metrics(num_classes: int) -> MetricCollection:
    task: Literal["binary", "multiclass"] = "binary" if num_classes == 2 else "multiclass"
    return MetricCollection(
        {
            "loss": MeanMetric(),
            "accuracy": Accuracy(task=task, num_classes=num_classes),
            "auroc": AUROC(task=task, num_classes=num_classes),
        },
        compute_groups=False,
    )


class MicrobiomeSystem(L.LightningModule):
    """What training any model shares: building it, its optimizer and tracking the best val_loss.

    A subclass names the models it trains, defines the metrics and the steps.

    The constructor arguments are stored in the checkpoint, so `load_from_checkpoint` rebuilds
    the network (including its data layout, ADR 0014) without the original data or Hydra config.
    """

    model_class: ClassVar[type[MicrobiomeModel]]
    train_metrics: MetricCollection
    val_metrics: MetricCollection

    def __init__(
        self,
        model_schema: dict,
        loss: dict | None = None,
        optimizer: dict | None = None,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)  # D: 0001

        if "layout" not in model_schema:
            raise ValueError(
                "model_schema has no data layout; checkpoints saved before ADR 0014 cannot be "
                "resumed or used for inference."
            )
        # Plain Python arguments, so the model keeps its layout as a dict, not a DictConfig
        model = instantiate({**model_schema, "_convert_": "all"})
        if not isinstance(model, self.model_class):
            raise TypeError(
                f"{type(self).__name__} trains {self.model_class.__name__} subclasses, "
                f"got {type(model).__name__}."
            )
        self.model = model
        self.loss_fn = instantiate(loss)
        self.optimizer_fn = instantiate(optimizer)

        # D: 0003 best so far val_loss and its epoch, as `val/acc_best` in lightning-hydra-template
        self.val_loss_best = MinMetric()
        self.val_loss_best_epoch = 0

    def _shared_step(self, batch, stage: str):
        raise NotImplementedError

    def _log_metrics(self, metrics: MetricCollection, stage: str) -> None:
        self.log_dict(
            {f"{stage}_{name}": metric for name, metric in metrics.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=stage == "val",
        )

    def on_train_start(self):
        # Lightning runs sanity validation before training; don't count it as a best value
        self.val_loss_best.reset()

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return
        loss = self.val_metrics["loss"].compute()
        if self.val_loss_best.update_count == 0 or loss < self.val_loss_best.compute():
            self.val_loss_best_epoch = self.current_epoch
        self.val_loss_best(loss)
        # Logged as a value, not the metric object, which Lightning would reset every epoch
        self.log("val_loss_best", self.val_loss_best.compute(), sync_dist=True)
        self.log("val_loss_best_epoch", float(self.val_loss_best_epoch))

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_step(batch, "val")

    def configure_optimizers(self):
        if self.optimizer_fn is None:
            raise ValueError("An optimizer is required for training.")
        return self.optimizer_fn(self.parameters())


class AutoEncoderSystem(MicrobiomeSystem):
    """Training, validation and prediction steps for an autoencoder over any set of modalities."""

    model_class = AutoEncoderModel

    def __init__(
        self,
        model_schema: dict,
        loss: dict | None = None,
        optimizer: dict | None = None,
    ):
        super().__init__(model_schema, loss, optimizer)
        # Separate attributes, not ModuleDict keys: "train" clashes with nn.Module.train
        self.train_metrics = _reconstruction_metrics(self.model.modalities)
        self.val_metrics = _reconstruction_metrics(self.model.modalities)

    def forward(self, inputs: dict[str, Tensor]) -> AutoEncoderOutput:
        output: AutoEncoderOutput = self.model(inputs)
        return output

    def _shared_step(self, batch, stage: str):
        if self.loss_fn is None:
            raise ValueError("A loss function is required for training and validation.")

        inputs = batch["inputs"]
        reconstructions = self(inputs).reconstructions
        loss = self.loss_fn(inputs, reconstructions)

        metrics = self.train_metrics if stage == "train" else self.val_metrics
        metrics["loss"].update(loss.detach(), weight=_batch_size(inputs))
        for modality, target in inputs.items():
            metrics[f"{modality}_mse"].update(reconstructions[modality], target)
        self._log_metrics(metrics, stage)
        return loss

    def predict_step(self, batch, batch_idx):
        output = self(batch["inputs"])
        return {**output.reconstructions, "latent": output.latent}


class ClassifierSystem(MicrobiomeSystem):
    """Training, validation and prediction steps for a classifier; needs a dataset with labels."""

    model_class = ClassifierModel

    def __init__(
        self,
        model_schema: dict,
        loss: dict | None = None,
        optimizer: dict | None = None,
    ):
        super().__init__(model_schema, loss, optimizer)
        self.train_metrics = _classification_metrics(self.model.num_classes)
        self.val_metrics = _classification_metrics(self.model.num_classes)

    def forward(self, inputs: dict[str, Tensor]) -> ClassifierOutput:
        output: ClassifierOutput = self.model(inputs)
        return output

    def _shared_step(self, batch, stage: str):
        if self.loss_fn is None:
            raise ValueError("A loss function is required for training and validation.")

        if "labels" not in batch:
            raise ValueError("A classifier needs labels: set label_column of the dataset.")

        logits = self(batch["inputs"]).logits
        labels = batch["labels"].long()
        loss = self.loss_fn(logits, labels.float() if self.model.num_classes == 2 else labels)

        metrics = self.train_metrics if stage == "train" else self.val_metrics
        metrics["loss"].update(loss.detach(), weight=len(labels))
        probabilities = self._probabilities(logits.detach())
        metrics["accuracy"].update(probabilities, labels)
        metrics["auroc"].update(probabilities, labels)
        self._log_metrics(metrics, stage)
        return loss

    def _probabilities(self, logits: Tensor) -> Tensor:
        return logits.sigmoid() if self.model.num_classes == 2 else logits.softmax(dim=-1)

    def predict_step(self, batch, batch_idx):
        output = self(batch["inputs"])
        probabilities = self._probabilities(output.logits)
        if self.model.num_classes == 2:
            probabilities = torch.stack([1 - probabilities, probabilities], dim=1)
        return {"probabilities": probabilities, "latent": output.latent}
