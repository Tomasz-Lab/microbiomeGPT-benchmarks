import logging
from collections.abc import Iterable
from typing import Any, ClassVar

import lightning.pytorch as L
import torch
from torch import Tensor, nn
from torchmetrics import MeanMetric, MeanSquaredError, MetricCollection, MinMetric
from torchmetrics.classification import (
    MulticlassAUROC,
    MulticlassAveragePrecision,
    MulticlassF1Score,
)

from mgptbench.models.autoencoder import AutoEncoder, AutoEncoderOutput
from mgptbench.models.base import MicrobiomeModel
from mgptbench.models.classifier import (
    Classifier,
    ClassifierOutput,
    NeuralClassifier,
    SklearnClassifier,
)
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
    # Two classes are treated as many: every metric is the mean over classes
    return MetricCollection(
        {
            "loss": MeanMetric(),
            "auroc": MulticlassAUROC(num_classes, average="macro"),
            "auprc": MulticlassAveragePrecision(num_classes, average="macro"),
            "f1": MulticlassF1Score(num_classes, average="macro"),
        },
        compute_groups=False,
    )


class MicrobiomeSystem(L.LightningModule):
    """What training any model shares: building it, its optimizer and tracking the best val_loss.

    A subclass names the models it trains, defines the metrics and the steps.

    The Trainer calls only the steps of the system, never a method of the model or `forward`. Each
    system calls what its models have, e.g. a loss on `forward` or one `fit`.

    The constructor arguments are stored in the checkpoint, so `load_from_checkpoint` rebuilds
    the network (including its data layout, ADR 0014) without the original data or Hydra config.
    """

    model_class: ClassVar[type[MicrobiomeModel]]
    """The models this system can train; it relies on their methods. Any other model is rejected."""

    model: Any
    pickled_state: ClassVar[bool] = False
    """Whether the checkpoint holds a pickled object; if so, load it only from a trusted run."""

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

    model_class = AutoEncoder  # encode, decode
    model: AutoEncoder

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
        latent = self.model.encode(inputs)
        return AutoEncoderOutput(latent=latent, reconstructions=self.model.decode(latent))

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
    """What every classifier shares however it learns: metrics, validation and prediction.

    Needs a datamodule with a target. A subclass adds the way of learning.
    """

    model_class = Classifier  # predict_proba
    model: Classifier

    def __init__(
        self,
        model_schema: dict,
        loss: dict | None = None,
        optimizer: dict | None = None,
    ):
        super().__init__(model_schema, loss, optimizer)
        self.val_metrics = _classification_metrics(len(self.model.classes))

    def forward(self, inputs: dict[str, Tensor]) -> ClassifierOutput:
        return ClassifierOutput(probabilities=self.model.predict_proba(inputs))

    def _shared_step(self, batch, stage: str):
        labels = batch["labels"]
        probabilities = self(batch["inputs"]).probabilities
        # Log loss; clamped, because a forest can give a class exactly zero
        loss = nn.functional.nll_loss(probabilities.clamp_min(1e-7).log(), labels)

        self.val_metrics["loss"].update(loss, weight=len(labels))
        for name in ("auroc", "auprc", "f1"):
            self.val_metrics[name].update(probabilities, labels)
        self._log_metrics(self.val_metrics, stage)
        return loss

    def predict_step(self, batch, batch_idx):
        return {"probabilities": self(batch["inputs"]).probabilities}


class GradientClassifierSystem(ClassifierSystem):
    """Trains a network: a loss on the logits and an optimizer step per batch."""

    model_class = NeuralClassifier  # forward, which gives logits
    model: NeuralClassifier

    def training_step(self, batch, batch_idx):
        if self.loss_fn is None:
            raise ValueError("A loss function is required for training.")
        loss = self.loss_fn(self.model(batch["inputs"]), batch["labels"])
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=len(batch["labels"]))
        return loss


class FittedClassifierSystem(ClassifierSystem):
    """Trains a model with one `fit` on the whole training set, e.g. a random forest."""

    model_class = SklearnClassifier  # fit
    model: SklearnClassifier
    pickled_state = True

    def on_train_start(self):
        super().on_train_start()
        self._check_one_epoch_on_one_device()
        self._batches: list[dict] = []

    def training_step(self, batch, batch_idx):
        self._batches.append(batch)
        if self.trainer.is_last_batch:
            self.model.fit(*self._whole_training_set())

    def configure_optimizers(self):
        return None

    def on_save_checkpoint(self, checkpoint):
        checkpoint["estimator"] = self.model.estimator

    def on_load_checkpoint(self, checkpoint):
        self.model.estimator = checkpoint["estimator"]

    def _whole_training_set(self) -> tuple[dict[str, Tensor], Tensor]:
        inputs = {
            modality: torch.cat([batch["inputs"][modality] for batch in self._batches])
            for modality in self.model.modalities
        }
        return inputs, torch.cat([batch["labels"] for batch in self._batches])

    def _check_one_epoch_on_one_device(self) -> None:
        if self.trainer.max_epochs != 1 or self.trainer.world_size != 1:
            raise ValueError(
                "A model fitted once needs trainer.max_epochs=1 and trainer.devices=1."
            )
