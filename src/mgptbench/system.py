import logging
from collections.abc import Iterable
from pathlib import Path

import lightning.pytorch as L
import torch
from torch import Tensor
from torchmetrics import MeanMetric, MeanSquaredError, MetricCollection, MinMetric

from mgptbench.models.autoencoder import AutoEncoderModel, AutoEncoderOutput
from mgptbench.schema import DataSchema
from mgptbench.utils.hydra_utils import instantiate

log = logging.getLogger(__name__)


def _batch_size(batch: dict[str, Tensor]) -> int:
    # Every modality has one row per sample
    return len(next(iter(batch.values())))


def _stage_metrics(modalities: Iterable[str]) -> MetricCollection:
    # Each metric gets its own inputs, so no shared compute groups
    return MetricCollection(
        {"loss": MeanMetric(), **{f"{m}_mse": MeanSquaredError() for m in modalities}},
        compute_groups=False,
    )


class AutoEncoderSystem(L.LightningModule):
    """Training, validation and prediction steps for an autoencoder over any set of modalities.

    The constructor arguments are stored in the checkpoint, so `load_from_checkpoint` rebuilds
    the network (including its data schema) without the original data or Hydra config.
    """

    def __init__(
        self,
        model_schema: dict,
        loss: dict | None = None,
        optimizer: dict | None = None,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)  # D: 0001

        model = instantiate(model_schema)
        if not isinstance(model, AutoEncoderModel):
            raise TypeError(
                f"AutoEncoderSystem trains AutoEncoderModel subclasses, got {type(model).__name__}."
            )
        self.model = model
        self.loss_fn = instantiate(loss)
        self.optimizer_fn = instantiate(optimizer)

        # Separate attributes, not ModuleDict keys: "train" clashes with nn.Module.train
        self.train_metrics = _stage_metrics(model.modalities)
        self.val_metrics = _stage_metrics(model.modalities)
        # D: 0003 best so far val_loss and its epoch, as `val/acc_best` in lightning-hydra-template
        self.val_loss_best = MinMetric()
        self.val_loss_best_epoch = 0

    def forward(self, inputs: dict[str, Tensor]) -> AutoEncoderOutput:
        output: AutoEncoderOutput = self.model(inputs)
        return output

    def _shared_step(self, batch, stage: str):
        if self.loss_fn is None:
            raise ValueError("A loss function is required for training and validation.")

        reconstructions = self(batch).reconstructions
        loss = self.loss_fn(batch, reconstructions)

        metrics = self.train_metrics if stage == "train" else self.val_metrics
        metrics["loss"].update(loss.detach(), weight=_batch_size(batch))

        for modality, target in batch.items():
            metrics[f"{modality}_mse"].update(reconstructions[modality], target)

        self.log_dict(
            {f"{stage}_{name}": metric for name, metric in metrics.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=stage == "val",
        )
        return loss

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

    def predict_step(self, batch, batch_idx):
        output = self(batch)
        return {**output.reconstructions, "latent": output.latent}

    def configure_optimizers(self):
        if self.optimizer_fn is None:
            raise ValueError("An optimizer is required for training.")
        return self.optimizer_fn(self.parameters())


def check_schema(expected: DataSchema, actual: DataSchema):
    for modality, names in expected.feature_names.items():
        actual_names = actual.feature_names.get(modality)
        if actual_names is None:
            raise ValueError(f"The data has no {modality} features, but the checkpoint needs them.")
        if actual_names != names:
            raise ValueError(
                f"{modality} features differ from the checkpoint: expected {len(names)} columns, "
                f"got {len(actual_names)} (names or order do not match)."
            )


def verify_checkpoint_schema(path: str | Path, data_schema: DataSchema):
    """Fail if the data columns differ from those the checkpoint was trained on."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model_schema = checkpoint.get("hyper_parameters", {}).get("model_schema", {})
    if "data_schema" not in model_schema:
        raise ValueError(
            f"Checkpoint {path} has no model_schema.data_schema; it was not saved by this system."
        )
    expected = model_schema["data_schema"]["feature_names"]
    check_schema(DataSchema.from_dict(expected), data_schema)
