import lightning.pytorch as L
import torch
from torch import Tensor

from mgptbench.models.classifier import ClassifierOutput, SklearnClassifier
from mgptbench.system._common import (
    build_model,
    classification_metrics,
    update_classification_metrics,
)


class FittedClassifierSystem(L.LightningModule):
    """Trains a model with one `fit` on the whole training set, e.g. a random forest."""

    def __init__(self, model_schema: dict):
        super().__init__()
        self.save_hyperparameters(logger=False)  # D: 0001
        self.model: SklearnClassifier = build_model(model_schema, expected=SklearnClassifier)
        self.val_metrics = classification_metrics(len(self.model.classes))

    def forward(self, inputs: dict[str, Tensor]) -> ClassifierOutput:
        return ClassifierOutput(probabilities=self.model.predict_proba(inputs))

    def on_train_start(self):
        self._check_one_epoch_on_one_device()
        self._batches: list[dict] = []

    def training_step(self, batch, batch_idx):
        self._batches.append(batch)
        if self.trainer.is_last_batch:
            self.model.fit(*self._whole_training_set())

    def configure_optimizers(self):
        return None  # nothing to optimize step by step

    def validation_step(self, batch, batch_idx):
        probabilities = self(batch["inputs"]).probabilities
        update_classification_metrics(self.val_metrics, probabilities, batch["labels"])
        self.log_dict(
            {f"val_{name}": metric for name, metric in self.val_metrics.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

    def predict_step(self, batch, batch_idx):
        return {"probabilities": self(batch["inputs"]).probabilities}

    # The estimator has no PyTorch weights, so it is saved in the checkpoint as a pickled object

    def on_save_checkpoint(self, checkpoint):
        checkpoint["estimator"] = self.model.estimator

    def on_load_checkpoint(self, checkpoint):
        self.model.estimator = checkpoint["estimator"]

    @classmethod
    def load_from_checkpoint(cls, *args, **kwargs):
        # Unpickling can run any code: load only checkpoints from trusted runs
        return super().load_from_checkpoint(*args, **{**kwargs, "weights_only": False})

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
