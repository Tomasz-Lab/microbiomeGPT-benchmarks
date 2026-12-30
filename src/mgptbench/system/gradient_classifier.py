import lightning.pytorch as L
from torch import Tensor
from torchmetrics import MinMetric

from mgptbench.models.classifier import ClassifierOutput, NeuralClassifier
from mgptbench.system._common import (
    build_model,
    classification_metrics,
    update_classification_metrics,
)
from mgptbench.utils.hydra_utils import instantiate


class GradientClassifierSystem(L.LightningModule):
    """Trains a neural classifier: a loss on the logits and an optimizer step per batch."""

    def __init__(self, model_schema: dict, loss: dict | None = None, optimizer: dict | None = None):
        super().__init__()
        self.save_hyperparameters(logger=False)  # D: 0001
        self.model: NeuralClassifier = build_model(model_schema, expected=NeuralClassifier)
        self.loss_fn = instantiate(loss)
        self.optimizer_fn = instantiate(optimizer)
        self.val_metrics = classification_metrics(len(self.model.classes))
        # D: 0003 best so far val_loss and its epoch
        self.val_loss_best = MinMetric()
        self.val_loss_best_epoch = 0

    def forward(self, inputs: dict[str, Tensor]) -> ClassifierOutput:
        return ClassifierOutput(probabilities=self.model.predict_proba(inputs))

    def training_step(self, batch, batch_idx):
        logits = self.model(batch["inputs"])
        loss = self.loss_fn(logits, batch["labels"])
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=len(batch["labels"]))
        return loss

    def configure_optimizers(self):
        return self.optimizer_fn(self.parameters())

    def validation_step(self, batch, batch_idx):
        probabilities = self(batch["inputs"]).probabilities
        update_classification_metrics(self.val_metrics, probabilities, batch["labels"])
        self.log_dict(
            {f"val_{name}": metric for name, metric in self.val_metrics.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=True,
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

    def predict_step(self, batch, batch_idx):
        return {"probabilities": self(batch["inputs"]).probabilities}
