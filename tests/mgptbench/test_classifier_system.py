import lightning.pytorch as L
import pytest
import torch
from torch.utils.data import DataLoader

from mgptbench.system import ClassifierSystem

NAME = "taxonomy_phylogenetic"
LAYOUT = {
    NAME: {
        "kind": "PhylogeneticCompositionalTable",
        "layout": {"columns": ["root", "A", "B"], "tree": "(A:0.5,B:0.1)root;"},
    }
}
LOSSES = {2: "torch.nn.BCEWithLogitsLoss", 3: "torch.nn.CrossEntropyLoss"}


def make_system(num_classes: int) -> ClassifierSystem:
    components = "mgptbench.models.components"
    model_schema = {
        "_target_": "mgptbench.models.classifier.EncoderClassifier",
        "layout": LAYOUT,
        "tokenizer": {
            "_target_": f"{components}.FeatureEmbeddingTokenizer",
            "_partial_": True,
            "embedding_dim": 16,
        },
        "encoder": {
            "_target_": f"{components}.GCNEEncoder",
            "_partial_": True,
            "input_dim": 16,
            "embedding_dim": 16,
            "num_layers": 2,
            "feedforward_dim": 32,
            "dropout": 0.0,
        },
        "pooling": {"_target_": f"{components}.MeanPooling"},
        "head": {
            "_target_": f"{components}.MLPClassificationHead",
            "embedding_dim": 16,
            "hidden_dims": [16],
            "num_classes": num_classes,
            "dropout": 0.0,
        },
    }
    return ClassifierSystem(
        model_schema=model_schema,
        loss={"_target_": LOSSES[num_classes]},
        optimizer={"_target_": "torch.optim.AdamW", "_partial_": True, "lr": 0.01},
    )


def make_samples(num_classes: int) -> list[dict]:
    """The class of a sample is set by the abundance of A."""
    abundance = torch.linspace(0, 1, 91)[:-1]
    return [
        {
            "inputs": {NAME: torch.stack([torch.tensor(1.0), a, 1 - a])},
            "labels": (a * num_classes).long(),
        }
        for a in abundance
    ]


@pytest.mark.parametrize("num_classes", [2, 3])
def test_classifier_learns_the_labels(num_classes):
    L.seed_everything(0)
    system = make_system(num_classes)
    samples = make_samples(num_classes)
    trainer = L.Trainer(
        max_epochs=30,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )

    trainer.fit(
        system,
        DataLoader(samples, batch_size=16, shuffle=True),
        DataLoader(samples, batch_size=16),
    )

    assert trainer.callback_metrics["val_accuracy"] > 0.9
    assert trainer.callback_metrics["val_auroc"] > 0.95
    assert {"train_loss", "val_loss", "val_loss_best"} <= set(trainer.callback_metrics)


@pytest.mark.parametrize("num_classes", [2, 3])
def test_predictions_are_probabilities_of_every_class(num_classes):
    system = make_system(num_classes).eval()

    prediction = system.predict_step({"inputs": {NAME: torch.rand(4, 3)}}, 0)

    assert prediction["probabilities"].shape == (4, num_classes)
    torch.testing.assert_close(prediction["probabilities"].sum(dim=1), torch.ones(4))
    assert prediction["latent"].shape == (4, 16)


def test_training_without_labels_is_rejected():
    system = make_system(num_classes=2)

    with pytest.raises(ValueError, match="needs labels"):
        system.training_step({"inputs": {NAME: torch.rand(4, 3)}}, 0)
