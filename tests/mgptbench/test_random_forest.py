"""A random forest goes through the same run_training as the networks - ADR 0016."""

import pandas as pd
import torch

from mgptbench.models.classifier import EstimatorClassifier
from mgptbench.run_training import run_training
from mgptbench.utils.hydra_utils import load_from_checkpoint


def read_tables(cfg) -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_csv(source.path, index_col=0)
        for name, source in cfg.modataset.modalities.items()
    }


def test_checkpoint_gives_the_same_predictions(cfg_random_forest, tmp_path, monkeypatch):
    # Given
    trained = []
    original = EstimatorClassifier.fit
    monkeypatch.setattr(
        EstimatorClassifier,
        "fit",
        lambda self, *args: (original(self, *args), trained.append(self)),
    )
    inputs = {
        name: torch.tensor(table.to_numpy(), dtype=torch.float32)
        for name, table in read_tables(cfg_random_forest).items()
    }

    # When
    run_training(cfg_random_forest)

    # Then
    for name in ("best", "last"):
        path = tmp_path / "checkpoints" / f"{name}.ckpt"
        restored = load_from_checkpoint(cfg_random_forest.system, str(path)).model
        probabilities = restored.predict_proba(inputs)
        assert restored.classes == ("healthy", "RA")
        assert probabilities.shape == (20, 2)
        torch.testing.assert_close(probabilities, trained[0].predict_proba(inputs))
