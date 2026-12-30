"""A forest, a linear model and a network go through the same run_training - ADR 0016."""

import pandas as pd
import torch

from mgptbench.run_training import run_training
from mgptbench.utils.hydra_utils import load_from_checkpoint


def test_classifier_trains_and_is_restored_from_checkpoint(cfg_classifier, tmp_path):
    # Given
    inputs = {
        name: torch.tensor(pd.read_csv(source.path, index_col=0).to_numpy(), dtype=torch.float32)
        for name, source in cfg_classifier.modataset.modalities.items()
    }

    # When
    run_training(cfg_classifier)

    # Then
    for name in ("best", "last"):
        path = tmp_path / "checkpoints" / f"{name}.ckpt"
        model = load_from_checkpoint(cfg_classifier.system, str(path)).model
        probabilities = model.predict_proba(inputs)
        assert model.classes == ("healthy", "RA")
        assert probabilities.shape == (20, 2)
        torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(20))
