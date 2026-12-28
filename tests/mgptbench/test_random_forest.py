"""[purbancz] The Random Forest wrapper, built from its config and run on the sample data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from data.modalities.base import Modality
from data.modalities.specs import PATHWAYS, TAXONOMY
from data.modataset.base import MultiOmicsDataset
from mgptbench.models.classifiers import RandomForest
from mgptbench.utils.hydra_utils import cfg_to_plain_dict, instantiate
from settings.hydra import CONFIG_PATH

DATA_DIR = Path(__file__).parents[1] / "data"


@pytest.fixture(scope="module")
def dataset() -> MultiOmicsDataset:
    metadata = pd.read_csv(DATA_DIR / "metadata_sample.csv").set_index("sample_id")
    modalities = {
        spec.name: Modality(
            spec=spec, data=pd.read_csv(DATA_DIR / f"{spec.name}_sample.csv", index_col=0)
        )
        for spec in (TAXONOMY, PATHWAYS)
    }
    # [purbancz] Only two samples are CRC
    kept = metadata.index[metadata["disease"].isin(["healthy", "RA"])]
    return MultiOmicsDataset("sample", modalities, metadata).select_samples(kept)


@pytest.fixture(scope="module")
def inputs(dataset) -> dict[str, np.ndarray]:
    return {
        name: modality.spec.kind.to_array(modality.data, dataset.sample_ids)
        for name, modality in dataset.modalities.items()
    }


@pytest.fixture(scope="module")
def labels(dataset) -> np.ndarray:
    return dataset.metadata.loc[list(dataset.sample_ids), "disease"].to_numpy()


def build_model(dataset: MultiOmicsDataset, seed: int = 0) -> RandomForest:
    cfg = OmegaConf.create(
        {
            "task": {"seed": seed},
            "model": OmegaConf.load(Path(CONFIG_PATH) / "model" / "random_forest.yaml"),
        }
    )
    # [purbancz] _convert_ keeps the layout a plain dict, as in AutoEncoderSystem
    return instantiate(
        {**cfg_to_plain_dict(cfg.model), "layout": dataset.layout(), "_convert_": "all"}
    )


def test_runs_on_sample_data(dataset, inputs, labels):
    # When
    model = build_model(dataset).fit(inputs, labels)
    probabilities = model.predict_proba(inputs)

    # Then
    assert model.classes_.tolist() == ["RA", "healthy"]
    assert probabilities.shape == (len(labels), 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    # [purbancz] Training samples, so this only checks that columns follow classes_
    assert (model.classes_[probabilities.argmax(axis=1)] == labels).mean() > 0.95
    assert len(model.feature_names) == model.model.n_features_in_


def test_seed_from_config_makes_runs_reproducible(dataset, inputs, labels):
    first, second, other = (
        build_model(dataset, seed).fit(inputs, labels).predict_proba(inputs) for seed in (0, 0, 1)
    )

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)


def test_saved_model_gives_the_same_predictions(dataset, inputs, labels, tmp_path):
    # Given
    model = build_model(dataset).fit(inputs, labels)

    # When
    model.save(tmp_path)
    restored = RandomForest.load(tmp_path)

    # Then
    np.testing.assert_array_equal(restored.predict_proba(inputs), model.predict_proba(inputs))
    assert restored.model.get_params() == model.model.get_params()
