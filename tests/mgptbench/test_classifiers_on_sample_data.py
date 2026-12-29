"""[purbancz] Every wrapped classifier, built from its config and run on the sample data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from huggingface_hub import try_to_load_from_cache
from omegaconf import OmegaConf

from data.modalities.base import Modality
from data.modalities.specs import PATHWAYS, TAXONOMY
from data.modataset.base import MultiOmicsDataset
from mgptbench.models.classifiers import Classifier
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


@pytest.fixture(params=["random_forest", "xgboost", "tabpfn", "catboost", "tabicl"])
def model_config(request) -> str:
    if request.param == "tabpfn" and not tabpfn_weights().exists():
        pytest.skip(f"TabPFN weights not found: {tabpfn_weights()}")
    if request.param == "tabicl" and not tabicl_weights_cached():
        pytest.skip("TabICL weights not found in the Hugging Face cache")
    return request.param


def tabpfn_weights() -> Path:
    from tabpfn.model_loading import get_cache_dir

    return get_cache_dir() / OmegaConf.load(Path(CONFIG_PATH) / "model" / "tabpfn.yaml").model_path


def tabicl_weights_cached() -> bool:
    filename = OmegaConf.load(Path(CONFIG_PATH) / "model" / "tabicl.yaml").checkpoint_version
    return isinstance(try_to_load_from_cache("jingang/TabICL", filename), str)


def build_model(
    model_config: str, dataset: MultiOmicsDataset, seed: int = 0, **params
) -> Classifier:
    cfg = OmegaConf.create(
        {
            "task": {"seed": seed},
            "model": OmegaConf.load(Path(CONFIG_PATH) / "model" / f"{model_config}.yaml"),
        }
    )
    if model_config in ("tabpfn", "catboost"):
        params = {"n_estimators": 1, **params}
    if model_config == "tabicl":
        params = {"n_estimators": 2, "device": "cpu", **params}
    # [purbancz] _convert_ keeps the layout a plain dict, as in AutoEncoderSystem
    return instantiate(
        {
            **cfg_to_plain_dict(cfg.model),
            **params,
            "layout": dataset.layout(),
            "_convert_": "all",
        }
    )


def test_runs_on_sample_data(model_config, dataset, inputs, labels):
    # When
    model = build_model(model_config, dataset).fit(inputs, labels)
    probabilities = model.predict_proba(inputs)

    # Then
    assert model.classes_.tolist() == ["RA", "healthy"]
    assert probabilities.shape == (len(labels), 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    # [purbancz] Training samples, so this only checks that columns follow classes_
    assert (model.classes_[probabilities.argmax(axis=1)] == labels).mean() > 0.95
    assert len(model.feature_names) == model.model.n_features_in_


def test_seed_from_config_makes_runs_reproducible(model_config, dataset, inputs, labels):
    params = {"subsample": 0.5} if model_config == "xgboost" else {}
    first, second, other = (
        build_model(model_config, dataset, seed, **params).fit(inputs, labels).predict_proba(inputs)
        for seed in (0, 0, 1)
    )

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)


def test_saved_model_gives_the_same_predictions(model_config, dataset, inputs, labels, tmp_path):
    # Given
    model = build_model(model_config, dataset).fit(inputs, labels)

    # When
    model.save(tmp_path)
    restored = type(model).load(tmp_path)

    # Then
    np.testing.assert_array_equal(restored.predict_proba(inputs), model.predict_proba(inputs))
    assert restored.classes_.tolist() == model.classes_.tolist()
