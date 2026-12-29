"""Both classifier experiments must build and train from their configs."""

import biom
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import open_dict

from mgptbench.models.classifier import EncoderClassifier, PhyloGCNE
from mgptbench.run_training import run_training
from mgptbench.utils.hydra_utils import cfg_to_plain_dict, instantiate
from settings.hydra import CONFIG_NAME, CONFIG_PATH, VERSION_BASE

LAYOUT = {
    "taxonomy_phylogenetic": {
        "kind": "PhylogeneticCompositionalTable",
        "layout": {"columns": ["root", "1", "2"], "tree": "(1:0.5,2:0.1)root;"},
    }
}


def load_config(experiment: str):
    with initialize_config_dir(config_dir=CONFIG_PATH, version_base=VERSION_BASE):
        return compose(
            config_name=CONFIG_NAME,
            return_hydra_config=True,
            overrides=[f"experiment={experiment}"],
        )


@pytest.fixture
def tiny_phylogcne_data(tmp_path, monkeypatch):
    """Files with the names the configs expect: 20 samples, 2 taxa, split 12/4/4."""
    folder = tmp_path / "PhyloGCNE"
    folder.mkdir()
    ids = [f"s{i}" for i in range(20)]
    values = np.random.default_rng(0).dirichlet(np.ones(2), 20).T

    def write_biom(name: str, part: slice) -> None:
        table = biom.Table(values[:, part], ["1", "2"], ids[part])
        (folder / name).write_text(table.to_json("test"))

    write_biom("table.biom", slice(0, 20))
    write_biom("test_1.biom", slice(16, 20))
    (folder / "phylogeny.nwk").write_text("(1:0.5,2:0.1)root;")
    (folder / "split_1_train.tsv").write_text("\n".join(["sample_id", *ids[:12]]) + "\n")
    (folder / "split_1_val.tsv").write_text("\n".join(["sample_id", *ids[12:16]]) + "\n")
    rows = [f"{sample}\t{i % 2}" for i, sample in enumerate(ids)]
    (folder / "metadata.tsv").write_text("\n".join(["sample_id\tgroup", *rows]) + "\n")
    monkeypatch.setenv("DATASET_DIR", str(tmp_path))


def test_configurable_model_starts_from_the_original_sizes():
    models = [
        instantiate(cfg_to_plain_dict(load_config(name).model) | {"layout": LAYOUT})
        for name in ("phylogcne_training", "gcne_classifier_training")
    ]

    assert [type(model) for model in models] == [PhyloGCNE, EncoderClassifier]
    original, configurable = [
        {name: tuple(weight.shape) for name, weight in model.state_dict().items()}
        for model in models
    ]
    assert original == configurable
    # Dropout has no weights, so it is compared separately
    rates = [[m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)] for model in models]
    assert rates[0] == rates[1]


@pytest.mark.parametrize("experiment", ["phylogcne_training", "gcne_classifier_training"])
def test_experiment_trains_and_saves_checkpoints(experiment, tiny_phylogcne_data, tmp_path):
    cfg = load_config(experiment)
    with open_dict(cfg):
        cfg.task.verbose = False
        cfg.trainer.max_epochs = 1
        cfg.trainer.accelerator = "cpu"
        cfg.trainer.enable_progress_bar = False
        cfg.trainer.logger = False
        cfg.hydra.runtime.output_dir = str(tmp_path)
    HydraConfig().set_config(cfg)

    run_training(cfg)

    GlobalHydra.instance().clear()
    assert (tmp_path / "checkpoints" / "best.ckpt").exists()
    assert (tmp_path / "checkpoints" / "last.ckpt").exists()
