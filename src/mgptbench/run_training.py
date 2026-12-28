import logging

import hydra
import lightning.pytorch as L
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from data.load import load_dataset
from data.modalities.registry import MODALITIES
from data.modataset.base import MultiOmicsDataset
from mgptbench.datamodules import MultiOmicsDataModule
from mgptbench.models.base import MicrobiomeModel
from mgptbench.models.contract import check_contract
from mgptbench.models.layout import check_layout
from mgptbench.utils.checkpoints import prepare_resume_checkpoint
from mgptbench.utils.data_state import data_state
from mgptbench.utils.environment import environment_state
from mgptbench.utils.git_state import git_state
from mgptbench.utils.hydra_utils import cfg_to_plain_dict, load_from_checkpoint
from mgptbench.utils.log_config import setup_logging

log = logging.getLogger(__name__)


def _check_model_contract(cfg: DictConfig) -> None:
    """D: 0013 fail on modalities the model cannot use, before loading data."""
    model_class = hydra.utils.get_object(cfg.model._target_)
    if not issubclass(model_class, MicrobiomeModel):
        raise TypeError(f"{model_class.__name__} is not a MicrobiomeModel")
    specs = [MODALITIES.get(name) for name in cfg.datamodule.modalities]
    check_contract(model_class.contract, specs)


def _create_training_data(cfg: DictConfig) -> tuple[MultiOmicsDataset, MultiOmicsDataModule]:
    """Keep the original dataset for source logging before the datamodule selects modalities."""
    dataset_spec = hydra.utils.instantiate(cfg.modataset)
    dataset = load_dataset(dataset_spec)
    datamodule = hydra.utils.instantiate(cfg.datamodule)(dataset=dataset)
    return dataset, datamodule


def _build_or_restore_system(cfg: DictConfig, layout: dict[str, dict]) -> L.LightningModule:
    system: L.LightningModule
    if cfg.task.resume_from is None:
        # D: 0001, 0014 the model is built from the data layout and stores it in the checkpoint
        model_schema = {**cfg_to_plain_dict(cfg.model), "layout": layout}
        system = hydra.utils.instantiate(cfg.system)(model_schema=model_schema)
    else:
        # D: 0014 resume continues the trained model, so it is rebuilt from the checkpoint
        system = load_from_checkpoint(cfg.system, cfg.task.resume_from)
        check_layout(system.model.layout, layout)
    return system


def _log_run_metadata(
    cfg: DictConfig,
    trainer: L.Trainer,
    dataset: MultiOmicsDataset,
    datamodule: MultiOmicsDataModule,
) -> None:
    # D: 0003, 0004
    if not trainer.loggers:
        return

    output_dir = HydraConfig.get().runtime.output_dir
    hparams = {
        "config": cfg_to_plain_dict(cfg),
        "code": git_state(output_dir),
        "env": environment_state(trainer),
        "dataset_stats": data_state(
            [source.describe().location for source in dataset.sources.values()],
            datamodule.split,
            output_dir,
        ),
    }
    for logger in trainer.loggers:
        logger.log_hyperparams(hparams)


def run_training(cfg: DictConfig, **_: object) -> None:
    setup_logging(logging.INFO if cfg.task.verbose else logging.WARNING)
    log.info("Starting training script..")
    L.seed_everything(cfg.task.seed, workers=True)

    _check_model_contract(cfg)
    dataset, datamodule = _create_training_data(cfg)
    system = _build_or_restore_system(cfg, datamodule.dataset.layout())
    trainer = hydra.utils.instantiate(cfg.trainer)

    _log_run_metadata(cfg, trainer, dataset, datamodule)
    ckpt_path = prepare_resume_checkpoint(trainer.checkpoint_callbacks, cfg.task.resume_from)
    trainer.fit(system, datamodule=datamodule, ckpt_path=ckpt_path)
