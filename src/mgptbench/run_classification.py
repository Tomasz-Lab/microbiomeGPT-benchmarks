import json
import logging
from collections.abc import Sequence
from pathlib import Path

import hydra
import lightning.pytorch as L
import numpy as np
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from data.load import load_dataset
from data.modalities.registry import MODALITIES
from data.modataset.base import MultiOmicsDataset
from data.splits import SampleId, Split
from mgptbench.models.classifiers import Classifier
from mgptbench.models.contract import check_contract
from mgptbench.utils.data_state import data_state
from mgptbench.utils.git_state import git_state
from mgptbench.utils.hydra_utils import cfg_to_plain_dict, instantiate
from mgptbench.utils.log_config import setup_logging
from mgptbench.utils.metrics import auprc, auroc, f1

log = logging.getLogger(__name__)

METRICS = {"auroc": auroc, "auprc": auprc, "f1": f1}


def _check_classifier_contract(cfg: DictConfig) -> None:
    model_class = hydra.utils.get_object(cfg.model._target_)
    if not issubclass(model_class, Classifier):
        raise TypeError(f"{model_class.__name__} is not a Classifier")
    check_contract(model_class.contract, [MODALITIES.get(m) for m in cfg.datamodule.modalities])


def select_labelled(
    dataset: MultiOmicsDataset, target: str, classes: Sequence | None = None
) -> MultiOmicsDataset:
    labels = dataset.metadata.loc[list(dataset.sample_ids), target]
    keep = labels.notna()
    n_missing = int((~keep).sum())
    if classes is not None:
        absent = set(classes) - set(labels[keep])
        if absent:
            raise ValueError(f"No samples with '{target}' equal to {sorted(absent, key=str)}.")
        keep &= labels.isin(list(classes))
    log.info(
        "Target '%s': kept %d of %d samples, removed %d without a label and %d of other classes",
        target,
        keep.sum(),
        len(labels),
        n_missing,
        len(labels) - n_missing - keep.sum(),
    )
    return dataset.select_samples(labels.index[keep])


def _check_classes_in_split(split: Split, labels: pd.Series) -> None:
    classes = set(labels)
    for part, ids in (("train", split.train), ("val", split.val), ("test", split.test)):
        absent = classes - set(labels.loc[list(ids)])
        if ids and absent:
            raise ValueError(
                f"Split part '{part}' has no samples of {sorted(absent, key=str)}; "
                "change the splitter (e.g. stratify_by) or task.classes."
            )


def _to_arrays(dataset: MultiOmicsDataset, ids: Sequence[SampleId]) -> dict[str, np.ndarray]:
    return {
        name: modality.spec.kind.to_array(modality.data, ids)
        for name, modality in dataset.modalities.items()
    }


def run_classification(cfg: DictConfig, **_: object) -> None:
    setup_logging(logging.INFO if cfg.task.verbose else logging.WARNING)
    output_dir = Path(HydraConfig.get().runtime.output_dir)

    L.seed_everything(cfg.task.seed)

    _check_classifier_contract(cfg)
    dataset = load_dataset(hydra.utils.instantiate(cfg.modataset))
    dataset = select_labelled(dataset, cfg.task.target, cfg.task.classes)
    datamodule = hydra.utils.instantiate(cfg.datamodule)(dataset=dataset)
    dataset, split = datamodule.dataset, datamodule.split
    labels = dataset.metadata[cfg.task.target]
    _check_classes_in_split(split, labels)

    run_info = {
        "config": cfg_to_plain_dict(cfg),
        "code": git_state(output_dir),
        "dataset_stats": data_state(
            [source.describe().location for source in dataset.sources.values()], split, output_dir
        ),
    }
    (output_dir / "run.json").write_text(json.dumps(run_info, indent=2))

    model: Classifier = instantiate(
        {**cfg_to_plain_dict(cfg.model), "layout": dataset.layout(), "_convert_": "all"}
    )
    model.fit(_to_arrays(dataset, split.train), labels.loc[list(split.train)].to_numpy())
    model.save(output_dir / "model")

    metrics, predictions = {}, []
    for part, ids in (("val", split.val), ("test", split.test)):
        if not ids:
            continue
        y = labels.loc[list(ids)].to_numpy()
        probabilities = model.predict_proba(_to_arrays(dataset, ids))
        metrics[part] = {
            name: metric(y, probabilities, model.classes_) for name, metric in METRICS.items()
        }
        log.info("%s: %s", part, metrics[part])
        table = pd.DataFrame(probabilities, columns=[f"prob_{c}" for c in model.classes_])
        table.insert(0, "sample_id", list(ids))
        table.insert(1, "split", part)
        table.insert(2, "label", y)
        predictions.append(table)

    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.concat(predictions).to_csv(output_dir / "predictions.csv", index=False)
    log.info("Done. Saved to %s", output_dir)
