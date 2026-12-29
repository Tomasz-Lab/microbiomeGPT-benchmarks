"""Every sample must reach the model with its own label."""

import pandas as pd

from data.modalities.base import Modality, ModalitySpec
from data.modalities.kinds import CompositionalTable
from data.modataset.base import MultiOmicsDataset
from data.splits import Split, Splitter
from mgptbench.datamodules import MultiOmicsDataModule

SPEC = ModalitySpec(name="taxonomy", kind=CompositionalTable(total=1.0), scope="per_sample")
# The first feature identifies the sample; labels and rows are in different, unsorted orders
FIRST_FEATURE = {"s3": 0.3, "s1": 0.1, "s4": 0.4, "s2": 0.2}
LABELS = {"s2": 1, "s4": 1, "s1": 0, "s3": 0}


class FixedSplitter(Splitter):
    def split(self, metadata: pd.DataFrame) -> Split:
        return Split(train=("s4", "s1"), val=("s2",), test=("s3",))


def make_data_module(label_column: str | None) -> MultiOmicsDataModule:
    table = pd.DataFrame({"a": FIRST_FEATURE, "b": {k: 1 - v for k, v in FIRST_FEATURE.items()}})
    dataset = MultiOmicsDataset(
        name="dummy",
        modalities={"taxonomy": Modality(spec=SPEC, data=table.loc[list(FIRST_FEATURE)])},
        metadata=pd.DataFrame({"group": pd.Series(LABELS)}).loc[list(LABELS)],
        label_column=label_column,
    )
    return MultiOmicsDataModule(dataset, ["taxonomy"], FixedSplitter(), batch_size=2)


def test_every_sample_gets_its_own_label():
    data_module = make_data_module(label_column="group")
    data_module.setup("fit")

    parts = {
        "train": data_module.train_dataset,
        "val": data_module.val_dataset,
        "test": data_module.test_dataset,
    }
    label_by_feature = {FIRST_FEATURE[sample]: label for sample, label in LABELS.items()}
    assert {name: len(part) for name, part in parts.items()} == {"train": 2, "val": 1, "test": 1}
    for part in parts.values():
        for i in range(len(part)):
            first_feature = round(part[i]["inputs"]["taxonomy"][0].item(), 1)
            assert part[i]["labels"] == label_by_feature[first_feature]


def test_batch_has_labels_only_if_the_dataset_has_them():
    labeled, unlabeled = make_data_module(label_column="group"), make_data_module(label_column=None)
    labeled.setup("fit")
    unlabeled.setup("fit")

    batch = next(iter(labeled.train_dataloader()))
    assert batch["inputs"]["taxonomy"].shape == (2, 2)
    assert batch["labels"].shape == (2,)
    assert set(next(iter(unlabeled.train_dataloader()))) == {"inputs"}
