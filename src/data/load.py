from data.modalities.base import Modality
from data.modalities.registry import MODALITIES
from data.modataset.base import MultiOmicsDataset, MultiOmicsDatasetSpec


def load_dataset(dataset_spec: MultiOmicsDatasetSpec) -> MultiOmicsDataset:
    """Build a `MultiOmicsDataset` from its recipe."""
    modalities = {}
    for name, source in dataset_spec.modalities.items():
        modality_spec = MODALITIES.get(name)
        raw = modality_spec.kind.set_sample_index(source.read())
        data = modality_spec.validate(raw)
        modalities[name] = Modality(spec=modality_spec, data=data)

    raw_metadata = dataset_spec.metadata.read()
    # The first column is the sample id, as in the modality tables.
    metadata = raw_metadata.set_index(raw_metadata.columns[0])

    return MultiOmicsDataset(
        name=dataset_spec.name,
        modalities=modalities,
        metadata=metadata,
        sources={**dataset_spec.modalities, "metadata": dataset_spec.metadata},
        label_column=dataset_spec.label_column,
    )
