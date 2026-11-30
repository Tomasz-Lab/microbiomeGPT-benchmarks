# 0012. The training pipeline does not know modality names

Status: Proposed
Date: 2026-11-30

## Context

The data layer and the Lightning system were written for one case: taxonomy and pathways. `BacteriaDataModule` took a `taxonomy` and a `pathways` argument, `BacteriaDataset` yielded a positional `(taxonomy, pathways)` tuple and reshaped it for the model (`unsqueeze(-1)`), `AutoEncoderSystem` unpacked `xt, xp = batch` and renamed the tensors, and `CompositeLoss` took `(xt, xt_pred, xp, xp_pred)`. Every layer knew the names, the number and the order of the modalities. A run on pathways alone, a third modality, or another model meant editing all of them. The knowledge was not needed: none of these classes does anything specific to taxonomy or pathways. They were coupled to one dataset only because they were first written for it.

## Decision

Modality names live only in configuration and in the modality registry. Every component between the loaded dataset and the model works on whatever modalities it is given, keyed by name. Each component has one responsibility:

- **`ModalityKind`**: knows how its kind of data becomes numbers. It already owns the other kind-specific operations (validation, sample selection), so conversion belongs here too. It returns numpy arrays, so `src/data` stays independent of torch.
- **`MultiOmicsDataset`**: knows what data exists. Holds and validates all loaded modalities and the metadata (ADR 0008), possibly more than one run uses, and defines the sample order.
- **`MultiOmicsDataModule`**: decides which data a run uses and how it is split. Selects the modalities named in the config and splits samples with a `Splitter` (ADR 0011).
- **`ModalityTensorDataset`**: presents one sample to PyTorch, as tensors keyed by modality name. It is an adapter only: no model-specific reshaping.
- **`AutoEncoderSystem`**: runs training, validation and prediction steps. Passes batches to the model and the loss as they come and reports metrics per modality.
- **`CompositeLoss`**: applies the same loss to each modality and sums the results.
- **The model**: the only component that knows its own internal tensor layout.

## Consequences

- A run on a different set of modalities, including one modality, is a config change (`datamodule.modalities`). Modality order in the config does not matter at the batch level.
- A new table modality needs a registry entry and a dataset source; no code in the data module, dataset, system or loss changes.
- Each component can be tested alone with any modality names.
