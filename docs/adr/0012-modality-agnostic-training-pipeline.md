# 0012. The training pipeline does not know modality names

Status: Proposed
Date: 2026-11-30

## Context

The data layer and the Lightning system were written for one case: taxonomy and pathways. `BacteriaDataModule` took a `taxonomy` and a `pathways` argument, `BacteriaDataset` yielded a positional `(taxonomy, pathways)` tuple and reshaped it for the model (`unsqueeze(-1)`), `AutoEncoderSystem` unpacked `xt, xp = batch` and renamed the tensors, and `CompositeLoss` took `(xt, xt_pred, xp, xp_pred)`. Every layer knew the names, the number and the order of the modalities. A run on pathways alone, a third modality, or another model meant editing all of them. The knowledge was not needed: none of these classes does anything specific to taxonomy or pathways. They were coupled to one dataset only because they were first written for it.

## Decision

Modality names live in configuration and in the modality registry only. Code between the loaded dataset and the model works on "whatever modalities it was given", keyed by name. Each component has one responsibility.

### `ModalityKind.to_array(data, ids)` (`src/data/modalities/`): how a kind becomes numbers
- Each kind already owns its kind-specific operations (`validate`, `sample_ids`, `select_samples`) so it also should know how to convert itself to array. That's why `to_array` absrtaction is added
- Returns `np.ndarray`, so `src/data` stays usable without torch (e.g. NMF/sklearn).

### `MultiOmicsDataset` (`src/data/modataset/`): what data exists
- Holds every loaded modality and the metadata, and validates them (ADR 0008).
- May hold more modalities than one run uses; one dataset config serves many experiments.
- Stays free of torch.

### `MultiOmicsDataModule` (`src/mgptbench/datamodules/`): prepare data to PyTroch model
- Takes the dataset, a list of modality names and a `Splitter` (ADR 0011).
- Splits on sample IDs (`select_samples`) and wraps each part in a `ModalityTensorDataset`. 
- Has no per-modality knowledge.

### `ModalityTensorDataset` (`src/mgptbench/datamodules/`): torch's view of one sample
- A thin adapter to torch's `Dataset` protocol: converts every modality once via `to_array`, then `__getitem__(idx)` returns `{modality name: Tensor[n_features]}`. The default collate turns this into a batch `dict[str, Tensor[B, F]]`.
- No model-specific reshape.

### `AutoEncoderSystem` and `CompositeLoss` (`src/mgptbench/`): train on whatever comes in
- The system passes the batch dict to the model and to the loss unchanged.
- `CompositeLoss.forward(targets, predictions)` computes the same per-modality loss for each key and sums it.

### The model (`ComposableAutoEncoder`): the only place that knows its tensor layout
- Takes `dict[str, Tensor[B, F]]` and returns reconstructions in the same layout. The `(B, F, 1)` layout its components need is created and removed inside `forward`.

## Consequences

- A run on a different set of modalities, including one modality, is a config change (`datamodule.modalities`). Modality order in the config does not matter at the batch level.
- A new table modality needs a registry entry and a dataset source; no code in the data module, dataset, system or loss changes.
- Each component can be tested alone with any modality names.
