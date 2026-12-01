# 0013. Models declare which modalities they accept

**Status** Proposed  
**Date** 2026-11-30

## Context

ADR 0012 keys batches by modality name and lets models infer their input dimensions from the selected data. A configuration can still select a kind of modality the model cannot process, such as a graph for a table-based model, or select several modalities for a model that expects one. These errors can surface deep in training or go undetected.

## Decision

- Each model declares a `ModelContract` that specifies the `ModalityKind` classes it accepts and the allowed number of modalities per run. The default is at least one modality with no upper limit. A model that takes exactly one modality sets the upper limit to one.

- The contract is a class attribute for any model becasue then can be inspected without creating a model instance or loading data.

- Training and factorization use the same `check_contract(contract, specs)` function to validate the `ModalitySpec`s selected for the run. Both check them before loading any data, using the specs from the modality registry for the modality names selected in the config. A `ContractError` reports the violated count limit or names the unsupported modality and its kind.


## Consequences

- Incompatible selections fail early with an error that tells the reader what to change. The same declarations can be used to build a model–dataset compatibility matrix without running the models.

- The shared check validates the configuration against the declared contract. Model tests still need to confirm that the implementation supports the inputs it declares.