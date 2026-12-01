# 0014. A trained model remembers the layout of the data it was trained on

Status: Proposed
Date: 2026-12-01

## Context

A trained model binds its weights to the structure of its input, for example row `i` of a feature embedding to column `i` of a table. Nothing records that structure as part of the model. When training resumes or inference runs on new data, a different number of features fails late with an unclear shape error, and the same number of different or reordered features runs without error and gives wrong results. ADR 0013 checks which kinds of modality a model accepts, and `ModalityKind.validate` checks that data is valid on its own, but neither checks that new data matches the data a trained model was built from.

## Decision

- **Layout.** The part of a modality's structure that model weights bind to, as plain JSON. It does not depend on the model. For `CompositionalTable` it is the ordered list of column names. Other kinds define their own, for example a node vocabulary for a graph or a token alphabet for sequences.

- **`ModalityKind` describes the layout.** Each kind has `layout(data) -> dict`, because the kind already owns the structure of its data (validation, sample selection, conversion to arrays). A new kind of modality describes its own layout.

- **`MultiOmicsDataset.layout()`** returns the kind and the layout of every modality. Training, inference and callbacks all read it from there.

- **The model is built from the layout and keeps it.** The model constructor takes the layout and derives its sizes from it, so sizes and feature names cannot disagree. The layout is stored with the model config in the checkpoint (ADR 0001), so the model can be rebuilt without data.

- **One shared check.** `check_layout(expected, actual)` compares the layout of the trained model with the layout of the loaded data and requires them to be equal. It fails with a `LayoutMismatchError` that names missing or extra modalities, changed kinds and, per modality, missing features, extra features or a different order.

- **When the check runs.** Inference and resume rebuild the model from the checkpoint and check `model.layout` against the loaded data before `predict` or `fit` starts.

- **Scope of the rule.** A trained model remembers everything it fitted on its training data that changes how input is read. Today that is the layout. State fitted on data that may be added later, such as normalisation statistics or a vocabulary built from the data, follows the same rule and is stored in the checkpoint.

## Consequences

- Resume and inference on data that does not match the trained model fail before any batch is processed, with an error that names the modality and the differing features.
- The check requires an exact match. A model that identifies features by name and could accept reordered or partial data would need a relaxed comparison; we do not add that until such a model exists.
- On resume the whole system (model, loss and optimizer) is rebuilt from the checkpoint, so changes to `cfg.model` and `cfg.system` are ignored. Resume continues the trained model; it does not build a new one.
- The model is built with plain Python arguments (`_convert_: all`), so it keeps its layout as a `dict`, not as an OmegaConf container, and compares it with the data as such.
- Checkpoints saved before this change have no layout and cannot be resumed or used for inference. We do not migrate them.
- Every new `ModalityKind` must implement `layout`.
