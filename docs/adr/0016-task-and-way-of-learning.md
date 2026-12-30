# 0016. What a model does is separate from how it learns

Status: Proposed
Date: 2026-12-30

A concept to discuss in the review of #206, not to be merged. It would amend ADR 0006 and replace ADR 0015 (proposed in #206).

## Context

ADR 0006 defines a model as a network that returns a latent. A random forest is not a network and has no latent, so it does not fit. #206 solves this with a separate `Classifier` family and a separate `run_classification`. That class is both the definition of a classifier and a base for library wrappers (`fit`, `save`, `load`), so a neural classifier (#214) cannot implement it, and there are two training paths to maintain.

## Decision

- **`MicrobiomeModel` holds only what every model has:** `contract`, `layout` and the `modalities` derived from it. It is not an `nn.Module` and has no `forward`.

- **The task is an interface of the model.** A `Classifier` returns the probability of every class with `predict_proba`. How it is trained or saved is not part of the definition. An `AutoEncoder` encodes a sample to a latent and reconstructs it (`encode`, `decode`). The definitions do not mention `nn.Module`; an implementation adds it.

- **The way of learning is a Lightning system.** `ClassifierSystem` holds what all classifiers share: metrics, validation and prediction. `FittedClassifierSystem` collects the training batches and calls `fit` once. `GradientClassifierSystem` trains a network with a loss and an optimizer.

- **Models from libraries use composition.** `EstimatorClassifier` takes any object with `fit` and `predict_proba`. A new model is a new `conf/model/*.yaml`, not a new class.

- **The datamodule gives the labels.** `target` and `classes` select the samples and number the classes. Batches are `{"inputs": {modality: ...}, "labels": ...}`; without a target there are no labels.

- **There is one training path.** `run_training`, the datamodule, callbacks, checkpoints and loggers are the same for every model. An experiment chooses the model and the system.

| | Neural classifier | Random forest |
|---|---|---|
| data, split, metrics, checkpoints, loggers | shared | shared |
| `conf/model` | `mlp_classifier` | `random_forest` |
| `conf/system` | `gradient_classifier` | `fitted_classifier` |
| training step | loss and optimizer step | collects batches, one `fit` on the last |
| epochs | many | one |

## What changes and why

| Today | Here | Why |
|---|---|---|
| `MicrobiomeModel` is an `nn.Module` with `forward` | only `contract`, `layout`, `modalities` | a random forest is a model too; `NMF` already has a `contract` but cannot be a `MicrobiomeModel` |
| every model returns a `RepresentationOutput` with a `latent` | each task defines its own output; `RepresentationOutput` is removed and `latent` is a field of `AutoEncoderOutput` | outputs of different tasks have nothing in common; a random forest has no latent, and a made-up one would be misleading |
| `modalities` belong to the autoencoder | derived from `layout` in `MicrobiomeModel` | every model has input modalities, even if only one |
| `Classifier` in #206 has `fit`, `save`, `load` | `Classifier` has `classes` and `predict_proba` | networks do not learn or save this way; probabilities are what all classifiers share |
| hooks `_fit`, `_save`, ... and one class per library in #206 | one `EstimatorClassifier` that holds an estimator | the wrappers differ only in the library class and the save format |
| `run_classification` next to `run_training` in #206 | `run_training`, without a single changed line | one place for data, split, metrics, checkpoints and W&B |

`predict_proba` rather than `forward`, because `forward` is a PyTorch convention. Probabilities rather than logits or a class, because a forest has no logits, and AUROC and AUPRC cannot be computed from a class alone.

## How each kind of model fits

| Model | Interface | System | On this branch |
|---|---|---|---|
| random forest | `EstimatorClassifier` | `FittedClassifierSystem` | works |
| logistic regression | `EstimatorClassifier`, only a new `conf/model` | `FittedClassifierSystem` | works |
| small network (`MLPClassifier`) | `NeuralClassifier` | `GradientClassifierSystem` | works |
| PhyloGCNE | `NeuralClassifier` | `GradientClassifierSystem` | placeholder, the network is in #214 |
| XGBoost, CatBoost, TabPFN, TabICL | `EstimatorClassifier` | `FittedClassifierSystem` | not tried |
| pretrained encoder with a classification head | `NeuralClassifier` | `GradientClassifierSystem` | not tried |
| GutFormer | `AutoEncoder` | `AutoEncoderSystem` | works |

```
MicrobiomeModel                 contract, layout, modalities
├── Classifier                  classes, predict_proba
│   ├── EstimatorClassifier     + fit; holds any estimator
│   └── NeuralClassifier        + nn.Module, forward -> logits
│       ├── MLPClassifier
│       └── PhyloGCNE
└── AutoEncoder                 encode, decode
    └── ComposableAutoEncoder   + nn.Module; tokenizer, encoder, latent, decoder, head
        └── GutFormer

MicrobiomeSystem                builds the model, tracks the best val_loss
├── ClassifierSystem            metrics, validation, prediction
│   ├── FittedClassifierSystem      one fit on the whole training set
│   └── GradientClassifierSystem    loss and optimizer
└── AutoEncoderSystem
```

All classifier experiments inherit `conf/experiment/default_classifier_training.yaml` (data, target, split, trainer) and set only the model, the system and the number of epochs:

- `experiment=random_forest_training`
- `experiment=logistic_regression_training`
- `experiment=mlp_classifier_training`

Regression would be a `Regressor` next to `Classifier`, with its own system and metrics.

## Consequences

- Results of all models land in the same place, including W&B.
- Lightning is designed for networks. For a fitted model the epochs, the learning curve and resuming have no meaning, and the training set must fit in memory.
- The fitted estimator is pickled in the checkpoint, which is an exception to ADR 0001. Only systems with `pickled_state` are loaded without `weights_only`, so load such checkpoints only from trusted runs.

## Open questions

- XGBoost, CatBoost, TabPFN and TabICL are not tried yet. TabPFN is the one to check first, because it has its own save format. Each library also needs its prefix in `ALLOWED_TARGET_PREFIXES`.
- #206 also evaluates on the test set and writes the predictions of validation and test samples. `run_training` does neither yet, for any model.
- #206 checks that every part of the split has every class; here only the training set is checked.
- PhyloGCNE in #214 returns one logit for two classes and uses a binary loss. Here every network returns one logit per class, so it would need two logits or its own `predict_proba` and loss handling.
