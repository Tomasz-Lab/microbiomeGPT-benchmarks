# 0016. What a model does is separate from how it learns

Status: Proposed
Date: 2026-12-30

A concept to discuss in the review of #206, not to be merged. It would amend ADR 0006 and replace ADR 0015 (proposed in #206).

## Context

ADR 0006 defines a model as a network that returns a latent. A random forest is not a network and has no latent, so it does not fit. #206 solves this with a separate `Classifier` family and a separate `run_classification`. That class is both the definition of a classifier and a base for library wrappers (`fit`, `save`, `load`), so a neural classifier (#214) cannot implement it, and there are two training paths to maintain.

## Decision

- **`MicrobiomeModel` holds only what every model has:** `contract`, `layout` and the `modalities` derived from it. It is not an `nn.Module` and has no `forward`.

- **The task is an interface of the model.** A `Classifier` returns the probability of every class with `predict_proba`. How it is trained or saved is not part of the definition. A neural classifier implements the same interface.

- **The way of learning is a Lightning system.** `ClassifierSystem` holds what all classifiers share: metrics, validation and prediction. `FittedClassifierSystem` collects the training batches and calls `fit` once. A system for neural classifiers would be another subclass, with a loss and an optimizer.

- **Models from libraries use composition.** `EstimatorClassifier` takes any object with `fit` and `predict_proba`. A new model is a new `conf/model/*.yaml`, not a new class.

- **The datamodule gives the labels.** `target` and `classes` select the samples and number the classes. Batches are `{"inputs": {modality: ...}, "labels": ...}`; without a target there are no labels.

- **There is one training path.** `run_training`, the datamodule, callbacks, checkpoints and loggers are the same for every model. An experiment chooses the model and the system.

| | Autoencoder | Random forest |
|---|---|---|
| data, split, checkpoints, loggers | shared | shared |
| `conf/model` | `gut_former` | `random_forest` |
| `conf/system` | `autoencoder` | `fitted_classifier` |
| training step | loss and optimizer step | collects batches, one `fit` on the last |
| epochs | many | one |

## What changes and why

| Today | Here | Why |
|---|---|---|
| `MicrobiomeModel` is an `nn.Module` with `forward` | only `contract`, `layout`, `modalities` | a random forest is a model too; `NMF` already has a `contract` but cannot be a `MicrobiomeModel` |
| every model returns a `latent` | only models that learn a representation | a random forest has none, and a made-up one would be misleading |
| `modalities` belong to the autoencoder | derived from `layout` in `MicrobiomeModel` | every model has input modalities, even if only one |
| `Classifier` in #206 has `fit`, `save`, `load` | `Classifier` has `classes` and `predict_proba` | networks do not learn or save this way; probabilities are what all classifiers share |
| hooks `_fit`, `_save`, ... and one class per library in #206 | one `EstimatorClassifier` that holds an estimator | the wrappers differ only in the library class and the save format |
| `run_classification` next to `run_training` in #206 | `run_training`, without a single changed line | one place for data, split, metrics, checkpoints and W&B |

`predict_proba` rather than `forward`, because `forward` is a PyTorch convention. Probabilities rather than logits or a class, because a forest has no logits, and AUROC and AUPRC cannot be computed from a class alone.

## How other models would fit

Only the random forest is implemented on this branch. The rest are sketches.

**Another model from a library** is a config. For example a linear model, with scaling fitted on the training set only:

```yaml
_target_: mgptbench.models.classifier.EstimatorClassifier
classes: ${datamodule.classes}
estimator:
  _target_: sklearn.pipeline.make_pipeline
  _args_:
    - _target_: sklearn.preprocessing.StandardScaler
    - _target_: sklearn.linear_model.LogisticRegression
```

**A neural classifier** (e.g. PhyloGCNE from #214) is the same `Classifier`, with `forward` added for its loss, and a system that trains with gradients:

```python
class NeuralClassifier(Classifier, nn.Module):
    @abstractmethod
    def forward(self, inputs) -> ClassifierOutput: ...  # logits, for the loss

    def predict_proba(self, inputs) -> Tensor: ...  # forward, then softmax


class GradientClassifierSystem(ClassifierSystem):
    model_class = NeuralClassifier

    def training_step(self, batch, batch_idx): ...  # loss on the logits
    def configure_optimizers(self): ...
```

A pretrained encoder with a classification head fits here too, so it can be compared with the random forest by the same code.

**An autoencoder that is not a network** (e.g. PCA or NMF): what defines an autoencoder is encoding and decoding, not `nn.Module`:

```python
class AutoEncoder(MicrobiomeModel):
    @abstractmethod
    def encode(self, inputs) -> Tensor: ...

    @abstractmethod
    def decode(self, latent) -> dict[str, Tensor]: ...
```

**Regression** would be a `Regressor` next to `Classifier`, with its own system and metrics.

## Consequences

- Results of all models land in the same place, including W&B.
- Lightning is designed for networks. For a fitted model the epochs, the learning curve and resuming have no meaning, and the training set must fit in memory.
- The fitted estimator is pickled in the checkpoint, which is an exception to ADR 0001. Only systems with `pickled_state` are loaded without `weights_only`, so load such checkpoints only from trusted runs.

## Open questions

- XGBoost, CatBoost, TabPFN and TabICL are not tried yet. TabPFN is the one to check first, because it has its own save format. Each library also needs its prefix in `ALLOWED_TARGET_PREFIXES`.
- #206 also evaluates on the test set and writes the predictions of validation and test samples. `run_training` does neither yet, for any model.
- #206 checks that every part of the split has every class; here only the training set is checked.
- `AutoEncoderModel` is still a network here. We would loosen it as sketched above when the first autoencoder that is not one arrives.
