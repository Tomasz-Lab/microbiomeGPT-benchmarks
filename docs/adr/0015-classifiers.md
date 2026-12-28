# 0015. Classification models are a separate family without a latent

Status: Proposed
Date: 2026-12-28

## Context

ADR 0006 requires every model to return a representation of each sample (`latent`) and treats classification only as a downstream evaluation of that latent.
Random Forest, XGBoost or TabPFN do not fit this scheme -- they predict a label directly from the abundance tables.
We need them as baselines, because #154 asks whether pretrained models beat them on the same tasks and splits.
`run_training` cannot run them either: it accepts only `MicrobiomeModel` subclasses, and its batches carry no labels.

## Decision

- Representation models (`MicrobiomeModel`, ADR 0006) map a profile to a latent.
Classifiers (`Classifier`, `mgptbench.models.classifiers`) map a profile directly to class probabilities.
A representation model with a classification head stays in the first family, because it still has a latent.
Using a classifier's internal embeddings (e.g. TabPFN's) as a latent would require a separate decision.

- The two families meet on a downstream task: the same target, samples, split and metrics.
Experiments that measure the latent itself do not apply to classifiers.

- Interface. A classifier has:
  - `contract`, a class attribute that declares the accepted modalities (ADR 0013);
  - `layout`, passed to the constructor (ADR 0014), which fixes the order in which modalities are joined into one feature matrix and gives names to its columns;
  - `fit(inputs, y)` and `predict_proba(inputs)`, where `inputs` maps modality name to an array `(n_samples, n_features)`;
  - `classes_`, the labels in the order of the `predict_proba` columns.
  - `save(path)` and `load(path)`, because each library has its own format;

- The base class joins the modalities.

- Whenever possible, a classifier is only a thin wrapper around an existing library, with its own `conf/model/*.yaml`.

- `run_classification` trains and evaluates one classifier on one target, without a Lightning `Trainer`.
It reuses `check_contract`, `load_dataset`, `MultiOmicsDataModule` (modality selection and split), `ModalityKind.to_array` and `data_state`.

- The target is a metadata column named in the task config, optionally with the list of classes to keep.
Samples with a missing label or another class are removed before the split, and the run logs how many.
Labels are read only by the task and, for stratification, the splitter; they are never part of `inputs`.

- The model is fitted on `train`. Metrics are reported on `val` and, when the split has one, on `test`.
`test` is never used for tuning or early stopping.

- Classifiers get the same input values as the representation models.
If we introduce shared scaling, classifiers use it too.

- Each run saves the fitted model, the class probabilities and true label per sample, the metrics (AUROC, AUPRC and F1, as in #153) and `split.json`.
The model is saved with its layout, classes and library version, in the library's own format where one exists.

## Consequences

- There are two training paths to maintain, and code that expects a `latent` does not work for every model in the repository.
- The same split config gives the same split only on the same samples, so both families must run on the same labelled samples.
- Regression is out of scope; if a task needs it, we add a separate `Regressor` next to `Classifier`, as scikit-learn, XGBoost and TabPFN do.
- The same task can later take latents instead of abundances as input.
- Random Forest may be saved with `joblib`, which is an exception to ADR 0001 (no pickled objects).
- Because classifiers are just wrappers, any argument of the original library's model can be set in the config without changing the code.
