"""Place for PhyloGCNE; the network itself is in #214."""

from collections.abc import Sequence

from torch import Tensor

from data.modalities.kinds import CompositionalTable
from mgptbench.models.classifier.neural import ClassifierOutput, NeuralClassifier
from mgptbench.models.contract import ModelContract


class PhyloGCNE(NeuralClassifier):
    """Tokenizer -> graph network on the phylogenetic tree -> pooling (latent) -> head (logits).

    It has to provide only what is below; training, metrics and checkpoints come from
    `GradientClassifierSystem`, as for `MLPClassifier`.
    """

    # In #214: the table with a phylogenetic tree, exactly one modality
    contract = ModelContract(accepts=(CompositionalTable,), max_modalities=1)

    def __init__(self, layout: dict[str, dict], classes: Sequence[str]):
        raise NotImplementedError("Only a placeholder, see #214.")

    def forward(self, inputs: dict[str, Tensor]) -> ClassifierOutput:
        raise NotImplementedError("Only a placeholder, see #214.")
