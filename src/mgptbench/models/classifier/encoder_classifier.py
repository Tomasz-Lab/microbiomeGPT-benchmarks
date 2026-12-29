"""Neural classifiers built around an encoder, e.g. a graph network or a transformer."""

from collections.abc import Callable

from torch import Tensor

from data.modalities.kinds import CompositionalTable
from mgptbench.models.classifier.base import ClassifierModel, ClassifierOutput
from mgptbench.models.components import ClassificationHead, Encoder, Pooling, Tokenizer
from mgptbench.models.contract import ModelContract


class EncoderClassifier(ClassifierModel):
    """Architecture: Tokenizer -> Encoder -> Pooling -> ClassificationHead

    Every part can be swapped. For neural networks trained with gradients only; a model without
    an encoder (e.g. a random forest on the table) does not belong here.
    """

    contract = ModelContract(accepts=(CompositionalTable,))

    def __init__(
        self,
        layout: dict[str, dict],
        tokenizer: Callable[[dict[str, dict]], Tokenizer],
        encoder: Encoder | Callable[[dict[str, dict]], Encoder],
        pooling: Pooling,
        head: ClassificationHead,
    ):
        super().__init__()
        self.layout = layout
        self.modalities = tuple(layout)
        self.tokenizer = tokenizer(layout)
        self.encoder = encoder if isinstance(encoder, Encoder) else encoder(layout)
        self.pooling = pooling
        self.head = head
        self.num_classes = head.num_classes

    def forward(self, inputs: dict[str, Tensor]) -> ClassifierOutput:
        if set(inputs) != set(self.modalities):
            raise ValueError(
                f"Expected inputs for modalities {sorted(self.modalities)}, got {sorted(inputs)}."
            )
        # Components work on (batch_size, num_features, 1): one value per feature token
        ordered_inputs = {modality: inputs[modality].unsqueeze(-1) for modality in self.modalities}

        hidden_states = self.encoder(self.tokenizer(ordered_inputs))
        latent = self.pooling(hidden_states)
        return ClassifierOutput(latent=latent, logits=self.head(latent))
