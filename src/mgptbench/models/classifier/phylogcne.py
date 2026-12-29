"""The original PhyloGCNE (github.com/xu-research-lab/PhyloGCNE), frozen at the sizes of its CRC 16S runs.

To try other values, configure an EncoderClassifier instead.
"""

from functools import partial

from data.modalities.kinds import PhylogeneticCompositionalTable
from mgptbench.models.classifier.encoder_classifier import EncoderClassifier
from mgptbench.models.components import (
    FeatureEmbeddingTokenizer,
    GCNEEncoder,
    MeanPooling,
    MLPClassificationHead,
)
from mgptbench.models.contract import ModelContract

TOKEN_DIM = 32
EMBEDDING_DIM = 100
NUM_LAYERS = 4
FEEDFORWARD_DIM = 200
HEAD_HIDDEN_DIMS = (50,)
DROPOUT = 0.1


class PhyloGCNETokenizer(FeatureEmbeddingTokenizer):
    def reset_parameters(self) -> None:
        # The original keeps PyTorch's default weights here, not Xavier
        self.value_projection.reset_parameters()


class PhyloGCNE(EncoderClassifier):
    contract = ModelContract(accepts=(PhylogeneticCompositionalTable,), max_modalities=1)

    def __init__(self, layout: dict[str, dict]):
        super().__init__(
            layout=layout,
            tokenizer=partial(PhyloGCNETokenizer, embedding_dim=TOKEN_DIM),
            encoder=partial(
                GCNEEncoder,
                input_dim=TOKEN_DIM,
                embedding_dim=EMBEDDING_DIM,
                num_layers=NUM_LAYERS,
                feedforward_dim=FEEDFORWARD_DIM,
                dropout=DROPOUT,
            ),
            pooling=MeanPooling(),
            head=MLPClassificationHead(
                EMBEDDING_DIM, HEAD_HIDDEN_DIMS, num_classes=2, dropout=DROPOUT
            ),
        )
