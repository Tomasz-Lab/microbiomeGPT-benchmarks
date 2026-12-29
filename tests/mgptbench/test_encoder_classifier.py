from functools import partial

import pytest
import torch

from mgptbench.models.classifier import EncoderClassifier
from mgptbench.models.components import (
    FeatureEmbeddingTokenizer,
    GCNEEncoder,
    JointTransformerEncoder,
    MeanPooling,
    MLPClassificationHead,
)

NAME = "taxonomy_phylogenetic"
LAYOUT = {
    NAME: {
        "kind": "PhylogeneticCompositionalTable",
        "layout": {"columns": ["root", "A", "B"], "tree": "(A:0.5,B:0.1)root;"},
    }
}
STACK = {"num_layers": 1, "num_heads": 2, "dropout": 0.0, "feedforward_dim": 16}


def make_classifier(encoder) -> EncoderClassifier:
    return EncoderClassifier(
        layout=LAYOUT,
        tokenizer=partial(FeatureEmbeddingTokenizer, embedding_dim=8),
        encoder=encoder,
        pooling=MeanPooling(),
        head=MLPClassificationHead(8, hidden_dims=[4], num_classes=2, dropout=0.0),
    )


@pytest.mark.parametrize(
    "encoder",
    [
        partial(
            GCNEEncoder, input_dim=8, embedding_dim=8, num_layers=2, feedforward_dim=16, dropout=0.0
        ),
        JointTransformerEncoder(embedding_dim=8, stacks=[STACK]),
    ],
    ids=["built from the layout", "ready"],
)
def test_classifier_returns_latent_and_logits(encoder):
    model = make_classifier(encoder)

    output = model({NAME: torch.rand(5, 3)})

    assert output.latent.shape == (5, 8)
    assert output.logits.shape == (5,)


def test_classifier_rejects_other_modalities():
    model = make_classifier(JointTransformerEncoder(embedding_dim=8, stacks=[STACK]))

    with pytest.raises(ValueError, match="Expected inputs for modalities"):
        model({"pathways": torch.rand(5, 3)})
