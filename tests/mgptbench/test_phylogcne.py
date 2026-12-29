import torch

from mgptbench.models.classifier import PhyloGCNE

NAME = "taxonomy_phylogenetic"
LAYOUT = {
    NAME: {
        "kind": "PhylogeneticCompositionalTable",
        "layout": {"columns": ["root", "A", "B"], "tree": "(A:0.5,B:0.1)root;"},
    }
}


def test_phylogcne_has_the_original_sizes():
    model = PhyloGCNE(LAYOUT)

    output = model({NAME: torch.rand(5, 3)})

    assert model.tokenizer.feature_embeddings(NAME).shape == (3, 32)
    assert output.latent.shape == (5, 100)
    assert output.logits.shape == (5,)
    # Every weight of the original, counted from its layers, for a tree with 3 nodes
    tokenizer = (32 + 32) + 3 * 32
    first_block = 32 * 100 + 100 + 100 + 200 + (32 * 100 + 100)  # msg, edge, bias, norm, residual
    next_block = 100 * 100 + 100 + 100 + 200
    ffn = (100 * 200 + 200) + (200 * 100 + 100) + 200
    head = (100 * 50 + 50) + (50 + 1)
    expected = tokenizer + first_block + 3 * next_block + 4 * ffn + head
    assert sum(p.numel() for p in model.parameters()) == expected
