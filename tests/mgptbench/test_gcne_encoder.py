"""Unit tests of GCNEEncoder and its parts."""

import torch

from mgptbench.models.components import GCNEEncoder
from mgptbench.models.components._gcne_encoder_parts import GCNEBlock

LAYOUT = {
    "taxonomy_phylogenetic": {
        "kind": "PhylogeneticCompositionalTable",
        "layout": {
            "columns": ["root", "AB", "A", "B", "C"],
            "tree": "((A:0.5,B:0.1)AB:0.2,C:0.3)root;",
        },
    }
}


def test_node_collects_normalised_messages_from_itself_and_its_children():
    # Tree: root (0) with children A (1) and B (2). Messages: three self loops, A -> root, B -> root
    block = GCNEBlock(
        msg_who=torch.tensor([0, 1, 2, 1, 2]),
        msg_where=torch.tensor([0, 1, 2, 0, 0]),
        msg_norm=torch.tensor([[0.5], [1.0], [1.0], [0.25], [0.25]]),
        edge_weight=torch.tensor([[0.0], [0.0], [0.0], [0.8], [0.4]]),
        input_dim=2,
        embedding_dim=2,
        dropout=0.0,
    )
    with torch.no_grad():
        block.lin_msg.weight.copy_(torch.eye(2))
        block.lin_edge.weight.copy_(torch.tensor([[1.0], [10.0]]))
    x = torch.tensor([[[2.0, 4.0], [1.0, 0.0], [3.0, 2.0]]])

    collected = block._msg_pass(x)

    # root = 0.5 * root + 0.25 * (A + edge A) + 0.25 * (B + edge B)
    root = [0.5 * 2 + 0.25 * (1 + 0.8) + 0.25 * (3 + 0.4), 0.5 * 4 + 0.25 * 8 + 0.25 * (2 + 4)]
    torch.testing.assert_close(collected, torch.tensor([[root, [1.0, 0.0], [3.0, 2.0]]]))


def test_every_node_sends_a_message_to_itself_and_to_its_parent():
    encoder = GCNEEncoder(
        LAYOUT, input_dim=4, embedding_dim=4, num_layers=1, feedforward_dim=8, dropout=0.0
    )
    block = encoder.layers[0]

    messages = list(zip(block.msg_who.tolist(), block.msg_where.tolist(), strict=True))
    assert messages == [(0, 0), (1, 1), (1, 0), (2, 2), (2, 1), (3, 3), (3, 1), (4, 4), (4, 0)]
    # A -> AB: A receives 1 message, AB receives 3
    torch.testing.assert_close(block.msg_norm[4], torch.tensor([1 / 3**0.5]))
    torch.testing.assert_close(block.edge_weight[4], torch.tensor([-4 * 0.5**2]).exp())
    assert block.edge_weight[3] == 0  # self loop has no edge


def test_information_moves_one_level_up_the_tree_per_layer():
    tokens = torch.rand(2, 5, 4, generator=torch.Generator().manual_seed(0))
    changed = tokens.clone()
    changed[:, 2] += 1  # node A

    def changed_nodes(num_layers: int) -> list[int]:
        torch.manual_seed(0)
        encoder = GCNEEncoder(
            LAYOUT,
            input_dim=4,
            embedding_dim=4,
            num_layers=num_layers,
            feedforward_dim=8,
            dropout=0.0,
        ).eval()
        before = encoder({"taxonomy_phylogenetic": tokens})
        after = encoder({"taxonomy_phylogenetic": changed})
        assert before.shape == tokens.shape
        different = (before != after).any(dim=2).any(dim=0)
        return different.nonzero().flatten().tolist()

    assert changed_nodes(num_layers=1) == [1, 2]  # A and its parent AB
    assert changed_nodes(num_layers=2) == [0, 1, 2]  # also the root


def test_first_layer_changes_the_token_size():
    encoder = GCNEEncoder(
        LAYOUT, input_dim=3, embedding_dim=4, num_layers=2, feedforward_dim=8, dropout=0.0
    )

    assert encoder({"taxonomy_phylogenetic": torch.rand(2, 5, 3)}).shape == (2, 5, 4)
