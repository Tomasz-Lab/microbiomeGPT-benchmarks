import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from io import StringIO
from typing import Any

import torch
from skbio import TreeNode
from torch import Tensor, nn

from mgptbench.models.components._gcne_encoder_parts import GCNEFFN, GCNEBlock
from mgptbench.models.components._transformer_stack import TransformerStack


class Encoder(nn.Module, ABC):
    """[purbancz] Fuses the tokens of all modalities into one sequence.

    How they are fused (jointly from the start, or encoded separately and mixed later)
    is up to the implementation.
    """

    @abstractmethod
    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        """[purbancz] modality name -> (batch_size, num_features, embedding_dim) becomes
        (batch_size, sequence_length, embedding_dim); sequence_length is set by the encoder."""


class JointTransformerEncoder(Encoder):
    """[purbancz] Concatenates all modalities into one sequence, then runs the stacks in order."""

    def __init__(self, embedding_dim: int, stacks: Sequence[Mapping[str, Any]]):
        super().__init__()
        if not stacks:
            raise ValueError("JointTransformerEncoder needs at least one stack.")
        self.embedding_dim = embedding_dim
        self.stacks = nn.Sequential(*(TransformerStack(embedding_dim, **s) for s in stacks))

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        hidden_states: Tensor = self.stacks(torch.cat(list(tokens.values()), dim=1))
        return hidden_states


class GCNEEncoder(Encoder):
    def __init__(
        self,
        layout: dict[str, dict],
        input_dim: int,
        embedding_dim: int,
        num_layers: int,
        feedforward_dim: int,
        dropout: float,
    ):
        super().__init__()
        if len(layout) != 1:
            raise ValueError(f"GCNEEncoder takes one modality, got {sorted(layout)}.")
        if num_layers < 1:
            raise ValueError(f"num_layers must be at least 1, got {num_layers}.")
        (self.modality,) = layout
        self.embedding_dim = embedding_dim

        newick = layout[self.modality]["layout"]["tree"]
        tree = TreeNode.read(StringIO(newick), format="newick", convert_underscores=False)
        messages = self._define_msg_direction_flow(tree)

        layers: list[nn.Module] = []
        for i in range(num_layers):
            block_input_dim = input_dim if i == 0 else embedding_dim
            layers.append(GCNEBlock(*messages, block_input_dim, embedding_dim, dropout))
            layers.append(GCNEFFN(embedding_dim, feedforward_dim, dropout))
        self.layers = nn.Sequential(*layers)

    def _norm(self, who_degree: int, where_degree: int) -> float:
        return 1 / math.sqrt(who_degree * where_degree)

    def _node_degree(self, node: TreeNode) -> int:
        return len(node.children) + 1

    def _edge_weight(self, edge_length: float) -> float:
        return math.exp(-4 * edge_length**2)

    def _define_msg_direction_flow(self, tree: TreeNode) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        nodes = list(tree.preorder())
        node_to_idx = {node.name: i for i, node in enumerate(nodes)}

        who, where, norm, edge_weight = [], [], [], []
        for node in nodes:
            node_id = node_to_idx[node.name]
            node_degree = self._node_degree(node)

            # self loop
            who.append(node_id)
            where.append(node_id)
            norm.append(self._norm(node_degree, node_degree))
            edge_weight.append(0.0)

            # edge to parent
            if node.parent is not None:
                who.append(node_id)
                where.append(node_to_idx[node.parent.name])
                norm.append(self._norm(node_degree, self._node_degree(node.parent)))
                edge_weight.append(self._edge_weight(node.length))

        return (
            torch.tensor(who),
            torch.tensor(where),
            torch.tensor(norm).unsqueeze(-1),
            torch.tensor(edge_weight).unsqueeze(-1),
        )

    def forward(self, tokens: dict[str, Tensor]) -> Tensor:
        hidden_states: Tensor = self.layers(tokens[self.modality])
        return hidden_states
