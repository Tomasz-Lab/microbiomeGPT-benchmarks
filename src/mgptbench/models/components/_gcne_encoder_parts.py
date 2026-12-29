import torch
from torch import Tensor, nn

from mgptbench.models.components._initialization import xavier_init_


class GCNEBlock(nn.Module):
    msg_who: Tensor
    msg_where: Tensor
    msg_norm: Tensor
    edge_weight: Tensor

    def __init__(
        self,
        msg_who: Tensor,
        msg_where: Tensor,
        msg_norm: Tensor,
        edge_weight: Tensor,
        input_dim: int,
        embedding_dim: int,
        dropout: float,
    ):
        super().__init__()
        # Buffers move to the GPU with the model
        self.register_buffer("msg_who", msg_who, persistent=False)
        self.register_buffer("msg_where", msg_where, persistent=False)
        self.register_buffer("msg_norm", msg_norm, persistent=False)
        self.register_buffer("edge_weight", edge_weight, persistent=False)
        self.embedding_dim = embedding_dim

        self.lin_msg = nn.Linear(input_dim, embedding_dim, bias=False)
        self.lin_edge = nn.Linear(1, embedding_dim, bias=False)
        self.node_bias = nn.Parameter(torch.zeros(embedding_dim))
        self.batch_norm = nn.BatchNorm1d(embedding_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        # The residual is added to the output, so it needs the same size
        self.lin_residual = (
            nn.Identity() if input_dim == embedding_dim else nn.Linear(input_dim, embedding_dim)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        xavier_init_(self.lin_msg, self.lin_edge)

    def _msg_pass(self, x: Tensor) -> Tensor:
        n_samples, n_nodes, _ = x.shape
        new_x = x.new_zeros(n_samples, n_nodes, self.embedding_dim)

        msg_value = self.lin_msg(x[:, self.msg_who, :])
        edge_value = self.lin_edge(self.edge_weight)
        msg_value = (msg_value + edge_value) * self.msg_norm

        return new_x.index_add(1, self.msg_where, msg_value)

    def forward(self, x: Tensor) -> Tensor:
        n_samples, n_nodes, _ = x.shape
        x_init_state = x

        x = self._msg_pass(x) + self.node_bias

        x = x.reshape(-1, self.embedding_dim)
        x = self.batch_norm(x)
        x = x.reshape(n_samples, n_nodes, self.embedding_dim)

        x = self.relu(x)
        x = self.dropout(x)

        x = x + self.lin_residual(x_init_state)
        return x


class GCNEFFN(nn.Module):
    def __init__(self, embedding_dim: int, feedforward_dim: int, dropout: float):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.lin_1 = nn.Linear(embedding_dim, feedforward_dim)
        self.lin_2 = nn.Linear(feedforward_dim, embedding_dim)
        self.batch_norm = nn.BatchNorm1d(embedding_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        n_samples, n_nodes, _ = x.shape
        x_before_ffn = x

        x = self.lin_1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.lin_2(x)
        x = self.dropout(x)

        x = x + x_before_ffn

        x = x.reshape(-1, self.embedding_dim)
        x = self.batch_norm(x)
        return x.reshape(n_samples, n_nodes, self.embedding_dim)
