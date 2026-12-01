"""Semantic Feature Extractor using Graph Isomorphism Network (GIN) and READOUT."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GINConv, global_add_pool, global_max_pool, global_mean_pool


def build_mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0) -> nn.Sequential:
    """Construct a 2-layer MLP with LayerNorm and ReLU activations for GINConv (Eq. 3)."""
    layers: list[nn.Module] = [
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
    ]
    if dropout > 0.0:
        layers.append(nn.Dropout(p=dropout))
    layers.extend([
        nn.Linear(hidden_dim, out_dim),
        nn.LayerNorm(out_dim),
        nn.ReLU(),
    ])
    return nn.Sequential(*layers)


class GINBackbone(nn.Module):
    """Configurable K-layer Graph Isomorphism Network (Eq. 3).

    Implements:
        f_v^{(k+1)} = MLP((1 + alpha^{(k)}) * f_v^{(k)} + sum_{u in N(v)} f_u^{(k)})
    where alpha^{(k)} is a learnable scalar parameter (`train_eps=True`).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.num_layers = num_layers
        self.convs = nn.ModuleList()

        for layer_idx in range(num_layers):
            layer_in = in_dim if layer_idx == 0 else hidden_dim
            layer_out = out_dim if layer_idx == num_layers - 1 else hidden_dim
            mlp = build_mlp(layer_in, hidden_dim, layer_out, dropout=dropout)
            self.convs.append(GINConv(nn=mlp, train_eps=True))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Compute node-level representations after K GIN message-passing layers."""
        h = x
        for conv in self.convs:
            h = conv(h, edge_index)
        return h


class SemanticFeatureExtractor(nn.Module):
    """Component A1: Semantic Feature Extractor h^{SE}(G) with READOUT pooling.

    Preserves semantic node attribute and topological structure of each individual graph,
    producing a fixed-size graph-level embedding via permutation-invariant READOUT.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 32,
        num_layers: int = 2,
        readout: str = "mean",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.readout_name = readout
        self.gin = GINBackbone(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.proj = nn.Linear(hidden_dim, out_dim) if hidden_dim != out_dim else nn.Identity()

        if readout == "mean":
            self._pool = global_mean_pool
        elif readout == "sum":
            self._pool = global_add_pool
        elif readout == "max":
            self._pool = global_max_pool
        else:
            raise ValueError(f"Unsupported readout '{readout}'. Expected mean, sum, or max.")

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """Return graph-level semantic embeddings of shape [num_graphs, out_dim]."""
        node_repr = self.gin(x, edge_index)
        graph_repr = self._pool(node_repr, batch)
        return self.proj(graph_repr)
