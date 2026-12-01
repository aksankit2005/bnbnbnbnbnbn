"""Structure Feature Extractor using latent-space KNN graphs and GIN without READOUT."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn

from models.gin_model import GINBackbone


@torch.no_grad()
def build_symmetric_knn_edge_index(embeddings: torch.Tensor, k: int) -> torch.Tensor:
    """Construct a symmetric KNN graph adjacency matrix in edge_index format (Eq. 4).

    A_{ij} = 1 if G_i in N_k(G_j) or G_j in N_k(G_i), else 0,
    where N_k(G_j) is the k-nearest neighbors set of G_j under Euclidean distance.
    Diagonal entries are excluded because GINConv already includes (1 + alpha) * f_v.
    """
    num_graphs = embeddings.size(0)
    device = embeddings.device

    if num_graphs <= 1 or k <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)

    # Pairwise Euclidean distance between graph embeddings: [N, N]
    dist_matrix = torch.cdist(embeddings, embeddings, p=2.0)
    dist_matrix.fill_diagonal_(float("inf"))

    k_eff = min(k, num_graphs - 1)
    _, knn_indices = torch.topk(dist_matrix, k=k_eff, dim=1, largest=False)

    adj = torch.zeros((num_graphs, num_graphs), dtype=torch.bool, device=device)
    row_indices = torch.arange(num_graphs, device=device).unsqueeze(1).expand_as(knn_indices)
    adj[row_indices, knn_indices] = True

    # Symmetrize: G_i in N_k(G_j) OR G_j in N_k(G_i)
    adj_sym = adj | adj.t()
    adj_sym.fill_diagonal_(False)

    edge_index = adj_sym.nonzero(as_tuple=False).t().contiguous()
    return edge_index


class StructureFeatureExtractor(nn.Module):
    """Component A2: Graph Database Structure Feature Extractor h^{ST}(G).

    Treats each graph in a domain batch as a node in a latent-space KNN graph and
    applies a GIN model (without READOUT) to capture inter-graph structural context.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 32,
        num_layers: int = 2,
        knn_k: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.knn_k = knn_k
        self.gin = GINBackbone(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.proj = nn.Linear(hidden_dim, out_dim) if hidden_dim != out_dim else nn.Identity()

    def forward(
        self,
        graph_embeddings: torch.Tensor,
        return_edge_index: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Compute structural representations of shape [num_graphs, out_dim]."""
        knn_edge_index = build_symmetric_knn_edge_index(graph_embeddings.detach(), k=self.knn_k)
        struct_repr = self.proj(self.gin(graph_embeddings, knn_edge_index))
        if return_edge_index:
            return struct_repr, knn_edge_index
        return struct_repr
