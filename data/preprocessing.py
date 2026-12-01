"""Graph validation, preprocessing, and cross-domain feature compatibility checks."""

from __future__ import annotations

from typing import List, Optional, Tuple
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops, remove_self_loops


class DomainFeatureMapper(nn.Module):
    """Documented linear projection layer when source and target node feature dimensions differ.

    Per Section III of the ARMET paper, ARMET normally assumes source and target node
    feature matrices share the same dimensionality and column semantics. When dimensions
    differ and `use_feature_mapper=True`, this module maps each domain's node features
    into a unified latent input dimension before the parameter-shared GIN encoder.
    """

    def __init__(self, source_in_dim: int, target_in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.source_proj = nn.Linear(source_in_dim, out_dim)
        self.target_proj = nn.Linear(target_in_dim, out_dim)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor, domain: str) -> torch.Tensor:
        if domain == "source":
            return self.act(self.source_proj(x))
        if domain == "target":
            return self.act(self.target_proj(x))
        raise ValueError(f"Unknown domain '{domain}'. Expected 'source' or 'target'.")


def _sanitize_node_features(
    x: Optional[torch.Tensor],
    num_nodes: int,
    handle_missing: str = "zero",
) -> torch.Tensor:
    """Validate and sanitize node feature tensor x of shape [num_nodes, num_features]."""
    if x is None:
        # Fallback for unattributed graphs: constant unit node feature
        return torch.ones((num_nodes, 1), dtype=torch.float32)

    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x, dtype=torch.float32)
    else:
        x = x.to(dtype=torch.float32)

    if x.dim() == 1:
        x = x.unsqueeze(-1)

    if x.size(0) != num_nodes:
        raise ValueError(
            f"Node feature row count ({x.size(0)}) does not match num_nodes ({num_nodes})."
        )

    invalid_mask = ~torch.isfinite(x)
    if invalid_mask.any():
        if handle_missing == "error":
            raise ValueError("Node features contain NaN or Inf values.")
        if handle_missing == "zero":
            x = torch.where(invalid_mask, torch.zeros_like(x), x)
        elif handle_missing == "mean":
            col_means = torch.nanmean(
                torch.where(invalid_mask, torch.nan, x), dim=0, keepdim=True
            )
            col_means = torch.where(torch.isfinite(col_means), col_means, torch.zeros_like(col_means))
            x = torch.where(invalid_mask, col_means.expand_as(x), x)
        else:
            raise ValueError(f"Unknown handle_missing strategy: {handle_missing}")

    return x


def _validate_edge_index(
    edge_index: Optional[torch.Tensor],
    num_nodes: int,
    ensure_self_loops: bool = False,
) -> torch.Tensor:
    """Validate edge_index shape, dtype, bounds, and handle empty graphs safely."""
    if num_nodes <= 0:
        raise ValueError(f"Graph must contain at least 1 node, got num_nodes={num_nodes}.")

    if edge_index is None or edge_index.numel() == 0:
        ei = torch.empty((2, 0), dtype=torch.long)
    else:
        if not isinstance(edge_index, torch.Tensor):
            ei = torch.as_tensor(edge_index, dtype=torch.long)
        else:
            ei = edge_index.to(dtype=torch.long)

        if ei.dim() != 2 or ei.size(0) != 2:
            raise ValueError(f"edge_index must have shape [2, E], got {tuple(ei.shape)}.")

        if ei.numel() > 0:
            min_idx = int(ei.min().item())
            max_idx = int(ei.max().item())
            if min_idx < 0 or max_idx >= num_nodes:
                raise ValueError(
                    f"edge_index contains out-of-bounds node index [{min_idx}, {max_idx}] "
                    f"for graph with {num_nodes} nodes."
                )

    if ensure_self_loops:
        ei, _ = remove_self_loops(ei)
        ei, _ = add_self_loops(ei, num_nodes=num_nodes)

    return ei


def preprocess_graph(
    data: Data,
    default_graph_id: int,
    handle_missing: str = "zero",
    ensure_self_loops: bool = False,
) -> Data:
    """Validate and clone a single PyG Data object into canonical ARMET format."""
    if not isinstance(data, Data):
        raise TypeError(f"Expected torch_geometric.data.Data, got {type(data)}.")

    num_nodes = data.num_nodes
    if num_nodes is None:
        if data.x is not None:
            num_nodes = data.x.size(0)
        elif data.edge_index is not None and data.edge_index.numel() > 0:
            num_nodes = int(data.edge_index.max().item()) + 1
        else:
            raise ValueError("Cannot infer num_nodes for graph with neither x nor edges.")

    x = _sanitize_node_features(data.x, num_nodes=num_nodes, handle_missing=handle_missing)
    edge_index = _validate_edge_index(
        data.edge_index, num_nodes=num_nodes, ensure_self_loops=ensure_self_loops
    )

    graph_id = getattr(data, "graph_id", None)
    if graph_id is None:
        graph_id_tensor = torch.tensor([default_graph_id], dtype=torch.long)
    elif isinstance(graph_id, torch.Tensor):
        graph_id_tensor = graph_id.view(-1)[:1].to(dtype=torch.long)
    else:
        graph_id_tensor = torch.tensor([int(graph_id)], dtype=torch.long)

    out = Data(x=x, edge_index=edge_index, num_nodes=num_nodes)
    out.graph_id = graph_id_tensor

    if hasattr(data, "y") and data.y is not None:
        y_val = data.y.view(-1)[:1].to(dtype=torch.long)
        out.y = y_val

    return out


def validate_source_normal_only(source_graphs: List[Data]) -> None:
    """Verify source domain contains ONLY normal graphs (label = 0) per ARMET problem setup."""
    if not source_graphs:
        raise ValueError("Source graph dataset is empty.")

    for idx, g in enumerate(source_graphs):
        if not hasattr(g, "y") or g.y is None:
            g.y = torch.tensor([0], dtype=torch.long)
        else:
            label = int(g.y.view(-1)[0].item())
            if label != 0:
                gid = g.graph_id.item() if hasattr(g, "graph_id") and g.graph_id is not None else idx
                raise ValueError(
                    f"Source graph at index {idx} (graph_id={gid}) has label {label}. "
                    "ARMET requires source domain to contain ONLY normal graphs (label = 0)."
                )


def strip_target_labels(target_graphs: List[Data]) -> List[Data]:
    """Return copies of target graphs without ground-truth labels to prevent data leakage."""
    unlabeled: List[Data] = []
    for g in target_graphs:
        clean = Data(x=g.x.clone(), edge_index=g.edge_index.clone(), num_nodes=g.num_nodes)
        clean.graph_id = g.graph_id.clone()
        unlabeled.append(clean)
    return unlabeled


def validate_cross_domain_compatibility(
    source_graphs: List[Data],
    target_graphs: List[Data],
    use_feature_mapper: bool = False,
) -> Tuple[int, int]:
    """Validate consistent feature dimensionality within and across source and target domains.

    Returns:
        (source_feat_dim, target_feat_dim)
    """
    if not source_graphs or not target_graphs:
        raise ValueError("Both source_graphs and target_graphs must be non-empty.")

    source_dims = {g.x.size(1) for g in source_graphs}
    target_dims = {g.x.size(1) for g in target_graphs}

    if len(source_dims) != 1:
        raise ValueError(f"Inconsistent node feature dimensions in source domain: {source_dims}")
    if len(target_dims) != 1:
        raise ValueError(f"Inconsistent node feature dimensions in target domain: {target_dims}")

    src_dim = next(iter(source_dims))
    tgt_dim = next(iter(target_dims))

    if src_dim != tgt_dim and not use_feature_mapper:
        raise ValueError(
            f"Source node feature dim ({src_dim}) != Target node feature dim ({tgt_dim}). "
            "ARMET assumes source and target node features share dimensionality and column "
            "semantics (Section III). Either align feature representations or set "
            "`use_feature_mapper=True` in ARMETConfig to project both domains."
        )

    return src_dim, tgt_dim
