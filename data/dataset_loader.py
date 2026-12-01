"""Dataset loaders, custom dataset converters, and synthetic cross-domain graph generator."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import from_networkx

from config import ARMETConfig
from data.preprocessing import (
    preprocess_graph,
    strip_target_labels,
    validate_cross_domain_compatibility,
    validate_source_normal_only,
)


def prepare_graph_datasets(
    source_graphs: List[Data],
    target_graphs: List[Data],
    config: ARMETConfig,
) -> Tuple[List[Data], List[Data], List[Data], int, int]:
    """Preprocess and validate source and target datasets.

    Returns:
        (clean_source, unlabeled_target_for_training, eval_target_with_labels, src_dim, tgt_dim)
    """
    clean_source = [
        preprocess_graph(
            g,
            default_graph_id=i,
            handle_missing=config.handle_missing_features,
        )
        for i, g in enumerate(source_graphs)
    ]
    clean_target = [
        preprocess_graph(
            g,
            default_graph_id=i,
            handle_missing=config.handle_missing_features,
        )
        for i, g in enumerate(target_graphs)
    ]

    validate_source_normal_only(clean_source)
    src_dim, tgt_dim = validate_cross_domain_compatibility(
        clean_source, clean_target, use_feature_mapper=config.use_feature_mapper
    )

    # Strictly strip target labels for training to guarantee zero data leakage.
    target_for_training = strip_target_labels(clean_target)
    return clean_source, target_for_training, clean_target, src_dim, tgt_dim


def create_domain_dataloaders(
    source_graphs: List[Data],
    target_graphs: List[Data],
    config: ARMETConfig,
) -> Tuple[DataLoader, DataLoader, DataLoader, int, int]:
    """Create separate DataLoaders for source, unlabeled target training, and target evaluation."""
    clean_source, target_train, target_eval, src_dim, tgt_dim = prepare_graph_datasets(
        source_graphs, target_graphs, config
    )

    source_loader = DataLoader(
        clean_source,
        batch_size=min(config.batch_size, len(clean_source)),
        shuffle=True,
        drop_last=False,
    )
    target_train_loader = DataLoader(
        target_train,
        batch_size=min(config.batch_size, len(target_train)),
        shuffle=True,
        drop_last=False,
    )
    target_eval_loader = DataLoader(
        target_eval,
        batch_size=min(config.batch_size, len(target_eval)),
        shuffle=False,
        drop_last=False,
    )

    return source_loader, target_train_loader, target_eval_loader, src_dim, tgt_dim


def from_networkx_list(
    nx_graphs: List[nx.Graph],
    node_attr_key: str = "x",
    labels: Optional[List[int]] = None,
    graph_ids: Optional[List[int]] = None,
) -> List[Data]:
    """Convert a list of NetworkX graphs into PyG Data objects."""
    pyg_list: List[Data] = []
    for idx, g in enumerate(nx_graphs):
        if g.number_of_nodes() == 0:
            raise ValueError(f"NetworkX graph at index {idx} has 0 nodes.")
        g_copy = nx.convert_node_labels_to_integers(g)
        data = from_networkx(g_copy)
        if node_attr_key in g_copy.nodes[0]:
            feats = [g_copy.nodes[n][node_attr_key] for n in range(g_copy.number_of_nodes())]
            data.x = torch.tensor(np.asarray(feats), dtype=torch.float32)
        else:
            degs = [[float(g_copy.degree(n))] for n in range(g_copy.number_of_nodes())]
            data.x = torch.tensor(degs, dtype=torch.float32)

        gid = graph_ids[idx] if graph_ids is not None else idx
        data.graph_id = torch.tensor([gid], dtype=torch.long)
        if labels is not None:
            data.y = torch.tensor([int(labels[idx])], dtype=torch.long)
        pyg_list.append(data)
    return pyg_list


def save_graph_dataset_pt(
    source_graphs: List[Data],
    target_graphs: List[Data],
    filepath: str | Path,
) -> None:
    """Save source and target graph datasets to a PyTorch .pt file."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"source": source_graphs, "target": target_graphs}, path)


def load_graph_dataset_pt(filepath: str | Path) -> Tuple[List[Data], List[Data]]:
    """Load source and target graph datasets from a PyTorch .pt file."""
    payload = torch.load(filepath, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "source" not in payload or "target" not in payload:
        raise ValueError("Expected .pt dictionary with keys 'source' and 'target'.")
    return payload["source"], payload["target"]


def load_graph_dataset_json(filepath: str | Path) -> Tuple[List[Data], List[Data]]:
    """Load source and target graph datasets from a JSON file.

    Expected schema:
    {
      "source": [{"graph_id": 0, "x": [[...]], "edge_index": [[...], [...]], "y": 0}, ...],
      "target": [{"graph_id": 100, "x": [[...]], "edge_index": [[...], [...]], "y": 1}, ...]
    }
    """
    with open(filepath, "r", encoding="utf-8") as f:
        raw = json.load(f)

    def _parse(records: List[Dict]) -> List[Data]:
        out: List[Data] = []
        for idx, rec in enumerate(records):
            x = torch.tensor(rec["x"], dtype=torch.float32)
            edge_index = torch.tensor(rec["edge_index"], dtype=torch.long)
            data = Data(x=x, edge_index=edge_index, num_nodes=x.size(0))
            data.graph_id = torch.tensor([int(rec.get("graph_id", idx))], dtype=torch.long)
            if "y" in rec and rec["y"] is not None:
                data.y = torch.tensor([int(rec["y"])], dtype=torch.long)
            out.append(data)
        return out

    return _parse(raw["source"]), _parse(raw["target"])


def _build_synthetic_graph(
    rng: np.random.Generator,
    graph_id: int,
    feat_dim: int,
    domain: str,
    is_anomaly: bool,
) -> Data:
    """Generate one synthetic graph exhibiting domain shift and graph-level anomalies.

    Normal graphs:
      - Connected Watts-Strogatz / small-world or cycle-like topology (10-16 nodes).
      - Node features drawn around a shared normal semantic prototype + domain-specific shift.
    Anomalous graphs (target only):
      - Dense clique / star hub injection or fragmented random topology (12-20 nodes).
      - Node features shifted in orthogonal/anomalous subspace + structural degree anomaly.
    """
    if not is_anomaly:
        num_nodes = int(rng.integers(10, 16))
        g = nx.watts_strogatz_graph(
            n=num_nodes, k=4, p=0.15 if domain == "source" else 0.25, seed=int(rng.integers(0, 10**9))
        )
        # Shared normal semantic prototype across domains + domain covariate shift
        proto = np.zeros(feat_dim, dtype=np.float32)
        proto[: feat_dim // 2] = 1.0
        domain_shift = 0.0 if domain == "source" else 0.65
        noise_scale = 0.25 if domain == "source" else 0.30
        x_np = proto[None, :] + domain_shift + rng.normal(0.0, noise_scale, size=(num_nodes, feat_dim))
    else:
        num_nodes = int(rng.integers(12, 20))
        # Structural anomaly: dense random / star-clique mixture
        g = nx.barabasi_albert_graph(n=num_nodes, m=4, seed=int(rng.integers(0, 10**9)))
        proto = np.zeros(feat_dim, dtype=np.float32)
        proto[feat_dim // 2 :] = -1.8
        proto[: feat_dim // 2] = -0.6
        domain_shift = 0.65
        x_np = proto[None, :] + domain_shift + rng.normal(0.0, 0.45, size=(num_nodes, feat_dim))

    # Ensure undirected edges in both directions for PyG
    edges = list(g.edges())
    if edges:
        src_nodes = [u for u, v in edges] + [v for u, v in edges]
        dst_nodes = [v for u, v in edges] + [u for u, v in edges]
        edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    data = Data(
        x=torch.tensor(x_np, dtype=torch.float32),
        edge_index=edge_index,
        num_nodes=num_nodes,
    )
    data.graph_id = torch.tensor([graph_id], dtype=torch.long)
    data.y = torch.tensor([1 if is_anomaly else 0], dtype=torch.long)
    return data


def generate_synthetic_cross_domain_dataset(
    num_source_normal: int = 200,
    num_target_normal: int = 180,
    num_target_anomaly: int = 40,
    feat_dim: int = 16,
    seed: int = 42,
) -> Tuple[List[Data], List[Data]]:
    """Create a synthetic cross-domain graph dataset matching the CD-GLAD problem setup.

    - Source domain: ONLY normal graphs (y = 0).
    - Target domain: Shifted normal graphs (y = 0) and anomalous graphs (y = 1).
    """
    rng = np.random.default_rng(seed)

    source_graphs = [
        _build_synthetic_graph(rng, graph_id=i, feat_dim=feat_dim, domain="source", is_anomaly=False)
        for i in range(num_source_normal)
    ]

    target_graphs: List[Data] = []
    for i in range(num_target_normal):
        target_graphs.append(
            _build_synthetic_graph(
                rng,
                graph_id=1000 + i,
                feat_dim=feat_dim,
                domain="target",
                is_anomaly=False,
            )
        )
    for j in range(num_target_anomaly):
        target_graphs.append(
            _build_synthetic_graph(
                rng,
                graph_id=1000 + num_target_normal + j,
                feat_dim=feat_dim,
                domain="target",
                is_anomaly=True,
            )
        )

    # Shuffle target order deterministically
    perm = rng.permutation(len(target_graphs))
    target_graphs = [target_graphs[int(idx)] for idx in perm]
    return source_graphs, target_graphs
