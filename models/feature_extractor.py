"""Parameters-Shared Feature Extractor combining Semantic and Structure branches."""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn
from torch_geometric.data import Batch

from config import ARMETConfig
from data.preprocessing import DomainFeatureMapper
from models.gin_model import SemanticFeatureExtractor
from models.structure_extractor import StructureFeatureExtractor


class SharedFeatureExtractor(nn.Module):
    """Component A: Parameters-Shared Feature Extractor h^{FE}(G) = h^{SE}(G) || h^{ST}(G).

    Parameters Theta^{FE} = (Theta^{SE}, Theta^{ST}) are shared across source and target domains.
    Separate KNN graphs are constructed for the source graph batch and the target graph batch.
    """

    def __init__(
        self,
        source_in_dim: int,
        target_in_dim: int,
        config: ARMETConfig,
    ) -> None:
        super().__init__()
        self.config = config

        if source_in_dim != target_in_dim:
            if not config.use_feature_mapper:
                raise ValueError(
                    f"Mismatched node feature dims ({source_in_dim} vs {target_in_dim}) "
                    "without use_feature_mapper=True."
                )
            self.feature_mapper: Optional[DomainFeatureMapper] = DomainFeatureMapper(
                source_in_dim=source_in_dim,
                target_in_dim=target_in_dim,
                out_dim=config.mapped_in_dim,
            )
            gin_in_dim = config.mapped_in_dim
        else:
            self.feature_mapper = None
            gin_in_dim = source_in_dim

        self.semantic_extractor = SemanticFeatureExtractor(
            in_dim=gin_in_dim,
            hidden_dim=config.gin_hidden_dim,
            out_dim=config.semantic_out_dim,
            num_layers=config.gin_layers,
            readout=config.readout,
            dropout=config.dropout,
        )

        self.structure_extractor = StructureFeatureExtractor(
            in_dim=config.semantic_out_dim,
            hidden_dim=config.gin_hidden_dim,
            out_dim=config.structure_out_dim,
            num_layers=config.structure_gin_layers,
            knn_k=config.knn_k,
            dropout=config.dropout,
        )

    def forward_domain(
        self,
        batch_data: Batch,
        domain: str,
        return_branches: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract h^{FE}(G) for a batch from a single domain ('source' or 'target')."""
        x = batch_data.x
        if self.feature_mapper is not None:
            x = self.feature_mapper(x, domain=domain)

        batch_vec = (
            batch_data.batch
            if hasattr(batch_data, "batch") and batch_data.batch is not None
            else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        )

        # Step 1: Semantic feature extraction h^{SE}(G)
        h_se = self.semantic_extractor(x, batch_data.edge_index, batch_vec)

        # Step 2: Structure feature extraction h^{ST}(G) over domain-specific KNN graph
        h_st = self.structure_extractor(h_se)

        # Step 3: Feature concatenation h^{FE}(G) = h^{SE}(G) || h^{ST}(G)
        h_fe = torch.cat([h_se, h_st], dim=-1)

        if return_branches:
            return h_fe, h_se, h_st
        return h_fe

    def forward(
        self,
        source_batch: Batch,
        target_batch: Batch,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract shared-parameter representations for both source and target batches."""
        h_source = self.forward_domain(source_batch, domain="source")
        h_target = self.forward_domain(target_batch, domain="target")
        return h_source, h_target
