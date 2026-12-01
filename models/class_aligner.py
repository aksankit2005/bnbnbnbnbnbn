"""Component D: Class Aligner based on source labels and target pseudo-labels (Eq. 7)."""

from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn as nn


def euclidean_distance(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Smooth Euclidean distance ||a - b||_2 with eps to keep gradients finite at zero."""
    diff = a - b
    return torch.sqrt(torch.sum(diff * diff) + eps)


class ClassAligner(nn.Module):
    """Class Centroid Alignment module (Eq. 7).

    Minimizes:
        L_CA = psi(C_n^s, C_n^t) - psi(C_a^t, C_n^t)
    where:
        - C_n^s: centroid of normal source graphs (true labels Y^s = 0),
        - C_n^t: centroid of pseudo-normal target graphs (Y_hat^t = 0),
        - C_a^t: centroid of pseudo-anomalous target graphs (Y_hat^t = 1),
        - psi: Euclidean distance.

    Safely handles batches where either pseudo-label class is empty.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(
        self,
        source_embeddings: torch.Tensor,
        target_embeddings: torch.Tensor,
        target_pseudo_labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, int]]:
        """Compute L_CA and return class counts for monitoring."""
        device = source_embeddings.device

        if source_embeddings.numel() == 0 or target_embeddings.numel() == 0:
            zero = (source_embeddings.sum() + target_embeddings.sum()) * 0.0
            return zero, {"target_pseudo_normal": 0, "target_pseudo_anomaly": 0}

        # All source graphs are normal (Y^s = 0)
        c_n_s = source_embeddings.mean(dim=0)

        normal_mask = target_pseudo_labels == 0
        anomaly_mask = target_pseudo_labels == 1
        num_tgt_normal = int(normal_mask.sum().item())
        num_tgt_anomaly = int(anomaly_mask.sum().item())

        counts = {
            "target_pseudo_normal": num_tgt_normal,
            "target_pseudo_anomaly": num_tgt_anomaly,
        }

        # If no target graphs are pseudo-labeled normal, C_n^t is undefined -> safe zero loss
        if num_tgt_normal == 0:
            zero = (source_embeddings.sum() + target_embeddings.sum()) * 0.0
            return zero, counts

        c_n_t = target_embeddings[normal_mask].mean(dim=0)
        inter_domain_align = euclidean_distance(c_n_s, c_n_t, eps=self.eps)

        # If no target graphs are pseudo-labeled anomalous, only align normal centroids
        if num_tgt_anomaly == 0:
            return inter_domain_align, counts

        c_a_t = target_embeddings[anomaly_mask].mean(dim=0)
        intra_domain_sep = euclidean_distance(c_a_t, c_n_t, eps=self.eps)

        loss_ca = inter_domain_align - intra_domain_sep
        return loss_ca, counts
