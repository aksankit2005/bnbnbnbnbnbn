"""Component B: One-Class Classifier based on Deep SVDD (Eq. 5)."""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn


class OneClassClassifier(nn.Module):
    """Deep SVDD One-Class Classifier h^s(.) with hypersphere center o.

    Objective (Eq. 5):
        L_SC = (1 / N_s) * sum_{m=1}^{N_s} || h^{FE}(G_m^s) - o ||_2^2

    Note on center `o`:
        Following Ruff et al. (Deep SVDD, ICML 2018 [39]), initializing `o` as the mean
        of an initial forward pass over normal source graphs (with small-magnitude entries
        nudged away from zero) avoids trivial hypersphere collapse. Supports 'init_mean',
        'ema', and 'learnable' modes.
    """

    def __init__(
        self,
        embedding_dim: int,
        center_mode: str = "init_mean",
        ema_decay: float = 0.9,
        eps: float = 0.05,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.center_mode = center_mode
        self.ema_decay = ema_decay
        self.eps = eps

        if center_mode == "learnable":
            self.center = nn.Parameter(torch.zeros(embedding_dim))
        else:
            self.register_buffer("center", torch.zeros(embedding_dim))

        self.register_buffer("center_initialized", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("calibrated_threshold", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("has_calibrated_threshold", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def initialize_center(self, source_embeddings: torch.Tensor) -> None:
        """Initialize hypersphere center o from normal source graph embeddings."""
        if source_embeddings.numel() == 0:
            raise ValueError("Cannot initialize hypersphere center from empty embeddings.")

        c = source_embeddings.mean(dim=0)
        # Prevent hypersphere collapse near the origin (Ruff et al., 2018)
        small_pos = (c >= 0) & (c < self.eps)
        small_neg = (c < 0) & (c > -self.eps)
        c = torch.where(small_pos, torch.full_like(c, self.eps), c)
        c = torch.where(small_neg, torch.full_like(c, -self.eps), c)

        self.center.data.copy_(c.to(self.center.device))
        self.center_initialized.fill_(True)

    @torch.no_grad()
    def maybe_update_center_ema(self, source_embeddings: torch.Tensor) -> None:
        """Update center with exponential moving average if center_mode == 'ema'."""
        if self.center_mode == "ema" and self.center_initialized.item():
            batch_mean = source_embeddings.mean(dim=0)
            updated = self.ema_decay * self.center + (1.0 - self.ema_decay) * batch_mean
            self.center.copy_(updated)

    def compute_squared_distances(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Compute squared Euclidean distance ||h - o||_2^2 for each graph embedding."""
        diff = embeddings - self.center.unsqueeze(0)
        return torch.sum(diff * diff, dim=-1)

    def compute_loss(self, source_embeddings: torch.Tensor) -> torch.Tensor:
        """Compute One-Class Deep SVDD loss L_SC (Eq. 5) on source normal graphs."""
        if not self.center_initialized.item():
            self.initialize_center(source_embeddings.detach())
        sq_dist = self.compute_squared_distances(source_embeddings)
        return sq_dist.mean()

    @torch.no_grad()
    def compute_threshold(
        self,
        source_scores: torch.Tensor,
        target_scores: Optional[torch.Tensor] = None,
        method: str = "source_quantile",
        quantile: float = 0.90,
        std_k: float = 2.0,
    ) -> torch.Tensor:
        """Compute decision threshold tau without using target ground-truth labels."""
        if method == "source_quantile":
            if source_scores.numel() == 0:
                raise ValueError("source_scores cannot be empty for 'source_quantile'.")
            return torch.quantile(source_scores.float(), q=quantile)

        if method == "source_std":
            if source_scores.numel() == 0:
                raise ValueError("source_scores cannot be empty for 'source_std'.")
            mean = source_scores.mean()
            std = source_scores.std(unbiased=False) if source_scores.numel() > 1 else torch.tensor(0.0, device=source_scores.device)
            return mean + std_k * std

        if method == "target_quantile":
            if target_scores is None or target_scores.numel() == 0:
                raise ValueError("target_scores must be non-empty for 'target_quantile'.")
            return torch.quantile(target_scores.float(), q=quantile)

        raise ValueError(f"Unsupported threshold method '{method}'.")

    @torch.no_grad()
    def calibrate_threshold(
        self,
        source_embeddings: torch.Tensor,
        method: str = "source_quantile",
        quantile: float = 0.95,
        std_k: float = 2.0,
    ) -> float:
        """Calibrate and store final prediction threshold using source normal graphs."""
        src_scores = self.compute_squared_distances(source_embeddings)
        tau = self.compute_threshold(
            source_scores=src_scores,
            method=method if method != "target_quantile" else "source_quantile",
            quantile=quantile,
            std_k=std_k,
        )
        self.calibrated_threshold.copy_(tau)
        self.has_calibrated_threshold.fill_(True)
        return float(tau.item())

    @torch.no_grad()
    def generate_pseudo_labels(
        self,
        target_embeddings: torch.Tensor,
        source_embeddings: torch.Tensor,
        method: str = "source_quantile",
        quantile: float = 0.90,
        std_k: float = 2.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate target pseudo-labels Y_hat^t in {0, 1} using h^s(.) (Section VI).

        Returns:
            (pseudo_labels, target_anomaly_scores)
        """
        src_scores = self.compute_squared_distances(source_embeddings)
        tgt_scores = self.compute_squared_distances(target_embeddings)
        tau = self.compute_threshold(
            source_scores=src_scores,
            target_scores=tgt_scores,
            method=method,
            quantile=quantile,
            std_k=std_k,
        )
        pseudo_labels = (tgt_scores > tau).long()
        return pseudo_labels, tgt_scores

    @torch.no_grad()
    def predict(
        self,
        embeddings: torch.Tensor,
        threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute anomaly scores and binary predictions (0 = Normal, 1 = Anomaly)."""
        scores = self.compute_squared_distances(embeddings)
        if threshold is None:
            if not self.has_calibrated_threshold.item():
                raise ValueError(
                    "No prediction threshold provided and calibrated_threshold has not been set."
                )
            tau = self.calibrated_threshold.item()
        else:
            tau = float(threshold)
        preds = (scores > tau).long()
        return scores, preds
