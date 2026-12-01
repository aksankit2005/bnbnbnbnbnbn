"""Loss functions for ARMET (Eq. 2, Eq. 5, Eq. 6, Eq. 7)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def domain_classification_loss(
    source_logits: torch.Tensor,
    target_logits: torch.Tensor,
) -> torch.Tensor:
    """Compute binary cross-entropy domain classification loss L_DA (Eq. 6).

    Source domain label d_i = 0, Target domain label d_i = 1.
    Eq. (6):
        L_DA = (1 / (N_s + N_t)) * sum [ d_i * log(1 / d_hat_i) + (1 - d_i) * log(1 / (1 - d_hat_i)) ]
    which equals standard binary cross-entropy loss with logits.
    """
    logits = torch.cat([source_logits, target_logits], dim=0)
    labels = torch.cat(
        [
            torch.zeros_like(source_logits),
            torch.ones_like(target_logits),
        ],
        dim=0,
    )
    return F.binary_cross_entropy_with_logits(logits, labels, reduction="mean")


def armet_total_loss(
    loss_sc: torch.Tensor,
    loss_da: torch.Tensor,
    loss_ca: torch.Tensor,
    lambda1: float,
    lambda2: float,
    lambda3: float,
) -> torch.Tensor:
    """Combined ARMET objective for updating Theta^{FE} (Eq. 2 & Eq. 8):

        L = lambda1 * L_SC - lambda2 * L_DA + lambda3 * L_CA

    Minimizing L w.r.t. Theta^{FE} minimizes L_SC and L_CA while maximizing L_DA
    (making graph representations domain-invariant).
    """
    return lambda1 * loss_sc - lambda2 * loss_da + lambda3 * loss_ca
