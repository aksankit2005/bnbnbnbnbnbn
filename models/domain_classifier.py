"""Component C: Adversarial Domain Classifier (Eq. 6, Eq. 8, Eq. 9)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd import Function


class _GradientReversalFunction(Function):
    """Gradient Reversal Layer (Ganin et al., JMLR 2016 [18])."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Apply identity in forward pass and scale-negate gradients in backward pass."""
    return _GradientReversalFunction.apply(x, alpha)


class DomainClassifier(nn.Module):
    """Neural network domain discriminator h^d(.) predicting source (0) vs target (1).

    Given graph representation h^{FE}(G_i), predicts logit for P(domain = target | h^{FE}(G_i)).
    Trained adversarially so h^d minimizes BCE loss while h^{FE} maximizes BCE loss
    (reducing domain discrepancy d_{H Delta H}(D^s, D^t)).
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        mid_dim = max(16, hidden_dim // 2)
        layers: list[nn.Module] = [
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(p=dropout))
        layers.extend([
            nn.Linear(hidden_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, 1),
        ])
        self.net = nn.Sequential(*layers)

    def forward(self, embeddings: torch.Tensor, use_grl: bool = False, grl_alpha: float = 1.0) -> torch.Tensor:
        """Return raw logits of shape [N] for domain classification (0=source, 1=target)."""
        h = grad_reverse(embeddings, alpha=grl_alpha) if use_grl else embeddings
        return self.net(h).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Return predicted probability d_hat_i in (0, 1) that each graph belongs to target domain."""
        logits = self.forward(embeddings, use_grl=False)
        return torch.sigmoid(logits)
