"""Per-pair learned variance head: predicts log-sigma per gene per pair.

Plugs into the existing CommutativeMonoid + PerturbationEncoder stack to give
heteroscedastic uncertainty estimates that the joint-conformal head can use.

Architecture: takes (e_A, e_B) -> log_sigma per gene. Commutative-by-construction
via (a + b, |a - b|) symmetrization.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SigmaHead(nn.Module):
    """Predict per-gene log-sigma for a pair (A, B) from (e_A, e_B)."""

    def __init__(self, embedding_dim: int, n_genes: int,
                 hidden: int = 128, log_sigma_init: float = 0.0) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.n_genes = n_genes
        # Symmetric features: sum and absolute difference (both commutative in (a, b))
        self.net = nn.Sequential(
            nn.Linear(2 * embedding_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_genes),
        )
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)
        # Bias so initial sigma ~= exp(log_sigma_init)
        with torch.no_grad():
            self.net[-1].bias.fill_(log_sigma_init)

    def symmetric_features(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cat([a + b, (a - b).abs()], dim=-1)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Returns log_sigma of shape (..., n_genes), clipped to [-3, 3] to
        prevent NaN-producing magnitudes."""
        x = self.symmetric_features(a, b)
        log_s = self.net(x)
        return torch.clamp(log_s, min=-3.0, max=3.0)

    def sigma(self, a: torch.Tensor, b: torch.Tensor,
              min_sigma: float = 1e-2) -> torch.Tensor:
        log_s = self.forward(a, b)
        return torch.clamp(log_s.exp(), min=min_sigma)
