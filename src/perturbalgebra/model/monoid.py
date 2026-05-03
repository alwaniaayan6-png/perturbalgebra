"""Learned commutative monoid operator g: R^d x R^d -> R^d.

Three modes:
  * additive: g(a, b) = a + b (the null hypothesis the algebra collapses to;
    used to test "did the algebra survive associativity-only training")
  * bilinear: g(a, b) = a + b + sigma(W [a; b] + b_) - small interaction term (commutativity
    enforced by symmetric W; associativity penalized by training loss).
  * symmetric_bilinear_residual: g(a, b) = a + b + h(a, b) where h is a *symmetric*
    bilinear residual (a^T M b for symmetric M, plus a small MLP on (a + b)).

For the synthetic SCM monoid recovery test, `symmetric_bilinear_residual` is the model,
and the ground-truth algebra in `data/synthetic.py` is the saturating-additive monoid.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CommutativeMonoid(nn.Module):
    """Symmetric residual on top of the additive base.

    g(a, b) = a + b + h(a, b)
    where h is constructed to be commutative-by-design:
        h(a, b) = MLP(a + b) + (a^T M b) * v
    with M = (M_raw + M_raw^T) / 2 (symmetric) and v a learnable direction.

    Associativity is *not* enforced by construction (that would degenerate the model);
    it is penalized by the training loss `L_assoc` in `loss/algebra.py`.
    """

    def __init__(
        self,
        embedding_dim: int,
        residual_hidden: int = 64,
        residual_strength_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        # Bilinear interaction: scalar contraction times a learned direction
        self.M_raw = nn.Parameter(torch.zeros(embedding_dim, embedding_dim))
        nn.init.normal_(self.M_raw, std=0.02)
        self.v = nn.Parameter(torch.zeros(embedding_dim))
        nn.init.normal_(self.v, std=0.05)
        # MLP on (a + b) — symmetric in (a, b) by construction
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, residual_hidden),
            nn.GELU(),
            nn.Linear(residual_hidden, embedding_dim),
        )
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)
        # Strength of the residual term (multiplied into the learned residual; trainable)
        self.residual_strength = nn.Parameter(torch.tensor(residual_strength_init))

    def symmetric_M(self) -> torch.Tensor:
        return 0.5 * (self.M_raw + self.M_raw.T)

    def residual(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Commutative-by-construction residual h(a, b) = h(b, a)."""
        sum_term = self.mlp(a + b)
        M = self.symmetric_M()
        # bilinear scalar: a^T M b == b^T M a since M is symmetric
        bilinear = (a @ M * b).sum(dim=-1, keepdim=True)
        bilinear_term = bilinear * self.v
        return sum_term + bilinear_term

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b + self.residual_strength * self.residual(a, b)

    def is_pure_additive(self) -> bool:
        """For the algebra-collapse-to-additive test: is the residual effectively zero?"""
        with torch.no_grad():
            return float(self.residual_strength.abs()) < 1e-3
