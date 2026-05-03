"""Helpers to predict pairwise effects from a trained PerturbAlgebra model."""
from __future__ import annotations

import torch

from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid


def additive_baseline_pred(
    encoder: PerturbationEncoder,
    pair_indices: torch.Tensor,
) -> torch.Tensor:
    """Baseline: decoder(e_A + e_B). The null comparison the algebra must beat."""
    e_a = encoder.encode(pair_indices[:, 0])
    e_b = encoder.encode(pair_indices[:, 1])
    return encoder.decode(e_a + e_b)


def monoid_pred_pairwise(
    encoder: PerturbationEncoder,
    monoid: CommutativeMonoid,
    pair_indices: torch.Tensor,
) -> torch.Tensor:
    """Full PerturbAlgebra prediction: decoder(g(e_A, e_B))."""
    e_a = encoder.encode(pair_indices[:, 0])
    e_b = encoder.encode(pair_indices[:, 1])
    return encoder.decode(monoid(e_a, e_b))
