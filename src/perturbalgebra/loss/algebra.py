"""Three-term PerturbAlgebra loss: reconstruction + associativity + synergy contrastive.

L_PA = L_recon + alpha * L_assoc + beta * L_synergy

- L_recon: per-cell MSE reconstruction (singles AND observed pairs).
- L_assoc: associativity penalty on randomly sampled triples (a, b, c).
  Commutativity is by-construction (CommutativeMonoid is symmetric in a, b),
  so we only penalize associativity here.
- L_synergy: contrastive over a learned scalar synergy latent s_AB. Pairs with
  s_AB ≈ 0 should match the additive prediction; pairs with s_AB != 0 should
  deviate from additive in the direction of the observed residual.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid


class L0Surrogate(nn.Module):
    """Smooth L0 surrogate: log(1 + (x / eps)^2) per element. Encourages sparsity
    without exact zero, so gradients propagate. Used as the residual penalty in
    L_assoc per the proposal."""

    def __init__(self, eps: float = 0.1) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log1p((x / self.eps) ** 2).sum() / x.numel()


def associativity_penalty(
    encoder: PerturbationEncoder,
    monoid: CommutativeMonoid,
    triples: torch.Tensor,
    surrogate: Optional[L0Surrogate] = None,
) -> torch.Tensor:
    """L_assoc: penalize ||g(g(a, b), c) - g(a, g(b, c))||^2 over random triples.

    triples: long tensor of shape (n_triples, 3) of perturbation indices.
    """
    if surrogate is None:
        surrogate = L0Surrogate(eps=0.1)
    e_a = encoder.encode(triples[:, 0])
    e_b = encoder.encode(triples[:, 1])
    e_c = encoder.encode(triples[:, 2])
    left = monoid(monoid(e_a, e_b), e_c)   # (g(a, b), c)
    right = monoid(e_a, monoid(e_b, e_c))  # (a, g(b, c))
    diff = left - right
    return surrogate(diff)


def synergy_contrastive(
    encoder: PerturbationEncoder,
    monoid: CommutativeMonoid,
    pair_indices: torch.Tensor,
    observed_pair_means: torch.Tensor,
    synergy_latent: nn.Parameter,
    margin: float = 0.5,
) -> torch.Tensor:
    """L_synergy: contrastive over a learned scalar synergy latent s_AB.

    For each pair (A, B):
      additive_pred = e_A + e_B (decoded to gene-space inside encoder)
      monoid_pred   = g(e_A, e_B) (decoded)
      observed      = mean of cells under (A, B)

    s_AB is a per-pair learnable scalar. The loss encourages:
      - When |s_AB| is small, monoid_pred should match additive_pred.
      - When |s_AB| is large, monoid_pred should deviate from additive_pred in the
        direction of the observed residual (observed - additive_pred).

    Implementation: a margin contrastive over the cosine similarity between
    (monoid_pred - additive_pred) and (observed - additive_pred), gated by sigmoid(s_AB).

    pair_indices: (n_pairs, 2) long tensor.
    observed_pair_means: (n_pairs, n_genes) tensor of population means.
    synergy_latent: (n_pairs,) parameter (learned per-pair).
    """
    e_a = encoder.encode(pair_indices[:, 0])
    e_b = encoder.encode(pair_indices[:, 1])
    additive_pred = encoder.decode(e_a + e_b)
    monoid_pred = encoder.decode(monoid(e_a, e_b))
    monoid_residual = monoid_pred - additive_pred           # (n, genes)
    observed_residual = observed_pair_means - additive_pred  # (n, genes)
    # Cosine similarity between predicted residual direction and observed residual direction
    cos = F.cosine_similarity(monoid_residual, observed_residual, dim=-1)
    s_norm = torch.sigmoid(synergy_latent)
    # Want: high cos when |s| is large; low penalty otherwise.
    # Margin loss: max(0, margin - s_norm * cos)
    loss = F.relu(margin - s_norm * cos)
    return loss.mean()


def reconstruction_singles(
    encoder: PerturbationEncoder,
    singles_means: torch.Tensor,  # (|A|, n_genes)
) -> torch.Tensor:
    """Match decoder(e_k) to the population mean of cells perturbed by k (per single)."""
    K = singles_means.shape[0]
    indices = torch.arange(K, device=singles_means.device)
    pred = encoder.forward_single(indices)
    return F.mse_loss(pred, singles_means)


def reconstruction_pairs(
    encoder: PerturbationEncoder,
    monoid: CommutativeMonoid,
    pair_indices: torch.Tensor,   # (n, 2)
    pair_means: torch.Tensor,     # (n, n_genes)
) -> torch.Tensor:
    """Match decoder(g(e_A, e_B)) to the population mean of (A, B)-cells."""
    e_a = encoder.encode(pair_indices[:, 0])
    e_b = encoder.encode(pair_indices[:, 1])
    pred = encoder.decode(monoid(e_a, e_b))
    return F.mse_loss(pred, pair_means)


def heteroscedastic_pair_nll(
    encoder: PerturbationEncoder,
    monoid: CommutativeMonoid,
    sigma_head: nn.Module,
    pair_indices: torch.Tensor,
    pair_means: torch.Tensor,
) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL on observed pairs:
        L = 0.5 * mean( (y - mu)^2 / sigma^2 + 2 * log_sigma )
    Replaces the MSE term in reconstruction_pairs when a sigma head is provided.
    """
    e_a = encoder.encode(pair_indices[:, 0])
    e_b = encoder.encode(pair_indices[:, 1])
    mu = encoder.decode(monoid(e_a, e_b))                 # (n, G)
    log_sigma = sigma_head(e_a, e_b)                      # (n, G)
    sigma_sq = (2 * log_sigma).exp().clamp(min=1e-6)
    diff_sq = (pair_means - mu) ** 2
    return 0.5 * (diff_sq / sigma_sq + 2 * log_sigma).mean()


def perturb_algebra_loss(
    encoder: PerturbationEncoder,
    monoid: CommutativeMonoid,
    singles_means: torch.Tensor,
    pair_indices: torch.Tensor,
    pair_means: torch.Tensor,
    synergy_latent: nn.Parameter,
    triples: torch.Tensor,
    alpha: float = 0.5,
    beta: float = 0.1,
    sigma_head: nn.Module = None,
    gamma_nll: float = 0.0,
) -> dict[str, torch.Tensor]:
    """The full PerturbAlgebra loss; returns a breakdown dict.

    When a sigma_head is provided and gamma_nll > 0, a heteroscedastic NLL term
    on observed pairs is added with weight gamma_nll. The MSE term remains so
    that the mean prediction is still trained directly.
    """
    L_recon_s = reconstruction_singles(encoder, singles_means)
    L_recon_p = reconstruction_pairs(encoder, monoid, pair_indices, pair_means)
    L_recon = L_recon_s + L_recon_p
    L_assoc = associativity_penalty(encoder, monoid, triples)
    L_synergy = synergy_contrastive(
        encoder, monoid, pair_indices, pair_means, synergy_latent
    )
    L_nll = torch.tensor(0.0, device=L_recon.device)
    if sigma_head is not None and gamma_nll > 0:
        L_nll = heteroscedastic_pair_nll(
            encoder, monoid, sigma_head, pair_indices, pair_means,
        )
    L_total = L_recon + alpha * L_assoc + beta * L_synergy + gamma_nll * L_nll
    return {
        "total": L_total,
        "recon_singles": L_recon_s.detach(),
        "recon_pairs": L_recon_p.detach(),
        "assoc": L_assoc.detach(),
        "synergy": L_synergy.detach(),
        "nll": L_nll.detach() if isinstance(L_nll, torch.Tensor) else torch.tensor(0.0),
    }
