import torch
import torch.nn as nn

from perturbalgebra.loss.algebra import (
    associativity_penalty,
    perturb_algebra_loss,
    reconstruction_singles,
    reconstruction_pairs,
    L0Surrogate,
)
from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid


def test_associativity_penalty_zero_when_additive():
    """If the monoid is set to pure additive (residual_strength=0), associativity is exact
    and the penalty should be zero."""
    enc = PerturbationEncoder(n_perturbations=5, embedding_dim=8, n_genes=10)
    g = CommutativeMonoid(embedding_dim=8)
    g.residual_strength.data.zero_()
    triples = torch.tensor([[0, 1, 2], [1, 2, 3], [0, 2, 4]])
    loss = associativity_penalty(enc, g, triples)
    assert loss.detach().item() < 1e-8


def test_reconstruction_singles_shape():
    enc = PerturbationEncoder(n_perturbations=10, embedding_dim=8, n_genes=15)
    means = torch.randn(10, 15)
    loss = reconstruction_singles(enc, means)
    assert loss.dim() == 0
    assert loss.requires_grad


def test_full_loss_smoke():
    enc = PerturbationEncoder(n_perturbations=10, embedding_dim=8, n_genes=15)
    g = CommutativeMonoid(embedding_dim=8)
    singles_means = torch.randn(10, 15)
    pair_indices = torch.tensor([[0, 1], [2, 3], [4, 5]])
    pair_means = torch.randn(3, 15)
    synergy_latent = nn.Parameter(torch.zeros(3))
    triples = torch.tensor([[0, 1, 2], [3, 4, 5]])
    out = perturb_algebra_loss(
        enc, g, singles_means, pair_indices, pair_means, synergy_latent, triples,
        alpha=0.5, beta=0.1
    )
    assert "total" in out
    assert out["total"].requires_grad
    out["total"].backward()
    # Verify gradients flow to monoid parameters
    assert g.M_raw.grad is not None
    assert g.v.grad is not None


def test_l0_surrogate_increases_with_magnitude():
    s = L0Surrogate(eps=0.1)
    small = s(torch.full((10,), 0.01))
    large = s(torch.full((10,), 1.0))
    assert float(large) > float(small)
