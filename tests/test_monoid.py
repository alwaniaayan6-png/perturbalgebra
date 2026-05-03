import torch

from perturbalgebra.model.monoid import CommutativeMonoid


def test_monoid_is_commutative_by_construction():
    torch.manual_seed(0)
    g = CommutativeMonoid(embedding_dim=16, residual_hidden=32)
    a = torch.randn(4, 16)
    b = torch.randn(4, 16)
    out_ab = g(a, b)
    out_ba = g(b, a)
    torch.testing.assert_close(out_ab, out_ba, rtol=1e-5, atol=1e-5)


def test_monoid_is_NOT_associative_by_default():
    """Associativity is enforced by training penalty, not by construction.
    A randomly initialized CommutativeMonoid should NOT be associative."""
    torch.manual_seed(0)
    g = CommutativeMonoid(embedding_dim=16)
    a, b, c = torch.randn(3, 1, 16)
    left = g(g(a, b), c)
    right = g(a, g(b, c))
    diff = (left - right).norm().item()
    assert diff > 1e-3, "monoid should not be associative-by-construction; the loss enforces it"


def test_residual_strength_zero_is_pure_additive():
    g = CommutativeMonoid(embedding_dim=8)
    g.residual_strength.data.zero_()
    a = torch.randn(3, 8)
    b = torch.randn(3, 8)
    torch.testing.assert_close(g(a, b), a + b)
    assert g.is_pure_additive()


def test_M_is_symmetric():
    g = CommutativeMonoid(embedding_dim=10)
    M = g.symmetric_M()
    torch.testing.assert_close(M, M.T)
