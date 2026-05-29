"""Unit tests for IterPert-style multimodal-prior acquisition."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from perturbalgebra.baselines.iterpert import (
    IterPertAcquisitionConfig,
    build_prior_kernels,
    fused_pair_kernel,
    iterpert_acquisition_scores,
)


def _toy_singles(K=8, G=20, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(K, G)).astype(np.float32)


def test_build_prior_kernels_shapes_and_psd():
    K = 6
    singles = _toy_singles(K=K, G=15, seed=0)
    kernels = build_prior_kernels(singles)
    assert set(kernels.keys()) == {"cos_lfc", "pearson_lfc", "gauss_lfc"}
    for name, M in kernels.items():
        assert M.shape == (K, K)
        # symmetry
        assert np.allclose(M, M.T, atol=1e-6), f"{name} not symmetric"
        # range [0, 1]
        assert M.min() >= -1e-6
        assert M.max() <= 1.0 + 1e-6
        # PSD: eigenvalues >= 0 up to numerical noise (Gram of normalized rows).
        # Use trace heuristic and smallest eigenvalue.
        w = np.linalg.eigvalsh(M)
        assert w.min() >= -1e-3, f"{name} not PSD; min eig {w.min()}"


def test_fused_kernel_in_unit_range():
    singles = _toy_singles(K=8, seed=1)
    kernels = build_prior_kernels(singles)
    pairs = np.array([[0, 1], [2, 3], [4, 5]])
    pool = np.array([[0, 2], [1, 3]])
    k = fused_pair_kernel(pairs, pool, kernels)
    assert k.shape == (3,)
    assert (k >= 0).all() and (k <= 1.0 + 1e-6).all()


def test_acquisition_uncovered_dominates_when_no_uncertainty():
    """When pool overlaps candidate pair on both perts, score should be small;
    when pool is disjoint, score should be larger."""
    singles = _toy_singles(K=10, seed=2)
    kernels = build_prior_kernels(singles)
    pairs = np.array([[0, 1], [5, 6]])
    pool_overlapping = np.array([[0, 1]])
    pool_disjoint = np.array([[7, 8]])
    s_overlap = iterpert_acquisition_scores(pairs, pool_overlapping, kernels)
    s_disjoint = iterpert_acquisition_scores(pairs, pool_disjoint, kernels)
    # The (0,1) pair under pool_overlapping=[(0,1)] should be scored MUCH lower
    # than the same pair under pool_disjoint=[(7,8)].
    assert s_overlap[0] < s_disjoint[0]


def test_acquisition_with_empty_pool_returns_max_uncovered():
    singles = _toy_singles(K=5, seed=3)
    kernels = build_prior_kernels(singles)
    pairs = np.array([[0, 1], [2, 3]])
    pool = np.zeros((0, 2), dtype=int)
    scores = iterpert_acquisition_scores(pairs, pool, kernels)
    # empty pool -> 1-fused = 1, so score == 1^gamma = 1
    assert np.allclose(scores, 1.0)


def test_acquisition_with_uncertainty_scales():
    singles = _toy_singles(K=6, seed=4)
    kernels = build_prior_kernels(singles)
    pairs = np.array([[0, 1], [2, 3]])
    pool = np.array([[4, 5]])
    base = iterpert_acquisition_scores(pairs, pool, kernels)
    weighted = iterpert_acquisition_scores(
        pairs, pool, kernels, uncertainty_scores=np.array([2.0, 0.5])
    )
    # weighted == base * uncertainty
    assert np.allclose(weighted[0], base[0] * 2.0, atol=1e-6)
    assert np.allclose(weighted[1], base[1] * 0.5, atol=1e-6)


def test_use_uncertainty_false_ignores_uncertainty():
    singles = _toy_singles(K=5, seed=5)
    kernels = build_prior_kernels(singles)
    pairs = np.array([[0, 1], [2, 3]])
    pool = np.array([[0, 4]])
    cfg = IterPertAcquisitionConfig(use_uncertainty=False)
    base = iterpert_acquisition_scores(pairs, pool, kernels, uncertainty_scores=np.array([100., 0.001]), config=cfg)
    no_unc = iterpert_acquisition_scores(pairs, pool, kernels, uncertainty_scores=None, config=cfg)
    assert np.allclose(base, no_unc)
