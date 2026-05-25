"""Unit tests for scPerturBench metrics adapter."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from perturbalgebra.wrappers.scperturbench import (
    common_degs_at_k,
    e_distance_means,
    evaluate_scperturbench,
    mse,
    pcc_delta,
    symmetric_kl_softmax,
    wasserstein_1d_per_gene,
)


def test_perfect_prediction():
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(10, 50)).astype(np.float32)
    rep = evaluate_scperturbench(obs.copy(), obs)
    assert rep.mse < 1e-10
    assert rep.pcc_delta > 0.999
    assert rep.common_degs_at_50 == 1.0
    assert rep.symmetric_kl < 1e-6
    assert rep.wasserstein_1d_per_gene < 1e-6


def test_random_prediction_near_chance_degs():
    rng = np.random.default_rng(1)
    obs = rng.normal(size=(20, 200)).astype(np.float32)
    pred = rng.normal(size=(20, 200)).astype(np.float32)
    rep = evaluate_scperturbench(pred, obs, top_k_degs=50)
    # Random predictions should give Common-DEGs near chance (50/200 = 0.25)
    assert 0.10 < rep.common_degs_at_50 < 0.40
    assert -0.2 < rep.pcc_delta < 0.2


def test_common_degs_chance_baseline():
    rng = np.random.default_rng(2)
    obs = rng.normal(size=(5, 100))
    pred = rng.normal(size=(5, 100))
    res = common_degs_at_k(pred, obs, k=10)
    assert abs(res["chance_baseline"] - 0.1) < 1e-9


def test_mse_zero_for_identity():
    a = np.ones((4, 8))
    assert mse(a, a) == 0.0


def test_pcc_delta_invariance_to_scale():
    rng = np.random.default_rng(3)
    obs = rng.normal(size=(10, 100))
    pred = obs * 2.0 + 5.0
    # Affine transform should give PCC = 1
    assert pcc_delta(pred, obs) > 0.999


def test_shape_mismatch_raises():
    import pytest

    a = np.zeros((4, 10))
    b = np.zeros((4, 11))
    with pytest.raises(ValueError):
        evaluate_scperturbench(a, b)


def test_wasserstein_zero_when_identical():
    rng = np.random.default_rng(4)
    obs = rng.normal(size=(8, 30))
    assert wasserstein_1d_per_gene(obs, obs) < 1e-6


def test_e_distance_zero_for_same_means():
    rng = np.random.default_rng(5)
    obs = rng.normal(size=(8, 30))
    # Different draws with same per-column mean (shuffle rows within each col)
    pred = obs.copy()
    rng.shuffle(pred)  # in-place row shuffle preserves column means
    # column means identical; e_distance_means should be zero
    assert e_distance_means(pred, obs) < 1e-6


def test_to_dict_round_trip():
    rng = np.random.default_rng(6)
    obs = rng.normal(size=(5, 20))
    pred = obs + 0.1 * rng.normal(size=(5, 20))
    rep = evaluate_scperturbench(pred, obs)
    d = rep.to_dict()
    for key in ("mse", "pcc_delta", "common_degs_at_50", "n_pairs", "n_genes"):
        assert key in d
