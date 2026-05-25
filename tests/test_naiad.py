"""Unit tests for the NAIAD baseline adaptation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from perturbalgebra.baselines.naiad import (
    NAIADEnsemble,
    NAIADModel,
    naiad_acquisition_scores,
    train_naiad,
)


def _toy_data(K=10, G=30, n_obs=15, seed=0):
    rng = np.random.default_rng(seed)
    singles = rng.normal(size=(K, G)).astype(np.float32) * 0.1
    obs_idx = np.array([(i, j) for i in range(K) for j in range(i + 1, K)])[:n_obs]
    obs_y = (singles[obs_idx[:, 0]] + singles[obs_idx[:, 1]]
             + 0.05 * rng.normal(size=(n_obs, G)).astype(np.float32))
    return K, G, singles, obs_idx, obs_y


def test_forward_shapes():
    K, G = 8, 20
    model = NAIADModel(n_perts=K, gene_dim=G, embedding_dim=16,
                       hidden_dim_W1=32, hidden_dim_W2=32)
    singles = torch.randn(K, G)
    pairs = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.long)
    out = model(pairs, singles)
    assert out["pred"].shape == (3, G)
    assert out["linear_pred"].shape == (3, G)
    # linear_pred = singles[i] + singles[j]
    expected = singles[0] + singles[1]
    assert torch.allclose(out["linear_pred"][0], expected)


def test_permutation_invariance_of_interaction():
    """Interaction term is sym in (i, j) under sum-aggregator."""
    K, G = 6, 12
    torch.manual_seed(0)
    model = NAIADModel(n_perts=K, gene_dim=G, embedding_dim=8,
                       hidden_dim_W1=16, hidden_dim_W2=16, aggregator="sum")
    singles = torch.zeros(K, G)  # zero out single-effect channel to isolate interaction
    ab = torch.tensor([[2, 5]], dtype=torch.long)
    ba = torch.tensor([[5, 2]], dtype=torch.long)
    o_ab = model(ab, singles)
    o_ba = model(ba, singles)
    # single_effect uses [Y_i, Y_j] concat which is NOT symmetric in general; we
    # just check that interaction (the embedding-based half) is permutation-invariant.
    assert torch.allclose(o_ab["interaction"], o_ba["interaction"], atol=1e-6)
    # With zero singles, the single_effect reduces to a constant bias vector and
    # is identical regardless of pair ordering.
    assert torch.allclose(o_ab["single_effect"], o_ba["single_effect"], atol=1e-6)


def test_ensemble_train_runs():
    K, G, singles, obs_idx, obs_y = _toy_data()
    ens = train_naiad(
        n_perts=K, gene_dim=G,
        singles_means_np=singles, observed_pair_indices=obs_idx,
        observed_pair_means_np=obs_y, seed=0,
        steps=20, ensemble_k=2, embedding_dim=8,
    )
    assert isinstance(ens, NAIADEnsemble)
    assert len(ens.models) == 2
    pool = np.array([(0, 5), (1, 6), (2, 7)])
    info = ens.predict_all(torch.tensor(pool, dtype=torch.long),
                           torch.tensor(singles, dtype=torch.float32))
    assert info["mean"].shape == (3, G)
    assert info["std"].shape == (3, G)
    assert (info["std"] >= 0).all()


def test_acquisition_strategies_return_one_score_per_pair():
    K, G, singles, obs_idx, obs_y = _toy_data()
    ens = train_naiad(
        n_perts=K, gene_dim=G,
        singles_means_np=singles, observed_pair_indices=obs_idx,
        observed_pair_means_np=obs_y, seed=0,
        steps=20, ensemble_k=2, embedding_dim=8,
    )
    pool = np.array([(0, 5), (1, 6), (2, 7), (3, 8)])
    for strategy in ("uncertainty", "mpe", "residual", "ucb"):
        scores = naiad_acquisition_scores(ens, pool, singles, strategy=strategy, kappa=1.0)
        assert scores.shape == (4,)
        assert np.all(np.isfinite(scores))


def test_ucb_dominates_residual_when_kappa_positive():
    """UCB = residual + kappa*uncertainty, so for kappa>0 the UCB score is >= residual."""
    K, G, singles, obs_idx, obs_y = _toy_data()
    ens = train_naiad(
        n_perts=K, gene_dim=G,
        singles_means_np=singles, observed_pair_indices=obs_idx,
        observed_pair_means_np=obs_y, seed=0,
        steps=20, ensemble_k=3, embedding_dim=8,
    )
    pool = np.array([(0, 5), (1, 6), (2, 7), (3, 8)])
    res = naiad_acquisition_scores(ens, pool, singles, strategy="residual")
    ucb = naiad_acquisition_scores(ens, pool, singles, strategy="ucb", kappa=1.0)
    assert np.all(ucb >= res - 1e-6)
