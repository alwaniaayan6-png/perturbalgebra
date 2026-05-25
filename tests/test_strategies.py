"""Unit tests for acquisition strategies."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from perturbalgebra.active.strategies import (
    AcquisitionInput,
    STRATEGY_REGISTRY,
    disagreement_strategy,
    ensemble_disagreement_strategy,
    expected_information_gain_strategy,
    get_strategy,
    iterpert_prior_stub_strategy,
    naiad_ucb_strategy,
    random_strategy,
    top_k_indices,
    width_strategy,
)


def _make_inp(n: int = 10, G: int = 5, K: int = 3, with_width: bool = False,
              with_ensemble: bool = False, with_prior: bool = False) -> AcquisitionInput:
    rng = np.random.default_rng(0)
    return AcquisitionInput(
        candidate_pair_indices=np.arange(n),
        monoid_predictions=rng.standard_normal((n, G)),
        additive_predictions=rng.standard_normal((n, G)),
        conformal_interval_widths=rng.uniform(0.1, 1.0, n) if with_width else None,
        ensemble_predictions=rng.standard_normal((K, n, G)) if with_ensemble else None,
        iterpert_prior_scores=rng.uniform(0, 1, n) if with_prior else None,
    )


def test_strategy_registry_lookup():
    s = get_strategy("disagreement")
    assert callable(s)
    with pytest.raises(KeyError):
        get_strategy("nonexistent")


def test_random_strategy_returns_correct_shape():
    inp = _make_inp(n=12)
    rng = np.random.default_rng(0)
    scores = random_strategy(inp, rng)
    assert scores.shape == (12,)
    assert (scores >= 0).all() and (scores <= 1).all()


def test_random_strategy_reproducible_under_seed():
    inp = _make_inp(n=8)
    s1 = random_strategy(inp, np.random.default_rng(42))
    s2 = random_strategy(inp, np.random.default_rng(42))
    assert np.array_equal(s1, s2)


def test_disagreement_strategy_zero_when_predictions_match():
    rng = np.random.default_rng(0)
    inp = AcquisitionInput(
        candidate_pair_indices=np.arange(5),
        monoid_predictions=rng.standard_normal((5, 4)),
        additive_predictions=None,  # placeholder, replaced below
    )
    inp.additive_predictions = inp.monoid_predictions.copy()
    scores = disagreement_strategy(inp, np.random.default_rng(0))
    assert np.allclose(scores, 0.0)


def test_width_strategy_requires_widths():
    inp = _make_inp(with_width=False)
    with pytest.raises(ValueError):
        width_strategy(inp, np.random.default_rng(0))


def test_ensemble_strategy_requires_ensemble():
    inp = _make_inp(with_ensemble=False)
    with pytest.raises(ValueError):
        ensemble_disagreement_strategy(inp, np.random.default_rng(0))


def test_naiad_ucb_runs_with_partial_data():
    """NAIAD UCB degrades gracefully when ensemble unavailable."""
    inp_with_width = _make_inp(with_width=True, with_ensemble=False)
    s = naiad_ucb_strategy(inp_with_width, np.random.default_rng(0))
    assert s.shape == (10,)


def test_iterpert_stub_warns_and_falls_back():
    inp = _make_inp(with_prior=False)
    with pytest.warns(UserWarning):
        s = iterpert_prior_stub_strategy(inp, np.random.default_rng(0))
    assert s.shape == (10,)


def test_top_k_indices_basic():
    scores = np.array([0.1, 0.9, 0.5, 0.8, 0.2])
    idx = top_k_indices(scores, k=2)
    assert set(idx) == {1, 3}


def test_top_k_indices_empty():
    assert top_k_indices(np.array([0.1, 0.2, 0.3]), k=0).size == 0


def test_top_k_indices_k_exceeds_n():
    idx = top_k_indices(np.array([0.1, 0.2, 0.3]), k=10)
    assert set(idx) == {0, 1, 2}


def test_eig_falls_back_to_width():
    inp_with_width = _make_inp(with_width=True, with_ensemble=False)
    with pytest.warns(UserWarning):
        s = expected_information_gain_strategy(inp_with_width, np.random.default_rng(0))
    assert s.shape == (10,)
