"""Unit tests for the e-process AL evaluator."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from perturbalgebra.eval.eprocess import (
    aggregate_across_seeds,
    evaluate_active_learning,
    evaluate_from_history,
)


def test_e1_at_round_zero():
    """An empty round list yields E = 1 (no evidence accumulated)."""
    res = evaluate_active_learning([], [])
    assert res.final_e == 1.0
    assert res.e_history.shape == (1,)


def test_e_constant_when_strategies_equal():
    """Identical residuals across rounds yield E = 1 exactly (s_r = 0 each round)."""
    rng = np.random.default_rng(0)
    same = [rng.standard_normal(20) for _ in range(5)]
    res = evaluate_active_learning(same, same, lambda_stake=0.5)
    assert np.allclose(res.e_history, 1.0)


def test_e_grows_when_strategy_dominates():
    """Strategy residuals always smaller than reference => wealth strictly increases."""
    rng = np.random.default_rng(42)
    strat = [rng.standard_normal(20) * 0.1 for _ in range(5)]
    ref = [rng.standard_normal(20) * 1.0 for _ in range(5)]
    res = evaluate_active_learning(strat, ref, lambda_stake=0.5)
    assert res.final_e > 1.0
    # Monotone non-decreasing
    diffs = np.diff(res.e_history)
    assert (diffs >= -1e-9).all()


def test_e_shrinks_when_strategy_loses():
    """Strategy residuals larger than reference => wealth decreases."""
    rng = np.random.default_rng(42)
    strat = [rng.standard_normal(20) * 1.5 for _ in range(5)]
    ref = [rng.standard_normal(20) * 0.1 for _ in range(5)]
    res = evaluate_active_learning(strat, ref, lambda_stake=0.5)
    assert res.final_e < 1.0


def test_lambda_validation():
    with pytest.raises(ValueError):
        evaluate_active_learning([np.zeros(2)], [np.zeros(2)], lambda_stake=1.5)
    with pytest.raises(ValueError):
        evaluate_active_learning([np.zeros(2)], [np.zeros(2)], lambda_stake=-0.1)


def test_round_count_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate_active_learning([np.zeros(2), np.zeros(2)], [np.zeros(2)])


def test_aggregate_geometric_mean():
    """Aggregation across seeds equals log-mean of per-seed wealth."""
    rng = np.random.default_rng(7)
    per_seed_results = []
    for _ in range(3):
        strat = [rng.standard_normal(10) * 0.5 for _ in range(4)]
        ref = [rng.standard_normal(10) * 1.0 for _ in range(4)]
        per_seed_results.append(
            evaluate_active_learning(strat, ref, lambda_stake=0.3)
        )
    agg = aggregate_across_seeds(per_seed_results)
    # Geometric mean of final wealth across seeds
    log_finals = [math.log(r.final_e) for r in per_seed_results]
    assert math.isclose(
        math.log(agg.final_e), sum(log_finals) / len(log_finals), abs_tol=1e-9
    )


def test_threshold_crossing_detection():
    """If wealth crosses 8, the headline threshold is flagged."""
    rng = np.random.default_rng(0)
    strat = [rng.standard_normal(50) * 0.01 for _ in range(20)]
    ref = [rng.standard_normal(50) * 1.0 for _ in range(20)]
    res = evaluate_active_learning(strat, ref, lambda_stake=0.5)
    # With this enormous gap, wealth should cross 8 quickly
    assert res.significant_at["headline_threshold_e8"] is True


def test_evaluate_from_history_smoothed_proxy():
    """The history-based proxy returns a valid E result without per-pair residuals."""
    strat_history = [
        {"round": r, "pearson_monoid": 0.9 + 0.01 * r} for r in range(5)
    ]
    ref_history = [{"round": r, "pearson_monoid": 0.9} for r in range(5)]
    res = evaluate_from_history(strat_history, ref_history, lambda_stake=0.3)
    # Strategy has slightly lower (1 - P) than reference each round => positive evidence
    assert res.final_e > 1.0
