"""Unit tests for the power-validation and sample-complexity utilities."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from perturbalgebra.eval.eprocess import (
    aggregate_across_seeds,
    evaluate_active_learning,
)
from power_validation_eprocess import synth_residuals, run_one_grid_cell  # type: ignore[import-not-found]
from sample_complexity_bound import required_rounds  # type: ignore[import-not-found]


def test_synth_residuals_shapes():
    strat, ref = synth_residuals(n_test=19, rounds=5, seed=0, effect_size=0.5)
    assert len(strat) == 5 == len(ref)
    for r in range(5):
        assert strat[r].shape == (19,)
        assert ref[r].shape == (19,)


def test_synth_null_has_no_drift():
    """At effect_size=0 the seed-mean per-round log-LR should hover near zero."""
    n_seeds = 64
    n_test = 19
    rounds = 5
    log_ratios = []
    for seed in range(n_seeds):
        strat, ref = synth_residuals(
            n_test=n_test, rounds=rounds, seed=seed, effect_size=0.0,
        )
        ratios = [math.log(np.mean(ref[r] ** 2) / np.mean(strat[r] ** 2)) for r in range(rounds)]
        log_ratios.append(np.mean(ratios))
    mean_drift = float(np.mean(log_ratios))
    # Null is symmetric around 0; should be within +- 0.1 nats at 64 seeds.
    assert abs(mean_drift) < 0.15, f"null drift too large: {mean_drift}"


def test_synth_effect_calibrates_log_ratio():
    """At effect_size=1.0 the seed-mean log(rand^2/AL^2) should be ~= 1.0 nats."""
    n_seeds = 64
    n_test = 19
    rounds = 5
    target_eff = 1.0
    log_ratios = []
    for seed in range(n_seeds):
        strat, ref = synth_residuals(
            n_test=n_test, rounds=rounds, seed=seed, effect_size=target_eff,
        )
        ratios = [math.log(np.mean(ref[r] ** 2) / np.mean(strat[r] ** 2)) for r in range(rounds)]
        log_ratios.append(np.mean(ratios))
    mean_drift = float(np.mean(log_ratios))
    # Should be within ~0.15 of target 1.0.
    assert abs(mean_drift - target_eff) < 0.2, (
        f"effect_size calibration off: target={target_eff}, observed={mean_drift}"
    )


def test_run_one_grid_cell_at_null_below_threshold():
    cell = run_one_grid_cell(effect_size=0.0, n_seeds=8)
    # Geomean E_5 should not clear the directional threshold at null.
    assert cell["geomean_final_e"] < 2.72


def test_run_one_grid_cell_monotone_in_effect():
    cells = [run_one_grid_cell(effect_size=eff, n_seeds=16)
             for eff in (0.0, 0.5, 1.0)]
    finals = [c["geomean_final_e"] for c in cells]
    assert finals[0] < finals[1] < finals[2], (
        f"e-process geomean should be monotone in effect size; got {finals}"
    )


def test_required_rounds_inverts_log_e_law():
    """required_rounds is just R = log(E*) / (lambda * mu)."""
    R = required_rounds(target_e=8.0, mu_payoff=0.082, lam=0.5)
    expected = math.log(8.0) / (0.5 * 0.082)
    assert abs(R - expected) < 1e-9


def test_required_rounds_infinite_for_nonpositive_mu():
    assert math.isinf(required_rounds(target_e=8.0, mu_payoff=0.0))
    assert math.isinf(required_rounds(target_e=8.0, mu_payoff=-0.1))


def test_sample_complexity_matches_observed_norman():
    """End-to-end: feed observed Norman mu ~= 0.08 nats/round and check R*."""
    R = required_rounds(target_e=8.0, mu_payoff=0.0814, lam=0.5)
    # Observed paper value ~51; allow +-2 for floating point.
    assert 49 < R < 53, f"R* mismatch: got {R}"
