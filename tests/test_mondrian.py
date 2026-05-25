"""Unit tests for Mondrian conformal stratified by Bliss-deviation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from perturbalgebra.loss.mondrian import (
    bliss_deviation_magnitude,
    clopper_pearson_interval,
    coverage_per_stratum_with_ci,
    mondrian_split_conformal,
    stratify_by_quintile,
)


def test_bliss_deviation_zero_when_independent():
    """If mu_AB equals exact Bliss, deviation is zero."""
    rng = np.random.default_rng(0)
    G = 50
    mu_A = rng.uniform(0, 1, (5, G))
    mu_B = rng.uniform(0, 1, (5, G))
    bliss = mu_A + mu_B - mu_A * mu_B
    dev = bliss_deviation_magnitude(bliss, mu_A, mu_B)
    assert np.allclose(dev, 0.0)


def test_bliss_deviation_positive_otherwise():
    rng = np.random.default_rng(7)
    G = 50
    mu_A = rng.uniform(0, 1, (5, G))
    mu_B = rng.uniform(0, 1, (5, G))
    mu_AB = rng.uniform(0, 1, (5, G))
    dev = bliss_deviation_magnitude(mu_AB, mu_A, mu_B)
    assert (dev > 0).all()


def test_quintile_stratification_buckets_correctly():
    """Quintile stratifier assigns integers 0..4 with roughly equal counts."""
    rng = np.random.default_rng(3)
    deviations = rng.uniform(0, 1, 50)
    strata = stratify_by_quintile(deviations)
    assert strata.min() == 0 and strata.max() == 4
    counts = np.bincount(strata, minlength=5)
    # Allow some imbalance because np.digitize is right-inclusive
    assert (counts >= 5).all()


def test_mondrian_global_fallback_when_small_stratum():
    """A stratum with fewer than min_per_stratum examples falls back to global."""
    rng = np.random.default_rng(0)
    calib_resid = rng.uniform(0, 1, 30)
    calib_strata = np.array([0] * 25 + [1, 2, 3, 4, 4])  # tiny strata 1-3
    test_resid = rng.uniform(0, 1, 10)
    test_strata = np.array([0, 1, 2, 3, 4, 0, 0, 1, 2, 3])
    cov = mondrian_split_conformal(
        calib_resid, calib_strata, test_resid, test_strata,
        test_sigma=None, alpha=0.1, min_per_stratum=5,
    )
    assert 1 in cov.fallback_strata
    assert 2 in cov.fallback_strata


def test_mondrian_coverage_close_to_nominal_on_uniform():
    """On a noise-free uniform calibration set, marginal coverage is close to nominal."""
    rng = np.random.default_rng(1)
    n = 200
    calib_resid = rng.uniform(0, 1, n)
    calib_strata = rng.integers(0, 5, n)
    test_resid = rng.uniform(0, 1, n)
    test_strata = rng.integers(0, 5, n)
    cov = mondrian_split_conformal(
        calib_resid, calib_strata, test_resid, test_strata,
        test_sigma=None, alpha=0.1, min_per_stratum=5,
    )
    # Per-stratum coverages should average near 0.9
    per_stratum = [v for v in cov.per_stratum_coverage.values() if np.isfinite(v)]
    assert 0.80 <= float(np.mean(per_stratum)) <= 0.99


def test_clopper_pearson_endpoints():
    lo, hi = clopper_pearson_interval(0, 10, conf=0.9)
    assert lo == 0.0
    assert hi > 0
    lo, hi = clopper_pearson_interval(10, 10, conf=0.9)
    assert lo < 1.0
    assert hi == 1.0


def test_coverage_per_stratum_with_ci_shape():
    rng = np.random.default_rng(0)
    n = 50
    calib_resid = rng.uniform(0, 1, n)
    calib_strata = rng.integers(0, 5, n)
    test_resid = rng.uniform(0, 1, n)
    test_strata = rng.integers(0, 5, n)
    cov = mondrian_split_conformal(
        calib_resid, calib_strata, test_resid, test_strata,
        test_sigma=None, alpha=0.1, min_per_stratum=3,
    )
    decorated = coverage_per_stratum_with_ci(cov)
    assert len(decorated) == len(cov.per_stratum_coverage)
    for k, (mean, (lo, hi)) in decorated.items():
        if np.isfinite(mean):
            assert lo <= mean <= hi
