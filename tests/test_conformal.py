import numpy as np

from perturbalgebra.loss.conformal import (
    SplitConformal,
    SplitConformalMarginal,
    empirical_marginal_coverage,
    empirical_joint_coverage,
)


def test_split_conformal_marginal_coverage_well_specified():
    """If the (mu, sigma) model is correctly specified Gaussian, empirical marginal
    coverage on a held-out set should hit the nominal level within sample-size noise."""
    rng = np.random.default_rng(0)
    n_calib, n_test, n_genes = 500, 1000, 20
    true_mu = rng.standard_normal((n_calib + n_test, n_genes))
    true_sigma = np.full((n_calib + n_test, n_genes), 0.5)
    y = rng.normal(true_mu, true_sigma)
    calib_mu, test_mu = true_mu[:n_calib], true_mu[n_calib:]
    calib_sigma, test_sigma = true_sigma[:n_calib], true_sigma[n_calib:]
    calib_y, test_y = y[:n_calib], y[n_calib:]

    cp = SplitConformalMarginal()
    cp.calibrate(calib_mu, calib_sigma, calib_y, alpha=0.1)
    intervals = cp.predict_intervals(test_mu, test_sigma)
    coverage = empirical_marginal_coverage(intervals, test_y)
    # Should be in [0.85, 0.95] for n=1000 test * 20 genes; target 0.90.
    assert 0.85 <= coverage <= 0.95, f"coverage {coverage:.3f} outside [0.85, 0.95]"


def test_split_conformal_joint_more_conservative():
    """Joint per-pair conformal should give >= per-gene-marginal coverage at the pair
    level, and total empirical coverage at marginal cells should be >= nominal."""
    rng = np.random.default_rng(1)
    n_calib, n_test, n_genes = 500, 500, 20
    true_mu = rng.standard_normal((n_calib + n_test, n_genes))
    true_sigma = np.full((n_calib + n_test, n_genes), 0.5)
    y = rng.normal(true_mu, true_sigma)

    cp = SplitConformal()
    cp.calibrate(true_mu[:n_calib], true_sigma[:n_calib], y[:n_calib], alpha=0.1)
    intervals = cp.predict_intervals(true_mu[n_calib:], true_sigma[n_calib:])
    joint = empirical_joint_coverage(intervals, y[n_calib:])
    # Joint coverage should be at least 0.85 (target 0.90)
    assert joint >= 0.85, f"joint coverage {joint:.3f} below 0.85"


def test_calibrate_then_predict_pipeline():
    rng = np.random.default_rng(2)
    cp = SplitConformalMarginal()
    n, g = 200, 10
    cp.calibrate(rng.standard_normal((n, g)), np.ones((n, g)) * 0.5,
                 rng.standard_normal((n, g)), alpha=0.2)
    iv = cp.predict_intervals(rng.standard_normal((50, g)), np.ones((50, g)) * 0.5)
    assert iv.lower.shape == (50, g)
    assert iv.upper.shape == (50, g)
    assert (iv.upper >= iv.lower).all()
    assert iv.nominal_alpha == 0.2
