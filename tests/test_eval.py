import numpy as np

from perturbalgebra.eval.active_pair import recall_at_k, top_k_by_interval_width
from perturbalgebra.eval.coverage import marginal_coverage_per_alpha


def test_top_k_by_width_is_descending():
    widths = np.array([0.1, 5.0, 2.0, 0.5, 3.0])
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
    top_3 = top_k_by_interval_width(widths, pairs, k=3)
    assert top_3 == [(1, 2), (0, 4), (2, 3)]


def test_recall_at_k():
    selected = [(0, 1), (1, 2), (3, 4)]
    truth = {(1, 0), (2, 1), (5, 6)}
    # selected & truth = {(0,1), (1,2)} == 2/3
    assert recall_at_k(selected, truth) == 2 / 3


def test_marginal_coverage_per_alpha():
    rng = np.random.default_rng(0)
    n, g = 200, 5
    mu = rng.standard_normal((n, g))
    sigma = np.ones((n, g)) * 0.5
    y = rng.normal(mu, sigma)
    # q quantile chosen such that ~90% should be inside
    q_levels = {0.1: 1.65}  # ~90% of standard normal mass
    cov = marginal_coverage_per_alpha(mu, sigma, y, q_levels)
    assert 0.85 <= cov[0.1] <= 0.95
