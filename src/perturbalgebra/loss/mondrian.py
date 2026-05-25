"""Mondrian (class-conditional) split conformal prediction.

Addresses the synergistic-tail undercoverage observed in the v3
hypothesis-testing paper, where the joint conformal head with sigma=1
undercovered jointly (78.9% empirical at nominal 80-95%) on Norman 2019.
The mechanism: pairs with large Bliss-deviation magnitude are systematically
harder to predict than pairs with small deviation, so a single global
quantile undercovers the hard pairs and overcovers the easy ones.

Mondrian conformal (Vovk, Lindsay, Nouretdinov 2003; Tibshirani 2023 sec 4)
addresses this by stratifying the calibration set into K disjoint strata
based on a side variable, computing per-stratum quantiles, and using the
stratum-matched quantile at test time. Coverage is then guaranteed
per-stratum under exchangeability within each stratum.

For CAL-Perturb, the side variable is the Bliss-deviation magnitude
|| mu_AB - (mu_A + mu_B - mu_A * mu_B) ||_2 / sqrt(G). We stratify into
quintiles, since this is the synergistic-top-quartile metric used in the
v3 hypothesis-testing paper plus a smoothing step.

Limitations:
  - Smaller per-stratum calibration set => wider intervals per stratum.
  - At very small per-stratum n (<10), the per-stratum quantile is noisy;
    we fall back to the global quantile in that case and flag it.
  - Stratifier must be computable on test-time inputs without seeing the
    label. The Bliss-deviation magnitude only requires the single-perturbation
    means mu_A and mu_B, which are known at acquisition time for any pair
    whose singles have been observed.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class MondrianCoverage:
    """Per-stratum coverage report at one nominal level."""

    nominal: float
    per_stratum_coverage: dict[int, float]
    per_stratum_width: dict[int, float]
    per_stratum_n_test: dict[int, int]
    per_stratum_n_calib: dict[int, int]
    per_stratum_q_alpha: dict[int, float]
    fallback_strata: list[int]  # strata that fell back to global quantile


def bliss_deviation_magnitude(
    mu_AB: np.ndarray,
    mu_A: np.ndarray,
    mu_B: np.ndarray,
    n_genes: int | None = None,
) -> np.ndarray:
    """Per-pair Bliss-deviation magnitude.

    Bliss independence prediction on probabilities:
        b_AB = mu_A + mu_B - mu_A * mu_B
    Deviation magnitude:
        d_AB = || mu_AB - b_AB ||_2 / sqrt(G)

    Args:
      mu_AB: (n_pairs, n_genes) observed pair means.
      mu_A, mu_B: (n_pairs, n_genes) corresponding single-perturbation means.
      n_genes: optional override for the sqrt(G) normalization.

    Returns:
      (n_pairs,) array of Bliss-deviation magnitudes.
    """
    G = n_genes if n_genes is not None else mu_AB.shape[-1]
    bliss = mu_A + mu_B - mu_A * mu_B
    diff = mu_AB - bliss
    return np.linalg.norm(diff, axis=-1) / np.sqrt(G)


def linear_additive_deviation_magnitude(
    mu_AB: np.ndarray,
    mu_A: np.ndarray,
    mu_B: np.ndarray,
    n_genes: int | None = None,
) -> np.ndarray:
    """Per-pair linear-additive deviation magnitude.

    Additive null on log-fold-change data (standard Norman 2019 GI score):
        d_AB = || mu_AB - (mu_A + mu_B) ||_2 / sqrt(G).

    Unlike Bliss-deviation, this operator is well-defined on unbounded
    log-fold-change vectors and does not rely on the probability-of-effect
    domain assumption.
    """
    G = n_genes if n_genes is not None else mu_AB.shape[-1]
    additive = mu_A + mu_B
    diff = mu_AB - additive
    return np.linalg.norm(diff, axis=-1) / np.sqrt(G)


def stratify_by_quintile(deviation_magnitudes: np.ndarray) -> np.ndarray:
    """Assign each pair to a Bliss-deviation quintile.

    Returns:
      (n_pairs,) int array in {0, 1, 2, 3, 4}.
    """
    if deviation_magnitudes.size == 0:
        return np.array([], dtype=int)
    quintile_edges = np.quantile(deviation_magnitudes, [0.2, 0.4, 0.6, 0.8])
    return np.digitize(deviation_magnitudes, quintile_edges, right=True).astype(int)


def mondrian_split_conformal(
    calib_residuals: np.ndarray,
    calib_strata: np.ndarray,
    test_residuals: np.ndarray,
    test_strata: np.ndarray,
    test_sigma: np.ndarray | None,
    alpha: float,
    min_per_stratum: int = 10,
) -> MondrianCoverage:
    """Compute Mondrian split-conformal coverage on a test set.

    Args:
      calib_residuals: (n_calib,) calibration non-conformity scores.
        Standard choice: max_g |y_g - mu_g| / sigma_g per pair (joint) or
        |y_g - mu_g| / sigma_g pooled across genes for marginal-per-gene.
      calib_strata: (n_calib,) stratum index per calibration pair.
      test_residuals: (n_test,) test non-conformity scores.
      test_strata: (n_test,) stratum index per test pair.
      test_sigma: (n_test,) per-pair scale used for width reporting;
        pass None to skip width reporting (set to 1.0).
      alpha: nominal miscoverage level (e.g. 0.10 for 90% coverage).
      min_per_stratum: if a stratum has fewer than this many calibration
        examples, fall back to the global quantile and flag.

    Returns:
      MondrianCoverage with per-stratum statistics.
    """
    if test_sigma is None:
        test_sigma = np.ones_like(test_residuals)

    global_q = float(
        np.quantile(calib_residuals, 1.0 - alpha, method="higher")
    )
    coverage_per_stratum: dict[int, float] = {}
    width_per_stratum: dict[int, float] = {}
    n_test_per_stratum: dict[int, int] = {}
    n_calib_per_stratum: dict[int, int] = {}
    q_per_stratum: dict[int, float] = {}
    fallback: list[int] = []

    all_strata = sorted(set(int(s) for s in np.concatenate([calib_strata, test_strata])))

    for k in all_strata:
        calib_mask = calib_strata == k
        test_mask = test_strata == k
        n_c = int(calib_mask.sum())
        n_t = int(test_mask.sum())
        n_calib_per_stratum[k] = n_c
        n_test_per_stratum[k] = n_t
        if n_t == 0:
            coverage_per_stratum[k] = float("nan")
            width_per_stratum[k] = float("nan")
            q_per_stratum[k] = float("nan")
            continue
        if n_c < min_per_stratum:
            q_alpha = global_q
            fallback.append(k)
        else:
            q_alpha = float(
                np.quantile(calib_residuals[calib_mask], 1.0 - alpha, method="higher")
            )
        q_per_stratum[k] = q_alpha
        covered = test_residuals[test_mask] <= q_alpha
        coverage_per_stratum[k] = float(covered.mean())
        # interval halfwidth = q_alpha * sigma; width = 2 * halfwidth
        width_per_stratum[k] = float(2.0 * q_alpha * np.mean(test_sigma[test_mask]))

    return MondrianCoverage(
        nominal=1.0 - alpha,
        per_stratum_coverage=coverage_per_stratum,
        per_stratum_width=width_per_stratum,
        per_stratum_n_test=n_test_per_stratum,
        per_stratum_n_calib=n_calib_per_stratum,
        per_stratum_q_alpha=q_per_stratum,
        fallback_strata=fallback,
    )


def clopper_pearson_interval(
    successes: int, trials: int, conf: float = 0.90
) -> tuple[float, float]:
    """Clopper-Pearson exact binomial confidence interval on coverage.

    Returns (lower, upper) at conf-level (default 90%).
    """
    if trials == 0:
        return (0.0, 1.0)
    from scipy.stats import beta

    alpha = 1.0 - conf
    lo = beta.ppf(alpha / 2.0, successes, trials - successes + 1) if successes > 0 else 0.0
    hi = (
        beta.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes)
        if successes < trials
        else 1.0
    )
    return (float(lo), float(hi))


def coverage_per_stratum_with_ci(
    cov_report: MondrianCoverage, conf: float = 0.90
) -> dict[int, tuple[float, tuple[float, float]]]:
    """Decorate the coverage report with Clopper-Pearson per-stratum CIs."""
    out: dict[int, tuple[float, tuple[float, float]]] = {}
    for k, cov in cov_report.per_stratum_coverage.items():
        n = cov_report.per_stratum_n_test[k]
        if n == 0 or not np.isfinite(cov):
            out[k] = (float("nan"), (float("nan"), float("nan")))
            continue
        successes = int(round(cov * n))
        ci = clopper_pearson_interval(successes, n, conf=conf)
        out[k] = (float(cov), ci)
    return out
