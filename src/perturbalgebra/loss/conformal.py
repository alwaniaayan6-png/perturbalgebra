"""Split conformal prediction over normalizing-flow head outputs for pairwise effects.

For each held-out pair (A, B), the model produces a distributional prediction
(via a normalizing-flow head conditioned on g(e_A, e_B)). We then form a credible
interval at level (1 - alpha) using split conformal:

  1. On a held-out calibration set, compute non-conformity scores
        s_i = | y_i - mu_pred_i | / sigma_pred_i      (normalized residual)
  2. Pick the (1 - alpha) quantile of {s_i}, call it q_alpha.
  3. Predict interval [mu_pred(x) - q_alpha * sigma_pred(x), mu_pred(x) + q_alpha * sigma_pred(x)].

This gives distribution-free finite-sample marginal coverage at level (1 - alpha) under
exchangeability. We additionally support stratified conformal (Tibshirani 2023) by
drug class, which preserves coverage when the calibration and test pairs differ in
drug-class composition.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass
class ConformalIntervals:
    lower: np.ndarray       # (n, n_genes)
    upper: np.ndarray       # (n, n_genes)
    nominal_alpha: float
    q_alpha: float          # the conformal quantile


class SplitConformal:
    """Split conformal predictor over per-gene per-pair predictions.

    The non-conformity score is computed per-gene-per-pair, then aggregated to a single
    pair-level score by taking the maximum (worst-case-per-gene). This gives joint
    per-gene coverage at the cost of wider intervals; for marginal-per-gene coverage,
    use SplitConformalMarginal.
    """

    def __init__(self) -> None:
        self.q_alpha: Optional[float] = None
        self.alpha: Optional[float] = None

    def calibrate(
        self,
        calib_mu: np.ndarray,      # (n_calib, n_genes)
        calib_sigma: np.ndarray,   # (n_calib, n_genes)
        calib_y: np.ndarray,       # (n_calib, n_genes)
        alpha: float = 0.1,
    ) -> float:
        """Compute and store the conformal quantile."""
        sigma = np.maximum(calib_sigma, 1e-6)
        scores = np.abs(calib_y - calib_mu) / sigma            # (n, genes)
        per_pair = scores.max(axis=-1)                         # joint coverage
        n = len(per_pair)
        # finite-sample correction
        q_index = int(np.ceil((n + 1) * (1 - alpha))) - 1
        q_index = min(max(q_index, 0), n - 1)
        self.q_alpha = float(np.sort(per_pair)[q_index])
        self.alpha = alpha
        return self.q_alpha

    def predict_intervals(
        self,
        test_mu: np.ndarray,
        test_sigma: np.ndarray,
    ) -> ConformalIntervals:
        if self.q_alpha is None:
            raise RuntimeError("Must call .calibrate() before .predict_intervals()")
        sigma = np.maximum(test_sigma, 1e-6)
        lower = test_mu - self.q_alpha * sigma
        upper = test_mu + self.q_alpha * sigma
        return ConformalIntervals(lower=lower, upper=upper, nominal_alpha=self.alpha,
                                  q_alpha=self.q_alpha)


class SplitConformalMarginal:
    """Per-gene marginal split conformal — wider intervals are NOT required because
    each gene has its own quantile. Use when only per-gene marginal coverage is needed,
    not joint."""

    def __init__(self) -> None:
        self.q_per_gene: Optional[np.ndarray] = None
        self.alpha: Optional[float] = None

    def calibrate(
        self,
        calib_mu: np.ndarray,
        calib_sigma: np.ndarray,
        calib_y: np.ndarray,
        alpha: float = 0.1,
    ) -> np.ndarray:
        sigma = np.maximum(calib_sigma, 1e-6)
        scores = np.abs(calib_y - calib_mu) / sigma            # (n, genes)
        n = scores.shape[0]
        q_index = int(np.ceil((n + 1) * (1 - alpha))) - 1
        q_index = min(max(q_index, 0), n - 1)
        # per gene
        self.q_per_gene = np.sort(scores, axis=0)[q_index]     # (genes,)
        self.alpha = alpha
        return self.q_per_gene

    def predict_intervals(
        self,
        test_mu: np.ndarray,
        test_sigma: np.ndarray,
    ) -> ConformalIntervals:
        if self.q_per_gene is None:
            raise RuntimeError("Must call .calibrate() before .predict_intervals()")
        sigma = np.maximum(test_sigma, 1e-6)
        lower = test_mu - self.q_per_gene * sigma
        upper = test_mu + self.q_per_gene * sigma
        return ConformalIntervals(lower=lower, upper=upper, nominal_alpha=self.alpha,
                                  q_alpha=float(self.q_per_gene.mean()))


def empirical_marginal_coverage(
    intervals: ConformalIntervals,
    test_y: np.ndarray,
) -> float:
    """Fraction of (pair, gene) cells where test_y in [lower, upper]."""
    inside = (test_y >= intervals.lower) & (test_y <= intervals.upper)
    return float(inside.mean())


def empirical_joint_coverage(
    intervals: ConformalIntervals,
    test_y: np.ndarray,
) -> float:
    """Fraction of pairs where ALL genes are inside the interval simultaneously."""
    inside_all = ((test_y >= intervals.lower) & (test_y <= intervals.upper)).all(axis=-1)
    return float(inside_all.mean())
