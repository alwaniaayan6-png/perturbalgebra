"""Coverage evaluation utilities for the conformal head."""
from __future__ import annotations

from typing import Iterable

import numpy as np


def marginal_coverage_per_alpha(
    mu: np.ndarray,
    sigma: np.ndarray,
    y: np.ndarray,
    q_alpha_per_level: dict[float, float],
) -> dict[float, float]:
    """For each pre-computed conformal quantile q_alpha, report empirical marginal
    coverage on (mu, sigma, y). Returns {alpha: coverage}."""
    out: dict[float, float] = {}
    sigma = np.maximum(sigma, 1e-6)
    for alpha, q in q_alpha_per_level.items():
        lower = mu - q * sigma
        upper = mu + q * sigma
        inside = ((y >= lower) & (y <= upper)).mean()
        out[alpha] = float(inside)
    return out


def conditional_coverage_by_strata(
    mu: np.ndarray,
    sigma: np.ndarray,
    y: np.ndarray,
    q_alpha: float,
    strata: np.ndarray,
) -> dict[int, float]:
    """Empirical coverage stratified by `strata` (e.g., drug class index)."""
    sigma = np.maximum(sigma, 1e-6)
    lower = mu - q_alpha * sigma
    upper = mu + q_alpha * sigma
    inside = (y >= lower) & (y <= upper)
    out: dict[int, float] = {}
    for s in np.unique(strata):
        mask = strata == s
        out[int(s)] = float(inside[mask].mean())
    return out
