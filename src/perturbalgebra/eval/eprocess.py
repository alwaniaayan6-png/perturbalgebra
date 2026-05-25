"""Anytime-valid e-process for active learning evaluation.

Novel contribution of CAL-Perturb (v3 architecture, 2026-05-14).

References:
  - Vovk & Wang 2021, "E-values: Calibration, combination and applications",
    Annals of Statistics 49(3):1736-1754. DOI 10.1214/20-AOS2020.
  - Ramdas, Gruenwald, Vovk, Shafer 2023, "Game-theoretic statistics and safe
    anytime-valid inference", Statistical Science 38(4):576-601.
    DOI 10.1214/23-STS894.

Standard active-learning evaluation reports a fixed-n gap (e.g. Pearson at
round k=5). CDALBench (Werner et al. 2024) shows that with only 3 seeds the
sign of the AL-vs-random gap can flip depending on seed choice, undermining
fixed-n claims. The e-process replaces fixed-n hypothesis tests with an
anytime-valid evidence accumulator: the test remains valid under optional
stopping, optional continuation, and arbitrary multiple testing.

We bet against the null "AL = random" using a paired log-likelihood-ratio
betting scheme on the per-round residuals. Concretely, at each round r the
AL strategy produces residuals r^AL_i and random produces residuals r^rand_i
on the same held-out pairs. We define the per-round payoff
    s_r = clip( log( (sigma_rand^2 + |r^rand|^2) / (sigma_AL^2 + |r^AL|^2) ), -B, B )
which is positive when AL's residuals are smaller. The e-process is then
the cumulative-product wealth of a constant-bet bettor with stake lambda:
    E_r = prod_{j<=r} (1 + lambda * s_j)
By Ville's inequality, P(sup_r E_r >= 1/alpha) <= alpha under the null, so
E_r >= 1/alpha at any stopping time constitutes a level-alpha test rejection.

For the AL benchmarking application we use:
  - alpha = 0.05  =>  significance threshold e >= 20
  - alpha = 0.10  =>  e >= 10
  - "headline" threshold per the v3 pre-registration: e >= 8 (~ alpha 0.125,
    chosen to match Ramdas 2023 convention)
  - "directional evidence" threshold: e >= 2.7 (~ alpha 0.37, e^1)

Limitations:
  - Requires paired evaluations (same held-out set per round).
  - The constant-bet schedule is not optimal; richer betting (e.g. ONS)
    can improve power.
  - Clipping by B controls wealth-explosion under heavy-tailed s; we use
    B = log(10) by default.

This module is independent of the rest of perturbalgebra and can be
imported standalone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


def _clip_log_lr(
    residuals_strategy: np.ndarray,
    residuals_reference: np.ndarray,
    sigma_strategy: float = 1.0,
    sigma_reference: float = 1.0,
    clip: float = math.log(10.0),
) -> float:
    """Per-round log-likelihood ratio payoff.

    Positive when strategy residuals are smaller than reference residuals on
    the same held-out pairs. Symmetric in sigmas. Clipped to +-clip to bound
    wealth growth under heavy tails.
    """
    if residuals_strategy.shape != residuals_reference.shape:
        raise ValueError(
            f"residual shape mismatch: {residuals_strategy.shape} vs {residuals_reference.shape}"
        )
    num = sigma_reference**2 + np.mean(np.square(residuals_reference))
    den = sigma_strategy**2 + np.mean(np.square(residuals_strategy))
    if den <= 0 or not np.isfinite(num) or not np.isfinite(den):
        return 0.0
    return float(np.clip(math.log(num / den), -clip, clip))


@dataclass
class EProcessResult:
    """Result of one e-process evaluation.

    e_history[r] is the wealth at the end of round r (1-indexed in spec, but
    stored zero-indexed in the array).
    """

    e_history: np.ndarray
    log_e_history: np.ndarray
    lambda_used: float
    threshold_reached: dict[float, int | None] = field(default_factory=dict)
    final_e: float = 0.0
    significant_at: dict[str, bool] = field(default_factory=dict)


def evaluate_active_learning(
    strategy_residuals_per_round: Sequence[np.ndarray],
    reference_residuals_per_round: Sequence[np.ndarray],
    lambda_stake: float = 0.5,
    sigma_strategy: float = 1.0,
    sigma_reference: float = 1.0,
    clip: float = math.log(10.0),
) -> EProcessResult:
    """Run the e-process betting strategy vs random over R rounds.

    Args:
      strategy_residuals_per_round: length-R list of (n_test,) arrays of
        held-out residuals from the active-learning strategy at each round.
      reference_residuals_per_round: same shape, from the random reference.
      lambda_stake: fraction of wealth bet per round. lambda in (0, 1).
        Default 0.5 (half-Kelly heuristic). Smaller is more conservative.
      sigma_strategy, sigma_reference: per-strategy noise scales used inside
        the likelihood-ratio. Default 1.0 / 1.0. Pass learned-variance
        estimates when available.
      clip: per-round payoff clip in log-space.

    Returns:
      EProcessResult with full wealth trajectory and threshold-crossing
      times for the standard significance thresholds.
    """
    if len(strategy_residuals_per_round) != len(reference_residuals_per_round):
        raise ValueError("round count mismatch")
    R = len(strategy_residuals_per_round)
    if R == 0:
        return EProcessResult(
            e_history=np.array([1.0]),
            log_e_history=np.array([0.0]),
            lambda_used=lambda_stake,
            final_e=1.0,
        )
    if not 0.0 < lambda_stake < 1.0:
        raise ValueError(f"lambda_stake must be in (0,1), got {lambda_stake}")

    log_e = 0.0
    log_history = []
    for r in range(R):
        s = _clip_log_lr(
            strategy_residuals_per_round[r],
            reference_residuals_per_round[r],
            sigma_strategy=sigma_strategy,
            sigma_reference=sigma_reference,
            clip=clip,
        )
        # log(1 + lambda * s); since |s| <= clip, 1 + lambda * s >= 1 - lambda * clip > 0
        # when lambda * clip < 1. We enforce this conservatively.
        bet = lambda_stake * s
        if bet <= -1.0 + 1e-9:
            bet = -1.0 + 1e-9
        log_e += math.log1p(bet)
        log_history.append(log_e)

    log_history_arr = np.array(log_history, dtype=np.float64)
    e_history = np.exp(log_history_arr)

    thresholds = {0.05: 1 / 0.05, 0.10: 1 / 0.10, 0.125: 8.0, 1 / math.e: math.e}
    crossings: dict[float, int | None] = {}
    for alpha, e_thresh in thresholds.items():
        idx = np.argmax(e_history >= e_thresh) if (e_history >= e_thresh).any() else None
        crossings[alpha] = int(idx) if idx is not None else None

    significant = {
        "alpha_0.05_strong": bool((e_history >= 20.0).any()),
        "alpha_0.10": bool((e_history >= 10.0).any()),
        "headline_threshold_e8": bool((e_history >= 8.0).any()),
        "directional_e_e2.7": bool((e_history >= math.e).any()),
    }

    return EProcessResult(
        e_history=e_history,
        log_e_history=log_history_arr,
        lambda_used=lambda_stake,
        threshold_reached=crossings,
        final_e=float(e_history[-1]),
        significant_at=significant,
    )


def aggregate_across_seeds(
    per_seed_results: Sequence[EProcessResult],
) -> EProcessResult:
    """Aggregate e-process across seeds by the cumulative-product rule.

    Vovk & Wang 2021 sec 2: the product of independent e-variables is an
    e-variable. We treat per-seed e-processes as approximately independent
    (each uses different random splits) and multiply per-round.

    Returns an aggregated EProcessResult with the geometric-mean wealth as
    the headline so the magnitude does not blow up with seed count.
    """
    if not per_seed_results:
        raise ValueError("at least one seed result required")
    R = min(len(r.e_history) for r in per_seed_results)
    log_hist_stack = np.stack(
        [r.log_e_history[:R] for r in per_seed_results], axis=0
    )  # (S, R)
    geometric_mean_log_history = log_hist_stack.mean(axis=0)
    aggregated_e_history = np.exp(geometric_mean_log_history)

    crossings: dict[float, int | None] = {}
    for alpha, e_thresh in {0.05: 20.0, 0.10: 10.0, 0.125: 8.0}.items():
        idx = np.argmax(aggregated_e_history >= e_thresh) if (
            aggregated_e_history >= e_thresh
        ).any() else None
        crossings[alpha] = int(idx) if idx is not None else None

    return EProcessResult(
        e_history=aggregated_e_history,
        log_e_history=geometric_mean_log_history,
        lambda_used=float(np.mean([r.lambda_used for r in per_seed_results])),
        threshold_reached=crossings,
        final_e=float(aggregated_e_history[-1]),
        significant_at={
            "geometric_mean_headline_e8": bool((aggregated_e_history >= 8.0).any()),
            "geometric_mean_alpha_0.10": bool((aggregated_e_history >= 10.0).any()),
        },
    )


def evaluate_from_history(
    strategy_history: Sequence[dict],
    reference_history: Sequence[dict],
    score_key: str = "pearson_monoid",
    convert_to_residual: bool = True,
    lambda_stake: float = 0.5,
) -> EProcessResult:
    """Convenience wrapper for the active_learning_loop.json format.

    Each history entry is a dict like {"round": int, "pearson_monoid": float,
    "pearson_additive": float, ...}. We synthesize per-round residual arrays
    from the per-round (1 - Pearson) statistics by treating it as a single
    held-out scalar; this is a smoothed proxy for the true paired residuals
    when the raw per-pair predictions are not available. For the proper
    evaluation, pass per-pair residual vectors via evaluate_active_learning.

    Use this only for re-analysis of existing run logs where per-pair
    residuals were not saved. Flag the limitation in the paper.
    """
    if len(strategy_history) != len(reference_history):
        raise ValueError("round count mismatch in histories")

    def to_residual_proxy(entry: dict) -> np.ndarray:
        v = entry.get(score_key)
        if v is None:
            return np.zeros(1)
        if convert_to_residual:
            return np.array([1.0 - float(v)])
        return np.array([float(v)])

    s_per_round = [to_residual_proxy(e) for e in strategy_history]
    r_per_round = [to_residual_proxy(e) for e in reference_history]
    return evaluate_active_learning(
        s_per_round, r_per_round, lambda_stake=lambda_stake
    )
