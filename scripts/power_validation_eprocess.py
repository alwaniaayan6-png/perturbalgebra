#!/usr/bin/env python
"""Positive-control power validation for the CAL-Perturb e-process.

The 30-seed sweeps on Norman 2019 and Replogle 2020 both produced
geometric-mean final wealth e_5 ~ 1, well below the headline threshold
e >= 8. A natural reviewer question is whether this is because the e-process
tool itself has no power at this sample size, or because the underlying
disagreement-vs-random gap is too small. This script answers the former by
running the e-process on synthetic residuals where a controlled gap is
injected and showing that the tool detects it when present.

Setup mirrors the Norman 2019 protocol: rounds = 5, n_test = 19, paired
per-round residuals, lambda_stake = 0.5, clip = log(10). Across a grid of
effect sizes (the per-round mean log-likelihood-ratio injected into the
synthetic AL residuals) we run 30 independent seeds, aggregate by geometric
mean across seeds, and report the seed-mean final e_5 plus the threshold
crossings.

Output: runs/cal_perturb_eprocess_power_validation_v1.json plus a printable
markdown-flavored table.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from perturbalgebra.eval.eprocess import (
    aggregate_across_seeds,
    evaluate_active_learning,
)


def synth_residuals(
    n_test: int,
    rounds: int,
    seed: int,
    effect_size: float,
    noise: float = 100.0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Generate paired (AL_strategy, random) per-round residuals where the
    AL strategy has systematically smaller residual norm than random.

    Residuals are sampled from a folded-Gaussian-like distribution. The
    "effect" is injected as a multiplicative scale factor on the random
    residual relative to the AL residual at each round.

    Default noise=100 matches the magnitude observed on Norman 2019
    per-pair monoid residuals (mean |r| ~ 90, mean r^2 ~ 10^4), so the
    sigma_strategy = sigma_reference = 1.0 prior used in
    `evaluate_active_learning` is negligible (matches the actual Norman call).

    Args:
        n_test: number of test pairs per round.
        rounds: number of acquisition rounds.
        seed: rng seed.
        effect_size: per-round log-likelihood-ratio mean injection. Concretely,
            log( mean|r_rand|^2 / mean|r_AL|^2 ) is on the order of
            `effect_size` per round at large noise (sigma << r).
        noise: per-pair gaussian noise scale (default 100 matches Norman).

    Returns:
        (strategy_residuals_per_round, reference_residuals_per_round).
    """
    rng = np.random.default_rng(seed)
    strat = []
    ref = []
    al_scale = noise
    rand_scale = noise * math.exp(effect_size / 2.0)
    for r in range(rounds):
        r_al = rng.normal(0.0, al_scale, size=n_test)
        r_rand = rng.normal(0.0, rand_scale, size=n_test)
        strat.append(np.abs(r_al))
        ref.append(np.abs(r_rand))
    return strat, ref


def run_one_grid_cell(
    effect_size: float, n_seeds: int = 30,
    rounds: int = 5, n_test: int = 19,
    lambda_stake: float = 0.5, clip: float = math.log(10.0),
) -> dict:
    """Run n_seeds independent e-processes at a given effect size and
    aggregate by geometric mean."""
    per_seed = []
    for seed in range(n_seeds):
        strat, ref = synth_residuals(
            n_test=n_test, rounds=rounds, seed=seed,
            effect_size=effect_size,
        )
        ep = evaluate_active_learning(
            strategy_residuals_per_round=strat,
            reference_residuals_per_round=ref,
            lambda_stake=lambda_stake, clip=clip,
        )
        per_seed.append(ep)
    agg = aggregate_across_seeds(per_seed)
    finals = [float(e.final_e) for e in per_seed]
    return {
        "effect_size": effect_size,
        "n_seeds": n_seeds,
        "rounds": rounds,
        "n_test": n_test,
        "lambda_stake": lambda_stake,
        "geomean_final_e": float(agg.final_e),
        "median_final_e": float(np.median(finals)),
        "max_final_e": float(np.max(finals)),
        "min_final_e": float(np.min(finals)),
        "n_seeds_clearing_2.72": int(sum(1 for f in finals if f >= 2.72)),
        "n_seeds_clearing_8": int(sum(1 for f in finals if f >= 8.0)),
        "geomean_significant_at": agg.significant_at,
    }


def main() -> None:
    # Effect sizes: 0 = null, 0.1 = tiny, 0.3 = small, 0.6 = moderate, 1.0 = large,
    # 1.5 = strong. Norman/Replogle observed payoffs hover near 0 (e_5 ~ 1.0-1.2).
    effects = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    cells = [run_one_grid_cell(eff) for eff in effects]

    out = {
        "tool": "power_validation_eprocess.py",
        "method": (
            "synthetic Gaussian paired residuals; per-round log-LR injected "
            "via multiplicative scale on the random residual; lambda=0.5, "
            "B=log 10, sigma_strategy=sigma_reference=1.0"
        ),
        "protocol_match": "Norman 2019 (rounds=5, n_test=19, n_seeds=30)",
        "thresholds": {"directional": math.e, "headline": 8.0, "strong": 20.0},
        "cells": cells,
    }
    out_path = ROOT / "runs/cal_perturb_eprocess_power_validation_v1.json"
    out_path.write_text(json.dumps(out, indent=2))

    # Table
    print(f"{'eff':>5} {'geomean_E_5':>12} {'median_E_5':>11} {'max':>9} "
          f"{'#>=2.72':>8} {'#>=8':>6} {'cleared_headline':>17}")
    print("-" * 78)
    for c in cells:
        cleared = c["geomean_significant_at"].get("geometric_mean_headline_e8", False)
        print(f"{c['effect_size']:>5.2f} {c['geomean_final_e']:>12.3f} "
              f"{c['median_final_e']:>11.3f} {c['max_final_e']:>9.2f} "
              f"{c['n_seeds_clearing_2.72']:>8d} {c['n_seeds_clearing_8']:>6d} "
              f"{str(cleared):>17}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
