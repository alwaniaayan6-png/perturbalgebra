#!/usr/bin/env python
"""Aggregate the four-cell scPerturBench head-to-head subset for the paper.

Cells:
  cohort in {norman, replogle} x model in {linear_additive, perturbalgebra}.

Reads four JSONs in runs/ produced by scripts/eval_scperturbench_metrics.py
and writes a single combined JSON plus a LaTeX-friendly table fragment.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CELLS = {
    ("norman", "linear_additive"): ROOT / "runs/scperturbench_norman_linear_baseline.json",
    ("norman", "perturbalgebra"): ROOT / "runs/scperturbench_norman_calperturb_seed0.json",
    ("replogle", "linear_additive"): ROOT / "runs/scperturbench_replogle_linear_baseline.json",
    ("replogle", "perturbalgebra"): ROOT / "runs/scperturbench_replogle_calperturb_seed0.json",
}

METRIC_KEYS = [
    "mse",
    "pcc_delta",
    "common_degs_at_50",
    "e_distance_means",
    "symmetric_kl",
    "wasserstein_1d_per_gene",
]
METRIC_DIRECTION = {  # +1 = higher is better, -1 = lower is better
    "mse": -1,
    "pcc_delta": +1,
    "common_degs_at_50": +1,
    "e_distance_means": -1,
    "symmetric_kl": -1,
    "wasserstein_1d_per_gene": -1,
}


def main() -> None:
    rows = {}
    for (cohort, model), path in CELLS.items():
        d = json.loads(path.read_text())
        metrics = d.get("metrics", d)
        rows[(cohort, model)] = {k: float(metrics[k]) for k in METRIC_KEYS}

    combined = {
        "cells": {f"{c}_{m}": rows[(c, m)] for (c, m) in rows},
        "metric_direction": METRIC_DIRECTION,
    }
    out_json = ROOT / "runs/scperturbench_subset_2x2.json"
    out_json.write_text(json.dumps(combined, indent=2))

    print(f"=== scPerturBench 2x2 subset ===")
    cohorts = ["norman", "replogle"]
    models = ["linear_additive", "perturbalgebra"]
    header = (
        f"{'Cohort':>9} {'Model':>16} | "
        + " ".join(f"{k:>12}" for k in METRIC_KEYS)
    )
    print(header)
    print("-" * len(header))
    for cohort in cohorts:
        for model in models:
            r = rows[(cohort, model)]
            cells = " ".join(f"{r[k]:>12.4g}" for k in METRIC_KEYS)
            print(f"{cohort:>9} {model:>16} | {cells}")
    print()

    # Compute the per-cohort winner: PerturbAlgebra dominates if it beats linear
    # on all 6 metrics by direction.
    for cohort in cohorts:
        wins = 0
        total = len(METRIC_KEYS)
        for k in METRIC_KEYS:
            d = METRIC_DIRECTION[k]
            a = rows[(cohort, "perturbalgebra")][k]
            b = rows[(cohort, "linear_additive")][k]
            if d > 0 and a > b:
                wins += 1
            elif d < 0 and a < b:
                wins += 1
        print(f"{cohort}: PerturbAlgebra wins {wins}/{total} metrics over linear-additive baseline")

    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()
