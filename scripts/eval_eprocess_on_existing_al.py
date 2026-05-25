#!/usr/bin/env python
"""Apply the anytime-valid e-process to existing active learning loop runs.

Reads runs/active_learning_loop/active_learning_loop.json and converts the
fixed-n round-by-round Pearson gap into an anytime-valid e-value trajectory.

Limitations:
  - The active_learning_loop.json saves per-round aggregated Pearson scalars,
    not per-pair residuals. So we use evaluate_from_history (smoothed
    proxy mode). The fully-correct evaluation requires per-pair residuals
    saved per round; we add that to BACKLOG.md.
  - We pair disagreement-acquired rounds against random-acquired rounds at
    matching n_observed within each seed.

Output: runs/cal_perturb_eprocess_v1.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from perturbalgebra.eval.eprocess import evaluate_from_history, aggregate_across_seeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--al-json",
        type=Path,
        default=ROOT / "runs" / "active_learning_loop" / "active_learning_loop.json",
    )
    parser.add_argument("--lambda-stake", type=float, default=0.5)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "runs" / "cal_perturb_eprocess_v1.json"
    )
    args = parser.parse_args()

    with open(args.al_json) as f:
        data = json.load(f)

    all_results = data.get("all_results", data)
    by_seed_strategy: dict[int, dict[str, list[dict]]] = {}
    for entry in all_results:
        seed = entry.get("seed")
        strat = entry.get("strategy")
        hist = entry.get("history", [])
        if seed is None or strat is None:
            continue
        by_seed_strategy.setdefault(seed, {})[strat] = hist

    per_seed_results = []
    eprocess_per_seed = []
    for seed, strat_hists in sorted(by_seed_strategy.items()):
        if "random" not in strat_hists or "disagreement" not in strat_hists:
            continue
        # Pair history entries by round index
        random_hist = sorted(strat_hists["random"], key=lambda d: d.get("round", 0))
        disagree_hist = sorted(strat_hists["disagreement"], key=lambda d: d.get("round", 0))
        n_rounds = min(len(random_hist), len(disagree_hist))
        random_hist = random_hist[:n_rounds]
        disagree_hist = disagree_hist[:n_rounds]

        ep = evaluate_from_history(
            strategy_history=disagree_hist,
            reference_history=random_hist,
            score_key="pearson_monoid",
            convert_to_residual=True,
            lambda_stake=args.lambda_stake,
        )
        eprocess_per_seed.append(ep)
        per_seed_results.append(
            {
                "seed": seed,
                "n_rounds": n_rounds,
                "e_history": ep.e_history.tolist(),
                "log_e_history": ep.log_e_history.tolist(),
                "final_e": ep.final_e,
                "lambda_used": ep.lambda_used,
                "threshold_crossings": {str(k): v for k, v in ep.threshold_reached.items()},
                "significant_at": ep.significant_at,
            }
        )

    aggregated = aggregate_across_seeds(eprocess_per_seed) if eprocess_per_seed else None

    out = {
        "tool": "eval_eprocess_on_existing_al.py",
        "version": 1,
        "source_json": str(args.al_json),
        "lambda_stake": args.lambda_stake,
        "method": (
            "Anytime-valid e-process bet against the null 'disagreement = random' "
            "using paired per-round (1 - Pearson) as a smoothed residual proxy. "
            "Per-pair residuals would tighten this; not saved in the legacy run."
        ),
        "limitation_proxy": (
            "Existing AL loop saved per-round aggregated Pearson scalars, not per-pair "
            "residuals. The smoothed-proxy e-process here lower-bounds the evidence; a "
            "future re-run with per-pair residual caching will tighten the e-value."
        ),
        "per_seed": per_seed_results,
        "aggregated_geometric_mean": (
            None
            if aggregated is None
            else {
                "e_history": aggregated.e_history.tolist(),
                "final_e": aggregated.final_e,
                "threshold_crossings": {str(k): v for k, v in aggregated.threshold_reached.items()},
                "significant_at": aggregated.significant_at,
            }
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
