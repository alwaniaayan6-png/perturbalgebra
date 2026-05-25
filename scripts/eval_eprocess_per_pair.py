#!/usr/bin/env python
"""Tight per-pair e-process for active learning runs with cached residuals.

Replaces the smoothed-proxy `eval_eprocess_on_existing_al.py` when the AL
loop was run with `--cache_residuals`. Each round saves per-pair L2 residual
norms across the held-out test pairs (n=39 on Norman). We use those vectors
directly in `evaluate_active_learning`, which gives the tight e-process by
Vovk & Wang 2021 / Ramdas 2023.

Pairing rule per pre-reg v3: pair AL-strategy residuals against random
residuals at matching round index, within a seed. Aggregate across seeds by
the geometric-mean rule (Vovk & Wang 2021 sec 2).

Output: runs/cal_perturb_eprocess_v2.json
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

from perturbalgebra.eval.eprocess import (
    aggregate_across_seeds,
    evaluate_active_learning,
)


def _per_round_residuals(history: list[dict], key: str) -> list[np.ndarray]:
    out = []
    for entry in sorted(history, key=lambda d: d.get("round", 0)):
        v = entry.get(key)
        if v is None:
            raise KeyError(
                f"history entry missing '{key}'; run active_learning_loop with --cache_residuals"
            )
        out.append(np.asarray(v, dtype=np.float64))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--al-json",
        type=Path,
        default=ROOT / "runs" / "active_learning_loop" / "active_learning_loop_residuals.json",
    )
    parser.add_argument("--lambda-stake", type=float, default=0.5)
    parser.add_argument(
        "--residual-key", type=str, default="per_pair_residual_monoid",
        help="Which cached residual array to use (monoid or additive head).",
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "runs" / "cal_perturb_eprocess_v2.json"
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

    per_seed = []
    ep_objs = []
    for seed, strat_hists in sorted(by_seed_strategy.items()):
        if "random" not in strat_hists or "disagreement" not in strat_hists:
            continue
        rand_resids = _per_round_residuals(strat_hists["random"], args.residual_key)
        disagree_resids = _per_round_residuals(strat_hists["disagreement"], args.residual_key)
        n_rounds = min(len(rand_resids), len(disagree_resids))
        rand_resids = rand_resids[:n_rounds]
        disagree_resids = disagree_resids[:n_rounds]

        ep = evaluate_active_learning(
            strategy_residuals_per_round=disagree_resids,
            reference_residuals_per_round=rand_resids,
            lambda_stake=args.lambda_stake,
        )
        ep_objs.append(ep)
        per_seed.append(
            {
                "seed": seed,
                "n_rounds": n_rounds,
                "n_pairs_per_round": int(rand_resids[0].size),
                "e_history": ep.e_history.tolist(),
                "log_e_history": ep.log_e_history.tolist(),
                "final_e": ep.final_e,
                "lambda_used": ep.lambda_used,
                "threshold_crossings": {str(k): v for k, v in ep.threshold_reached.items()},
                "significant_at": ep.significant_at,
            }
        )

    aggregated = aggregate_across_seeds(ep_objs) if ep_objs else None

    out = {
        "tool": "eval_eprocess_per_pair.py",
        "version": 2,
        "source_json": str(args.al_json),
        "residual_key": args.residual_key,
        "lambda_stake": args.lambda_stake,
        "method": (
            "Tight anytime-valid e-process: per-pair L2 residual norms used directly "
            "in the betting payoff (Vovk-Wang 2021, Ramdas 2023). Pairs AL vs random "
            "at matching round within each seed; geometric-mean aggregation across seeds."
        ),
        "per_seed": per_seed,
        "aggregated_geometric_mean": (
            None
            if aggregated is None
            else {
                "e_history": aggregated.e_history.tolist(),
                "final_e": aggregated.final_e,
                "threshold_crossings": {
                    str(k): v for k, v in aggregated.threshold_reached.items()
                },
                "significant_at": aggregated.significant_at,
            }
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str))
    print(f"wrote {args.out}")
    if aggregated is not None:
        print(f"aggregated geometric-mean final_e = {aggregated.final_e:.4f}")


if __name__ == "__main__":
    main()
