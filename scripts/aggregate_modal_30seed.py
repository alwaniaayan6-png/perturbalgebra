#!/usr/bin/env python
"""Aggregate the 30-seed Modal AL sweep into a single JSON and run the per-pair e-process.

Reads per-(seed, strategy) JSONs from `runs/modal_al_30seed/seed{N}_{strategy}/al.json`
(populated via `modal volume get perturbalgebra-runs modal_al_30seed/ runs/`), merges them
into a single `runs/modal_al_30seed_combined.json`, and runs
`eval_eprocess_per_pair.py` over all 30 seeds.

Output:
  - runs/modal_al_30seed_combined.json
  - runs/cal_perturb_eprocess_30seed_v1.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dir", type=Path,
        default=ROOT / "runs" / "modal_al_30seed",
        help="Directory containing seed{N}_{strategy}/al.json subdirs.",
    )
    p.add_argument(
        "--out", type=Path,
        default=ROOT / "runs" / "modal_al_30seed_combined.json",
    )
    p.add_argument(
        "--eprocess-out", type=Path,
        default=ROOT / "runs" / "cal_perturb_eprocess_30seed_v1.json",
    )
    p.add_argument("--n-seeds", type=int, default=30)
    args = p.parse_args()

    all_results = []
    missing = []
    for seed in range(args.n_seeds):
        for strategy in ("random", "disagreement"):
            path = args.dir / f"seed{seed}_{strategy}" / "al.json"
            if not path.exists():
                missing.append(str(path))
                continue
            blob = json.loads(path.read_text())
            for entry in blob.get("all_results", []):
                all_results.append(entry)

    combined = {
        "tool": "aggregate_modal_30seed.py",
        "n_seeds": args.n_seeds,
        "n_results": len(all_results),
        "missing_paths": missing,
        "all_results": all_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(combined, indent=2, default=str))
    print(f"wrote {args.out}: {len(all_results)} entries, {len(missing)} missing")
    if missing:
        print(f"  missing examples: {missing[:5]}")

    # Run per-pair e-process on the combined JSON
    from perturbalgebra.eval.eprocess import (
        aggregate_across_seeds,
        evaluate_active_learning,
    )
    import numpy as np

    by_seed = {}
    for r in all_results:
        s = r.get("seed")
        strat = r.get("strategy")
        if s is None or strat is None:
            continue
        by_seed.setdefault(s, {})[strat] = r.get("history", [])

    per_seed_out = []
    ep_objs = []
    for seed, strat_hist in sorted(by_seed.items()):
        if "random" not in strat_hist or "disagreement" not in strat_hist:
            continue
        rand_h = sorted(strat_hist["random"], key=lambda d: d.get("round", 0))
        dis_h = sorted(strat_hist["disagreement"], key=lambda d: d.get("round", 0))
        n_rounds = min(len(rand_h), len(dis_h))
        try:
            rand_resids = [np.asarray(rand_h[r]["per_pair_residual_monoid"]) for r in range(n_rounds)]
            dis_resids = [np.asarray(dis_h[r]["per_pair_residual_monoid"]) for r in range(n_rounds)]
        except KeyError:
            print(f"  seed {seed}: missing per-pair residuals; skipping")
            continue
        ep = evaluate_active_learning(
            strategy_residuals_per_round=dis_resids,
            reference_residuals_per_round=rand_resids,
            lambda_stake=0.5,
        )
        ep_objs.append(ep)
        per_seed_out.append({
            "seed": seed,
            "n_rounds": n_rounds,
            "final_e": ep.final_e,
            "e_history": ep.e_history.tolist(),
            "log_e_history": ep.log_e_history.tolist(),
            "significant_at": ep.significant_at,
            "threshold_crossings": {str(k): v for k, v in ep.threshold_reached.items()},
        })

    aggregated = aggregate_across_seeds(ep_objs) if ep_objs else None
    eprocess_out = {
        "tool": "aggregate_modal_30seed.py",
        "lambda_stake": 0.5,
        "residual_key": "per_pair_residual_monoid",
        "n_seeds_aggregated": len(per_seed_out),
        "per_seed": per_seed_out,
        "aggregated_geometric_mean": (
            None if aggregated is None else {
                "final_e": aggregated.final_e,
                "e_history": aggregated.e_history.tolist(),
                "threshold_crossings": {
                    str(k): v for k, v in aggregated.threshold_reached.items()
                },
                "significant_at": aggregated.significant_at,
            }
        ),
    }
    args.eprocess_out.write_text(json.dumps(eprocess_out, indent=2, default=str))
    print(f"wrote {args.eprocess_out}")
    if aggregated is not None:
        print(f"aggregated geometric-mean final_e (30 seeds) = {aggregated.final_e:.4f}")
        print(f"significant_at: {aggregated.significant_at}")


if __name__ == "__main__":
    main()
