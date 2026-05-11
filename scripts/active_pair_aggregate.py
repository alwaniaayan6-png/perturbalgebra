"""Aggregate active-pair recall@k across all available Norman checkpoints.

Currently each run has its own active_pair_metrics.json (computed by
scripts/eval_active_pair.py). This script reads all of them and reports
mean ± std of recall@k across seeds, for both Bliss and linear-additive
oracles.

Provides multi-seed statistical power for the active-pair claims.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent
RUNS = REPO / "runs"


def main():
    metric_files = sorted(RUNS.glob("norman_*/active_pair_metrics.json"))
    if not metric_files:
        raise SystemExit("No active_pair_metrics.json files found. Run scripts/eval_active_pair.py first.")
    print(f"Found {len(metric_files)} active-pair metric files")

    # Group by config (d=32, d=64, sigma)
    groups = {
        "d=32": [],
        "d=32+sigma": [],
        "d=64": [],
    }
    for mf in metric_files:
        name = mf.parent.name
        if name.startswith("norman_sigma_v2_seed"):
            groups["d=32+sigma"].append(mf)
        elif name.startswith("norman_d64_seed"):
            groups["d=64"].append(mf)
        elif name.startswith("norman_seed") or name == "norman_main":
            groups["d=32"].append(mf)

    output = {}
    for group_name, files in groups.items():
        if not files:
            continue
        rows = [json.load(open(f)) for f in files]
        n = len(rows)
        oracles = ["bliss", "linear_additive"]
        ks = [5, 10, 20]
        block = {"n_seeds": n, "files": [str(f) for f in files], "per_oracle": {}}
        for oracle in oracles:
            per_k = {}
            for k in ks:
                w_vals, a_vals, d_vals = [], [], []
                for r in rows:
                    by_oracle = r.get("by_oracle", {})
                    if oracle in by_oracle and str(k) in by_oracle[oracle]["recall_at_k"]:
                        rk = by_oracle[oracle]["recall_at_k"][str(k)]
                    elif oracle == "bliss" and str(k) in r.get("recall_at_k", {}):
                        rk = r["recall_at_k"][str(k)]
                    else:
                        continue
                    w_vals.append(rk["monoid_width"])
                    a_vals.append(rk["additive_width"])
                    d_vals.append(rk["monoid_minus_additive_disagreement"])
                if not w_vals:
                    continue
                per_k[k] = {
                    "n_seeds": len(w_vals),
                    "monoid_width_mean": float(np.mean(w_vals)),
                    "monoid_width_std": float(np.std(w_vals)),
                    "additive_width_mean": float(np.mean(a_vals)),
                    "additive_width_std": float(np.std(a_vals)),
                    "disagreement_mean": float(np.mean(d_vals)),
                    "disagreement_std": float(np.std(d_vals)),
                }
            block["per_oracle"][oracle] = per_k
        output[group_name] = block

    out = RUNS / "active_pair_aggregate.json"
    with open(out, "w") as f:
        json.dump(output, f, indent=2)

    print("\n" + "=" * 100)
    print("Active-pair recall@k aggregate across Norman checkpoints")
    print("=" * 100)
    for group_name, block in output.items():
        print(f"\n[{group_name}] (n={block['n_seeds']} seeds)")
        for oracle, per_k in block["per_oracle"].items():
            print(f"  oracle = {oracle}")
            for k, m in sorted(per_k.items()):
                print(f"    k={k:2}: monoid_w={m['monoid_width_mean']:.3f}±{m['monoid_width_std']:.3f}  "
                      f"add_w={m['additive_width_mean']:.3f}±{m['additive_width_std']:.3f}  "
                      f"disagree={m['disagreement_mean']:.3f}±{m['disagreement_std']:.3f}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
