"""Synthetic SCM rate validation at LARGER K (extends wk2_robustness_sweep).

Current sweep covers K ∈ {15, 30, 60}. This script extends to K ∈ {100, 120}
to test the rate M = ω(K^{1+γ} log K) at larger scale. Uses M = K^{1.2}
(matching wk2_robustness_sweep) and 3 seeds per K to give mean ± std.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from wk2_robustness_sweep import run_one


def main():
    out = REPO / "runs" / "scm_largeK.json"
    Ks = [100, 120]
    seeds = [0, 1, 2]
    G = 200
    cells_per_condition = 100
    embedding_dim = 16
    residual_hidden = 64
    steps = 2000
    triples_per_step = 32
    lr = 1e-3  # Reduced from 5e-3; K=100/120 hits overflow with the higher lr
    alpha_truth = 0.15
    noise_scale = 0.5
    alpha_assoc = 0.5
    beta_synergy = 0.1

    results = []
    t0_total = time.time()
    for K in Ks:
        for seed in seeds:
            print(f"\n=== K={K} seed={seed} ===", flush=True)
            t0 = time.time()
            r = run_one(
                seed=seed, K=K, G=G,
                alpha_truth=alpha_truth, noise_scale=noise_scale,
                cells_per_condition=cells_per_condition,
                embedding_dim=embedding_dim, residual_hidden=residual_hidden,
                steps=steps, triples_per_step=triples_per_step, lr=lr,
                alpha_assoc=alpha_assoc, beta_synergy=beta_synergy,
            )
            r["wall_time_sec"] = time.time() - t0
            results.append(r)
            print(f"  result: delta_pearson_held={r.get('delta_pearson_held', float('nan')):.4f}  "
                  f"wall={r['wall_time_sec']:.1f}s")

    # Aggregate
    by_K = {}
    for K in Ks:
        rows = [r for r in results if r["K"] == K and not r.get("skipped", False)]
        deltas = [r["delta_pearson_held"] for r in rows if "delta_pearson_held" in r]
        by_K[K] = {
            "n_seeds": len(rows),
            "mean_delta": float(np.mean(deltas)) if deltas else None,
            "std_delta": float(np.std(deltas)) if deltas else None,
            "all_deltas": deltas,
        }

    summary = {
        "Ks": Ks, "n_seeds_per_K": len(seeds),
        "M_scaling": "K^1.2",
        "alpha_truth": alpha_truth, "noise_scale": noise_scale,
        "total_wall_time_sec": time.time() - t0_total,
        "by_K": by_K,
        "all_results": results,
    }
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Synthetic SCM at larger K — summary")
    print("=" * 60)
    for K in Ks:
        b = by_K[K]
        print(f"  K={K:>3}: n={b['n_seeds']}  mean Δ Pearson = {b['mean_delta']:+.4f} ± {b['std_delta']:.4f}")
    print(f"  output: {out}")


if __name__ == "__main__":
    sys.exit(main() or 0)
