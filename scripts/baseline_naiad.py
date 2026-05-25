#!/usr/bin/env python
"""Head-to-head: NAIAD baseline vs CAL-Perturb on Norman 2019 AL loop.

Runs NAIAD's training + acquisition strategy under the same n_init / rounds /
acquire_per_round / n_test / seeds protocol as scripts/active_learning_loop.py.
Caches per-pair residuals for tight e-process re-analysis.

Output: runs/baseline_naiad/baseline_naiad.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from perturbalgebra.baselines.naiad import (
    NAIADEnsemble,
    naiad_acquisition_scores,
    train_naiad,
)
from train_norman import load_norman_pop_means


def evaluate_ensemble(ensemble: NAIADEnsemble, test_pair_indices, test_pair_means, singles_means_np):
    pool = torch.tensor(test_pair_indices, dtype=torch.long)
    singles = torch.tensor(singles_means_np, dtype=torch.float32)
    info = ensemble.predict_all(pool, singles)
    pred = info["mean"].numpy()
    p = float(pearsonr(pred.flatten(), test_pair_means.flatten())[0])
    residuals = np.linalg.norm(pred - test_pair_means, axis=-1)
    return {
        "pearson_naiad": p,
        "per_pair_residual_naiad": residuals.astype(np.float32).tolist(),
    }


def main(args):
    print("Loading Norman ...", flush=True)
    singles_named, pairs_named, gene_names, _ = load_norman_pop_means(str(args.norman_h5ad))
    G = len(gene_names)
    singles_sorted = sorted(singles_named.keys())
    name_to_idx = {n: i for i, n in enumerate(singles_sorted)}
    K = len(singles_sorted)
    singles_means_np = np.stack([singles_named[n] for n in singles_sorted], axis=0)

    all_pairs_named = sorted(pairs_named.keys())
    all_pair_indices = [(name_to_idx[a], name_to_idx[b]) for (a, b) in all_pairs_named]
    all_pair_means = np.stack([pairs_named[k] for k in all_pairs_named], axis=0).astype(np.float32)
    n_total = len(all_pair_indices)
    print(f"K={K} singles, n_pairs={n_total}, G={G}", flush=True)

    out_dir = ROOT / "runs" / "baseline_naiad"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    t0_total = time.time()

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total)
        test_idx = perm[: args.n_test]
        non_test = perm[args.n_test :]
        init_pool = non_test[: args.n_init]
        acquisition_pool = list(non_test[args.n_init :])
        test_pair_indices = np.asarray([all_pair_indices[i] for i in test_idx])
        test_pair_means = all_pair_means[test_idx]

        for strategy in args.strategies:
            print(f"\n=== seed={seed} strategy={strategy} ===", flush=True)
            observed = list(init_pool)
            pool = list(acquisition_pool)
            history = []
            for round_i in range(args.rounds):
                obs_pair_indices_np = np.asarray([all_pair_indices[i] for i in observed])
                obs_pair_means_np = all_pair_means[observed]

                t_train = time.time()
                ensemble = train_naiad(
                    n_perts=K, gene_dim=G,
                    singles_means_np=singles_means_np,
                    observed_pair_indices=obs_pair_indices_np,
                    observed_pair_means_np=obs_pair_means_np,
                    seed=seed, steps=args.steps,
                    embedding_dim=args.embedding_dim,
                    ensemble_k=args.ensemble_k,
                )
                train_t = time.time() - t_train

                m = evaluate_ensemble(ensemble, test_pair_indices, test_pair_means, singles_means_np)
                m["round"] = round_i
                m["n_observed"] = len(observed)
                m["train_time_sec"] = train_t
                history.append(m)
                print(f"  round {round_i}: |obs|={len(observed)}  "
                      f"pearson_naiad={m['pearson_naiad']:.4f}  train={train_t:.1f}s", flush=True)

                if round_i < args.rounds - 1 and len(pool) > 0:
                    pool_pair_indices = np.asarray([all_pair_indices[i] for i in pool])
                    if strategy == "random":
                        sub_rng = np.random.default_rng(seed * 1000 + round_i)
                        scores = sub_rng.random(len(pool))
                    else:
                        scores = naiad_acquisition_scores(
                            ensemble, pool_pair_indices, singles_means_np,
                            strategy=strategy, kappa=args.kappa,
                        )
                    top_k_pool_idx = np.argsort(-scores)[: args.acquire_per_round]
                    acquired = [pool[i] for i in top_k_pool_idx]
                    observed = list(observed) + acquired
                    pool = [p for i, p in enumerate(pool) if i not in set(top_k_pool_idx.tolist())]

            all_results.append({
                "seed": seed,
                "strategy": strategy,
                "history": history,
            })

    output = {
        "args": vars(args),
        "all_results": all_results,
        "total_wall_time_sec": time.time() - t0_total,
    }
    with open(out_dir / "baseline_naiad.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nWrote {out_dir / 'baseline_naiad.json'}")
    print(f"Total wall time: {(time.time() - t0_total) / 60:.1f} min")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--norman_h5ad", type=str, default=str(ROOT / "data" / "Norman_2019.h5ad"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 42])
    p.add_argument("--strategies", type=str, nargs="+",
                   default=["random", "ucb", "mpe", "residual", "uncertainty"])
    p.add_argument("--n_init", type=int, default=30)
    p.add_argument("--n_test", type=int, default=39)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--acquire_per_round", type=int, default=10)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--embedding_dim", type=int, default=64)
    p.add_argument("--ensemble_k", type=int, default=5)
    p.add_argument("--kappa", type=float, default=1.0)
    args = p.parse_args()
    sys.exit(main(args) or 0)
