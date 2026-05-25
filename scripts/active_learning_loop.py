"""Active-learning loop: does the disagreement signal actually accelerate learning?

The paper claims "disagreement-based ranker recalls 0.55–0.67 of true synergistic
pairs at k=20." That's a static rank-order claim. The OPERATIONAL test is:
if you USE the disagreement signal to acquire which pair to measure next,
does the model improve FASTER than random acquisition?

Protocol:
  1. Reserve 39 held-out pairs (final test set; never seen during training).
  2. Initialize observed set = 30 random pairs from the remaining 92 train pairs.
  3. Acquisition pool = the 62 remaining train pairs.
  4. Repeat for R rounds:
       a. Train on observed set.
       b. Evaluate on the 39 held-out test pairs (held-out Pearson).
       c. Score acquisition-pool pairs by either:
          - random (baseline)
          - disagreement (||monoid − additive_encoder||₂ per pair)
       d. Acquire top-K acquisition pool pairs by chosen score.
       e. Move them from acquisition pool to observed set.
  5. Compare held-out Pearson across rounds, random vs disagreement.

If the disagreement signal works, the disagreement curve climbs faster than
random. If they're the same, the signal has no operational value — even
though it has rank-order correlation with synergy (paper §6).

Cost: ~5 rounds × 4 seeds × 2 strategies = 40 train cycles, ~2 min each = ~80 min.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from perturbalgebra.loss.algebra import perturb_algebra_loss
from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid
from train_norman import load_norman_pop_means


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def train_one(K, G, singles_means_np, observed_pair_keys, observed_pair_means_np,
              seed, steps=1500, embedding_dim=32, residual_hidden=128,
              triples_per_step=32, lr=5e-3, alpha_assoc=0.5, beta_synergy=0.1):
    set_seed(seed)
    device = "cpu"
    singles_means = torch.tensor(singles_means_np, dtype=torch.float32, device=device)
    obs_pair_indices = torch.tensor(observed_pair_keys, dtype=torch.long, device=device)
    obs_pair_means = torch.tensor(observed_pair_means_np, dtype=torch.float32, device=device)
    synergy_latent = nn.Parameter(torch.zeros(len(observed_pair_keys), device=device))

    encoder = PerturbationEncoder(K, embedding_dim, G).to(device)
    monoid = CommutativeMonoid(embedding_dim, residual_hidden=residual_hidden).to(device)
    optim = torch.optim.AdamW(
        list(encoder.parameters()) + list(monoid.parameters()) + [synergy_latent],
        lr=lr, weight_decay=1e-4,
    )

    for step in range(steps):
        triple_idx = np.array([random.sample(range(K), 3) for _ in range(triples_per_step)])
        triples = torch.tensor(triple_idx, dtype=torch.long, device=device)
        out = perturb_algebra_loss(
            encoder, monoid, singles_means, obs_pair_indices, obs_pair_means,
            synergy_latent, triples,
            alpha=alpha_assoc, beta=beta_synergy,
        )
        optim.zero_grad()
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(monoid.parameters()), 1.0,
        )
        optim.step()
    return encoder, monoid


def evaluate(encoder, monoid, pair_indices_np, pair_means_np, return_residuals=False):
    if len(pair_indices_np) == 0:
        return {}
    held_t = torch.tensor(pair_indices_np, dtype=torch.long)
    with torch.no_grad():
        e_a = encoder.encode(held_t[:, 0])
        e_b = encoder.encode(held_t[:, 1])
        pred_monoid = encoder.decode(monoid(e_a, e_b)).numpy()
        pred_additive = encoder.decode(e_a + e_b).numpy()
    p_monoid = float(pearsonr(pred_monoid.flatten(), pair_means_np.flatten())[0])
    p_add = float(pearsonr(pred_additive.flatten(), pair_means_np.flatten())[0])
    out = {"pearson_monoid": p_monoid, "pearson_additive": p_add, "delta": p_monoid - p_add}
    if return_residuals:
        # Per-pair L2 residual norm in gene space; primary signal for per-pair e-process.
        res_monoid = np.linalg.norm(pred_monoid - pair_means_np, axis=-1)
        res_additive = np.linalg.norm(pred_additive - pair_means_np, axis=-1)
        out["per_pair_residual_monoid"] = res_monoid.astype(np.float32).tolist()
        out["per_pair_residual_additive"] = res_additive.astype(np.float32).tolist()
    return out


def score_acquisition_pool(encoder, monoid, pool_pair_indices, strategy):
    """Return scores; we acquire the highest-scoring pairs."""
    held_t = torch.tensor(pool_pair_indices, dtype=torch.long)
    with torch.no_grad():
        e_a = encoder.encode(held_t[:, 0])
        e_b = encoder.encode(held_t[:, 1])
        pred_monoid = encoder.decode(monoid(e_a, e_b)).numpy()
        pred_additive = encoder.decode(e_a + e_b).numpy()
    disagreement = np.linalg.norm(pred_monoid - pred_additive, axis=-1)
    if strategy == "random":
        return np.random.rand(len(pool_pair_indices))
    elif strategy == "disagreement":
        return disagreement
    raise ValueError(strategy)


def load_cohort(args):
    """Return (singles, pairs, gene_names) for the requested cohort."""
    if args.cohort == "norman":
        print("Loading Norman ...", flush=True)
        s, p, g, _ = load_norman_pop_means(str(args.h5ad))
        return s, p, g
    if args.cohort == "replogle":
        print("Loading Replogle 2020 (pop-mean h5ad) ...", flush=True)
        import anndata as ad
        adata = ad.read_h5ad(str(args.h5ad))
        s, p = {}, {}
        for i, row in adata.obs.iterrows():
            nperts = int(row["nperts"])
            vec = np.asarray(adata.X[adata.obs.index.get_loc(i)]).flatten().astype(np.float32)
            if nperts == 1:
                s[str(row.get("gene_A", row["perturbation"]))] = vec
            elif nperts == 2:
                a = str(row["gene_A"]) if "gene_A" in row.index else row["perturbation"].split("+")[0]
                b = str(row["gene_B"]) if "gene_B" in row.index else row["perturbation"].split("+")[1]
                p[tuple(sorted([a, b]))] = vec
        return s, p, list(adata.var_names)
    raise ValueError(f"unknown cohort {args.cohort}")


def main(args):
    singles_named, pairs_named, gene_names = load_cohort(args)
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

    out_dir = REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    t0_total = time.time()

    for seed in args.seeds:
        # Fixed test split per seed
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total)
        test_idx = perm[:args.n_test]
        non_test = perm[args.n_test:]
        init_pool = non_test[:args.n_init]
        acquisition_pool = list(non_test[args.n_init:])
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
                encoder, monoid = train_one(
                    K, G, singles_means_np,
                    obs_pair_indices_np, obs_pair_means_np, seed,
                    steps=args.steps,
                )
                train_t = time.time() - t_train

                # Evaluate on test (cache per-pair residuals for tight e-process)
                m = evaluate(
                    encoder, monoid, test_pair_indices, test_pair_means,
                    return_residuals=args.cache_residuals,
                )
                m["round"] = round_i
                m["n_observed"] = len(observed)
                m["train_time_sec"] = train_t
                history.append(m)
                print(f"  round {round_i}: |obs|={len(observed)}  "
                      f"test pearson_monoid={m['pearson_monoid']:.4f}  "
                      f"pearson_additive={m['pearson_additive']:.4f}  "
                      f"delta={m['delta']:+.4f}  train={train_t:.1f}s",
                      flush=True)

                if round_i < args.rounds - 1 and len(pool) > 0:
                    pool_pair_indices = np.asarray([all_pair_indices[i] for i in pool])
                    # For random strategy, use a different rng per seed-round to vary
                    if strategy == "random":
                        sub_rng = np.random.default_rng(seed * 1000 + round_i)
                        scores = sub_rng.random(len(pool))
                    else:
                        scores = score_acquisition_pool(encoder, monoid, pool_pair_indices, strategy)
                    top_k_pool_idx = np.argsort(-scores)[:args.acquire_per_round]
                    acquired = [pool[i] for i in top_k_pool_idx]
                    observed = list(observed) + acquired
                    pool = [p for i, p in enumerate(pool) if i not in set(top_k_pool_idx.tolist())]

            all_results.append({
                "seed": seed,
                "strategy": strategy,
                "n_init": args.n_init,
                "n_test": args.n_test,
                "rounds": args.rounds,
                "acquire_per_round": args.acquire_per_round,
                "history": history,
            })

    # Aggregate across seeds within each strategy
    summary = {}
    for strategy in args.strategies:
        rows = [r for r in all_results if r["strategy"] == strategy]
        per_round = {}
        for round_i in range(args.rounds):
            ms = [r["history"][round_i] for r in rows if round_i < len(r["history"])]
            if not ms:
                continue
            per_round[round_i] = {
                "n_observed": ms[0]["n_observed"],
                "mean_pearson_monoid": float(np.mean([m["pearson_monoid"] for m in ms])),
                "std_pearson_monoid": float(np.std([m["pearson_monoid"] for m in ms])),
                "mean_pearson_additive": float(np.mean([m["pearson_additive"] for m in ms])),
                "mean_delta": float(np.mean([m["delta"] for m in ms])),
                "std_delta": float(np.std([m["delta"] for m in ms])),
                "n_seeds": len(ms),
            }
        summary[strategy] = per_round

    output = {
        "args": vars(args),
        "all_results": all_results,
        "summary": summary,
        "total_wall_time_sec": time.time() - t0_total,
    }
    with open(out_dir / args.out_name, "w") as f:
        json.dump(output, f, indent=2)

    print("\n" + "=" * 80)
    print("Active-learning loop summary")
    print("=" * 80)
    for round_i in range(args.rounds):
        any_strat = list(summary.keys())[0]
        n_obs = summary[any_strat].get(round_i, {}).get("n_observed", "?")
        print(f"\nRound {round_i} (|obs| = {n_obs})")
        for strategy in args.strategies:
            block = summary[strategy].get(round_i)
            if block is None:
                continue
            print(f"  {strategy:15s}: pearson_monoid = {block['mean_pearson_monoid']:.4f} "
                  f"± {block['std_pearson_monoid']:.4f}  Δ = {block['mean_delta']:+.4f} ± {block['std_delta']:.4f}")

    print(f"\nWrote {out_dir / args.out_name}")
    print(f"Total wall time: {(time.time() - t0_total) / 60:.1f} min")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", type=str, choices=["norman", "replogle"], default="norman")
    p.add_argument("--h5ad", type=str, default=str(REPO / "data" / "Norman_2019.h5ad"))
    # Back-compat: --norman_h5ad still accepted; aliased to --h5ad.
    p.add_argument("--norman_h5ad", type=str, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 42])
    p.add_argument("--strategies", type=str, nargs="+", default=["random", "disagreement"])
    p.add_argument("--n_init", type=int, default=30)
    p.add_argument("--n_test", type=int, default=39)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--acquire_per_round", type=int, default=10)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--cache_residuals", action="store_true",
                   help="Save per-pair test residuals in history for tight e-process re-analysis.")
    p.add_argument("--out_name", type=str, default="active_learning_loop.json")
    p.add_argument("--out_dir", type=str, default="runs/active_learning_loop")
    args = p.parse_args()
    if args.norman_h5ad is not None:
        args.h5ad = args.norman_h5ad
    sys.exit(main(args) or 0)
