"""Wk-2 robustness sweep: vary K, alpha, and noise to harden the empirical
case for the combinatorial-identifiability theorem.

The Wk-2 recovery curve at K=30 PASSES at M = K^{1.0}. This sweep checks that
the recovery edge does not collapse when (i) K grows, (ii) the ground-truth
interaction strength changes, or (iii) observation noise grows.

For each (K, alpha, noise) triple, run the same training procedure as
test2_synthetic_monoid_recovery.py at observed_frac corresponding to M = K^{1.2}
(the empirical PASS regime from wk2_recovery_curve.py) and report mean
delta-Pearson over 3 seeds.

If the recovery edge holds across this 4D sweep, the empirical foundation for
the theorem is robust beyond the toy K=30 setting.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr

import sys
REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))

from perturbalgebra.data.synthetic import (
    GroundTruthAlgebra,
    SyntheticPerturbSCM,
    generate_synthetic_dataset,
)
from perturbalgebra.loss.algebra import perturb_algebra_loss
from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def run_one(seed: int, K: int, G: int, alpha_truth: float, noise_scale: float,
            cells_per_condition: int, embedding_dim: int, residual_hidden: int,
            steps: int, triples_per_step: int, lr: float,
            alpha_assoc: float, beta_synergy: float) -> dict:
    set_seed(seed)
    scm = SyntheticPerturbSCM(
        n_genes=G, n_perturbations=K,
        cells_per_condition=cells_per_condition,
        sparsity=0.10, noise_scale=noise_scale, seed=seed,
    ).build()
    algebra = GroundTruthAlgebra(mode="saturating", alpha=alpha_truth)

    # Target M = K^{1.2}: keep recovery in the regime where the wk2 curve passed at K=30
    total_pairs = K * (K - 1) // 2
    m_target = int(round(K ** 1.2))
    observed_frac = min(0.95, max(2 / total_pairs, m_target / total_pairs))

    ds = generate_synthetic_dataset(
        scm, algebra, observed_pair_fraction=observed_frac, seed=seed,
    )
    n_obs = len(ds["observed_pairs"])
    n_held = len(ds["held_out_truth"])
    if n_obs == 0 or n_held == 0:
        return {"seed": seed, "K": K, "alpha_truth": alpha_truth,
                "noise_scale": noise_scale, "skipped": True,
                "reason": "empty observed or held-out set"}

    device = "cpu"
    singles_means_np = np.stack(
        [ds["singles"][k].mean(axis=0) for k in range(K)], axis=0)
    obs_pair_keys = list(ds["observed_pairs"].keys())
    obs_pair_means_np = np.stack(
        [ds["observed_pairs"][ab].mean(axis=0) for ab in obs_pair_keys], axis=0)
    singles_means = torch.tensor(singles_means_np, dtype=torch.float32, device=device)
    pair_indices = torch.tensor(obs_pair_keys, dtype=torch.long, device=device)
    pair_means = torch.tensor(obs_pair_means_np, dtype=torch.float32, device=device)
    synergy_latent = nn.Parameter(torch.zeros(len(obs_pair_keys), device=device))

    encoder = PerturbationEncoder(K, embedding_dim, G).to(device)
    monoid = CommutativeMonoid(embedding_dim, residual_hidden=residual_hidden).to(device)
    optim = torch.optim.AdamW(
        list(encoder.parameters()) + list(monoid.parameters()) + [synergy_latent],
        lr=lr, weight_decay=1e-4,
    )

    t0 = time.time()
    for _ in range(steps):
        triple_idx = np.array([random.sample(range(K), 3) for _ in range(triples_per_step)])
        triples = torch.tensor(triple_idx, dtype=torch.long, device=device)
        out = perturb_algebra_loss(
            encoder, monoid, singles_means, pair_indices, pair_means,
            synergy_latent, triples, alpha=alpha_assoc, beta=beta_synergy,
        )
        optim.zero_grad()
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(monoid.parameters()), 1.0)
        optim.step()
    train_time = time.time() - t0

    held_out_keys = list(ds["held_out_truth"].keys())
    held_out_truth_np = np.stack([ds["held_out_truth"][ab] for ab in held_out_keys], axis=0)
    encoder.eval(); monoid.eval()
    with torch.no_grad():
        idx = torch.tensor(held_out_keys, dtype=torch.long, device=device)
        e_a = encoder.encode(idx[:, 0]); e_b = encoder.encode(idx[:, 1])
        pred_monoid = encoder.decode(monoid(e_a, e_b)).cpu().numpy()
        pred_additive = encoder.decode(e_a + e_b).cpu().numpy()
    p_monoid = float(pearsonr(pred_monoid.flatten(), held_out_truth_np.flatten())[0])
    p_additive = float(pearsonr(pred_additive.flatten(), held_out_truth_np.flatten())[0])

    return {
        "seed": seed, "K": K, "alpha_truth": alpha_truth, "noise_scale": noise_scale,
        "n_observed_pairs": n_obs, "n_held_out_pairs": n_held,
        "observed_frac": observed_frac, "m_target_K_1_2": m_target,
        "pearson_monoid": p_monoid, "pearson_additive": p_additive,
        "delta_pearson": p_monoid - p_additive,
        "residual_strength": float(monoid.residual_strength.detach().abs()),
        "training_time_sec": train_time, "skipped": False,
    }


def main(args):
    Ks = args.Ks
    alphas = args.alphas
    noises = args.noises
    seeds = args.seeds

    # Default: K-scaling slice (alpha=0.15, noise=0.5)
    # Then alpha slice (K=30, noise=0.5)
    # Then noise slice (K=30, alpha=0.15)
    base_alpha = 0.15
    base_noise = 0.5
    base_K = 30

    configs = []
    for K in Ks:
        configs.append({"K": K, "alpha": base_alpha, "noise": base_noise, "slice": "K"})
    for a in alphas:
        if a == base_alpha and base_K in Ks:
            continue  # avoid double-counting the base point
        configs.append({"K": base_K, "alpha": a, "noise": base_noise, "slice": "alpha"})
    for nz in noises:
        if nz == base_noise:
            continue
        configs.append({"K": base_K, "alpha": base_alpha, "noise": nz, "slice": "noise"})

    print(f"{len(configs)} (K, alpha, noise) configs * {len(seeds)} seeds = "
          f"{len(configs) * len(seeds)} runs")
    print()

    results = []
    for cfg in configs:
        for seed in seeds:
            print(f"[slice={cfg['slice']}, K={cfg['K']}, alpha={cfg['alpha']}, "
                  f"noise={cfg['noise']}, seed={seed}] training ...")
            r = run_one(
                seed=seed, K=cfg["K"], G=args.n_genes,
                alpha_truth=cfg["alpha"], noise_scale=cfg["noise"],
                cells_per_condition=args.cells_per_condition,
                embedding_dim=args.embedding_dim,
                residual_hidden=args.residual_hidden,
                steps=args.steps, triples_per_step=args.triples_per_step,
                lr=args.lr, alpha_assoc=args.alpha_assoc,
                beta_synergy=args.beta_synergy,
            )
            r["slice"] = cfg["slice"]
            results.append(r)
            if r.get("skipped"):
                print(f"  SKIPPED: {r['reason']}")
            else:
                print(f"  monoid={r['pearson_monoid']:.4f}  "
                      f"additive={r['pearson_additive']:.4f}  "
                      f"delta={r['delta_pearson']:+.4f}  "
                      f"residual={r['residual_strength']:.4f}  "
                      f"({r['training_time_sec']:.1f}s)")

    # Aggregate per (slice, K, alpha, noise)
    from collections import defaultdict
    agg = defaultdict(list)
    for r in results:
        if not r.get("skipped"):
            agg[(r["slice"], r["K"], r["alpha_truth"], r["noise_scale"])].append(r)
    summary = []
    for (slice_, K, a, nz), rs in agg.items():
        deltas = [r["delta_pearson"] for r in rs]
        summary.append({
            "slice": slice_, "K": K, "alpha_truth": a, "noise_scale": nz,
            "n_seeds": len(rs),
            "mean_delta_pearson": float(np.mean(deltas)),
            "std_delta_pearson": float(np.std(deltas)),
            "mean_pearson_monoid": float(np.mean([r["pearson_monoid"] for r in rs])),
            "mean_pearson_additive": float(np.mean([r["pearson_additive"] for r in rs])),
            "n_observed_pairs_typical": rs[0]["n_observed_pairs"],
        })

    # Sort by slice then by varying axis
    def sort_key(s):
        if s["slice"] == "K": return (0, s["K"])
        if s["slice"] == "alpha": return (1, s["alpha_truth"])
        return (2, s["noise_scale"])
    summary.sort(key=sort_key)

    out_dir = REPO / "runs"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "wk2_robustness_sweep.json"
    with open(out_file, "w") as f:
        json.dump({"config": vars(args), "summary": summary, "raw_results": results},
                  f, indent=2, default=str)

    print()
    print("=" * 92)
    print("WK-2 ROBUSTNESS SWEEP SUMMARY (target M = K^{1.2}, 3 seeds per cell)")
    print("=" * 92)
    print(f"{'slice':>8s}  {'K':>4s}  {'alpha':>6s}  {'noise':>6s}  {'M':>4s}  "
          f"{'monoid':>8s}  {'additive':>8s}  {'delta':>8s}  {'std':>7s}")
    for s in summary:
        marker = "  <- base" if (s["K"] == 30 and s["alpha_truth"] == 0.15
                                  and s["noise_scale"] == 0.5) else ""
        print(f"{s['slice']:>8s}  {s['K']:>4d}  {s['alpha_truth']:>6.3f}  "
              f"{s['noise_scale']:>6.2f}  {s['n_observed_pairs_typical']:>4d}  "
              f"{s['mean_pearson_monoid']:>8.4f}  {s['mean_pearson_additive']:>8.4f}  "
              f"{s['mean_delta_pearson']:>+8.4f}  {s['std_delta_pearson']:>7.4f}{marker}")
    fail_cells = [s for s in summary if s["mean_delta_pearson"] <= 0.02]
    print()
    if fail_cells:
        print(f"FAILURES (mean delta <= 0.02): {len(fail_cells)} cells")
        for s in fail_cells:
            print(f"  {s['slice']} K={s['K']} alpha={s['alpha_truth']} noise={s['noise_scale']}: "
                  f"delta={s['mean_delta_pearson']:+.4f}")
    else:
        print("NO FAILURES: recovery edge holds across all (K, alpha, noise) cells.")
    print(f"Result file: {out_file}")
    print("=" * 92)
    return 0 if not fail_cells else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--Ks", type=int, nargs="+", default=[15, 30, 60])
    p.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.15, 0.30, 0.60])
    p.add_argument("--noises", type=float, nargs="+", default=[0.25, 0.50, 1.00, 2.00])
    p.add_argument("--n_genes", type=int, default=100)
    p.add_argument("--cells_per_condition", type=int, default=500)
    p.add_argument("--embedding_dim", type=int, default=16)
    p.add_argument("--residual_hidden", type=int, default=64)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--triples_per_step", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--alpha_assoc", type=float, default=0.5)
    p.add_argument("--beta_synergy", type=float, default=0.1)
    args = p.parse_args()
    sys.exit(main(args))
