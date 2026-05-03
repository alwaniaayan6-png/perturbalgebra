"""Wk-1 dangerous-assumption test 3: does the algebra collapse to additive
when the synergy-contrastive loss is removed (associativity penalty alone)?

If yes (residual norm < 5% above additive variance), then the synergy-contrastive
loss is doing all the heavy lifting — quantifies how much novelty actually depends
on it. If no, the algebra survives associativity-only training.

Setting:
- Same synthetic SCM as Test 2 (saturating-additive ground truth, alpha=0.15).
- Train PerturbAlgebra with beta=0.0 (no synergy contrastive), alpha=0.5
  (associativity penalty active).
- Compare residual norm distribution against the additive variance under noise.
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
from scipy.stats import pearsonr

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


def set_seed(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def predict_pair(encoder, monoid, pair_keys, device, use_monoid):
    encoder.eval(); monoid.eval()
    with torch.no_grad():
        idx = torch.tensor(pair_keys, dtype=torch.long, device=device)
        e_a = encoder.encode(idx[:, 0])
        e_b = encoder.encode(idx[:, 1])
        combined = monoid(e_a, e_b) if use_monoid else (e_a + e_b)
        return encoder.decode(combined).cpu().numpy()


def main(args):
    set_seed(args.seed)
    scm = SyntheticPerturbSCM(
        n_genes=args.n_genes, n_perturbations=args.n_perturbations,
        cells_per_condition=args.cells_per_condition,
        sparsity=0.10, noise_scale=0.5, seed=args.seed,
    ).build()
    algebra = GroundTruthAlgebra(mode="saturating", alpha=0.15)
    ds = generate_synthetic_dataset(
        scm, algebra, observed_pair_fraction=args.observed_frac, seed=args.seed,
    )

    device = "cpu"
    K, G = ds["n_perturbations"], ds["n_genes"]
    singles_means_np = np.stack([ds["singles"][k].mean(axis=0) for k in range(K)], axis=0)
    obs_pair_keys = list(ds["observed_pairs"].keys())
    obs_pair_means_np = np.stack(
        [ds["observed_pairs"][ab].mean(axis=0) for ab in obs_pair_keys], axis=0,
    )
    singles_means = torch.tensor(singles_means_np, dtype=torch.float32)
    pair_indices = torch.tensor(obs_pair_keys, dtype=torch.long)
    pair_means = torch.tensor(obs_pair_means_np, dtype=torch.float32)
    synergy_latent = nn.Parameter(torch.zeros(len(obs_pair_keys)))

    encoder = PerturbationEncoder(K, args.embedding_dim, G).to(device)
    monoid = CommutativeMonoid(args.embedding_dim, residual_hidden=args.residual_hidden).to(device)
    optim = torch.optim.AdamW(
        list(encoder.parameters()) + list(monoid.parameters()) + [synergy_latent],
        lr=args.lr, weight_decay=1e-4,
    )

    # Critical: beta = 0 (no synergy-contrastive)
    print(f"Training with synergy-contrastive disabled (beta=0); "
          f"associativity penalty alpha={args.alpha} active")
    losses = []
    t0 = time.time()
    for step in range(args.steps):
        triples = torch.tensor(
            np.array([random.sample(range(K), 3) for _ in range(args.triples_per_step)]),
            dtype=torch.long,
        )
        out = perturb_algebra_loss(
            encoder, monoid, singles_means, pair_indices, pair_means,
            synergy_latent, triples, alpha=args.alpha, beta=0.0,
        )
        optim.zero_grad()
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(monoid.parameters()), 1.0
        )
        optim.step()
        losses.append(out["total"].item())
        if step % max(1, args.steps // 8) == 0:
            print(f"  step {step:4d}: total={out['total'].item():.4f} "
                  f"(recon_s={out['recon_singles']:.4f} recon_p={out['recon_pairs']:.4f} "
                  f"assoc={out['assoc']:.4f})")
    print(f"Done in {time.time()-t0:.1f}s")

    # Held-out evaluation
    held_out_keys = list(ds["held_out_truth"].keys())
    held_out_truth_np = np.stack([ds["held_out_truth"][ab] for ab in held_out_keys], axis=0)
    pred_monoid = predict_pair(encoder, monoid, held_out_keys, device, True)
    pred_additive = predict_pair(encoder, monoid, held_out_keys, device, False)

    # Residual: pred_monoid - pred_additive (per pair)
    residual = pred_monoid - pred_additive  # (n_pairs, n_genes)
    residual_per_pair_norm = np.linalg.norm(residual, axis=-1)  # (n_pairs,)
    additive_pred_norm = np.linalg.norm(pred_additive, axis=-1)
    relative_residual = residual_per_pair_norm / np.maximum(additive_pred_norm, 1e-6)

    # Pre-reg test: does the algebra collapse?
    # We compare relative residual norm to the additive variance under observation noise.
    # The synthetic SCM has noise_scale=0.5 per gene; with G genes, additive variance is ~0.5 * sqrt(G).
    additive_variance = 0.5 * np.sqrt(args.n_genes)
    # Fraction of pairs whose residual exceeds 5% of additive variance
    threshold = 0.05 * additive_variance
    fraction_above = float((residual_per_pair_norm > threshold).mean())
    median_residual_norm = float(np.median(residual_per_pair_norm))
    median_relative = float(np.median(relative_residual))
    residual_strength = float(monoid.residual_strength.detach().abs())

    # Recovery vs ground truth
    pearson_monoid = float(pearsonr(pred_monoid.flatten(), held_out_truth_np.flatten())[0])
    pearson_additive = float(pearsonr(pred_additive.flatten(), held_out_truth_np.flatten())[0])

    # PASS criterion (per proposal §3.2 footnote, §11.2 Wk-3 stopping):
    # If <5% of pairs have residual > threshold, algebra has collapsed.
    PASS = fraction_above >= 0.05  # i.e., the algebra has NOT collapsed
    result = {
        "config": vars(args),
        "n_observed_pairs": len(obs_pair_keys),
        "n_held_out_pairs": len(held_out_keys),
        "median_residual_per_pair_norm": median_residual_norm,
        "median_relative_residual": median_relative,
        "fraction_pairs_residual_above_5pct_additive_var": fraction_above,
        "additive_variance_estimate": float(additive_variance),
        "threshold": float(threshold),
        "residual_strength": residual_strength,
        "pearson_monoid_overall": pearson_monoid,
        "pearson_additive_overall": pearson_additive,
        "delta_pearson": pearson_monoid - pearson_additive,
        "pre_reg_passed": bool(PASS),
        "interpretation": (
            "Algebra survived associativity-only training." if PASS else
            "Algebra COLLAPSED to additive under associativity-only training; "
            "synergy-contrastive loss is doing the heavy lifting (which is OK if "
            "it learns interpretable synergy latents, but must be debugged)."
        ),
    }

    out_dir = REPO / "runs"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"test3_algebra_collapse_seed{args.seed}.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("WK-1 TEST 3 RESULT — algebra collapse to additive")
    print("=" * 60)
    print(f"  Median residual norm:               {median_residual_norm:.4f}")
    print(f"  Median relative residual:           {median_relative:.4f}")
    print(f"  Fraction >5% additive variance:     {fraction_above:.3f}")
    print(f"  Additive variance estimate:         {additive_variance:.4f}")
    print(f"  Pearson (monoid):                   {pearson_monoid:.4f}")
    print(f"  Pearson (additive):                 {pearson_additive:.4f}")
    print(f"  Δ Pearson:                          {pearson_monoid - pearson_additive:+.4f}")
    print(f"  Residual strength param:            {residual_strength:.4f}")
    print(f"  Algebra survived associativity-only? {'YES' if PASS else 'NO'}")
    print(f"  Result file: {out_file}")
    print("=" * 60)
    return 0 if PASS else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_genes", type=int, default=100)
    p.add_argument("--n_perturbations", type=int, default=30)
    p.add_argument("--cells_per_condition", type=int, default=500)
    p.add_argument("--observed_frac", type=float, default=0.30)
    p.add_argument("--embedding_dim", type=int, default=16)
    p.add_argument("--residual_hidden", type=int, default=64)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--triples_per_step", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--alpha", type=float, default=0.5)
    args = p.parse_args()
    sys.exit(main(args))
