"""Wk-1 dangerous-assumption test 2: synthetic-SCM monoid recovery.

Question: under sparse mechanism shift on singles + a learned commutative monoid,
can PerturbAlgebra recover the ground-truth pairwise effect distribution?

If recovery fails on synthetic with known ground-truth, the H1 theorem is empty.

Setting:
- 100 genes, |A| = 30 single perturbations, sparse mechanism shift (10% of genes per single).
- Ground-truth algebra: saturating-additive, alpha = 0.15 (small interaction term).
- Train PerturbAlgebra on (singles + 30% of pairs); evaluate Pearson recovery on
  the 70% held-out pairs.
- Compare to additive baseline (decoder(e_A + e_B)).

Pass criterion (per pre-registration §6 Wk-3 stopping):
  PerturbAlgebra Pearson recovery on held-out pairs > additive baseline + 0.02.
  If not, the algebra has collapsed to additive and the synergy-contrastive loss
  must be debugged.
"""
from __future__ import annotations

import argparse
import json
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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def per_pair_population_means(pairs_data: dict) -> dict:
    """Convert (cells, genes) per pair to (genes,) population means."""
    return {ab: cells.mean(axis=0) for ab, cells in pairs_data.items()}


def predict_pair_means(
    encoder: PerturbationEncoder,
    monoid: CommutativeMonoid,
    pair_keys: list,
    device: str,
    use_monoid: bool,
) -> np.ndarray:
    encoder.eval(); monoid.eval()
    with torch.no_grad():
        idx = torch.tensor(pair_keys, dtype=torch.long, device=device)
        e_a = encoder.encode(idx[:, 0])
        e_b = encoder.encode(idx[:, 1])
        if use_monoid:
            combined = monoid(e_a, e_b)
        else:
            combined = e_a + e_b
        pred = encoder.decode(combined)
    return pred.cpu().numpy()


def main(args):
    set_seed(args.seed)

    print(f"Building synthetic SCM: {args.n_perturbations} perturbations × {args.n_genes} genes "
          f"× {args.cells_per_condition} cells/condition")
    scm = SyntheticPerturbSCM(
        n_genes=args.n_genes,
        n_perturbations=args.n_perturbations,
        cells_per_condition=args.cells_per_condition,
        sparsity=0.10,
        noise_scale=0.5,
        seed=args.seed,
    ).build()
    algebra = GroundTruthAlgebra(mode="saturating", alpha=0.15)

    print(f"Generating dataset (observed_pair_fraction={args.observed_frac})")
    ds = generate_synthetic_dataset(
        scm, algebra,
        observed_pair_fraction=args.observed_frac,
        seed=args.seed,
    )
    print(f"  observed: {len(ds['observed_pairs'])} pairs; held-out: {len(ds['held_out_truth'])} pairs")

    device = "cpu"
    K, G = ds["n_perturbations"], ds["n_genes"]

    # Population means for singles and observed pairs (input to training)
    singles_means_np = np.stack([ds["singles"][k].mean(axis=0) for k in range(K)], axis=0)
    obs_pair_keys = list(ds["observed_pairs"].keys())
    obs_pair_means_np = np.stack(
        [ds["observed_pairs"][ab].mean(axis=0) for ab in obs_pair_keys], axis=0
    )

    singles_means = torch.tensor(singles_means_np, dtype=torch.float32, device=device)
    pair_indices = torch.tensor(obs_pair_keys, dtype=torch.long, device=device)
    pair_means = torch.tensor(obs_pair_means_np, dtype=torch.float32, device=device)
    synergy_latent = nn.Parameter(torch.zeros(len(obs_pair_keys), device=device))

    encoder = PerturbationEncoder(K, args.embedding_dim, G).to(device)
    monoid = CommutativeMonoid(args.embedding_dim, residual_hidden=args.residual_hidden).to(device)

    optim = torch.optim.AdamW(
        list(encoder.parameters()) + list(monoid.parameters()) + [synergy_latent],
        lr=args.lr, weight_decay=1e-4,
    )

    print(f"Training {args.steps} steps (lr={args.lr}, alpha={args.alpha}, beta={args.beta})")
    t0 = time.time()
    losses = []
    for step in range(args.steps):
        # Sample a batch of associativity triples
        triple_idx = np.array([
            random.sample(range(K), 3) for _ in range(args.triples_per_step)
        ])
        triples = torch.tensor(triple_idx, dtype=torch.long, device=device)

        out = perturb_algebra_loss(
            encoder, monoid, singles_means, pair_indices, pair_means,
            synergy_latent, triples, alpha=args.alpha, beta=args.beta,
        )
        optim.zero_grad()
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(monoid.parameters()), 1.0
        )
        optim.step()
        losses.append(out["total"].item())

        if step % max(1, args.steps // 10) == 0:
            print(f"  step {step:4d}: total={out['total'].item():.4f} "
                  f"(recon_s={out['recon_singles']:.4f} recon_p={out['recon_pairs']:.4f} "
                  f"assoc={out['assoc']:.4f} synergy={out['synergy']:.4f})")

    train_time = time.time() - t0
    print(f"Training done in {train_time:.1f}s")

    # Recovery on held-out pairs
    held_out_keys = list(ds["held_out_truth"].keys())
    held_out_truth_np = np.stack([ds["held_out_truth"][ab] for ab in held_out_keys], axis=0)

    pred_monoid = predict_pair_means(encoder, monoid, held_out_keys, device, use_monoid=True)
    pred_additive = predict_pair_means(encoder, monoid, held_out_keys, device, use_monoid=False)

    # Per-gene-flattened Pearson on held-out
    def overall_pearson(pred, truth):
        return float(pearsonr(pred.flatten(), truth.flatten())[0])

    pearson_monoid = overall_pearson(pred_monoid, held_out_truth_np)
    pearson_additive = overall_pearson(pred_additive, held_out_truth_np)
    delta = pearson_monoid - pearson_additive

    # Per-pair Pearson (median across pairs)
    per_pair_pearsons_monoid = [
        float(pearsonr(pred_monoid[i], held_out_truth_np[i])[0])
        for i in range(len(held_out_keys))
    ]
    per_pair_pearsons_additive = [
        float(pearsonr(pred_additive[i], held_out_truth_np[i])[0])
        for i in range(len(held_out_keys))
    ]

    # Residual norm: did the algebra collapse?
    residual_strength = float(monoid.residual_strength.detach().abs())
    residual_norm = float((torch.tensor(pred_monoid) - torch.tensor(pred_additive)).norm())

    # Pre-registered pass criterion
    PASS_THRESHOLD = 0.02
    pre_reg_passed = delta > PASS_THRESHOLD

    result = {
        "config": vars(args),
        "n_observed_pairs": len(obs_pair_keys),
        "n_held_out_pairs": len(held_out_keys),
        "all_possible_pairs": len(ds["all_pairs"]),
        "pearson_monoid_overall": pearson_monoid,
        "pearson_additive_overall": pearson_additive,
        "delta_pearson": delta,
        "median_per_pair_pearson_monoid": float(np.median(per_pair_pearsons_monoid)),
        "median_per_pair_pearson_additive": float(np.median(per_pair_pearsons_additive)),
        "residual_strength": residual_strength,
        "residual_norm": residual_norm,
        "training_time_sec": train_time,
        "pre_reg_threshold": PASS_THRESHOLD,
        "pre_reg_passed": pre_reg_passed,
        "final_loss": losses[-1],
    }

    out_dir = REPO / "runs"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"test2_synthetic_monoid_recovery_seed{args.seed}.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("WK-1 TEST 2 RESULT — synthetic monoid recovery")
    print("=" * 60)
    print(f"  Pearson (monoid):    {pearson_monoid:.4f}")
    print(f"  Pearson (additive):  {pearson_additive:.4f}")
    print(f"  Δ Pearson:           {delta:+.4f}")
    print(f"  Pre-reg pass (Δ > {PASS_THRESHOLD}): {'YES' if pre_reg_passed else 'NO'}")
    print(f"  Residual strength:   {residual_strength:.4f}")
    print(f"  Result file: {out_file}")
    print("=" * 60)
    return 0 if pre_reg_passed else 1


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
    p.add_argument("--beta", type=float, default=0.1)
    args = p.parse_args()
    sys.exit(main(args))
