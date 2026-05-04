"""SAMS-VAE-style baseline: same encoder/decoder as PerturbAlgebra but
forces the pair prediction to the additive composition (Bereket & Karaletsos
2023 NeurIPS impose additive structure as a prior).

Training: only reconstruction (no associativity penalty, no synergy contrastive,
no commutative monoid residual). Prediction:
    decoder(e_A + e_B)
exactly matches the additive baseline this repo already reports — but trained as
a separate model so the 'additive' competitor is at full capacity / convergence.

Outputs the same eval_metrics shape as scripts/train_norman.py for direct
side-by-side comparison.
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

from perturbalgebra.model.encoder import PerturbationEncoder
from train_norman import load_norman_pop_means, build_tensors


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def main(args):
    out_dir = REPO / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    singles, pairs, gene_names, _ = load_norman_pop_means(args.norman_h5ad)
    n_genes = len(gene_names)
    data = build_tensors(singles, pairs, n_genes, args.observed_frac, args.seed)
    K, G = data["K"], data["G"]
    print(f"K={K} G={G} obs_pairs={len(data['obs_pairs'])} held={len(data['held_pairs'])}",
          flush=True)

    device = args.device
    singles_means = torch.tensor(data["singles_means_np"], dtype=torch.float32, device=device)
    obs_pair_idx = torch.tensor(data["obs_pairs"], dtype=torch.long, device=device)
    obs_pair_means = torch.tensor(data["obs_means_np"], dtype=torch.float32, device=device)
    encoder = PerturbationEncoder(K, args.embedding_dim, G).to(device)

    optim = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=1e-4)

    t0 = time.time()
    for step in range(args.steps):
        # SAMS-VAE-style: only reconstruction (singles + additive pairs)
        e_singles = encoder.encode(torch.arange(K, device=device))
        pred_s = encoder.decode(e_singles)
        L_s = F.mse_loss(pred_s, singles_means)
        e_a = encoder.encode(obs_pair_idx[:, 0])
        e_b = encoder.encode(obs_pair_idx[:, 1])
        pred_p = encoder.decode(e_a + e_b)
        L_p = F.mse_loss(pred_p, obs_pair_means)
        loss = L_s + L_p
        optim.zero_grad(); loss.backward(); optim.step()
        if step % args.log_every == 0:
            print(f"  step {step:5d}: total={float(loss):.4f} (s={float(L_s):.4f} p={float(L_p):.4f})",
                  flush=True)
    train_time = time.time() - t0

    # Held-out eval
    held_pair_idx = torch.tensor(data["held_pairs"], dtype=torch.long, device=device)
    held_truth = data["held_means_np"]
    encoder.eval()
    with torch.no_grad():
        e_a = encoder.encode(held_pair_idx[:, 0])
        e_b = encoder.encode(held_pair_idx[:, 1])
        pred_held = encoder.decode(e_a + e_b).cpu().numpy()
    p_overall = float(pearsonr(pred_held.flatten(), held_truth.flatten())[0])
    p_per_pair = [float(pearsonr(pred_held[i], held_truth[i])[0])
                  for i in range(len(data["held_pairs"]))]
    metrics = {
        "method": "SAMS-VAE-style (same encoder, additive prior, no monoid)",
        "n_held_pairs": len(data["held_pairs"]),
        "pearson_overall": p_overall,
        "median_per_pair_pearson": float(np.median(p_per_pair)),
        "p25_per_pair_pearson": float(np.percentile(p_per_pair, 25)),
        "train_time_sec": train_time, "steps": args.steps, "seed": args.seed,
    }
    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\n" + "=" * 60)
    print(f"SAMS-VAE baseline run '{args.run_name}'")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--norman_h5ad", type=str,
                   default=str(REPO / "data" / "Norman_2019.h5ad"))
    p.add_argument("--run_name", type=str, default="norman_sams_vae")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--observed_frac", type=float, default=0.70)
    p.add_argument("--embedding_dim", type=int, default=32)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--log_every", type=int, default=500)
    args = p.parse_args()
    sys.exit(main(args))
