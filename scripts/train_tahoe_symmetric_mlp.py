"""Ablation: Tahoe with a symmetric-MLP head instead of the commutative monoid.

The hypothesis we want to test:
  Does PerturbAlgebra's edge over the encoder-additive baseline come from
  (a) the algebraic structure (commutative monoid + associativity penalty +
      synergy-contrastive loss), or
  (b) just having a learned nonlinear symmetric head on (e_a + e_b)?

We swap CommutativeMonoid for SymmetricMLPHead, which is:
    g(a, b) = a + b + alpha * MLP(a + b)
This is symmetric-by-construction (input is a+b so commutative) but NOT
algebraic (no bilinear (a^T M b)v term, no associativity penalty, no
synergy-contrastive loss). The training loss is reconstruction only.

If PerturbAlgebra >> Symmetric-MLP, the algebra is doing real work beyond
symmetry. If they are comparable, the algebra adds nothing beyond a learned
symmetric nonlinearity, and the paper's framing is weaker.

Output: runs/tahoe_symmlp_seed{S}/eval_metrics.json with the same shape as
the main Tahoe trainer for apples-to-apples comparison.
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

from perturbalgebra.data.tahoe import load_tahoe_pop_means
from perturbalgebra.model.encoder import PerturbationEncoder

# Reuse the existing train tensors builder
from train_tahoe_cross_context import build_tensors


class SymmetricMLPHead(nn.Module):
    """g(a, b) = a + b + alpha * MLP(a + b).

    Commutative-by-construction (MLP input is symmetric in (a, b)).
    NO bilinear interaction, NO associativity-penalty target.
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden: int = 128,
        strength_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embedding_dim),
        )
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)
        self.strength = nn.Parameter(torch.tensor(strength_init))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b + self.strength * self.mlp(a + b)


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def evaluate(encoder, head, data, device):
    if len(data["held_pairs"]) == 0:
        return {}
    held_pair_indices = torch.tensor(data["held_pairs"], dtype=torch.long, device=device)
    held_truth = data["held_means_np"]
    with torch.no_grad():
        e_a = encoder.encode(held_pair_indices[:, 0])
        e_b = encoder.encode(held_pair_indices[:, 1])
        pred_head = encoder.decode(head(e_a, e_b)).cpu().numpy()
        pred_additive_enc = encoder.decode(e_a + e_b).cpu().numpy()

    line_b = data["singles_means_np"][:data["n_lines"]]
    drug_b = data["singles_means_np"][data["n_lines"]:]
    g_mean = data["global_mean"]
    pred_tukey = np.stack([
        line_b[a] + drug_b[b - data["n_lines"]] - g_mean
        for (a, b) in data["held_pairs"]
    ], axis=0).astype(np.float32)

    p_head = float(pearsonr(pred_head.flatten(), held_truth.flatten())[0])
    p_add_enc = float(pearsonr(pred_additive_enc.flatten(), held_truth.flatten())[0])
    p_tukey = float(pearsonr(pred_tukey.flatten(), held_truth.flatten())[0])

    per_pair_head = [float(pearsonr(pred_head[i], held_truth[i])[0]) for i in range(len(data["held_pairs"]))]
    per_pair_add_enc = [float(pearsonr(pred_additive_enc[i], held_truth[i])[0]) for i in range(len(data["held_pairs"]))]
    per_pair_tukey = [float(pearsonr(pred_tukey[i], held_truth[i])[0]) for i in range(len(data["held_pairs"]))]

    return {
        "n_held_pairs": len(data["held_pairs"]),
        "method": "symmetric_mlp_head",
        "pearson_head_overall": p_head,
        "pearson_additive_encoder_overall": p_add_enc,
        "pearson_additive_tukey_overall": p_tukey,
        "delta_pearson_vs_encoder_additive": p_head - p_add_enc,
        "delta_pearson_vs_tukey_additive": p_head - p_tukey,
        "median_per_pair_pearson_head": float(np.median(per_pair_head)),
        "median_per_pair_pearson_additive_encoder": float(np.median(per_pair_add_enc)),
        "median_per_pair_pearson_additive_tukey": float(np.median(per_pair_tukey)),
        # For compatibility with aggregate_tahoe_runs.py which expects pearson_monoid_overall:
        "pearson_monoid_overall": p_head,
        "median_per_pair_pearson_monoid": float(np.median(per_pair_head)),
    }


def main(args):
    out_dir = REPO / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {out_dir}", flush=True)

    parquet_paths = sorted(Path(args.tahoe_dir).glob("*.parquet"))
    if not parquet_paths:
        raise SystemExit(f"No parquet shards in {args.tahoe_dir}")

    pop = load_tahoe_pop_means(
        parquet_paths,
        n_top_genes=args.n_top_genes,
        min_cells_per_combo=args.min_cells_per_combo,
    )
    data = build_tensors(pop, args.observed_frac, args.seed)
    print(f"K={data['K']} (lines={data['n_lines']}, drugs={data['n_drugs']})  "
          f"G={data['G']}  observed={len(data['obs_pairs'])}  held={len(data['held_pairs'])}",
          flush=True)

    set_seed(args.seed)
    device = args.device
    K, G = data["K"], data["G"]
    singles_means = torch.tensor(data["singles_means_np"], dtype=torch.float32, device=device)
    obs_pair_indices = torch.tensor(data["obs_pairs"], dtype=torch.long, device=device)
    obs_pair_means = torch.tensor(data["obs_means_np"], dtype=torch.float32, device=device)

    encoder = PerturbationEncoder(K, args.embedding_dim, G).to(device)
    head = SymmetricMLPHead(args.embedding_dim, hidden=args.residual_hidden).to(device)
    optim = torch.optim.AdamW(
        list(encoder.parameters()) + list(head.parameters()),
        lr=args.lr, weight_decay=1e-4,
    )

    history = []
    t0 = time.time()
    for step in range(args.steps):
        # Reconstruct singles (same as PerturbAlgebra)
        single_indices = torch.arange(K, device=device)
        e_single = encoder.encode(single_indices)
        pred_singles = encoder.decode(e_single)
        loss_singles = F.mse_loss(pred_singles, singles_means)

        # Reconstruct pairs via the symmetric MLP head
        e_a = encoder.encode(obs_pair_indices[:, 0])
        e_b = encoder.encode(obs_pair_indices[:, 1])
        pred_pairs = encoder.decode(head(e_a, e_b))
        loss_pairs = F.mse_loss(pred_pairs, obs_pair_means)

        loss = loss_singles + loss_pairs

        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(head.parameters()), 1.0,
        )
        optim.step()

        if step % args.log_every == 0 or step == args.steps - 1:
            entry = {
                "step": step, "elapsed_sec": time.time() - t0,
                "loss_singles": float(loss_singles), "loss_pairs": float(loss_pairs),
                "total": float(loss),
                "strength": float(head.strength.detach().abs()),
            }
            history.append(entry)
            print(f"  step {step:5d}: total={entry['total']:.4f} "
                  f"recon_p={entry['loss_pairs']:.4f} str={entry['strength']:.4f}",
                  flush=True)
    train_time = time.time() - t0

    encoder.eval(); head.eval()
    eval_metrics = evaluate(encoder, head, data, device)
    eval_metrics["train_time_sec"] = train_time
    eval_metrics["steps"] = args.steps
    eval_metrics["seed"] = args.seed
    eval_metrics["embedding_dim"] = args.embedding_dim
    eval_metrics["n_top_genes"] = args.n_top_genes

    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=2)
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Symmetric-MLP ablation '{args.run_name}' complete")
    print("=" * 60)
    for k, v in eval_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
    print(f"  outputs: {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tahoe_dir", type=str, default=str(REPO / "data" / "tahoe"))
    p.add_argument("--run_name", type=str, default="tahoe_symmlp_seed42")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--observed_frac", type=float, default=0.70)
    p.add_argument("--n_top_genes", type=int, default=2000)
    p.add_argument("--min_cells_per_combo", type=int, default=5)
    p.add_argument("--embedding_dim", type=int, default=32)
    p.add_argument("--residual_hidden", type=int, default=128)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--log_every", type=int, default=500)
    args = p.parse_args()
    sys.exit(main(args) or 0)
