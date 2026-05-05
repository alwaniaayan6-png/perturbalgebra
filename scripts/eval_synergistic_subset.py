"""Synergistic top-quartile delta-Pearson analysis.

Per pre-registration v1 §6 row 4:

    "PerturbAlgebra below additive baseline + 0.02 on synergistic top-quartile"

This script loads a trained Norman checkpoint, recomputes the train/test split
that was used during training, computes Bliss-synergy magnitude on every
held-out pair, and reports Pearson(monoid) - Pearson(additive) on the
top-quartile-by-Bliss-magnitude subset of the held-out pairs.

Output: runs/{run_name}/synergistic_subset_metrics.json with the per-checkpoint
top-quartile delta. Aggregator combines across seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr

import sys
REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from perturbalgebra.data.norman import bliss_synergy_per_pair
from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid


def load_checkpoint(run_dir: Path):
    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    cfg = state["config"]
    encoder = PerturbationEncoder(cfg["K"], cfg["embedding_dim"], cfg["G"])
    encoder.load_state_dict(state["encoder"])
    monoid = CommutativeMonoid(cfg["embedding_dim"], residual_hidden=cfg["residual_hidden"])
    monoid.load_state_dict(state["monoid"])
    encoder.eval(); monoid.eval()
    return encoder, monoid, cfg, state["pert_to_idx"]


def main(args):
    run_dir = REPO / "runs" / args.run_name
    if not (run_dir / "checkpoint.pt").exists():
        raise SystemExit(f"No checkpoint at {run_dir}/checkpoint.pt")
    encoder, monoid, cfg, pert_to_idx = load_checkpoint(run_dir)

    from train_norman import load_norman_pop_means, build_tensors
    singles_named, pairs_named, gene_names, _ = load_norman_pop_means(args.norman_h5ad)
    n_genes = len(gene_names)
    data = build_tensors(
        singles_named, pairs_named, n_genes,
        cfg.get("observed_frac", 0.70),
        cfg["seed"],
    )
    held_pairs = data["held_pairs"]
    held_means = data["held_means_np"]
    if len(held_pairs) < args.min_held:
        raise SystemExit(
            f"Held-out set has only {len(held_pairs)} pairs (< {args.min_held})"
        )

    # Compute Bliss-synergy magnitude on held-out pairs
    name_to_idx = {n: i for i, n in enumerate(sorted(singles_named.keys()))}
    idx_singles = {name_to_idx[n]: v for n, v in singles_named.items()}
    idx_to_name = {i: n for n, i in pert_to_idx.items()}
    held_idx_pairs = [
        (name_to_idx[idx_to_name[a]], name_to_idx[idx_to_name[b]])
        for (a, b) in held_pairs
    ]
    held_pair_means_dict = {
        held_idx_pairs[i]: held_means[i] for i in range(len(held_pairs))
    }
    bliss = bliss_synergy_per_pair(idx_singles, held_pair_means_dict)

    # Identify top quartile by Bliss magnitude
    sorted_held = sorted(
        range(len(held_pairs)),
        key=lambda i: bliss.get(held_idx_pairs[i], 0.0),
        reverse=True,
    )
    n_top = max(1, len(held_pairs) // 4)
    top_subset_indices = sorted_held[:n_top]

    # Predict on held-out pairs
    held_t = torch.tensor(held_pairs, dtype=torch.long)
    with torch.no_grad():
        e_a = encoder.encode(held_t[:, 0])
        e_b = encoder.encode(held_t[:, 1])
        pred_monoid = encoder.decode(monoid(e_a, e_b)).cpu().numpy()
        pred_additive = encoder.decode(e_a + e_b).cpu().numpy()
    truth = held_means

    # Overall Pearson (matches existing eval_metrics)
    p_monoid_overall = float(pearsonr(pred_monoid.flatten(), truth.flatten())[0])
    p_additive_overall = float(pearsonr(pred_additive.flatten(), truth.flatten())[0])

    # Top-quartile Pearson — flatten predictions and truth restricted to top subset
    top_pred_monoid = pred_monoid[top_subset_indices]
    top_pred_additive = pred_additive[top_subset_indices]
    top_truth = truth[top_subset_indices]
    p_monoid_top = float(pearsonr(top_pred_monoid.flatten(), top_truth.flatten())[0])
    p_additive_top = float(pearsonr(top_pred_additive.flatten(), top_truth.flatten())[0])

    # Per-pair Pearson on the top subset
    per_pair_monoid = [
        float(pearsonr(top_pred_monoid[i], top_truth[i])[0])
        for i in range(n_top)
    ]
    per_pair_additive = [
        float(pearsonr(top_pred_additive[i], top_truth[i])[0])
        for i in range(n_top)
    ]

    metrics = {
        "run_name": args.run_name,
        "seed": cfg["seed"],
        "embedding_dim": cfg["embedding_dim"],
        "steps": cfg["steps"],
        "n_held_pairs": len(held_pairs),
        "n_top_quartile": n_top,
        "top_pair_names": [
            (idx_to_name[a], idx_to_name[b])
            for (a, b) in [held_pairs[i] for i in top_subset_indices]
        ],
        "pearson_monoid_overall": p_monoid_overall,
        "pearson_additive_overall": p_additive_overall,
        "delta_pearson_overall": p_monoid_overall - p_additive_overall,
        "pearson_monoid_top_quartile": p_monoid_top,
        "pearson_additive_top_quartile": p_additive_top,
        "delta_pearson_top_quartile": p_monoid_top - p_additive_top,
        "median_per_pair_pearson_monoid_top": float(np.median(per_pair_monoid)),
        "median_per_pair_pearson_additive_top": float(np.median(per_pair_additive)),
        "delta_median_per_pair_top": float(
            np.median(per_pair_monoid) - np.median(per_pair_additive)
        ),
    }

    out_file = run_dir / "synergistic_subset_metrics.json"
    with open(out_file, "w") as f:
        json.dump(metrics, f, indent=2)

    print("=" * 70)
    print(f"Synergistic top-quartile analysis for '{args.run_name}'")
    print("=" * 70)
    print(f"  seed={cfg['seed']}  d={cfg['embedding_dim']}  steps={cfg['steps']}")
    print(f"  held-out: {len(held_pairs)} pairs   top quartile: {n_top} pairs")
    print(f"  overall   Pearson  monoid={p_monoid_overall:.4f}  "
          f"additive={p_additive_overall:.4f}  delta={p_monoid_overall - p_additive_overall:+.4f}")
    print(f"  top-quart Pearson  monoid={p_monoid_top:.4f}     "
          f"additive={p_additive_top:.4f}     delta={p_monoid_top - p_additive_top:+.4f}")
    print(f"  top-quart median per-pair  monoid={np.median(per_pair_monoid):.4f}  "
          f"additive={np.median(per_pair_additive):.4f}")
    print(f"  output: {out_file}")
    print("=" * 70)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--norman_h5ad", type=str,
                   default=str(REPO / "data" / "Norman_2019.h5ad"))
    p.add_argument("--min_held", type=int, default=8,
                   help="Minimum held-out pairs required for the analysis to run.")
    args = p.parse_args()
    sys.exit(main(args) or 0)
