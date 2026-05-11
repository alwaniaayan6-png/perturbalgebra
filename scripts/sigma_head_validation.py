"""Validate that the σ-head learns meaningful per-pair uncertainty.

The σ-head outputs a predicted variance for each held-out pair. If this
prediction is informative, it should correlate positively with the actual
per-pair error (RMSE or 1 - Pearson). If the σ-head just learned a constant,
the correlation will be ~0.

This is an audit-critical check: the paper claims the σ-head 70× tightens
joint-conformal intervals at preserved coverage. For that claim to be honest,
the σ-head must actually distinguish high-uncertainty from low-uncertainty
pairs — not just shrink a constant.

For each `norman_sigma_v2_seed*` checkpoint, we:
  1. Load encoder + monoid + σ-head
  2. Reconstruct the held-out pairs (same split as training)
  3. Compute predicted per-pair σ (RMS of per-gene σ predictions)
  4. Compute actual per-pair RMSE against ground-truth held-out means
  5. Report Spearman + Pearson correlation between predicted σ and actual RMSE

Output: runs/sigma_head_validation.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid
from perturbalgebra.model.sigma_head import SigmaHead
from train_norman import load_norman_pop_means, build_tensors


def load_sigma_checkpoint(run_dir: Path):
    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    cfg = state["config"]
    encoder = PerturbationEncoder(cfg["K"], cfg["embedding_dim"], cfg["G"])
    encoder.load_state_dict(state["encoder"])
    monoid = CommutativeMonoid(cfg["embedding_dim"], residual_hidden=cfg["residual_hidden"])
    monoid.load_state_dict(state["monoid"])
    sigma_head = SigmaHead(cfg["embedding_dim"], cfg["G"])
    sigma_head.load_state_dict(state["sigma_head"])
    encoder.eval(); monoid.eval(); sigma_head.eval()
    return encoder, monoid, sigma_head, cfg, state["pert_to_idx"]


def validate_one(run_dir: Path, norman_h5ad: Path):
    encoder, monoid, sigma_head, cfg, pert_to_idx = load_sigma_checkpoint(run_dir)
    singles_named, pairs_named, gene_names, _ = load_norman_pop_means(str(norman_h5ad))
    n_genes = len(gene_names)
    data = build_tensors(
        singles_named, pairs_named, n_genes,
        cfg.get("observed_frac", 0.70),
        cfg["seed"],
    )
    held_pairs = data["held_pairs"]
    held_truth = data["held_means_np"]
    if len(held_pairs) == 0:
        return None

    name_to_idx = {n: i for i, n in enumerate(sorted(singles_named.keys()))}
    idx_to_name = {i: n for n, i in pert_to_idx.items()}
    held_idx_pairs = [
        (name_to_idx[idx_to_name[a]], name_to_idx[idx_to_name[b]])
        for (a, b) in held_pairs
    ]
    held_t = torch.tensor(held_idx_pairs, dtype=torch.long)

    with torch.no_grad():
        e_a = encoder.encode(held_t[:, 0])
        e_b = encoder.encode(held_t[:, 1])
        composed = monoid(e_a, e_b)
        pred_means = encoder.decode(composed).numpy()
        # σ-head takes the two pair embeddings (commutative-by-construction)
        log_sigma = sigma_head(e_a, e_b).numpy()
        pred_sigma = np.exp(log_sigma)  # (n_held, G)

    # Per-pair predicted σ (RMS over genes)
    per_pair_sigma = np.sqrt((pred_sigma ** 2).mean(axis=1))  # (n_held,)
    # Per-pair actual error
    per_pair_rmse = np.sqrt(((pred_means - held_truth) ** 2).mean(axis=1))  # (n_held,)
    # Per-pair Pearson (one number per pair)
    per_pair_pearson = np.array([
        float(pearsonr(pred_means[i], held_truth[i])[0])
        for i in range(len(held_pairs))
    ])

    if np.std(per_pair_sigma) < 1e-9:
        return {
            "run": run_dir.name,
            "n_held_pairs": len(held_pairs),
            "sigma_constant": True,
            "sigma_mean": float(per_pair_sigma.mean()),
            "sigma_std": float(per_pair_sigma.std()),
        }

    spearman_r_sigma_rmse, spearman_p_sigma_rmse = spearmanr(per_pair_sigma, per_pair_rmse)
    pearson_r_sigma_rmse, pearson_p_sigma_rmse = pearsonr(per_pair_sigma, per_pair_rmse)
    spearman_r_sigma_neg_pearson, spearman_p_sigma_neg_pearson = spearmanr(
        per_pair_sigma, -per_pair_pearson
    )

    return {
        "run": run_dir.name,
        "n_held_pairs": len(held_pairs),
        "sigma_constant": False,
        "sigma_mean": float(per_pair_sigma.mean()),
        "sigma_std": float(per_pair_sigma.std()),
        "sigma_range": [float(per_pair_sigma.min()), float(per_pair_sigma.max())],
        "spearman_sigma_vs_rmse": float(spearman_r_sigma_rmse),
        "spearman_sigma_vs_rmse_p": float(spearman_p_sigma_rmse),
        "pearson_sigma_vs_rmse": float(pearson_r_sigma_rmse),
        "pearson_sigma_vs_rmse_p": float(pearson_p_sigma_rmse),
        "spearman_sigma_vs_neg_pearson": float(spearman_r_sigma_neg_pearson),
        "spearman_sigma_vs_neg_pearson_p": float(spearman_p_sigma_neg_pearson),
        "per_pair_sigma": per_pair_sigma.tolist(),
        "per_pair_rmse": per_pair_rmse.tolist(),
        "per_pair_pearson": per_pair_pearson.tolist(),
    }


def main():
    norman_h5ad = REPO / "data" / "Norman_2019.h5ad"
    run_dirs = sorted((REPO / "runs").glob("norman_sigma_v2_seed*"))
    if not run_dirs:
        raise SystemExit("No norman_sigma_v2_seed* runs found")

    results = []
    for d in run_dirs:
        ckpt = d / "checkpoint.pt"
        if not ckpt.exists():
            continue
        print(f"=== {d.name} ===", flush=True)
        r = validate_one(d, norman_h5ad)
        if r is None:
            print("  SKIPPED (no held-out pairs)")
            continue
        if r.get("sigma_constant"):
            print(f"  σ is essentially constant: mean={r['sigma_mean']:.4f}, std={r['sigma_std']:.4e}")
        else:
            print(f"  n={r['n_held_pairs']}  σ_mean={r['sigma_mean']:.4f}  "
                  f"σ_range=[{r['sigma_range'][0]:.4f}, {r['sigma_range'][1]:.4f}]")
            print(f"  Spearman(σ, RMSE) = {r['spearman_sigma_vs_rmse']:+.4f}  "
                  f"p={r['spearman_sigma_vs_rmse_p']:.4f}")
            print(f"  Spearman(σ, -Pearson) = {r['spearman_sigma_vs_neg_pearson']:+.4f}  "
                  f"p={r['spearman_sigma_vs_neg_pearson_p']:.4f}")
        results.append(r)

    # Aggregate across seeds
    valid = [r for r in results if not r.get("sigma_constant")]
    if valid:
        sp_rmse = [r["spearman_sigma_vs_rmse"] for r in valid]
        sp_pearson = [r["spearman_sigma_vs_neg_pearson"] for r in valid]
        agg = {
            "n_seeds": len(valid),
            "mean_spearman_sigma_vs_rmse": float(np.mean(sp_rmse)),
            "std_spearman_sigma_vs_rmse": float(np.std(sp_rmse)),
            "mean_spearman_sigma_vs_neg_pearson": float(np.mean(sp_pearson)),
            "std_spearman_sigma_vs_neg_pearson": float(np.std(sp_pearson)),
            "frac_seeds_sigma_rmse_corr_significant": float(
                np.mean([r["spearman_sigma_vs_rmse_p"] < 0.05 for r in valid])
            ),
        }
    else:
        agg = {"n_seeds": 0}

    out = REPO / "runs" / "sigma_head_validation.json"
    with open(out, "w") as f:
        json.dump({"per_seed": results, "aggregate": agg}, f, indent=2)
    print(f"\nWrote {out}")
    print(f"Aggregate: {json.dumps(agg, indent=2)}")


if __name__ == "__main__":
    main()
