"""Three audit-strengthening Norman analyses bundled into one script:

1. Bootstrap CIs on per-pair Pearson distributions (PerturbAlgebra d=32 + σ-head).
2. Binomial CIs on conformal coverage at α ∈ {0.05, 0.10, 0.20} (n=19 test set).
3. Correlation between learned σ and Bliss synergy magnitude per pair.

All three address concrete audit questions:
1. Are the median-per-pair-Pearson numbers we report stable across seeds, with
   honest uncertainty quantification at n=4 seeds × 39 held-out pairs?
2. The paper claims "marginal coverage hits target ±1.5pp" — what's the
   actual binomial CI given n=19? Is the ±1.5pp claim defensible?
3. The σ-head correlates with RMSE (validated). Does it ALSO correlate with
   the Bliss-defined synergy magnitude — i.e., does the model know its
   uncertainty is higher on Bliss-synergistic pairs?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import beta, binomtest, pearsonr, spearmanr

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from perturbalgebra.data.norman import bliss_synergy_per_pair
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
    has_sigma = "sigma_head" in state
    sigma_head = None
    if has_sigma:
        sigma_head = SigmaHead(cfg["embedding_dim"], cfg["G"])
        sigma_head.load_state_dict(state["sigma_head"])
        sigma_head.eval()
    encoder.eval(); monoid.eval()
    return encoder, monoid, sigma_head, cfg, state["pert_to_idx"]


def load_plain_checkpoint(run_dir: Path):
    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    cfg = state["config"]
    encoder = PerturbationEncoder(cfg["K"], cfg["embedding_dim"], cfg["G"])
    encoder.load_state_dict(state["encoder"])
    monoid = CommutativeMonoid(cfg["embedding_dim"], residual_hidden=cfg["residual_hidden"])
    monoid.load_state_dict(state["monoid"])
    encoder.eval(); monoid.eval()
    return encoder, monoid, cfg, state["pert_to_idx"]


def per_pair_pearson_for_run(run_dir: Path, norman_h5ad: Path):
    """Compute per-pair Pearson on held-out for a single Norman checkpoint."""
    if "sigma_v2" in run_dir.name:
        encoder, monoid, sigma_head, cfg, pert_to_idx = load_sigma_checkpoint(run_dir)
    else:
        encoder, monoid, cfg, pert_to_idx = load_plain_checkpoint(run_dir)
        sigma_head = None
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
        pred_monoid = encoder.decode(composed).numpy()
        pred_additive = encoder.decode(e_a + e_b).numpy()
        if sigma_head is not None:
            log_sigma = sigma_head(e_a, e_b).numpy()
            per_pair_sigma = np.sqrt((np.exp(log_sigma) ** 2).mean(axis=1))
        else:
            per_pair_sigma = None

    # Per-pair Pearson against truth
    per_pair_monoid = np.array([
        float(pearsonr(pred_monoid[i], held_truth[i])[0])
        for i in range(len(held_pairs))
    ])
    per_pair_additive = np.array([
        float(pearsonr(pred_additive[i], held_truth[i])[0])
        for i in range(len(held_pairs))
    ])

    # Bliss synergy per held-out pair
    idx_singles = {name_to_idx[n]: v for n, v in singles_named.items()}
    held_pair_means_dict = {
        held_idx_pairs[i]: held_truth[i] for i in range(len(held_pairs))
    }
    bliss = bliss_synergy_per_pair(idx_singles, held_pair_means_dict)
    per_pair_bliss = np.array([
        bliss.get(held_idx_pairs[i], 0.0) for i in range(len(held_pairs))
    ])

    return {
        "run": run_dir.name,
        "seed": cfg["seed"],
        "n_held_pairs": len(held_pairs),
        "per_pair_monoid_pearson": per_pair_monoid.tolist(),
        "per_pair_additive_pearson": per_pair_additive.tolist(),
        "per_pair_bliss_magnitude": per_pair_bliss.tolist(),
        "per_pair_sigma": per_pair_sigma.tolist() if per_pair_sigma is not None else None,
    }


def bootstrap_ci(data, stat_fn=np.median, B=10000, alpha=0.10, seed=12345):
    rng = np.random.default_rng(seed)
    n = len(data)
    samples = np.array([stat_fn(data[rng.integers(0, n, n)]) for _ in range(B)])
    lo = float(np.quantile(samples, alpha / 2))
    hi = float(np.quantile(samples, 1 - alpha / 2))
    return float(stat_fn(data)), lo, hi


def per_pair_bootstrap(run_dir_set, norman_h5ad):
    """Aggregate per-pair Pearson across seeds, then bootstrap CI on the median."""
    all_monoid = []; all_additive = []; all_bliss = []; all_sigma = []
    per_seed = []
    for d in run_dir_set:
        r = per_pair_pearson_for_run(d, norman_h5ad)
        if r is None:
            continue
        all_monoid.extend(r["per_pair_monoid_pearson"])
        all_additive.extend(r["per_pair_additive_pearson"])
        all_bliss.extend(r["per_pair_bliss_magnitude"])
        if r["per_pair_sigma"] is not None:
            all_sigma.extend(r["per_pair_sigma"])
        per_seed.append({
            "seed": r["seed"],
            "n_held": r["n_held_pairs"],
            "median_monoid": float(np.median(r["per_pair_monoid_pearson"])),
            "median_additive": float(np.median(r["per_pair_additive_pearson"])),
        })
    median_monoid, lo_m, hi_m = bootstrap_ci(np.asarray(all_monoid), np.median)
    median_additive, lo_a, hi_a = bootstrap_ci(np.asarray(all_additive), np.median)
    median_delta, lo_d, hi_d = bootstrap_ci(
        np.asarray(all_monoid) - np.asarray(all_additive), np.median
    )
    return {
        "per_seed": per_seed,
        "n_total_held_pairs": len(all_monoid),
        "median_per_pair_monoid": median_monoid,
        "median_per_pair_monoid_bca_90": [lo_m, hi_m],
        "median_per_pair_additive": median_additive,
        "median_per_pair_additive_bca_90": [lo_a, hi_a],
        "median_per_pair_delta_monoid_minus_additive": median_delta,
        "median_per_pair_delta_bca_90": [lo_d, hi_d],
        "all_monoid": all_monoid,
        "all_additive": all_additive,
        "all_bliss": all_bliss,
        "all_sigma": all_sigma if all_sigma else None,
    }


def binomial_ci_for_coverage(n_test, observed_coverage, alpha=0.10):
    """Clopper–Pearson exact binomial CI on coverage at n_test."""
    n_covered = int(round(observed_coverage * n_test))
    # Clopper–Pearson (exact) two-sided 1-alpha CI
    lo = beta.ppf(alpha / 2, n_covered, n_test - n_covered + 1) if n_covered > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, n_covered + 1, n_test - n_covered) if n_covered < n_test else 1.0
    return float(lo), float(hi), n_covered


def main():
    norman_h5ad = REPO / "data" / "Norman_2019.h5ad"
    sigma_runs = sorted((REPO / "runs").glob("norman_sigma_v2_seed*"))
    d32_runs = sorted([d for d in (REPO / "runs").glob("norman_seed*") if d.is_dir()])
    if not sigma_runs and not d32_runs:
        raise SystemExit("No runs found")

    output = {}

    # --- Analysis 1: bootstrap CIs on per-pair Pearson ---
    print("=" * 80); print("(1) Per-pair Pearson bootstrap CIs"); print("=" * 80)
    print(f"\nPerturbAlgebra d=32 baseline (norman_seed*):")
    d32_boot = per_pair_bootstrap(d32_runs, norman_h5ad)
    print(f"  n_total_held = {d32_boot['n_total_held_pairs']}")
    lo, hi = d32_boot['median_per_pair_monoid_bca_90']
    print(f"  median per-pair monoid Pearson: {d32_boot['median_per_pair_monoid']:.4f}  90% CI [{lo:.4f}, {hi:.4f}]")
    lo, hi = d32_boot['median_per_pair_additive_bca_90']
    print(f"  median per-pair additive Pearson: {d32_boot['median_per_pair_additive']:.4f}  90% CI [{lo:.4f}, {hi:.4f}]")
    lo, hi = d32_boot['median_per_pair_delta_bca_90']
    print(f"  median per-pair Δ (monoid-additive): {d32_boot['median_per_pair_delta_monoid_minus_additive']:+.4f}  90% CI [{lo:+.4f}, {hi:+.4f}]")
    output["per_pair_bootstrap_d32"] = d32_boot

    if sigma_runs:
        print(f"\nPerturbAlgebra d=32 + σ-head (norman_sigma_v2_seed*):")
        sigma_boot = per_pair_bootstrap(sigma_runs, norman_h5ad)
        print(f"  n_total_held = {sigma_boot['n_total_held_pairs']}")
        lo, hi = sigma_boot['median_per_pair_monoid_bca_90']
        print(f"  median per-pair monoid Pearson: {sigma_boot['median_per_pair_monoid']:.4f}  90% CI [{lo:.4f}, {hi:.4f}]")
        output["per_pair_bootstrap_sigma"] = sigma_boot

    # --- Analysis 2: binomial CIs on calibration coverage ---
    print("\n" + "=" * 80); print("(2) Binomial CIs on Norman conformal coverage (n=19)"); print("=" * 80)
    cal_file = REPO / "runs" / "norman_main" / "calibration_metrics.json"
    if cal_file.exists():
        cal = json.load(open(cal_file))
        n_test = cal.get("n_test", 19)
        binomial_results = {}
        for alpha_str, payload in cal["alphas"].items():
            nominal = 1 - float(alpha_str)
            cov = payload["marginal"]["empirical_marginal_coverage"]
            lo, hi, n_cov = binomial_ci_for_coverage(n_test, cov)
            binomial_results[alpha_str] = {
                "nominal": nominal, "empirical": cov,
                "binomial_90_ci": [lo, hi],
                "n_covered": n_cov, "n_test": n_test,
            }
            print(f"  α={alpha_str}: nominal={nominal:.2f}  empirical={cov:.4f}  "
                  f"({n_cov}/{n_test})  90% CI [{lo:.4f}, {hi:.4f}]")
        output["binomial_ci_calibration"] = binomial_results

    # --- Analysis 3: σ-head vs Bliss synergy magnitude ---
    if sigma_boot.get("all_sigma"):
        print("\n" + "=" * 80); print("(3) σ-head vs Bliss synergy magnitude per pair"); print("=" * 80)
        sigma = np.asarray(sigma_boot["all_sigma"])
        bliss = np.asarray(sigma_boot["all_bliss"])
        s_r, s_p = spearmanr(sigma, bliss)
        p_r, p_p = pearsonr(sigma, bliss)
        print(f"  Spearman(σ, Bliss) = {s_r:+.4f}  p={s_p:.4f}")
        print(f"  Pearson(σ, Bliss)  = {p_r:+.4f}  p={p_p:.4f}")
        output["sigma_vs_bliss"] = {
            "spearman_r": float(s_r), "spearman_p": float(s_p),
            "pearson_r": float(p_r), "pearson_p": float(p_p),
            "n": len(sigma),
        }

    out = REPO / "runs" / "norman_extra_analyses.json"
    with open(out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
