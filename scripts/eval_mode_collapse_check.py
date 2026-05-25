#!/usr/bin/env python
"""Mode-collapse check on existing Norman runs.

PerturBench (Wu et al. 2024) and Wei 2025 Nat Methods identify mode collapse
as a widespread issue: a model can score high on Pearson (a global trend
metric) while predicting only the population mean (collapsing per-
perturbation specificity). The detection signal is a large gap between
Pearson and rank-aware metrics like Common-DEGs and E-distance.

We compute four metrics per seed:
  - Pearson(pred, obs) (per-pair averaged): the trend-tracking metric
  - Common-DEGs overlap @ k=50: rank-based agreement on top differentially
    expressed genes between predicted and observed effects
  - E-distance (RBF kernel MMD): distribution-level proxy
  - Pearson rank gap: 1 - rank_correlation(pred_ranks, obs_ranks)

If the model is mode-collapsing, Pearson will remain high while Common-DEGs
collapses to ~k/G (chance) and Pearson rank gap rises sharply.

Output: runs/cal_perturb_mode_collapse_v1.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid
from train_norman import load_norman_pop_means, build_tensors  # type: ignore[import-not-found]


def common_degs_at_k(pred: np.ndarray, obs: np.ndarray, k: int = 50) -> float:
    """Fraction of top-k DEGs by |effect| that overlap between pred and obs."""
    pred_top = np.argsort(-np.abs(pred))[:k]
    obs_top = np.argsort(-np.abs(obs))[:k]
    return float(len(set(pred_top) & set(obs_top)) / k)


def e_distance(pred: np.ndarray, obs: np.ndarray, max_elements: int = 5000) -> float:
    """Energy distance between pred and obs distributions over genes.

    Subsamples to at most max_elements scalar values to bound pairwise cost.
    The 1-D empirical energy distance with N samples costs O(N^2) memory;
    at N=5000 this is ~100MB.
    """
    rng = np.random.default_rng(0)
    p = pred.reshape(-1)
    o = obs.reshape(-1)
    if p.size > max_elements:
        idx_p = rng.choice(p.size, max_elements, replace=False)
        p = p[idx_p]
    if o.size > max_elements:
        idx_o = rng.choice(o.size, max_elements, replace=False)
        o = o[idx_o]
    e_pp = float(np.mean(np.abs(p[:, None] - p[None, :])))
    e_oo = float(np.mean(np.abs(o[:, None] - o[None, :])))
    e_po = float(np.mean(np.abs(p[:, None] - o[None, :])))
    return 2 * e_po - e_pp - e_oo


def pearson_rank(pred: np.ndarray, obs: np.ndarray) -> float:
    from scipy.stats import spearmanr  # type: ignore[import-untyped]

    rho, _ = spearmanr(pred.flatten(), obs.flatten())
    return float(rho) if rho == rho else float("nan")  # nan-guard


def pearson_pp(pred: np.ndarray, obs: np.ndarray) -> float:
    if pred.size == 0:
        return float("nan")
    a = pred - pred.mean()
    b = obs - obs.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        return float("nan")
    return float((a * b).sum() / denom)


def _rebuild_models(ckpt: dict, device: torch.device):
    cfg = ckpt["config"]
    encoder = PerturbationEncoder(cfg["K"], cfg["embedding_dim"], cfg["G"])
    encoder.load_state_dict(ckpt["encoder"])
    encoder.to(device).eval()
    monoid = CommutativeMonoid(cfg["embedding_dim"], residual_hidden=cfg["residual_hidden"])
    monoid.load_state_dict(ckpt["monoid"])
    monoid.to(device).eval()
    return encoder, monoid


@torch.no_grad()
def evaluate_seed(run_dir: Path, norman_h5ad: Path, seed: int, k_degs: int = 50) -> dict:
    ckpt_path = run_dir / "checkpoint.pt"
    if not ckpt_path.exists():
        return {"seed": seed, "status": "no_checkpoint"}
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    train_seed = cfg.get("seed", seed)

    singles, pairs, gene_names, _ = load_norman_pop_means(str(norman_h5ad))
    data = build_tensors(singles, pairs, n_genes=len(gene_names), observed_frac=0.70, seed=train_seed)
    if data["pert_to_idx"] != ckpt["pert_to_idx"]:
        return {"seed": seed, "status": "pert_idx_mismatch"}

    device = torch.device("cpu")
    encoder, monoid = _rebuild_models(ckpt, device)

    held_pairs = data["held_pairs"]
    held_means_np = data["held_means_np"]
    if not held_pairs:
        return {"seed": seed, "status": "no_held"}

    a_idx = torch.tensor([p[0] for p in held_pairs], dtype=torch.long, device=device)
    b_idx = torch.tensor([p[1] for p in held_pairs], dtype=torch.long, device=device)
    e_a = encoder.encode(a_idx)
    e_b = encoder.encode(b_idx)
    pred_monoid = encoder.decode(monoid(e_a, e_b)).cpu().numpy()
    pred_additive = encoder.decode(e_a + e_b).cpu().numpy()

    per_pair_pearson_mon = [pearson_pp(pred_monoid[i], held_means_np[i]) for i in range(len(held_pairs))]
    per_pair_pearson_add = [pearson_pp(pred_additive[i], held_means_np[i]) for i in range(len(held_pairs))]
    per_pair_common_mon = [
        common_degs_at_k(pred_monoid[i], held_means_np[i], k=k_degs)
        for i in range(len(held_pairs))
    ]
    per_pair_common_add = [
        common_degs_at_k(pred_additive[i], held_means_np[i], k=k_degs)
        for i in range(len(held_pairs))
    ]
    # E-distance over the full held set
    e_dist_mon = e_distance(pred_monoid, held_means_np)
    e_dist_add = e_distance(pred_additive, held_means_np)
    spearman_mon = pearson_rank(pred_monoid, held_means_np)
    spearman_add = pearson_rank(pred_additive, held_means_np)

    chance_common_degs = k_degs / pred_monoid.shape[-1]

    return {
        "seed": seed,
        "status": "ok",
        "n_held": len(held_pairs),
        "n_genes": pred_monoid.shape[-1],
        "k_degs": k_degs,
        "chance_common_degs_at_k": chance_common_degs,
        "monoid": {
            "mean_per_pair_pearson": float(np.nanmean(per_pair_pearson_mon)),
            "mean_common_degs_at_k": float(np.nanmean(per_pair_common_mon)),
            "common_degs_over_chance": float(np.nanmean(per_pair_common_mon)) / chance_common_degs,
            "spearman_pred_vs_obs": spearman_mon,
            "e_distance": e_dist_mon,
            "mode_collapse_flag": (
                float(np.nanmean(per_pair_pearson_mon)) > 0.7
                and float(np.nanmean(per_pair_common_mon)) / chance_common_degs < 2.0
            ),
        },
        "additive": {
            "mean_per_pair_pearson": float(np.nanmean(per_pair_pearson_add)),
            "mean_common_degs_at_k": float(np.nanmean(per_pair_common_add)),
            "common_degs_over_chance": float(np.nanmean(per_pair_common_add)) / chance_common_degs,
            "spearman_pred_vs_obs": spearman_add,
            "e_distance": e_dist_add,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--norman-h5ad", type=Path, default=ROOT / "data" / "Norman_2019.h5ad")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 42])
    parser.add_argument("--run-prefix", type=str, default="norman_seed")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "cal_perturb_mode_collapse_v1.json")
    args = parser.parse_args()

    per_seed: list[dict] = []
    for seed in args.seeds:
        run_dir = (
            args.runs_dir / "norman_main"
            if args.run_prefix == "norman_main"
            else args.runs_dir / f"{args.run_prefix}{seed}"
        )
        if not run_dir.exists():
            per_seed.append({"seed": seed, "status": "missing_run_dir"})
            continue
        try:
            res = evaluate_seed(run_dir, args.norman_h5ad, seed)
        except Exception as e:
            res = {"seed": seed, "status": "error", "error": repr(e)}
        per_seed.append(res)

    out = {
        "tool": "eval_mode_collapse_check.py",
        "version": 1,
        "interpretation": (
            "mode_collapse_flag is True when per-pair Pearson > 0.7 but "
            "Common-DEGs@50 is < 2x chance, indicating the model captures "
            "global magnitude but not per-pair gene specificity."
        ),
        "per_seed": per_seed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
