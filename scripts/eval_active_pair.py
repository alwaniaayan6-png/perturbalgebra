"""Local-runnable active-pair benchmark.

Measures whether ranking unseen pairs by PerturbAlgebra's conformal interval
width identifies the true high-synergy pairs in the held-out set, and compares
against an additive-baseline ranker (which uses the same interval width over
e_A + e_B predictions).

Inputs: a trained Norman checkpoint at runs/{run_name}/checkpoint.pt.
Outputs: runs/{run_name}/active_pair_metrics.json with recall@k for both
PerturbAlgebra and the additive baseline at k = 5, 10, 20.

Note: the v0.3 proposal target is to compare against GEARS and Tahoe-x1; those
require external code/checkpoints not present in this repo. Hooks for those
baselines are documented in the source but only the additive comparison is
executed here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sys
REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from perturbalgebra.eval.active_pair import top_k_by_interval_width, recall_at_k
from perturbalgebra.loss.conformal import SplitConformalMarginal
from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid
from perturbalgebra.data.norman import (
    bliss_synergy_per_pair,
    linear_additive_deviation_per_pair,
)


def load_checkpoint(run_dir: Path):
    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    cfg = state["config"]
    encoder = PerturbationEncoder(cfg["K"], cfg["embedding_dim"], cfg["G"])
    encoder.load_state_dict(state["encoder"])
    monoid = CommutativeMonoid(cfg["embedding_dim"], residual_hidden=cfg["residual_hidden"])
    monoid.load_state_dict(state["monoid"])
    encoder.eval(); monoid.eval()
    return encoder, monoid, cfg, state["pert_to_idx"]


def define_oracle_synergy(singles_named: dict, pairs_named: dict,
                          quantile: float = 0.75,
                          oracle: str = "bliss") -> set[tuple[str, str]]:
    """Top-quartile by deviation magnitude is the oracle synergy set.

    oracle: "bliss" (pre-reg primary) or "linear_additive" (cleaner for LFC).
    """
    name_to_idx = {n: i for i, n in enumerate(sorted(singles_named.keys()))}
    idx_singles = {name_to_idx[n]: v for n, v in singles_named.items()}
    idx_pairs = {(name_to_idx[a], name_to_idx[b]): v
                 for (a, b), v in pairs_named.items()}
    if oracle == "bliss":
        scores = bliss_synergy_per_pair(idx_singles, idx_pairs)
    elif oracle == "linear_additive":
        scores = linear_additive_deviation_per_pair(idx_singles, idx_pairs)
    else:
        raise ValueError(f"Unknown oracle: {oracle}")
    if not scores:
        return set()
    cutoff = float(np.percentile(list(scores.values()), quantile * 100))
    idx_to_name = {i: n for n, i in name_to_idx.items()}
    return {
        tuple(sorted([idx_to_name[a], idx_to_name[b]]))
        for (a, b), m in scores.items() if m >= cutoff
    }


def main(args):
    run_dir = REPO / "runs" / args.run_name
    encoder, monoid, cfg, pert_to_idx = load_checkpoint(run_dir)

    # Reload Norman with the same split used for training
    from train_norman import load_norman_pop_means, build_tensors
    singles_named, pairs_named, gene_names, _ = load_norman_pop_means(args.norman_h5ad)
    n_genes = len(gene_names)
    data = build_tensors(singles_named, pairs_named, n_genes,
                         cfg.get("observed_frac", 0.70),
                         cfg["seed"])
    held_pairs = data["held_pairs"]; held_means = data["held_means_np"]
    obs_pairs = data["obs_pairs"]; obs_means = data["obs_means_np"]

    if len(held_pairs) < args.min_test or len(obs_pairs) < args.min_calib:
        raise SystemExit(
            f"Not enough pairs: held={len(held_pairs)} (min {args.min_test}), "
            f"obs={len(obs_pairs)} (min {args.min_calib})"
        )

    # Calibrate conformal on the LAST 50% of observed pairs (proper held-out split
    # was built into training, but for the active-pair benchmark we reuse the
    # observed pairs as both training and calibration of the predictor).
    n_obs = len(obs_pairs)
    n_cal = max(20, int(0.5 * n_obs))
    cal_idx = list(range(n_obs - n_cal, n_obs))
    with torch.no_grad():
        cal_pair_t = torch.tensor([obs_pairs[i] for i in cal_idx], dtype=torch.long)
        cal_e_a = encoder.encode(cal_pair_t[:, 0])
        cal_e_b = encoder.encode(cal_pair_t[:, 1])
        cal_pred_monoid = encoder.decode(monoid(cal_e_a, cal_e_b)).cpu().numpy()
        cal_pred_additive = encoder.decode(cal_e_a + cal_e_b).cpu().numpy()
        cal_truth = obs_means[cal_idx]
    cal_sigma = np.ones_like(cal_pred_monoid)
    conf_monoid = SplitConformalMarginal()
    conf_monoid.calibrate(cal_pred_monoid, cal_sigma, cal_truth, alpha=args.alpha)
    conf_additive = SplitConformalMarginal()
    conf_additive.calibrate(cal_pred_additive, cal_sigma, cal_truth, alpha=args.alpha)

    # Score held-out pairs by interval width
    with torch.no_grad():
        held_t = torch.tensor(held_pairs, dtype=torch.long)
        e_a = encoder.encode(held_t[:, 0]); e_b = encoder.encode(held_t[:, 1])
        held_pred_monoid = encoder.decode(monoid(e_a, e_b)).cpu().numpy()
        held_pred_additive = encoder.decode(e_a + e_b).cpu().numpy()
    held_sigma = np.ones_like(held_pred_monoid)
    monoid_int = conf_monoid.predict_intervals(held_pred_monoid, held_sigma)
    additive_int = conf_additive.predict_intervals(held_pred_additive, held_sigma)
    monoid_widths = np.mean(monoid_int.upper - monoid_int.lower, axis=-1)  # (n_held,)
    additive_widths = np.mean(additive_int.upper - additive_int.lower, axis=-1)

    # Also compute "magnitude of monoid-additive disagreement" — an alternative
    # ranker that uses the algebra's own non-additive prediction as the
    # information signal.
    disagreement = np.linalg.norm(held_pred_monoid - held_pred_additive, axis=-1)

    # Map held-out pair indices back to perturbation names for oracle scoring
    idx_to_name = {i: n for n, i in pert_to_idx.items()}
    held_pairs_named = [(idx_to_name[a], idx_to_name[b]) for (a, b) in held_pairs]
    held_set = {tuple(sorted(p)) for p in held_pairs_named}
    oracles_to_run = ["bliss", "linear_additive"]
    by_oracle = {}
    for oracle_name in oracles_to_run:
        oracle_synergy = define_oracle_synergy(
            singles_named, pairs_named,
            quantile=args.quantile, oracle=oracle_name,
        )
        oracle_in_held = oracle_synergy & held_set
        by_oracle[oracle_name] = {
            "n_oracle_synergy_total": len(oracle_synergy),
            "n_oracle_in_held": len(oracle_in_held),
            "recall_at_k": {},
        }
        for k in args.ks:
            sel_monoid = top_k_by_interval_width(monoid_widths, held_pairs_named, k=k)
            sel_additive = top_k_by_interval_width(additive_widths, held_pairs_named, k=k)
            sel_disagree = top_k_by_interval_width(disagreement, held_pairs_named, k=k)
            by_oracle[oracle_name]["recall_at_k"][str(k)] = {
                "monoid_width": recall_at_k(sel_monoid, oracle_in_held),
                "additive_width": recall_at_k(sel_additive, oracle_in_held),
                "monoid_minus_additive_disagreement": recall_at_k(sel_disagree, oracle_in_held),
            }
    # Backwards-compat: top-level fields = bliss-oracle results
    metrics = {
        "run_name": args.run_name,
        "n_held_pairs": len(held_pairs),
        "alpha": args.alpha,
        "ks": args.ks,
        "n_oracle_synergy_total": by_oracle["bliss"]["n_oracle_synergy_total"],
        "n_oracle_in_held": by_oracle["bliss"]["n_oracle_in_held"],
        "recall_at_k": by_oracle["bliss"]["recall_at_k"],
        "by_oracle": by_oracle,
    }

    out_file = run_dir / "active_pair_metrics.json"
    with open(out_file, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 72)
    print(f"Active-pair benchmark for '{args.run_name}'")
    print("=" * 72)
    for oracle_name, payload in by_oracle.items():
        print(f"  oracle={oracle_name}  n_held_pairs={len(held_pairs)}  "
              f"oracle_in_held={payload['n_oracle_in_held']}  "
              f"(quantile={args.quantile})")
        for k, r in payload["recall_at_k"].items():
            print(f"    k={k}: monoid_width={r['monoid_width']:.4f}  "
                  f"additive_width={r['additive_width']:.4f}  "
                  f"disagreement={r['monoid_minus_additive_disagreement']:.4f}")
    print(f"  output: {run_dir / 'active_pair_metrics.json'}")
    print("=" * 72)
    return 0




if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", type=str, default="norman_main")
    p.add_argument("--norman_h5ad", type=str,
                   default=str(REPO / "data" / "Norman_2019.h5ad"))
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--quantile", type=float, default=0.75)
    p.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20])
    p.add_argument("--min_calib", type=int, default=10)
    p.add_argument("--min_test", type=int, default=5)
    args = p.parse_args()
    sys.exit(main(args))
