"""Local-runnable conformal-calibration experiment.

Reads a trained checkpoint from runs/{run_name}/checkpoint.pt, splits the
held-out pairs into a calibration set and a final-test set, fits both joint
and per-gene-marginal split conformal heads, and reports empirical coverage.

This is the calibration counterpart to scripts/modal_calibrate_tahoe.py:
- Local: uses Norman 2019 held-out pairs as the calibration source.
- Modal: optionally swaps Norman for a Tahoe-100M slice when the data volume
  contains tahoe_slice.h5ad.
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

from perturbalgebra.loss.conformal import (
    SplitConformal, SplitConformalMarginal,
    empirical_marginal_coverage, empirical_joint_coverage,
)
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


def build_norman_held_out(h5ad_path: Path, pert_to_idx: dict,
                           observed_frac_for_train: float,
                           seed_used_for_split: int):
    """Reconstruct the same train/held-out split that was used in training, then
    return the held-out (pair_indices, pair_means)."""
    sys.path.insert(0, str(REPO / "scripts"))
    from train_norman import load_norman_pop_means, build_tensors
    singles, pairs, gene_names, _ = load_norman_pop_means(str(h5ad_path))
    n_genes = len(gene_names)
    data = build_tensors(singles, pairs, n_genes,
                         observed_frac_for_train, seed_used_for_split)
    return data


def main(args):
    run_dir = REPO / "runs" / args.run_name
    if not run_dir.exists():
        raise SystemExit(f"Run dir not found: {run_dir}")
    encoder, monoid, cfg, pert_to_idx = load_checkpoint(run_dir)

    # IMPORTANT: build_norman_held_out reconstructs the SAME train/held-out
    # split that train_norman.py used. The split uses (observed_frac_for_train,
    # seed). train_norman doesn't store observed_frac in the checkpoint config
    # historically, so we accept it as a CLI arg with a default matching the
    # train_norman default of 0.70.
    train_observed_frac = cfg.get("observed_frac", args.train_observed_frac)
    data = build_norman_held_out(
        Path(args.norman_h5ad),
        pert_to_idx,
        train_observed_frac,
        cfg["seed"],
    )

    # Re-split held-out into calibration vs final-test per the conformal protocol
    held_pairs = data["held_pairs"]
    held_means = data["held_means_np"]
    rng = np.random.default_rng(args.calib_seed)
    n_held = len(held_pairs)
    if n_held < args.min_calib + args.min_test:
        raise SystemExit(
            f"Not enough held-out pairs for calib+test split: have {n_held}, "
            f"need >= {args.min_calib + args.min_test}"
        )
    perm = rng.permutation(n_held)
    n_cal = max(args.min_calib, int(round(args.calib_frac * n_held)))
    cal_idx = perm[:n_cal].tolist()
    test_idx = perm[n_cal:].tolist()

    with torch.no_grad():
        idx_t = torch.tensor(held_pairs, dtype=torch.long)
        e_a = encoder.encode(idx_t[:, 0])
        e_b = encoder.encode(idx_t[:, 1])
        all_pred = encoder.decode(monoid(e_a, e_b)).cpu().numpy()
    cal_pred = all_pred[cal_idx]; cal_truth = held_means[cal_idx]
    test_pred = all_pred[test_idx]; test_truth = held_means[test_idx]
    cal_sigma = np.ones_like(cal_pred); test_sigma = np.ones_like(test_pred)

    results = {
        "run_name": args.run_name,
        "n_calib": len(cal_idx), "n_test": len(test_idx),
        "alphas": {},
    }
    for alpha in args.alphas:
        target_cov = 1 - alpha
        # Joint
        joint = SplitConformal()
        joint.calibrate(cal_pred, cal_sigma, cal_truth, alpha=alpha)
        joint_int = joint.predict_intervals(test_pred, test_sigma)
        joint_marg_cov = empirical_marginal_coverage(joint_int, test_truth)
        joint_joint_cov = empirical_joint_coverage(joint_int, test_truth)
        # Marginal
        marg = SplitConformalMarginal()
        marg.calibrate(cal_pred, cal_sigma, cal_truth, alpha=alpha)
        marg_int = marg.predict_intervals(test_pred, test_sigma)
        marg_marg_cov = empirical_marginal_coverage(marg_int, test_truth)
        marg_joint_cov = empirical_joint_coverage(marg_int, test_truth)
        results["alphas"][f"{alpha:.2f}"] = {
            "target_coverage": target_cov,
            "joint": {
                "q_alpha": joint.q_alpha,
                "empirical_marginal_coverage": joint_marg_cov,
                "empirical_joint_coverage": joint_joint_cov,
                "mean_interval_width": float(np.mean(joint_int.upper - joint_int.lower)),
            },
            "marginal": {
                "q_per_gene_mean": float(marg.q_per_gene.mean()),
                "empirical_marginal_coverage": marg_marg_cov,
                "empirical_joint_coverage": marg_joint_cov,
                "mean_interval_width": float(np.mean(marg_int.upper - marg_int.lower)),
            },
        }

    out_file = run_dir / "calibration_metrics.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 72)
    print(f"Conformal calibration on '{args.run_name}'")
    print("=" * 72)
    print(f"  n_calib={len(cal_idx)}, n_test={len(test_idx)}")
    for a, r in results["alphas"].items():
        print(f"  alpha={a} (target={r['target_coverage']:.2f}):")
        print(f"    joint:    marg_cov={r['joint']['empirical_marginal_coverage']:.4f}  "
              f"joint_cov={r['joint']['empirical_joint_coverage']:.4f}  "
              f"width={r['joint']['mean_interval_width']:.4f}  "
              f"q={r['joint']['q_alpha']:.4f}")
        print(f"    marginal: marg_cov={r['marginal']['empirical_marginal_coverage']:.4f}  "
              f"joint_cov={r['marginal']['empirical_joint_coverage']:.4f}  "
              f"width={r['marginal']['mean_interval_width']:.4f}  "
              f"q_mean={r['marginal']['q_per_gene_mean']:.4f}")
    print(f"  output: {out_file}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", type=str, default="norman_main")
    p.add_argument("--norman_h5ad", type=str,
                   default=str(REPO / "data" / "Norman_2019.h5ad"))
    p.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    p.add_argument("--calib_frac", type=float, default=0.5)
    p.add_argument("--min_calib", type=int, default=10)
    p.add_argument("--min_test", type=int, default=10)
    p.add_argument("--calib_seed", type=int, default=2026)
    p.add_argument("--train_observed_frac", type=float, default=0.70,
                   help="The observed_frac used at training time (must match "
                        "train_norman --observed_frac so the split is reconstructed).")
    args = p.parse_args()
    sys.exit(main(args))
