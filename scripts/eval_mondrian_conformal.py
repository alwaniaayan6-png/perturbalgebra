#!/usr/bin/env python
"""Mondrian split-conformal evaluation on existing Norman 2019 runs.

E1 of the CAL-Perturb v3 plan. Loads existing checkpoints, predicts held-out
pairs, stratifies by Bliss-deviation quintile, runs per-stratum conformal
calibration at three nominal levels, and reports per-stratum coverage with
Clopper-Pearson 90% binomial CIs.

Output: runs/cal_perturb_mondrian_v1.json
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
from perturbalgebra.loss.mondrian import (
    bliss_deviation_magnitude,
    linear_additive_deviation_magnitude,
    stratify_by_quintile,
    mondrian_split_conformal,
    coverage_per_stratum_with_ci,
)

# Import the existing data loader from the training script
from train_norman import (  # type: ignore[import-not-found]
    load_norman_pop_means,
    load_replogle_pop_means,
    build_tensors,
)


def _rebuild_models(
    ckpt: dict, device: torch.device
) -> tuple[PerturbationEncoder, CommutativeMonoid, dict[str, int]]:
    cfg = ckpt["config"]
    K, G, d, H = cfg["K"], cfg["G"], cfg["embedding_dim"], cfg["residual_hidden"]
    encoder = PerturbationEncoder(K, d, G)
    encoder.load_state_dict(ckpt["encoder"])
    encoder.to(device).eval()
    monoid = CommutativeMonoid(d, residual_hidden=H)
    monoid.load_state_dict(ckpt["monoid"])
    monoid.to(device).eval()
    pert_to_idx = ckpt["pert_to_idx"]
    return encoder, monoid, pert_to_idx


@torch.no_grad()
def _predict_held_pairs(
    encoder: PerturbationEncoder,
    monoid: CommutativeMonoid,
    held_pairs: list[tuple[int, int]],
    device: torch.device,
) -> np.ndarray:
    if not held_pairs:
        return np.zeros((0,))
    a_idx = torch.tensor([p[0] for p in held_pairs], dtype=torch.long, device=device)
    b_idx = torch.tensor([p[1] for p in held_pairs], dtype=torch.long, device=device)
    e_a = encoder.encode(a_idx)
    e_b = encoder.encode(b_idx)
    g = monoid(e_a, e_b)
    pred = encoder.decode(g)
    return pred.cpu().numpy()


def _per_pair_scores(
    pred: np.ndarray, obs: np.ndarray, sigma: np.ndarray | None = None
) -> np.ndarray:
    """Non-conformity score per pair: max per-gene |y - mu| / sigma (joint head)."""
    if sigma is None:
        sigma = np.ones_like(pred)
    return np.max(np.abs(obs - pred) / sigma, axis=-1)


def _per_pair_widths(
    sigma: np.ndarray | None, n_pairs: int, q_alpha: float
) -> np.ndarray:
    if sigma is None:
        return np.full(n_pairs, 2.0 * q_alpha)
    return 2.0 * q_alpha * sigma.mean(axis=-1)


def _calib_test_split(
    n_pairs: int, seed: int, calib_frac: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 9000)
    perm = rng.permutation(n_pairs)
    n_calib = max(1, int(round(calib_frac * n_pairs)))
    return perm[:n_calib], perm[n_calib:]


def evaluate_seed(
    run_dir: Path,
    norman_h5ad: Path,
    seed: int,
    alphas: tuple[float, ...] = (0.05, 0.10, 0.20),
    observed_frac: float = 0.70,
    stratifier: str = "bliss",
    cohort: str = "norman",
) -> dict:
    ckpt_path = run_dir / "checkpoint.pt"
    if not ckpt_path.exists():
        return {"seed": seed, "status": "no_checkpoint"}
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    # Use the same seed used at training time to recover the train/held split
    train_seed = cfg.get("seed", seed)
    if cohort == "replogle":
        singles, pairs, gene_names, _ = load_replogle_pop_means(str(norman_h5ad))
    else:
        singles, pairs, gene_names, _ = load_norman_pop_means(str(norman_h5ad))
    # The Mondrian eval must reuse the same observed_frac the model was trained
    # with so the train/held split is reproducible; fall back to the script
    # default if the checkpoint did not record it.
    cfg_observed_frac = cfg.get("observed_frac", observed_frac)
    if cfg_observed_frac is not None:
        observed_frac = float(cfg_observed_frac)
    data = build_tensors(
        singles, pairs, n_genes=len(gene_names),
        observed_frac=observed_frac, seed=train_seed,
    )

    device = torch.device("cpu")
    encoder, monoid, pert_to_idx_ckpt = _rebuild_models(ckpt, device)

    # Sanity check: pert_to_idx mapping from checkpoint must match the loader's
    if data["pert_to_idx"] != pert_to_idx_ckpt:
        return {
            "seed": seed,
            "status": "pert_idx_mismatch",
            "note": "loader produced a different pert ordering than the checkpoint",
        }

    held_pairs = data["held_pairs"]
    held_means_np = data["held_means_np"]
    n_held = len(held_pairs)
    if n_held < 4:
        return {"seed": seed, "status": "too_few_held", "n_held": n_held}

    # Per-pair predictions
    pred = _predict_held_pairs(encoder, monoid, held_pairs, device)

    # Bliss-deviation strata: needs per-pair singles means + observed pair means
    singles_means_np = data["singles_means_np"]
    mu_A_per_pair = np.stack([singles_means_np[a] for (a, b) in held_pairs], axis=0)
    mu_B_per_pair = np.stack([singles_means_np[b] for (a, b) in held_pairs], axis=0)
    if stratifier == "bliss":
        deviation = bliss_deviation_magnitude(held_means_np, mu_A_per_pair, mu_B_per_pair)
    elif stratifier == "linear_additive":
        deviation = linear_additive_deviation_magnitude(held_means_np, mu_A_per_pair, mu_B_per_pair)
    else:
        raise ValueError(f"unknown stratifier '{stratifier}'")
    strata = stratify_by_quintile(deviation)

    # Non-conformity scores. Joint (max-per-gene) and marginal (per-gene-residual pooled).
    score_joint = _per_pair_scores(pred, held_means_np, sigma=None)
    score_marg_pool = np.abs(pred - held_means_np).flatten()  # per-gene flat
    # Marginal-per-gene Mondrian is heavier; we do joint Mondrian as primary
    # and report global marginal for reference.

    # 50/50 calibration/test split
    calib_idx, test_idx = _calib_test_split(n_held, seed=seed)

    results_per_alpha: dict[str, dict] = {}
    for alpha in alphas:
        cov = mondrian_split_conformal(
            calib_residuals=score_joint[calib_idx],
            calib_strata=strata[calib_idx],
            test_residuals=score_joint[test_idx],
            test_strata=strata[test_idx],
            test_sigma=None,
            alpha=alpha,
            min_per_stratum=3,
        )
        cov_with_ci = coverage_per_stratum_with_ci(cov, conf=0.90)
        # Also compute the global (non-Mondrian) coverage for comparison
        q_global = float(
            np.quantile(score_joint[calib_idx], 1.0 - alpha, method="higher")
        )
        global_cov = float((score_joint[test_idx] <= q_global).mean())
        # Per-stratum coverage if the GLOBAL quantile is applied to each stratum's
        # test points (the comparator for H3).
        global_per_stratum_coverage: dict[int, float] = {}
        test_strata_arr = strata[test_idx]
        test_scores = score_joint[test_idx]
        for s in range(5):
            mask = (test_strata_arr == s)
            if mask.any():
                global_per_stratum_coverage[int(s)] = float(
                    (test_scores[mask] <= q_global).mean()
                )
            else:
                global_per_stratum_coverage[int(s)] = float("nan")

        results_per_alpha[f"alpha_{alpha:.2f}"] = {
            "nominal": 1.0 - alpha,
            "global_coverage": global_cov,
            "global_q_alpha": q_global,
            "global_per_stratum_coverage": global_per_stratum_coverage,
            "per_stratum_n_test": cov.per_stratum_n_test,
            "per_stratum_n_calib": cov.per_stratum_n_calib,
            "per_stratum_coverage": cov.per_stratum_coverage,
            "per_stratum_q_alpha": cov.per_stratum_q_alpha,
            "per_stratum_width": cov.per_stratum_width,
            "fallback_strata": cov.fallback_strata,
            "per_stratum_clopper_pearson_90ci": {
                k: {"coverage": v[0], "ci_lo": v[1][0], "ci_hi": v[1][1]}
                for k, v in cov_with_ci.items()
            },
        }

    return {
        "seed": seed,
        "status": "ok",
        "train_seed": train_seed,
        "n_held": n_held,
        "n_calib": int(len(calib_idx)),
        "n_test": int(len(test_idx)),
        "bliss_deviation_quintile_edges": np.quantile(
            deviation, [0.2, 0.4, 0.6, 0.8]
        ).tolist(),
        "per_alpha": results_per_alpha,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", type=str, default="norman",
                        choices=["norman", "replogle"])
    parser.add_argument("--norman-h5ad", type=Path, default=ROOT / "data" / "Norman_2019.h5ad",
                        help="Path to cohort h5ad. With --cohort replogle, set this to the "
                             "output of prep_replogle_2020.py.")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 42])
    parser.add_argument(
        "--run-prefix", type=str, default="norman_seed",
        help="Subdir prefix, e.g. norman_seed or norman_main",
    )
    parser.add_argument(
        "--run-suffix", type=str, default="",
        help="Subdir suffix appended after the seed number, e.g. '_steps2000_d32' "
             "for the Modal 30-seed sweep.",
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "runs" / "cal_perturb_mondrian_v1.json"
    )
    parser.add_argument(
        "--stratifier", type=str, default="bliss",
        choices=["bliss", "linear_additive"],
        help="Stratification variable for the Mondrian conformal head.",
    )
    args = parser.parse_args()

    per_seed: list[dict] = []
    for seed in args.seeds:
        if args.run_prefix == "norman_main":
            run_dir = args.runs_dir / "norman_main"
        elif (seed == 42
              and not args.run_suffix
              and not (args.runs_dir / f"{args.run_prefix}42").exists()):
            # Legacy convention: seed=42 lives at `norman_main/` not `norman_seed42/`.
            run_dir = args.runs_dir / "norman_main"
        else:
            run_dir = args.runs_dir / f"{args.run_prefix}{seed}{args.run_suffix}"
        if not run_dir.exists():
            per_seed.append({"seed": seed, "status": "missing_run_dir", "run_dir": str(run_dir)})
            continue
        try:
            res = evaluate_seed(
                run_dir, args.norman_h5ad, seed,
                stratifier=args.stratifier, cohort=args.cohort,
            )
        except Exception as e:
            res = {"seed": seed, "status": "error", "error": repr(e), "run_dir": str(run_dir)}
        per_seed.append(res)

    out = {
        "tool": "eval_mondrian_conformal.py",
        "version": 1,
        "cohort": args.cohort,
        "norman_h5ad": str(args.norman_h5ad),
        "alphas": [0.05, 0.10, 0.20],
        "stratifier": args.stratifier,
        "method": (
            f"Mondrian split conformal, {args.stratifier}-deviation quintile stratification"
        ),
        "per_seed": per_seed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
