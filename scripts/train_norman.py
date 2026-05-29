"""Train PerturbAlgebra on real Norman 2019 data (local; CPU or single GPU).

Reads `data/Norman_2019.h5ad`, builds singles + observed pairs + held-out pairs
splits, trains encoder+monoid+synergy with the 3-term loss, and writes
`runs/norman/{checkpoint.pt, history.json, eval_metrics.json}`.

This is the local-runnable counterpart to `scripts/modal_train_norman.py`, which
wraps the same training body in Modal infrastructure for GPU acceleration on
larger configs.

Cost note: local CPU run is free. For Modal GPU launches, see
`modal_train_norman.py` and review estimated cost first.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr

import sys
REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))

from perturbalgebra.loss.algebra import perturb_algebra_loss
from perturbalgebra.loss.conformal import (
    SplitConformal,
    SplitConformalMarginal,
    empirical_marginal_coverage,
    empirical_joint_coverage,
)
from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid
from perturbalgebra.model.sigma_head import SigmaHead


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_norman_pop_means(h5ad_path: str, control_labels=None,
                          min_cells: int = 5):
    """Load Norman 2019 and return per-perturbation control-subtracted population
    means as numpy arrays.

    Returns:
        singles: dict {pert_name -> np.ndarray (n_genes,)}
        pairs: dict {(name_a, name_b) -> np.ndarray (n_genes,)}, where (a, b) is
            sorted alphabetically and both a and b have a registered single.
        gene_names: list[str] of length n_genes
        n_cells_per_pert: dict {label -> int} for diagnostics
    """
    import anndata as ad
    if control_labels is None:
        control_labels = {"non-targeting", "control", "ctrl", "NT", "nan", "None"}

    print(f"Loading {h5ad_path} ...", flush=True)
    adata = ad.read_h5ad(h5ad_path)
    n_genes = adata.shape[1]
    print(f"  {adata.shape[0]} cells, {n_genes} genes", flush=True)

    # Find perturbation column
    pert_col = None
    for c in ["perturbation", "perturbation_name", "perturbation_label", "guide_identity"]:
        if c in adata.obs.columns:
            pert_col = c; break
    if pert_col is None:
        raise ValueError(f"No perturbation column in {list(adata.obs.columns)}")

    pert_series = adata.obs[pert_col].astype(str)
    if "nperts" not in adata.obs.columns:
        raise ValueError("Need 'nperts' column to classify singles vs combos")
    nperts = adata.obs["nperts"].to_numpy()

    is_control = pert_series.isin(control_labels).to_numpy()
    if is_control.sum() == 0:
        is_control = adata.obs[pert_col].isna().to_numpy()
    if is_control.sum() == 0:
        raise ValueError("No control cells identifiable")
    control_mean = np.asarray(adata.X[is_control].mean(axis=0)).flatten()
    print(f"  control: {int(is_control.sum())} cells", flush=True)

    n_cells_per_pert = {}
    singles: dict[str, np.ndarray] = {}
    for pert_name in pert_series.dropna().unique():
        if pert_name in control_labels:
            continue
        mask = ((pert_series == pert_name).to_numpy()) & (nperts == 1)
        c = int(mask.sum())
        if c < min_cells:
            continue
        n_cells_per_pert[pert_name] = c
        singles[pert_name] = np.asarray(adata.X[mask].mean(axis=0)).flatten() - control_mean

    pairs: dict[tuple[str, str], np.ndarray] = {}
    for pert_name in pert_series.dropna().unique():
        if pert_name in control_labels:
            continue
        mask = ((pert_series == pert_name).to_numpy()) & (nperts == 2)
        c = int(mask.sum())
        if c < min_cells:
            continue
        parts = str(pert_name).split("_")
        if len(parts) != 2:
            continue
        a_name, b_name = parts[0].strip(), parts[1].strip()
        if a_name not in singles or b_name not in singles or a_name == b_name:
            continue
        n_cells_per_pert[pert_name] = c
        key = tuple(sorted([a_name, b_name]))
        pairs[key] = np.asarray(adata.X[mask].mean(axis=0)).flatten() - control_mean

    gene_names = list(adata.var_names)
    print(f"  loaded {len(singles)} singles, {len(pairs)} combos with both singles registered",
          flush=True)
    return singles, pairs, gene_names, n_cells_per_pert


def load_replogle_pop_means(h5ad_path: str):
    """Load a Replogle 2020 pop-mean h5ad (the output of prep_replogle_2020.py)
    and return the same (singles, pairs, gene_names, n_cells_per_pert) tuple
    as load_norman_pop_means.

    Expects obs columns: perturbation, gene_A, gene_B, nperts, n_cells. Rows are
    one per perturbation (singles + pairs). Cell counts are read from n_cells.
    """
    import anndata as ad
    print(f"Loading {h5ad_path} ...", flush=True)
    adata = ad.read_h5ad(h5ad_path)
    if not adata.var_names.is_unique:
        adata.var_names_make_unique()
    obs = adata.obs
    needed = {"perturbation", "gene_A", "gene_B", "nperts", "n_cells"}
    missing = needed - set(obs.columns)
    if missing:
        raise ValueError(f"Replogle h5ad missing obs columns: {missing}")
    gene_names = list(adata.var_names)
    n_genes = len(gene_names)

    singles: dict = {}
    pairs: dict = {}
    n_cells_per_pert: dict = {}
    for i, row in obs.iterrows():
        vec = np.asarray(adata.X[obs.index.get_loc(i)]).flatten().astype(np.float32)
        nperts = int(row["nperts"])
        n_cells_per_pert[str(row["perturbation"])] = int(row["n_cells"])
        if nperts == 1:
            name = str(row["gene_A"]) if not (
                isinstance(row.get("gene_A"), float) and np.isnan(row.get("gene_A"))
            ) else str(row["perturbation"])
            singles[name] = vec
        elif nperts == 2:
            a = str(row["gene_A"])
            b = str(row["gene_B"])
            key = tuple(sorted([a, b]))
            pairs[key] = vec
    # Keep only pairs whose both singles are registered.
    pairs = {k: v for k, v in pairs.items() if k[0] in singles and k[1] in singles}
    print(f"  loaded {len(singles)} singles, {len(pairs)} combos with both singles registered, "
          f"{n_genes} genes", flush=True)
    return singles, pairs, gene_names, n_cells_per_pert


def build_tensors(singles: dict, pairs: dict, n_genes: int,
                  observed_frac: float, seed: int):
    """Build training tensors and a held-out pair set."""
    rng = np.random.default_rng(seed)
    pert_names = sorted(singles.keys())
    pert_to_idx = {n: i for i, n in enumerate(pert_names)}
    K = len(pert_names)

    singles_means_np = np.stack([singles[n] for n in pert_names], axis=0)

    pair_keys_named = sorted(pairs.keys())
    pair_idx_pairs = [(pert_to_idx[a], pert_to_idx[b]) for (a, b) in pair_keys_named]

    n_pairs_total = len(pair_idx_pairs)
    n_obs = max(1, int(round(observed_frac * n_pairs_total)))
    perm = rng.permutation(n_pairs_total)
    obs_idx = perm[:n_obs]; held_idx = perm[n_obs:]
    obs_pairs = [pair_idx_pairs[i] for i in obs_idx]
    obs_means = np.stack([pairs[pair_keys_named[i]] for i in obs_idx], axis=0)
    held_pairs = [pair_idx_pairs[i] for i in held_idx]
    held_means = np.stack([pairs[pair_keys_named[i]] for i in held_idx], axis=0) \
        if len(held_idx) > 0 else np.zeros((0, n_genes))

    return {
        "K": K, "G": n_genes, "pert_names": pert_names, "pert_to_idx": pert_to_idx,
        "singles_means_np": singles_means_np.astype(np.float32),
        "obs_pairs": obs_pairs,
        "obs_means_np": obs_means.astype(np.float32),
        "held_pairs": held_pairs,
        "held_means_np": held_means.astype(np.float32),
        "pair_keys_named": pair_keys_named,
        "obs_idx": obs_idx.tolist(), "held_idx": held_idx.tolist(),
    }


def train_one_run(data: dict, embedding_dim: int, residual_hidden: int,
                  steps: int, triples_per_step: int, lr: float,
                  alpha_assoc: float, beta_synergy: float,
                  device: str, seed: int, log_every: int = 100,
                  use_sigma_head: bool = False, gamma_nll: float = 0.1):
    set_seed(seed)
    K, G = data["K"], data["G"]
    singles_means = torch.tensor(data["singles_means_np"], dtype=torch.float32, device=device)
    obs_pair_indices = torch.tensor(data["obs_pairs"], dtype=torch.long, device=device)
    obs_pair_means = torch.tensor(data["obs_means_np"], dtype=torch.float32, device=device)
    synergy_latent = nn.Parameter(torch.zeros(len(data["obs_pairs"]), device=device))

    encoder = PerturbationEncoder(K, embedding_dim, G).to(device)
    monoid = CommutativeMonoid(embedding_dim, residual_hidden=residual_hidden).to(device)
    sigma_head = SigmaHead(embedding_dim, G, hidden=128).to(device) if use_sigma_head else None

    optim_params = list(encoder.parameters()) + list(monoid.parameters()) + [synergy_latent]
    if sigma_head is not None:
        optim_params += list(sigma_head.parameters())
    optim = torch.optim.AdamW(optim_params, lr=lr, weight_decay=1e-4)

    history = []
    t0 = time.time()
    # Warmup: do not turn on heteroscedastic NLL until the mean predictor has
    # learned reasonable values, otherwise sigma chases noise and diverges.
    nll_warmup_steps = steps // 4
    for step in range(steps):
        triple_idx = np.array([random.sample(range(K), 3) for _ in range(triples_per_step)])
        triples = torch.tensor(triple_idx, dtype=torch.long, device=device)
        gamma_eff = gamma_nll if (sigma_head is not None and step >= nll_warmup_steps) else 0.0
        out = perturb_algebra_loss(
            encoder, monoid, singles_means, obs_pair_indices, obs_pair_means,
            synergy_latent, triples, alpha=alpha_assoc, beta=beta_synergy,
            sigma_head=sigma_head, gamma_nll=gamma_eff,
        )
        optim.zero_grad()
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(monoid.parameters()), 1.0,
        )
        optim.step()
        if step % log_every == 0 or step == steps - 1:
            entry = {
                "step": step, "elapsed_sec": time.time() - t0,
                "total": float(out["total"]),
                "recon_singles": float(out["recon_singles"]),
                "recon_pairs": float(out["recon_pairs"]),
                "assoc": float(out["assoc"]), "synergy": float(out["synergy"]),
                "residual_strength": float(monoid.residual_strength.detach().abs()),
            }
            history.append(entry)
            print(f"  step {step:5d}: total={entry['total']:.4f} "
                  f"recon_s={entry['recon_singles']:.4f} recon_p={entry['recon_pairs']:.4f} "
                  f"assoc={entry['assoc']:.4f} syn={entry['synergy']:.4f} "
                  f"r_strength={entry['residual_strength']:.4f}", flush=True)
    train_time = time.time() - t0

    # Held-out evaluation
    encoder.eval(); monoid.eval()
    if sigma_head is not None:
        sigma_head.eval()
    eval_metrics: dict = {"train_time_sec": train_time, "steps": steps,
                          "use_sigma_head": use_sigma_head}
    if len(data["held_pairs"]) > 0:
        held_pair_indices = torch.tensor(data["held_pairs"], dtype=torch.long, device=device)
        held_means = torch.tensor(data["held_means_np"], dtype=torch.float32, device=device)
        with torch.no_grad():
            e_a = encoder.encode(held_pair_indices[:, 0])
            e_b = encoder.encode(held_pair_indices[:, 1])
            pred_monoid = encoder.decode(monoid(e_a, e_b)).cpu().numpy()
            pred_additive = encoder.decode(e_a + e_b).cpu().numpy()
            held_truth = held_means.cpu().numpy()

        p_monoid = float(pearsonr(pred_monoid.flatten(), held_truth.flatten())[0])
        p_additive = float(pearsonr(pred_additive.flatten(), held_truth.flatten())[0])
        per_pair_p_monoid = [
            float(pearsonr(pred_monoid[i], held_truth[i])[0])
            for i in range(len(data["held_pairs"]))
        ]
        per_pair_p_additive = [
            float(pearsonr(pred_additive[i], held_truth[i])[0])
            for i in range(len(data["held_pairs"]))
        ]
        eval_metrics.update({
            "n_held_pairs": len(data["held_pairs"]),
            "pearson_monoid_overall": p_monoid,
            "pearson_additive_overall": p_additive,
            "delta_pearson": p_monoid - p_additive,
            "median_per_pair_pearson_monoid": float(np.median(per_pair_p_monoid)),
            "median_per_pair_pearson_additive": float(np.median(per_pair_p_additive)),
            "p25_per_pair_pearson_monoid": float(np.percentile(per_pair_p_monoid, 25)),
        })

        # Split-conformal head with constant sigma=1 (model has no per-pair sigma
        # output; absolute-residual conformal is the right baseline). Use last
        # 20% of observed pairs as the calibration split.
        n_obs = len(data["obs_pairs"])
        if n_obs >= 20:
            n_cal = max(10, int(0.2 * n_obs))
            cal_idx = list(range(n_obs - n_cal, n_obs))
            with torch.no_grad():
                cal_pair_indices = torch.tensor(
                    [data["obs_pairs"][i] for i in cal_idx],
                    dtype=torch.long, device=device,
                )
                cal_e_a = encoder.encode(cal_pair_indices[:, 0])
                cal_e_b = encoder.encode(cal_pair_indices[:, 1])
                cal_pred = encoder.decode(monoid(cal_e_a, cal_e_b)).cpu().numpy()
                cal_truth = data["obs_means_np"][cal_idx]
            # Per-pair sigma if head exists, else constant
            if sigma_head is not None:
                with torch.no_grad():
                    cal_e_a_t = encoder.encode(torch.tensor(
                        [data["obs_pairs"][i][0] for i in cal_idx],
                        dtype=torch.long, device=device))
                    cal_e_b_t = encoder.encode(torch.tensor(
                        [data["obs_pairs"][i][1] for i in cal_idx],
                        dtype=torch.long, device=device))
                    cal_sigma = sigma_head.sigma(cal_e_a_t, cal_e_b_t).cpu().numpy()
                    held_e_a = encoder.encode(held_pair_indices[:, 0])
                    held_e_b = encoder.encode(held_pair_indices[:, 1])
                    test_sigma = sigma_head.sigma(held_e_a, held_e_b).cpu().numpy()
            else:
                cal_sigma = np.ones_like(cal_pred)
                test_sigma = np.ones_like(pred_monoid)
            # Marginal head
            conf = SplitConformalMarginal()
            conf.calibrate(cal_pred, cal_sigma, cal_truth, alpha=0.10)
            intervals = conf.predict_intervals(pred_monoid, test_sigma)
            covered = empirical_marginal_coverage(intervals, held_truth)
            width = float(np.mean(intervals.upper - intervals.lower))
            eval_metrics["conformal_alpha"] = 0.10
            eval_metrics["conformal_target_coverage"] = 0.90
            eval_metrics["conformal_empirical_marginal_coverage"] = float(covered)
            eval_metrics["conformal_mean_interval_width"] = width
            eval_metrics["conformal_q_per_gene_mean"] = float(intervals.q_alpha)
            # Joint head with the same sigma source
            joint_conf = SplitConformal()
            joint_conf.calibrate(cal_pred, cal_sigma, cal_truth, alpha=0.10)
            joint_intervals = joint_conf.predict_intervals(pred_monoid, test_sigma)
            eval_metrics["conformal_joint_marginal_coverage"] = empirical_marginal_coverage(joint_intervals, held_truth)
            eval_metrics["conformal_joint_joint_coverage"] = empirical_joint_coverage(joint_intervals, held_truth)
            eval_metrics["conformal_joint_mean_width"] = float(np.mean(joint_intervals.upper - joint_intervals.lower))
            eval_metrics["conformal_joint_q_alpha"] = float(joint_conf.q_alpha)

    state = {
        "encoder": encoder.state_dict(),
        "monoid": monoid.state_dict(),
        "synergy_latent": synergy_latent.detach().cpu(),
        "config": {
            "K": K, "G": G, "embedding_dim": embedding_dim,
            "residual_hidden": residual_hidden, "steps": steps,
            "triples_per_step": triples_per_step, "lr": lr,
            "alpha_assoc": alpha_assoc, "beta_synergy": beta_synergy, "seed": seed,
            "observed_frac": data.get("observed_frac"),
            "use_sigma_head": use_sigma_head, "gamma_nll": gamma_nll,
        },
        "pert_to_idx": data["pert_to_idx"],
    }
    if sigma_head is not None:
        state["sigma_head"] = sigma_head.state_dict()
    return state, history, eval_metrics


def main(args):
    out_dir = REPO / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {out_dir}", flush=True)

    cohort = getattr(args, "cohort", "norman")
    if cohort == "replogle":
        singles, pairs, gene_names, n_cells_per_pert = load_replogle_pop_means(args.norman_h5ad)
    else:
        singles, pairs, gene_names, n_cells_per_pert = load_norman_pop_means(args.norman_h5ad)
    if len(singles) < 10 or len(pairs) < 10:
        raise RuntimeError(
            f"Too few perturbations after filtering: {len(singles)} singles, {len(pairs)} pairs"
        )
    n_genes = len(gene_names)

    data = build_tensors(singles, pairs, n_genes, args.observed_frac, args.seed)
    data["observed_frac"] = args.observed_frac  # propagate so checkpoint records it
    print(f"K={data['K']}, G={data['G']}, observed_pairs={len(data['obs_pairs'])}, "
          f"held_out_pairs={len(data['held_pairs'])}", flush=True)

    device = args.device
    state, history, eval_metrics = train_one_run(
        data, args.embedding_dim, args.residual_hidden,
        args.steps, args.triples_per_step, args.lr,
        args.alpha_assoc, args.beta_synergy,
        device=device, seed=args.seed, log_every=args.log_every,
        use_sigma_head=args.use_sigma_head, gamma_nll=args.gamma_nll,
    )

    torch.save(state, out_dir / "checkpoint.pt")
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Norman training run '{args.run_name}' complete")
    print("=" * 60)
    for k, v in eval_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
    print(f"  outputs: {out_dir}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", type=str, default="norman",
                   choices=["norman", "replogle"],
                   help="Which cohort loader to use. 'replogle' expects the h5ad "
                        "produced by prep_replogle_2020.py.")
    p.add_argument("--norman_h5ad", type=str,
                   default=str(REPO / "data" / "Norman_2019.h5ad"),
                   help="Path to the cohort h5ad (Norman_2019 default; "
                        "use --cohort replogle to switch loader).")
    p.add_argument("--run_name", type=str, default="norman_default")
    p.add_argument("--device", type=str, default="cpu",
                   choices=["cpu", "cuda", "mps"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--observed_frac", type=float, default=0.70,
                   help="Fraction of combos used as training pairs (rest is held-out).")
    p.add_argument("--embedding_dim", type=int, default=32)
    p.add_argument("--residual_hidden", type=int, default=128)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--triples_per_step", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--alpha_assoc", type=float, default=0.5)
    p.add_argument("--beta_synergy", type=float, default=0.1)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--use_sigma_head", action="store_true",
                   help="Train a per-pair learned sigma head + heteroscedastic NLL.")
    p.add_argument("--gamma_nll", type=float, default=0.1,
                   help="Weight on the heteroscedastic NLL term (only if --use_sigma_head).")
    args = p.parse_args()
    sys.exit(main(args))
