"""Wk-2 empirical sanity check for the combinatorial identifiability theorem.

Sweep the fraction of observed pairs M / C(K,2) and measure
PerturbAlgebra recovery on held-out pairs vs. additive baseline. The theorem
asserts non-vacuous identifiability when M = Omega(K^{1+gamma}). For K=30:

    K^{1.0} = 30  pairs  ->  frac = 30/435  = 0.069
    K^{1.2} = 60  pairs  ->  frac = 60/435  = 0.138
    K^{1.5} = 164 pairs  ->  frac = 164/435 = 0.378
    K^{1.8} = 449 pairs  ->  exceeds C(K,2) = 435 (saturated)

Stopping rule (pre-reg Wk-2 kill):
  If recovery only emerges at observed_frac > C(K,2)^{-1} * K^{1.5} ~ 0.378,
  the theorem is empty in the regime we care about (M << K^2) and we kill
  -> pivot to CisCompose. If a meaningful recovery edge (delta_pearson > 0.05
  over additive) appears at frac corresponding to M <= K^{1.2}, the theorem is
  empirically supported in the useful regime.

Reusing exactly the SCM/algebra/training code paths from test2 keeps this
test comparable to the seed-0/1/2/42 numbers already in runs/.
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
from scipy.stats import pearsonr

import sys
REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))

from perturbalgebra.data.synthetic import (
    GroundTruthAlgebra,
    SyntheticPerturbSCM,
    generate_synthetic_dataset,
)
from perturbalgebra.loss.algebra import perturb_algebra_loss
from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_one(seed: int, observed_frac: float, K: int, G: int,
            cells_per_condition: int, embedding_dim: int, residual_hidden: int,
            steps: int, triples_per_step: int, lr: float,
            alpha: float, beta: float) -> dict:
    set_seed(seed)
    scm = SyntheticPerturbSCM(
        n_genes=G, n_perturbations=K,
        cells_per_condition=cells_per_condition,
        sparsity=0.10, noise_scale=0.5, seed=seed,
    ).build()
    algebra = GroundTruthAlgebra(mode="saturating", alpha=0.15)
    ds = generate_synthetic_dataset(
        scm, algebra,
        observed_pair_fraction=observed_frac,
        seed=seed,
    )
    n_obs = len(ds["observed_pairs"])
    n_held = len(ds["held_out_truth"])
    if n_obs == 0 or n_held == 0:
        return {
            "seed": seed, "observed_frac": observed_frac,
            "n_observed_pairs": n_obs, "n_held_out_pairs": n_held,
            "skipped": True, "reason": "empty observed or held-out set",
        }

    device = "cpu"

    singles_means_np = np.stack(
        [ds["singles"][k].mean(axis=0) for k in range(K)], axis=0
    )
    obs_pair_keys = list(ds["observed_pairs"].keys())
    obs_pair_means_np = np.stack(
        [ds["observed_pairs"][ab].mean(axis=0) for ab in obs_pair_keys], axis=0
    )
    singles_means = torch.tensor(singles_means_np, dtype=torch.float32, device=device)
    pair_indices = torch.tensor(obs_pair_keys, dtype=torch.long, device=device)
    pair_means = torch.tensor(obs_pair_means_np, dtype=torch.float32, device=device)
    synergy_latent = nn.Parameter(torch.zeros(len(obs_pair_keys), device=device))

    encoder = PerturbationEncoder(K, embedding_dim, G).to(device)
    monoid = CommutativeMonoid(embedding_dim, residual_hidden=residual_hidden).to(device)

    optim = torch.optim.AdamW(
        list(encoder.parameters()) + list(monoid.parameters()) + [synergy_latent],
        lr=lr, weight_decay=1e-4,
    )

    t0 = time.time()
    for _ in range(steps):
        triple_idx = np.array([
            random.sample(range(K), 3) for _ in range(triples_per_step)
        ])
        triples = torch.tensor(triple_idx, dtype=torch.long, device=device)
        out = perturb_algebra_loss(
            encoder, monoid, singles_means, pair_indices, pair_means,
            synergy_latent, triples, alpha=alpha, beta=beta,
        )
        optim.zero_grad()
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(monoid.parameters()), 1.0
        )
        optim.step()
    train_time = time.time() - t0

    held_out_keys = list(ds["held_out_truth"].keys())
    held_out_truth_np = np.stack([ds["held_out_truth"][ab] for ab in held_out_keys], axis=0)

    encoder.eval(); monoid.eval()
    with torch.no_grad():
        idx = torch.tensor(held_out_keys, dtype=torch.long, device=device)
        e_a = encoder.encode(idx[:, 0])
        e_b = encoder.encode(idx[:, 1])
        pred_monoid = encoder.decode(monoid(e_a, e_b)).cpu().numpy()
        pred_additive = encoder.decode(e_a + e_b).cpu().numpy()

    p_monoid = float(pearsonr(pred_monoid.flatten(), held_out_truth_np.flatten())[0])
    p_additive = float(pearsonr(pred_additive.flatten(), held_out_truth_np.flatten())[0])
    return {
        "seed": seed,
        "observed_frac": observed_frac,
        "n_observed_pairs": n_obs,
        "n_held_out_pairs": n_held,
        "all_possible_pairs": len(ds["all_pairs"]),
        "pearson_monoid": p_monoid,
        "pearson_additive": p_additive,
        "delta_pearson": p_monoid - p_additive,
        "residual_strength": float(monoid.residual_strength.detach().abs()),
        "training_time_sec": train_time,
        "skipped": False,
    }


def main(args):
    K = args.n_perturbations
    G = args.n_genes
    total_pairs = K * (K - 1) // 2

    # M-targets (number of observed pairs) at K^gamma for gamma in {1.0, 1.2, 1.5, 1.8}
    # plus the saturating endpoint at 95% of all pairs.
    gammas = [1.0, 1.2, 1.5, 1.8]
    m_targets = [int(round(K ** g)) for g in gammas]
    fracs = []
    labels = []
    for g, m in zip(gammas, m_targets):
        frac = min(0.95, m / total_pairs)
        fracs.append(frac)
        labels.append(f"K^{g}")
    fracs.append(0.95)
    labels.append("0.95 (saturated)")

    print(f"K = {K}, total possible pairs = {total_pairs}")
    print(f"Sweep targets:")
    for label, g, m, f in zip(labels[:-1], gammas, m_targets, fracs[:-1]):
        print(f"  {label}:  M={m:4d}  -> frac={f:.4f}")
    print(f"  {labels[-1]}: frac={fracs[-1]:.4f}")
    print(f"Seeds: {args.seeds}")
    print()

    sweep_results = []
    for f, label in zip(fracs, labels):
        for seed in args.seeds:
            print(f"[seed={seed}, {label}, frac={f:.4f}] training ...")
            r = run_one(
                seed=seed, observed_frac=f, K=K, G=G,
                cells_per_condition=args.cells_per_condition,
                embedding_dim=args.embedding_dim,
                residual_hidden=args.residual_hidden,
                steps=args.steps,
                triples_per_step=args.triples_per_step,
                lr=args.lr,
                alpha=args.alpha,
                beta=args.beta,
            )
            r["sweep_label"] = label
            sweep_results.append(r)
            if r.get("skipped"):
                print(f"  SKIPPED: {r['reason']}")
            else:
                print(f"  monoid={r['pearson_monoid']:.4f}  "
                      f"additive={r['pearson_additive']:.4f}  "
                      f"delta={r['delta_pearson']:+.4f}  "
                      f"residual={r['residual_strength']:.4f}  "
                      f"({r['training_time_sec']:.1f}s)")

    # Aggregate per (label, frac) over seeds
    from collections import defaultdict
    agg = defaultdict(list)
    for r in sweep_results:
        if not r.get("skipped"):
            agg[(r["sweep_label"], r["observed_frac"])].append(r)

    summary = []
    for (label, f), rs in agg.items():
        deltas = [r["delta_pearson"] for r in rs]
        monoids = [r["pearson_monoid"] for r in rs]
        additives = [r["pearson_additive"] for r in rs]
        summary.append({
            "label": label,
            "observed_frac": f,
            "n_seeds": len(rs),
            "mean_delta_pearson": float(np.mean(deltas)),
            "std_delta_pearson": float(np.std(deltas)),
            "mean_pearson_monoid": float(np.mean(monoids)),
            "mean_pearson_additive": float(np.mean(additives)),
            "n_observed_pairs_typical": rs[0]["n_observed_pairs"],
        })

    summary.sort(key=lambda x: x["observed_frac"])

    out_dir = REPO / "runs"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "wk2_recovery_curve.json"
    with open(out_file, "w") as f:
        json.dump({
            "config": vars(args),
            "K": K, "G": G, "total_pairs": total_pairs,
            "sweep_summary": summary,
            "raw_results": sweep_results,
        }, f, indent=2, default=str)

    # Pre-reg verdict
    USEFUL_REGIME_GAMMA = 1.2
    USEFUL_REGIME_LABEL = f"K^{USEFUL_REGIME_GAMMA}"
    KILL_GAMMA = 1.5
    KILL_LABEL = f"K^{KILL_GAMMA}"
    DELTA_THRESHOLD = 0.05  # meaningful improvement over additive

    print("\n" + "=" * 72)
    print("WK-2 RECOVERY CURVE SUMMARY")
    print("=" * 72)
    print(f"{'label':>20s}  {'frac':>7s}  {'M':>5s}  {'monoid':>8s}  "
          f"{'additive':>8s}  {'delta':>8s}  {'std':>7s}")
    for s in summary:
        print(f"{s['label']:>20s}  {s['observed_frac']:>7.4f}  "
              f"{s['n_observed_pairs_typical']:>5d}  "
              f"{s['mean_pearson_monoid']:>8.4f}  "
              f"{s['mean_pearson_additive']:>8.4f}  "
              f"{s['mean_delta_pearson']:>+8.4f}  "
              f"{s['std_delta_pearson']:>7.4f}")

    # Decide pre-reg verdict
    useful = next((s for s in summary if s["label"] == USEFUL_REGIME_LABEL), None)
    kill = next((s for s in summary if s["label"] == KILL_LABEL), None)
    print()
    if useful is not None:
        if useful["mean_delta_pearson"] > DELTA_THRESHOLD:
            verdict = (f"PASS at K^{USEFUL_REGIME_GAMMA}: mean delta "
                       f"{useful['mean_delta_pearson']:+.4f} > {DELTA_THRESHOLD}")
        elif kill is not None and kill["mean_delta_pearson"] > DELTA_THRESHOLD:
            verdict = (f"BORDERLINE: needs M ~ K^{KILL_GAMMA} "
                       f"(delta {kill['mean_delta_pearson']:+.4f}) -- "
                       f"theorem regime tight; sharpen scope before Wk-3.")
        else:
            verdict = (f"FAIL: recovery does not emerge at M <= K^{KILL_GAMMA}. "
                       f"Per pre-reg, kill PerturbAlgebra and pivot to CisCompose.")
    else:
        verdict = "INDETERMINATE: useful-regime label not found in sweep."
    print(f"VERDICT: {verdict}")
    print(f"Result file: {out_file}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n_genes", type=int, default=100)
    p.add_argument("--n_perturbations", type=int, default=30)
    p.add_argument("--cells_per_condition", type=int, default=500)
    p.add_argument("--embedding_dim", type=int, default=16)
    p.add_argument("--residual_hidden", type=int, default=64)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--triples_per_step", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.1)
    args = p.parse_args()
    sys.exit(main(args))
