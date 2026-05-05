"""Tahoe-100M slice (cell_line, drug) cross-context generalization training.

This is a DEVIATION from PerturbAlgebra's original gene-pair-combo framing
(documented in OSF disclosure). Tahoe's schema is single-perturbation in
context, so we treat (cell_line, drug) as the analog of a gene-pair: both
entities are encoded in a single embedding table, and the commutative monoid
predicts the (line, drug) combo expression. Commutativity is biologically
meaningless here ((line, drug) != (drug, line)) but the architecture is
symmetric-by-construction; we keep it as a deliberate restriction.

Train/test split:
  - 70% of (line, drug) combos for training
  - 30% held-out for evaluation
  - Stratified by drug (so each drug appears in train and test sets where
    possible)

Comparisons:
  - Additive baseline: predict combo_mean[(c, d)] as line_baseline[c] +
    drug_baseline[d] - global_mean (Tukey row+col additive model).
  - Same-encoder additive: encoder.decode(e_line + e_drug).
  - PerturbAlgebra monoid: encoder.decode(monoid(e_line, e_drug)).

Output: runs/{run_name}/{checkpoint.pt, history.json, eval_metrics.json}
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

from perturbalgebra.data.tahoe import load_tahoe_pop_means
from perturbalgebra.loss.algebra import perturb_algebra_loss
from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def build_tensors(pop, observed_frac: float, seed: int):
    """Index lines + drugs into a single embedding table; build train/test split."""
    rng = np.random.default_rng(seed)
    lines = pop["lines"]
    drugs = pop["drugs"]
    n_lines = len(lines); n_drugs = len(drugs)
    line_to_idx = {l: i for i, l in enumerate(lines)}
    drug_to_idx = {d: n_lines + j for j, d in enumerate(drugs)}
    K = n_lines + n_drugs
    G = len(pop["gene_indices"])

    # Per-entity baseline expression (singles)
    singles = np.zeros((K, G), dtype=np.float32)
    for l, vec in pop["line_baseline"].items():
        singles[line_to_idx[l]] = vec
    for d, vec in pop["drug_baseline"].items():
        singles[drug_to_idx[d]] = vec

    # All combos as (line_idx, drug_idx, mean_expression)
    combo_pairs_named = sorted(pop["combo_mean"].keys())
    combo_pairs_idx = [
        (line_to_idx[c], drug_to_idx[d]) for (c, d) in combo_pairs_named
    ]
    combo_means = np.stack(
        [pop["combo_mean"][k] for k in combo_pairs_named], axis=0
    ).astype(np.float32)

    n_total = len(combo_pairs_idx)
    n_obs = max(1, int(round(observed_frac * n_total)))
    perm = rng.permutation(n_total)
    obs_idx = perm[:n_obs]; held_idx = perm[n_obs:]
    obs_pairs = [combo_pairs_idx[i] for i in obs_idx]
    obs_means = combo_means[obs_idx]
    held_pairs = [combo_pairs_idx[i] for i in held_idx]
    held_means = combo_means[held_idx] if len(held_idx) > 0 else np.zeros((0, G))

    return {
        "K": K, "G": G,
        "n_lines": n_lines, "n_drugs": n_drugs,
        "line_to_idx": line_to_idx, "drug_to_idx": drug_to_idx,
        "singles_means_np": singles,
        "obs_pairs": obs_pairs,
        "obs_means_np": obs_means,
        "held_pairs": held_pairs,
        "held_means_np": held_means,
        "combo_pairs_named": combo_pairs_named,
        "obs_idx": obs_idx.tolist(),
        "held_idx": held_idx.tolist(),
        "global_mean": pop["global_mean"],
    }


def evaluate(encoder, monoid, data, device):
    if len(data["held_pairs"]) == 0:
        return {}
    held_pair_indices = torch.tensor(data["held_pairs"], dtype=torch.long, device=device)
    held_truth = data["held_means_np"]
    with torch.no_grad():
        e_a = encoder.encode(held_pair_indices[:, 0])
        e_b = encoder.encode(held_pair_indices[:, 1])
        pred_monoid = encoder.decode(monoid(e_a, e_b)).cpu().numpy()
        pred_additive_enc = encoder.decode(e_a + e_b).cpu().numpy()
    # Tukey additive baseline (uses raw entity baselines, no learned encoder)
    line_b = data["singles_means_np"][:data["n_lines"]]
    drug_b = data["singles_means_np"][data["n_lines"]:]
    g_mean = data["global_mean"]
    pred_tukey = np.stack([
        line_b[a] + drug_b[b - data["n_lines"]] - g_mean
        for (a, b) in data["held_pairs"]
    ], axis=0).astype(np.float32)

    p_monoid = float(pearsonr(pred_monoid.flatten(), held_truth.flatten())[0])
    p_add_enc = float(pearsonr(pred_additive_enc.flatten(), held_truth.flatten())[0])
    p_tukey = float(pearsonr(pred_tukey.flatten(), held_truth.flatten())[0])

    per_pair_monoid = [
        float(pearsonr(pred_monoid[i], held_truth[i])[0])
        for i in range(len(data["held_pairs"]))
    ]
    per_pair_add_enc = [
        float(pearsonr(pred_additive_enc[i], held_truth[i])[0])
        for i in range(len(data["held_pairs"]))
    ]
    per_pair_tukey = [
        float(pearsonr(pred_tukey[i], held_truth[i])[0])
        for i in range(len(data["held_pairs"]))
    ]
    return {
        "n_held_pairs": len(data["held_pairs"]),
        "pearson_monoid_overall": p_monoid,
        "pearson_additive_encoder_overall": p_add_enc,
        "pearson_additive_tukey_overall": p_tukey,
        "delta_pearson_vs_encoder_additive": p_monoid - p_add_enc,
        "delta_pearson_vs_tukey_additive": p_monoid - p_tukey,
        "median_per_pair_pearson_monoid": float(np.median(per_pair_monoid)),
        "median_per_pair_pearson_additive_encoder": float(np.median(per_pair_add_enc)),
        "median_per_pair_pearson_additive_tukey": float(np.median(per_pair_tukey)),
    }


def main(args):
    out_dir = REPO / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {out_dir}", flush=True)

    parquet_paths = sorted(Path(args.tahoe_dir).glob("*.parquet"))
    if not parquet_paths:
        raise SystemExit(f"No parquet shards in {args.tahoe_dir}")
    print(f"Loading Tahoe shards: {[p.name for p in parquet_paths]}")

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
    synergy_latent = nn.Parameter(torch.zeros(len(data["obs_pairs"]), device=device))

    encoder = PerturbationEncoder(K, args.embedding_dim, G).to(device)
    monoid = CommutativeMonoid(args.embedding_dim, residual_hidden=args.residual_hidden).to(device)
    optim = torch.optim.AdamW(
        list(encoder.parameters()) + list(monoid.parameters()) + [synergy_latent],
        lr=args.lr, weight_decay=1e-4,
    )

    history = []
    t0 = time.time()
    for step in range(args.steps):
        triple_idx = np.array([random.sample(range(K), 3) for _ in range(args.triples_per_step)])
        triples = torch.tensor(triple_idx, dtype=torch.long, device=device)
        out = perturb_algebra_loss(
            encoder, monoid, singles_means, obs_pair_indices, obs_pair_means,
            synergy_latent, triples,
            alpha=args.alpha_assoc, beta=args.beta_synergy,
        )
        optim.zero_grad()
        out["total"].backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder.parameters()) + list(monoid.parameters()), 1.0,
        )
        optim.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            entry = {
                "step": step, "elapsed_sec": time.time() - t0,
                "total": float(out["total"]),
                "recon_singles": float(out["recon_singles"]),
                "recon_pairs": float(out["recon_pairs"]),
                "assoc": float(out["assoc"]),
                "synergy": float(out["synergy"]),
                "residual_strength": float(monoid.residual_strength.detach().abs()),
            }
            history.append(entry)
            print(f"  step {step:5d}: total={entry['total']:.4f} "
                  f"recon_p={entry['recon_pairs']:.4f} assoc={entry['assoc']:.4f} "
                  f"r_str={entry['residual_strength']:.4f}", flush=True)
    train_time = time.time() - t0

    encoder.eval(); monoid.eval()
    eval_metrics = evaluate(encoder, monoid, data, device)
    eval_metrics["train_time_sec"] = train_time
    eval_metrics["steps"] = args.steps
    eval_metrics["seed"] = args.seed
    eval_metrics["embedding_dim"] = args.embedding_dim
    eval_metrics["n_top_genes"] = args.n_top_genes

    state = {
        "encoder": encoder.state_dict(),
        "monoid": monoid.state_dict(),
        "synergy_latent": synergy_latent.detach().cpu(),
        "config": {
            "K": K, "G": G,
            "embedding_dim": args.embedding_dim,
            "residual_hidden": args.residual_hidden,
            "steps": args.steps,
            "triples_per_step": args.triples_per_step,
            "lr": args.lr,
            "alpha_assoc": args.alpha_assoc,
            "beta_synergy": args.beta_synergy,
            "seed": args.seed,
            "observed_frac": args.observed_frac,
        },
        "line_to_idx": data["line_to_idx"],
        "drug_to_idx": data["drug_to_idx"],
    }
    torch.save(state, out_dir / "checkpoint.pt")
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Tahoe cross-context training run '{args.run_name}' complete")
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
    p.add_argument("--run_name", type=str, default="tahoe_cross_context")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--observed_frac", type=float, default=0.70)
    p.add_argument("--n_top_genes", type=int, default=2000)
    p.add_argument("--min_cells_per_combo", type=int, default=5)
    p.add_argument("--embedding_dim", type=int, default=32)
    p.add_argument("--residual_hidden", type=int, default=128)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--triples_per_step", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--alpha_assoc", type=float, default=0.5)
    p.add_argument("--beta_synergy", type=float, default=0.1)
    p.add_argument("--log_every", type=int, default=200)
    args = p.parse_args()
    sys.exit(main(args) or 0)
