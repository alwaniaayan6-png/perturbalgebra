"""Batch synergistic top-quartile analysis: process all Norman checkpoints in one pass.

Loads Norman 2019 once, then for each matching `runs/norman_*/checkpoint.pt`:
  1. Reload split using cfg["seed"] and cfg["observed_frac"]
  2. Compute Bliss-synergy magnitude on held-out pairs
  3. Identify top-quartile-by-Bliss subset
  4. Compute Pearson(monoid) - Pearson(additive) on the subset

Writes runs/{run_name}/synergistic_subset_metrics.json for each checkpoint.

Per pre-registration v1 §6 row 4, the kill criterion was "PerturbAlgebra below
additive baseline + 0.02 on synergistic top-quartile". This script provides the
data needed to evaluate that criterion explicitly per seed and aggregate across
seeds. The OSF bundle (disclosed deviation #4) interpreted the threshold as
overall held-out Pearson Δ; this analysis reports both.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr

import sys
REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from perturbalgebra.data.norman import bliss_synergy_per_pair, linear_additive_deviation_per_pair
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


def synergistic_subset_metrics(
    encoder, monoid, cfg, pert_to_idx,
    singles_named, pairs_named, n_genes,
    oracle: str = "bliss",
):
    """Compute the per-seed synergistic-top-quartile delta-Pearson result.

    oracle:
      - "bliss"           — pre-registered Bliss-deviation oracle (faithful to pre-reg §11.3)
      - "linear_additive" — supplementary: ||observed - (a+b)||, cleaner for LFC data
    """
    from train_norman import build_tensors

    data = build_tensors(
        singles_named, pairs_named, n_genes,
        cfg.get("observed_frac", 0.70),
        cfg["seed"],
    )
    held_pairs = data["held_pairs"]
    held_means = data["held_means_np"]
    if len(held_pairs) < 8:
        return None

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
    if oracle == "bliss":
        score = bliss_synergy_per_pair(idx_singles, held_pair_means_dict)
    elif oracle == "linear_additive":
        score = linear_additive_deviation_per_pair(idx_singles, held_pair_means_dict)
    else:
        raise ValueError(f"Unknown oracle: {oracle}")

    sorted_held = sorted(
        range(len(held_pairs)),
        key=lambda i: score.get(held_idx_pairs[i], 0.0),
        reverse=True,
    )
    n_top = max(1, len(held_pairs) // 4)
    top_subset_indices = sorted_held[:n_top]

    held_t = torch.tensor(held_pairs, dtype=torch.long)
    with torch.no_grad():
        e_a = encoder.encode(held_t[:, 0])
        e_b = encoder.encode(held_t[:, 1])
        pred_monoid = encoder.decode(monoid(e_a, e_b)).cpu().numpy()
        pred_additive = encoder.decode(e_a + e_b).cpu().numpy()
    truth = held_means

    p_monoid_overall = float(pearsonr(pred_monoid.flatten(), truth.flatten())[0])
    p_additive_overall = float(pearsonr(pred_additive.flatten(), truth.flatten())[0])

    top_pred_monoid = pred_monoid[top_subset_indices]
    top_pred_additive = pred_additive[top_subset_indices]
    top_truth = truth[top_subset_indices]
    p_monoid_top = float(pearsonr(top_pred_monoid.flatten(), top_truth.flatten())[0])
    p_additive_top = float(pearsonr(top_pred_additive.flatten(), top_truth.flatten())[0])

    per_pair_monoid = [
        float(pearsonr(top_pred_monoid[i], top_truth[i])[0])
        for i in range(n_top)
    ]
    per_pair_additive = [
        float(pearsonr(top_pred_additive[i], top_truth[i])[0])
        for i in range(n_top)
    ]
    per_pair_monoid_all = [
        float(pearsonr(pred_monoid[i], truth[i])[0])
        for i in range(len(held_pairs))
    ]
    per_pair_additive_all = [
        float(pearsonr(pred_additive[i], truth[i])[0])
        for i in range(len(held_pairs))
    ]

    return {
        "seed": cfg["seed"],
        "embedding_dim": cfg["embedding_dim"],
        "steps": cfg["steps"],
        "use_sigma_head": cfg.get("use_sigma_head", False),
        "oracle": oracle,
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
        "median_per_pair_pearson_monoid_all": float(np.median(per_pair_monoid_all)),
        "median_per_pair_pearson_additive_all": float(np.median(per_pair_additive_all)),
        "delta_median_per_pair_all": float(
            np.median(per_pair_monoid_all) - np.median(per_pair_additive_all)
        ),
    }


def main(args):
    pattern = re.compile(args.run_pattern)
    runs = REPO / "runs"
    candidate_dirs = [
        d for d in runs.iterdir()
        if d.is_dir() and pattern.match(d.name) and (d / "checkpoint.pt").exists()
    ]
    candidate_dirs.sort(key=lambda d: d.name)
    print(f"Found {len(candidate_dirs)} checkpoints matching pattern '{args.run_pattern}'")
    for d in candidate_dirs:
        print(f"  {d.name}")

    print(f"\nLoading Norman 2019 once: {args.norman_h5ad}")
    from train_norman import load_norman_pop_means
    singles_named, pairs_named, gene_names, _ = load_norman_pop_means(args.norman_h5ad)
    n_genes = len(gene_names)

    oracles = args.oracles
    print(f"Running oracles: {oracles}")

    summary_all = {oracle: [] for oracle in oracles}
    for d in candidate_dirs:
        try:
            encoder, monoid, cfg, pert_to_idx = load_checkpoint(d)
        except Exception as e:
            print(f"  [skip] {d.name}: failed to load checkpoint: {e}")
            continue
        per_run_block = {}
        for oracle in oracles:
            try:
                metrics = synergistic_subset_metrics(
                    encoder, monoid, cfg, pert_to_idx,
                    singles_named, pairs_named, n_genes,
                    oracle=oracle,
                )
            except Exception as e:
                print(f"  [skip] {d.name} oracle={oracle}: error: {e}")
                continue
            if metrics is None:
                print(f"  [skip] {d.name}: too few held-out pairs")
                continue
            metrics["run_name"] = d.name
            per_run_block[oracle] = metrics
            summary_all[oracle].append(metrics)

        if per_run_block:
            # Primary oracle = bliss (pre-reg-faithful) when available; else first.
            primary = "bliss" if "bliss" in per_run_block else oracles[0]
            primary_metrics = per_run_block[primary]
            out_file = d / "synergistic_subset_metrics.json"
            # Backwards compat: top-level fields are the primary oracle's; nested
            # `by_oracle` stores all oracle results.
            payload = dict(primary_metrics)
            payload["by_oracle"] = per_run_block
            with open(out_file, "w") as f:
                json.dump(payload, f, indent=2)
            line = f"  {d.name:32s}  d={cfg['embedding_dim']:>2}  steps={cfg['steps']:>4}"
            for oracle in oracles:
                if oracle in per_run_block:
                    m = per_run_block[oracle]
                    line += (f"  [{oracle}] Δ_top_q={m['delta_pearson_top_quartile']:+.4f}")
            print(line)

    for oracle in oracles:
        out_summary = runs / f"synergistic_subset_summary_{oracle}.json"
        with open(out_summary, "w") as f:
            json.dump(summary_all[oracle], f, indent=2)
        print(f"Wrote summary for oracle={oracle}: {out_summary}")
    # Backwards compat: synergistic_subset_summary.json points to bliss
    if "bliss" in summary_all:
        compat = runs / "synergistic_subset_summary.json"
        with open(compat, "w") as f:
            json.dump(summary_all["bliss"], f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--norman_h5ad", type=str,
                   default=str(REPO / "data" / "Norman_2019.h5ad"))
    p.add_argument("--run_pattern", type=str,
                   default=r"^norman_(seed\d+|main|d64_seed\d+|sigma_v2_seed\d+)$")
    p.add_argument("--oracles", type=str, nargs="+",
                   default=["bliss", "linear_additive"],
                   help="Synergy oracles to run; first one becomes the primary.")
    args = p.parse_args()
    sys.exit(main(args) or 0)
