"""Wk-1 dangerous-assumption test 1: Norman synergy diversity.

Question: are the top-quartile-by-Bliss-synergy combos in Norman 2019 dominated
by < 3 distinct perturbations, or genuinely diverse?

If dominated, our empirical foundation is too thin and we fall back to LINCS combos.

Two run modes:
  * --synthetic: uses synthetic Norman-shaped data (fast smoke test of the code path).
  * --norman_h5ad <path>: uses real Norman 2019 anndata pulled from scperturb.

For real Norman:
  1. Pull from scperturb: https://projects.sanderlab.org/scperturb/
     File: Norman_2019.h5ad (~5 GB).
  2. Or via huggingface: huggingface.co/datasets/EleutherAI/openassistant-perturbations
  3. Save to data/Norman_2019.h5ad and pass --norman_h5ad data/Norman_2019.h5ad.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))

from perturbalgebra.data.norman import (
    bliss_synergy_per_pair,
    synergy_diversity_check,
    top_quartile_synergistic,
)


def synthetic_norman_shape(seed: int = 0) -> tuple[dict, dict]:
    """Build synthetic Norman-shaped data: ~150 single perturbations, ~137 combos,
    ~5000 genes. Per-gene effects + a controlled distribution of Bliss synergy
    magnitudes (some pairs synergistic, most additive)."""
    rng = np.random.default_rng(seed)
    n_singles = 150
    n_combos = 137
    n_genes = 5000

    # Single effects: each perturbation shifts ~5% of genes
    singles = {}
    for k in range(n_singles):
        v = np.zeros(n_genes)
        n_shift = max(1, int(n_genes * 0.05))
        idx = rng.choice(n_genes, n_shift, replace=False)
        v[idx] = rng.standard_normal(n_shift) * 0.5
        singles[k] = v

    # Combos: pick random pairs, simulate Bliss synergy
    pair_keys = []
    pair_effects = {}
    for _ in range(n_combos):
        a, b = rng.choice(n_singles, 2, replace=False).tolist()
        if (a, b) in pair_effects or (b, a) in pair_effects:
            continue
        # 30% synergistic with magnitude ~ |Normal(0, 0.5)|; 70% nearly Bliss-additive
        bliss = singles[a] + singles[b] - singles[a] * singles[b]
        if rng.uniform() < 0.3:
            synergy_vec = rng.standard_normal(n_genes) * 0.5 * rng.choice([-1, 1])
            pair_effects[(min(a, b), max(a, b))] = bliss + synergy_vec
        else:
            pair_effects[(min(a, b), max(a, b))] = bliss + rng.standard_normal(n_genes) * 0.05
        pair_keys.append((min(a, b), max(a, b)))
    return singles, pair_effects


def real_norman_loader(h5ad_path: str) -> tuple[dict, dict]:
    """Load real Norman 2019 anndata and compute per-perturbation mean expression vectors."""
    try:
        import anndata as ad
    except ImportError:
        print("ERROR: anndata not installed. pip install anndata.")
        sys.exit(2)

    print(f"Loading {h5ad_path} ...")
    adata = ad.read_h5ad(h5ad_path)
    # Norman 2019 has obs['perturbation_name'] like "AHR" (single) or "AHR+KLF1" (combo)
    # Different scperturb versions use different column names; try the canonical scperturb harmonized name.
    pert_col = None
    for c in ["perturbation", "perturbation_name", "perturbation_label", "guide_identity"]:
        if c in adata.obs.columns:
            pert_col = c; break
    if pert_col is None:
        raise ValueError(f"Could not find perturbation column in {adata.obs.columns}")

    # Mean expression vector per perturbation; subtract control mean to get effect.
    # adata.X may be a scipy sparse matrix; current scipy requires numpy boolean
    # arrays (not pandas Series) for boolean-mask row indexing.
    pert_series = adata.obs[pert_col].astype(str)
    control_labels = {"non-targeting", "control", "ctrl", "NT", "nan", "None"}
    is_control = pert_series.isin(control_labels).to_numpy()
    if is_control.sum() == 0:
        is_control = adata.obs[pert_col].isna().to_numpy()
    if is_control.sum() == 0:
        raise ValueError("Could not identify control cells in Norman anndata")
    control_mean = np.asarray(adata.X[is_control].mean(axis=0)).flatten()

    # scperturb-harmonized Norman uses underscore as the combo separator
    # ("SET_KLF1") and provides an authoritative nperts column. Use nperts to
    # classify singles vs combos rather than substring heuristics, since some
    # gene symbols themselves contain underscores in other datasets.
    if "nperts" not in adata.obs.columns:
        raise ValueError("Expected 'nperts' column in Norman anndata obs")
    nperts = adata.obs["nperts"].to_numpy()

    singles: dict[int, np.ndarray] = {}
    pairs: dict[tuple, np.ndarray] = {}
    pert_to_idx: dict[str, int] = {}
    def _idx(name: str) -> int:
        nonlocal next_idx
        if name not in pert_to_idx:
            pert_to_idx[name] = next_idx; next_idx += 1
        return pert_to_idx[name]
    next_idx = 0

    # Pass 1: register singles first so pair-component lookups have stable indices
    for pert_name in pert_series.dropna().unique():
        if pert_name in control_labels:
            continue
        mask = ((pert_series == pert_name).to_numpy()) & (nperts == 1)
        if mask.sum() < 5:
            continue
        eff = np.asarray(adata.X[mask].mean(axis=0)).flatten() - control_mean
        singles[_idx(pert_name)] = eff

    # Pass 2: combos
    for pert_name in pert_series.dropna().unique():
        if pert_name in control_labels:
            continue
        mask = ((pert_series == pert_name).to_numpy()) & (nperts == 2)
        if mask.sum() < 5:
            continue
        parts = str(pert_name).split("_")
        if len(parts) != 2:
            continue
        a_name, b_name = parts[0].strip(), parts[1].strip()
        # Both components must have been observed as singles for Bliss synergy
        if a_name not in pert_to_idx or b_name not in pert_to_idx:
            continue
        a, b = pert_to_idx[a_name], pert_to_idx[b_name]
        if a == b:
            continue
        eff = np.asarray(adata.X[mask].mean(axis=0)).flatten() - control_mean
        pairs[(min(a, b), max(a, b))] = eff

    print(f"Loaded {len(singles)} singles, {len(pairs)} combos from real Norman anndata")
    return singles, pairs


def main(args):
    if args.norman_h5ad:
        singles, pairs = real_norman_loader(args.norman_h5ad)
        mode = "real"
    else:
        print("Running synthetic-mode Norman shape check (smoke test)")
        singles, pairs = synthetic_norman_shape(seed=args.seed)
        mode = "synthetic"

    bliss = bliss_synergy_per_pair(singles, pairs)
    if not bliss:
        print("ERROR: no pairs survived Bliss computation")
        sys.exit(2)

    diversity = synergy_diversity_check(bliss, diversity_floor=args.diversity_floor)
    top_pairs = top_quartile_synergistic(bliss)

    # Distribution stats
    magnitudes = sorted(bliss.values(), reverse=True)
    summary = {
        "mode": mode,
        "n_singles": len(singles),
        "n_pairs": len(pairs),
        "n_pairs_with_bliss": len(bliss),
        "top_quartile_size": len(top_pairs),
        "n_unique_perturbations_in_top": diversity["n_unique_perturbations_in_top"],
        "diversity_floor": args.diversity_floor,
        "dominated": diversity["dominated"],
        "top_quartile_examples": [list(p) for p in top_pairs[:10]],
        "magnitude_quantiles": {
            "p10": float(np.percentile(magnitudes, 10)),
            "p25": float(np.percentile(magnitudes, 25)),
            "p50": float(np.percentile(magnitudes, 50)),
            "p75": float(np.percentile(magnitudes, 75)),
            "p90": float(np.percentile(magnitudes, 90)),
        },
    }
    out_file = REPO / "runs" / f"test1_norman_synergy_diversity_{mode}_seed{args.seed}.json"
    out_file.parent.mkdir(exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"WK-1 TEST 1 RESULT — Norman synergy diversity ({mode} mode)")
    print("=" * 60)
    print(f"  Top-quartile size:                  {len(top_pairs)}")
    print(f"  Unique perturbations in top:        {diversity['n_unique_perturbations_in_top']}")
    print(f"  Diversity floor:                    {args.diversity_floor}")
    print(f"  Dominated (< floor unique perts):   {'YES (FAIL)' if diversity['dominated'] else 'NO (PASS)'}")
    print(f"  Magnitude quantiles: p25={summary['magnitude_quantiles']['p25']:.3f} "
          f"p50={summary['magnitude_quantiles']['p50']:.3f} p75={summary['magnitude_quantiles']['p75']:.3f}")
    print(f"  Result file: {out_file}")
    print("=" * 60)
    return 1 if diversity["dominated"] else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--norman_h5ad", type=str, default=None,
                   help="Path to real Norman 2019 anndata (h5ad). If omitted, runs synthetic-mode smoke test.")
    p.add_argument("--diversity_floor", type=int, default=3,
                   help="Minimum number of unique perturbations expected in the top-quartile.")
    args = p.parse_args()
    sys.exit(main(args))
