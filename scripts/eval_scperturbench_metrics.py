#!/usr/bin/env python
"""Compute scPerturBench metrics for a CAL-Perturb checkpoint on Norman / Replogle.

Loads a saved (encoder, monoid) checkpoint, predicts pair effects on the
held-out split for the requested cohort, and writes the 6 scPerturBench
metrics plus K5 mode-collapse statistics.

Output: runs/scperturbench_<cohort>_<config_tag>.json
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
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from perturbalgebra.model.encoder import PerturbationEncoder
from perturbalgebra.model.monoid import CommutativeMonoid
from perturbalgebra.wrappers.scperturbench import evaluate_scperturbench


def _load_pop_means(cohort: str, path: Path):
    if cohort == "norman":
        from train_norman import load_norman_pop_means
        singles, pairs, gene_names, _ = load_norman_pop_means(str(path))
        return singles, pairs, gene_names
    if cohort == "replogle":
        # The prep script saves the LFC pop-means directly into the h5ad; load
        # rows by perturbation column.
        import anndata as ad
        adata = ad.read_h5ad(str(path))
        singles = {}
        pairs = {}
        for i, row in adata.obs.iterrows():
            name = str(row["perturbation"])
            nperts = int(row["nperts"])
            vec = np.asarray(adata.X[adata.obs.index.get_loc(i)]).flatten().astype(np.float32)
            if nperts == 1:
                singles[str(row.get("gene_A", name))] = vec
            elif nperts == 2:
                a = str(row["gene_A"]) if "gene_A" in row.index else name.split("+")[0]
                b = str(row["gene_B"]) if "gene_B" in row.index else name.split("+")[1]
                pairs[tuple(sorted([a, b]))] = vec
        gene_names = list(adata.var_names)
        return singles, pairs, gene_names
    raise ValueError(f"unknown cohort {cohort}")


def _split_train_test(pairs: dict, frac_test: float, seed: int):
    rng = np.random.default_rng(seed)
    keys = sorted(pairs.keys())
    perm = rng.permutation(len(keys))
    n_test = max(1, int(round(frac_test * len(keys))))
    test_keys = [keys[i] for i in perm[:n_test]]
    return test_keys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cohort", type=str, choices=["norman", "replogle"], required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=False,
                   help="Optional checkpoint path; if omitted, evaluate the linear-additive baseline.")
    p.add_argument("--embedding_dim", type=int, default=32)
    p.add_argument("--residual_hidden", type=int, default=128)
    p.add_argument("--frac_test", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    singles, pairs, gene_names = _load_pop_means(args.cohort, args.data)
    pert_names = sorted(singles.keys())
    name_to_idx = {n: i for i, n in enumerate(pert_names)}
    K = len(pert_names)
    G = len(gene_names)
    singles_mat = np.stack([singles[n] for n in pert_names], axis=0).astype(np.float32)

    # Restrict to pairs where both singles are known
    valid_pairs = {k: v for k, v in pairs.items() if k[0] in name_to_idx and k[1] in name_to_idx}
    print(f"cohort={args.cohort} K={K} G={G} n_valid_pairs={len(valid_pairs)}")

    test_keys = _split_train_test(valid_pairs, args.frac_test, args.seed)
    obs_test = np.stack([valid_pairs[k] for k in test_keys], axis=0).astype(np.float32)
    test_pair_idx = np.asarray([(name_to_idx[a], name_to_idx[b]) for (a, b) in test_keys])

    if args.ckpt is not None and args.ckpt.exists():
        encoder = PerturbationEncoder(K, args.embedding_dim, G)
        monoid = CommutativeMonoid(args.embedding_dim, residual_hidden=args.residual_hidden)
        state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        # checkpoint format from train_norman.py: dict with 'encoder', 'monoid'
        if "encoder" in state and "monoid" in state:
            encoder.load_state_dict(state["encoder"])
            monoid.load_state_dict(state["monoid"])
        else:
            raise ValueError("checkpoint must contain 'encoder' and 'monoid' state dicts")
        encoder.eval(); monoid.eval()
        with torch.no_grad():
            held_t = torch.tensor(test_pair_idx, dtype=torch.long)
            e_a = encoder.encode(held_t[:, 0])
            e_b = encoder.encode(held_t[:, 1])
            pred = encoder.decode(monoid(e_a, e_b)).numpy()
        model_tag = f"monoid_d{args.embedding_dim}"
    else:
        # Linear-additive baseline: singles[a] + singles[b]
        pred = singles_mat[test_pair_idx[:, 0]] + singles_mat[test_pair_idx[:, 1]]
        model_tag = "linear_additive_baseline"

    report = evaluate_scperturbench(pred.astype(np.float32), obs_test, top_k_degs=50)
    out = {
        "cohort": args.cohort,
        "data_path": str(args.data),
        "ckpt": str(args.ckpt) if args.ckpt is not None else None,
        "model_tag": model_tag,
        "n_test_pairs": len(test_keys),
        "seed": args.seed,
        "metrics": report.to_dict(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str))
    print(f"wrote {args.out}")
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
