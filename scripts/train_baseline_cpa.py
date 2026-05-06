"""CPA (Compositional Perturbation Autoencoder) baseline wrapper for Norman 2019.

CPA from Lotfollahi et al. 2023 (MSB). The cpa-tools pip package fails to
install on Python 3.13 (PyYAML cython build issue); this script is intended
to run inside a Python 3.11 environment (e.g. a Modal image).

The script handles import failures gracefully: if cpa-tools isn't available,
it writes a FAILED_IMPORT status JSON and exits non-zero. The same pattern is
used for split, train, and eval failures so a partial run still leaves a
diagnostic artifact in `runs/{run_name}/eval_metrics.json`.

Output: runs/{run_name}/eval_metrics.json with the same shape conventions as
the GEARS wrapper (status, error, traceback, test_metrics).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent


def main(args):
    out_dir = REPO / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "eval_metrics.json"

    try:
        import torch
        import anndata as ad
        import scanpy as sc
        import scipy.sparse as sp
        import scvi
        import cpa
        print(f"cpa-tools version: {getattr(cpa, '__version__', 'unknown')}", flush=True)
        scvi.settings.seed = args.seed
    except ImportError as e:
        result = {
            "method": "CPA",
            "status": "FAILED_IMPORT",
            "error": repr(e),
            "note": "cpa-tools needs Python 3.11; install via "
                    "`pip install cpa-tools` in a Py3.11 venv or Modal image.",
        }
        with open(metrics_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"CPA import failed: {e}")
        return 2

    print(f"Loading Norman from {args.norman_h5ad} ...", flush=True)
    adata = ad.read_h5ad(args.norman_h5ad)
    pert = adata.obs["perturbation"].astype(str)
    nperts = adata.obs["nperts"].to_numpy()

    # CPA expects condition column with format 'A' for single, 'A+B' for combo,
    # and 'control' (or similar) for control. Build it.
    cond = []
    for p, n in zip(pert, nperts):
        if p in ("control", "ctrl", "non-targeting", "NT"):
            cond.append("ctrl")
        elif n == 1:
            cond.append(f"{p}")
        elif n == 2:
            parts = p.split("_")
            if len(parts) == 2:
                cond.append(f"{parts[0]}+{parts[1]}")
            else:
                cond.append(f"{p}")
        else:
            cond.append("ctrl")
    adata.obs["condition"] = cond
    adata.obs["cell_type"] = "K562"
    # CPA requires a dosage column; Norman is a CRISPR perturbation experiment
    # without a dose variable, so we set dose=1.0 uniformly.
    adata.obs["dose"] = 1.0

    # CPA-style split column: train / valid / test
    rng = np.random.default_rng(args.seed)
    unique_combos = sorted({c for c in cond if "+" in c})
    rng.shuffle(unique_combos)
    n_combos = len(unique_combos)
    n_test = max(1, int(0.30 * n_combos))
    test_combos = set(unique_combos[:n_test])
    split = []
    for c in cond:
        if c == "ctrl":
            split.append("train")
        elif c in test_combos:
            split.append("test")
        else:
            split.append("train")
    adata.obs["split"] = split

    try:
        cpa.CPA.setup_anndata(
            adata,
            perturbation_key="condition",
            control_group="ctrl",
            dosage_key="dose",
            categorical_covariate_keys=["cell_type"],
            is_count_data=False,
        )
    except Exception as e:
        result = {
            "method": "CPA",
            "status": "FAILED_SETUP",
            "error": repr(e),
            "traceback": traceback.format_exc(),
        }
        with open(metrics_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"CPA setup failed:\n{traceback.format_exc()}")
        return 3

    try:
        # Seeding via scvi (already set above); cpa.CPA does not accept a seed kwarg.
        # cpa-tools 0.8.8 simplified the constructor — no separate adv kwargs.
        model = cpa.CPA(
            adata=adata,
            split_key="split",
            train_split="train",
            valid_split="train",  # no separate valid; CPA accepts overlap
            test_split="test",
            n_latent=args.n_latent,
            n_hidden_encoder=256,
            n_layers_encoder=2,
            n_hidden_decoder=256,
            n_layers_decoder=2,
            use_batch_norm_encoder=True,
            use_batch_norm_decoder=True,
            dropout_rate_encoder=0.1,
            dropout_rate_decoder=0.1,
        )
    except Exception as e:
        result = {
            "method": "CPA",
            "status": "FAILED_INIT",
            "error": repr(e),
            "traceback": traceback.format_exc(),
        }
        with open(metrics_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"CPA init failed:\n{traceback.format_exc()}")
        return 4

    t0 = time.time()
    try:
        model.train(
            max_epochs=args.epochs,
            use_gpu=torch.cuda.is_available(),
            batch_size=args.batch_size,
            plan_kwargs={"lr": 1e-3},
            early_stopping_patience=20,
            check_val_every_n_epoch=10,
        )
    except Exception as e:
        result = {
            "method": "CPA",
            "status": "FAILED_TRAIN",
            "error": repr(e),
            "traceback": traceback.format_exc(),
        }
        with open(metrics_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"CPA training failed:\n{traceback.format_exc()}")
        return 5
    train_time = time.time() - t0

    try:
        # Predict mean expression on held-out combos using CPA's predict() which
        # writes predictions to adata.obsm["CPA_pred"] in-place. We then read
        # that key and compute Pearson against the observed mean.
        from scipy.stats import pearsonr
        cond_arr = np.array(cond)
        split_arr = np.array(split)
        test_mask = split_arr == "test"
        test_combos_arr = cond_arr[test_mask]
        unique_test = sorted(set(test_combos_arr))

        # First, run predict on the whole adata; CPA writes to adata.obsm
        try:
            model.predict(adata=adata, batch_size=args.batch_size)
        except TypeError:
            # Older API: just predict()
            model.predict()
        pred_key = None
        for k in adata.obsm.keys():
            if "CPA" in k or "pred" in k.lower():
                pred_key = k
                break
        if pred_key is None:
            raise RuntimeError(
                f"No CPA prediction key in adata.obsm: {list(adata.obsm.keys())}"
            )
        print(f"CPA prediction stored in adata.obsm['{pred_key}']", flush=True)
        preds = adata.obsm[pred_key]

        def _dense_mean(mat, mask):
            sub = mat[mask] if hasattr(mat, "__getitem__") else mat
            if sp.issparse(sub):
                return np.asarray(sub.mean(axis=0)).flatten()
            return np.asarray(sub).mean(axis=0)

        per_pair_pearson = []
        for combo in unique_test:
            cells_in_combo = test_mask & (cond_arr == combo)
            if cells_in_combo.sum() < 5:
                continue
            try:
                pred_mean = _dense_mean(preds, cells_in_combo)
                obs_mean = _dense_mean(adata.X, cells_in_combo)
                if np.std(pred_mean) > 1e-9 and np.std(obs_mean) > 1e-9:
                    per_pair_pearson.append(float(pearsonr(pred_mean, obs_mean)[0]))
            except Exception:
                continue
    except Exception as e:
        result = {
            "method": "CPA",
            "status": "FAILED_EVAL",
            "error": repr(e),
            "traceback": traceback.format_exc(),
            "epochs": args.epochs,
            "train_time_sec": train_time,
        }
        with open(metrics_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"CPA eval failed:\n{traceback.format_exc()}")
        return 6

    status = "OK" if len(per_pair_pearson) >= 5 else "FAILED_EVAL_LOW_COVERAGE"
    result = {
        "method": "CPA",
        "status": status,
        "epochs": args.epochs,
        "train_time_sec": train_time,
        "n_test_combos": len(per_pair_pearson),
        "split_note": (
            "70/30 train/test on combos, random partition, no Bliss-magnitude "
            "stratification — deviation from PerturbAlgebra Norman pre-reg "
            "(80/10/10 stratified). Comparison-table cell is approximate."
        ),
        "mean_per_pair_pearson": float(np.mean(per_pair_pearson)) if per_pair_pearson else None,
        "median_per_pair_pearson": float(np.median(per_pair_pearson)) if per_pair_pearson else None,
        "std_per_pair_pearson": float(np.std(per_pair_pearson)) if per_pair_pearson else None,
        "per_pair_pearson_values": per_pair_pearson,
    }
    with open(metrics_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"CPA done; metrics in {metrics_path}")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--norman_h5ad", type=str,
                   default=str(REPO / "data" / "Norman_2019.h5ad"))
    p.add_argument("--run_name", type=str, default="cpa_norman")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--n_latent", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=128)
    args = p.parse_args()
    sys.exit(main(args))
