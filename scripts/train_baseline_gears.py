"""GEARS baseline wrapper for Norman 2019 (cell-gears package).

Loads Norman in GEARS' expected format, trains GEARS, evaluates on the same
held-out pair set used by PerturbAlgebra. This is a best-effort wrapper —
GEARS is heavyweight (graph-based, requires Gene Ontology), and a fully
faithful run takes hours on GPU. We run a short training pass (50 epochs) to
demonstrate the comparison plumbing works; final-quality numbers require a
longer run.

Output: runs/{run_name}/eval_metrics.json with the same shape as
scripts/train_norman.py for direct comparison.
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
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))


def main(args):
    out_dir = REPO / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "eval_metrics.json"

    try:
        import torch
        import anndata as ad
        from gears import GEARS, PertData
    except ImportError as e:
        result = {
            "method": "GEARS",
            "status": "FAILED_IMPORT",
            "error": repr(e),
            "note": "cell-gears installed but a transitive dep is missing. "
                    "Try: pip install dcor torch-geometric.",
        }
        with open(metrics_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"GEARS import failed: {e}")
        return 2

    # GEARS expects an AnnData with specific obs columns: 'condition', 'cell_type'.
    # 'condition' is e.g. 'A+ctrl' for single A, 'A+B' for combo, 'ctrl' for control.
    print("Loading Norman and converting to GEARS format ...", flush=True)
    adata = ad.read_h5ad(args.norman_h5ad)
    pert = adata.obs["perturbation"].astype(str)
    nperts = adata.obs["nperts"].to_numpy()
    cond = []
    for p, n in zip(pert, nperts):
        if p in ("control", "ctrl", "non-targeting", "NT"):
            cond.append("ctrl")
        elif n == 1:
            cond.append(f"{p}+ctrl")
        elif n == 2:
            parts = p.split("_")
            if len(parts) == 2:
                cond.append(f"{parts[0]}+{parts[1]}")
            else:
                cond.append(f"{p}+ctrl")
        else:
            cond.append("ctrl")
    adata.obs["condition"] = cond
    adata.obs["cell_type"] = "K562"
    # GEARS PertData expects a 'gene_name' column on adata.var
    if "gene_name" not in adata.var.columns:
        adata.var["gene_name"] = adata.var_names.astype(str)

    # GEARS PertData wants a directory it can save to
    gears_dir = out_dir / "gears_data"
    gears_dir.mkdir(parents=True, exist_ok=True)
    pert_data = PertData(str(gears_dir))
    try:
        pert_data.new_data_process(dataset_name="norman2019_pa", adata=adata)
    except Exception as e:
        result = {
            "method": "GEARS",
            "status": "FAILED_PROCESS",
            "error": repr(e),
            "traceback": traceback.format_exc(),
        }
        with open(metrics_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"GEARS data processing failed:\n{traceback.format_exc()}")
        return 3

    try:
        pert_data.prepare_split(split="combo_seen0", seed=args.seed,
                                train_gene_set_size=0.7)
        pert_data.get_dataloader(batch_size=args.batch_size,
                                 test_batch_size=args.batch_size)
    except Exception as e:
        result = {
            "method": "GEARS",
            "status": "FAILED_SPLIT",
            "error": repr(e),
            "traceback": traceback.format_exc(),
        }
        with open(metrics_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"GEARS split/dataloader failed:\n{traceback.format_exc()}")
        return 5

    device = "cpu" if not torch.cuda.is_available() else "cuda"
    model = GEARS(pert_data, device=device,
                  weight_bias_track=False, proj_name="pa", exp_name="pa_short")
    model.model_initialize(hidden_size=64, num_go_gnn_layers=1,
                           num_gene_gnn_layers=1)

    t0 = time.time()
    try:
        model.train(epochs=args.epochs, lr=1e-3)
    except Exception as e:
        result = {
            "method": "GEARS",
            "status": "FAILED_TRAIN",
            "error": repr(e),
            "traceback": traceback.format_exc(),
        }
        with open(metrics_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"GEARS training failed:\n{traceback.format_exc()}")
        return 4
    train_time = time.time() - t0

    # Held-out eval: GEARS' compute_metrics takes a results dict from evaluate()
    try:
        from gears.inference import compute_metrics, evaluate
        test_loader = pert_data.dataloader["test_loader"]
        results = evaluate(test_loader, model.best_model, uncertainty=False,
                           device=device)
        test_metrics, test_metrics_pert = compute_metrics(results)
    except Exception as e:
        result = {
            "method": "GEARS",
            "status": "FAILED_EVAL",
            "error": repr(e),
            "traceback": traceback.format_exc(),
            "epochs": args.epochs,
            "train_time_sec": train_time,
            "device": device,
        }
        with open(metrics_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"GEARS eval failed:\n{traceback.format_exc()}")
        return 6

    def _to_jsonable(d):
        out = {}
        for k, v in d.items():
            if hasattr(v, "tolist"):
                out[k] = v.tolist()
            elif hasattr(v, "__float__"):
                try:
                    out[k] = float(v)
                except Exception:
                    out[k] = repr(v)
            elif isinstance(v, dict):
                out[k] = _to_jsonable(v)
            else:
                out[k] = v
        return out

    result = {
        "method": "GEARS",
        "status": "OK",
        "epochs": args.epochs, "train_time_sec": train_time, "device": device,
        "test_metrics": _to_jsonable(test_metrics),
        "test_metrics_per_pert": _to_jsonable(test_metrics_pert),
    }
    with open(metrics_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"GEARS done; metrics in {metrics_path}")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--norman_h5ad", type=str,
                   default=str(REPO / "data" / "Norman_2019.h5ad"))
    p.add_argument("--run_name", type=str, default="gears_norman")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=10,
                   help="Short demo run; full GEARS uses 100+ epochs.")
    p.add_argument("--batch_size", type=int, default=128)
    args = p.parse_args()
    sys.exit(main(args))
